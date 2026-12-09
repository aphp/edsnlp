import asyncio
import threading
import time
from copy import copy

import pytest

import edsnlp
from edsnlp.core.stream import (
    Batchable,
    BatchifyOp,
    MapBatchesOp,
    Stream,
    UnbatchifyOp,
)
from edsnlp.data.converters import InputConverterError
from edsnlp.utils.batching import batchify_by_fragment, batchify_by_length_sum


def prepare_gpu_error_batch(batch, device):
    return list(batch)


def raise_on_bad_gpu_batch(batch):
    if "bad" in batch:
        raise ValueError("bad gpu batch")
    return {"items": [item.upper() for item in batch]}


def postprocess_gpu_error_batch(docs, result, inputs=None):
    return result["items"]


def uppercase_batch(batch):
    return [item.upper() for item in batch]


def wait_and_return(item):
    time.sleep(0.02)
    return item


def batch_sizes(batch):
    return [len(batch)] * len(batch)


def fail_on_rule(doc):
    if doc.text == "fail rule":
        raise ValueError("rule error")
    return doc


def twice(doc):
    yield doc
    yield doc


class FailingBatchPipe:
    """
    The FailingBatchPipe processes whole batches like a trainable component, and fails
    on a batch that contains the text "fail batch"
    """

    def batch_process(self, docs):
        if any(doc.text == "fail batch" for doc in docs):
            raise ValueError("batch error")
        return docs

    def __call__(self, doc):
        return self.batch_process([doc])[0]


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_executor_validation():
    with pytest.raises(ValueError, match="greater than or equal to zero"):
        edsnlp.data.from_queue(batch_wait_timeout=-0.1)
    with pytest.raises(ValueError, match="from_queue"):
        Stream().executor()

    stream = Stream(ops=[BatchifyOp(None, batchify_by_fragment)]).set_processing(
        backend="multiprocessing",
        num_cpu_workers=2,
        worker_assignment="dynamic",
    )
    with pytest.raises(ValueError, match="fragment or dataset boundaries"):
        stream._make_stages(split_torch_pipes=False)


@pytest.mark.anyio
async def test_executor_converter():
    nlp = edsnlp.blank("eds")
    nlp.add_pipe("eds.covid")
    stream = edsnlp.data.from_queue(converter="omop").map_pipeline(nlp)
    async with stream.executor(converter="omop", span_getter="ents") as executor:
        row = await executor.submit({"note_id": "doc-1", "note_text": "Pas de covid."})
    assert row["note_id"] == "doc-1"
    assert [(ent["start_char"], ent["end_char"]) for ent in row["entities"]] == [
        (7, 12)
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "processing",
    [
        {},
        {
            "backend": "multiprocessing",
            "num_cpu_workers": 2,
            "worker_assignment": "dynamic",
        },
    ],
    ids=["simple", "multiprocessing"],
)
async def test_executor_item_error(processing):
    def raise_on_bad(item):
        if item == "bad":
            raise ValueError("bad item")
        return item.upper()

    stream = edsnlp.data.from_queue().map(raise_on_bad).set_processing(**processing)
    async with stream.executor() as executor:
        results = await asyncio.gather(
            executor.submit("foo"),
            executor.submit("bad"),
            executor.submit("bar"),
            return_exceptions=True,
        )
        assert results[0] == "FOO"
        assert isinstance(results[1], ValueError)
        assert str(results[1]) == "bad item"
        assert results[2] == "BAR"
        assert await executor.submit("baz") == "BAZ"


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore:Using fork start method with GPU workers")
@pytest.mark.parametrize(
    "processing",
    [
        {},
        {
            "backend": "multiprocessing",
            "num_cpu_workers": 1,
            "num_gpu_workers": 1,
            "gpu_worker_devices": ["cpu"],
            "worker_assignment": "dynamic",
            "process_start_method": "spawn",
        },
    ],
    ids=["simple", "multiprocessing"],
)
async def test_executor_gpu_forward_error(processing):
    pytest.importorskip("torch")

    stream = (
        edsnlp.data.from_queue()
        .map_gpu(
            prepare_gpu_error_batch,
            raise_on_bad_gpu_batch,
            postprocess=postprocess_gpu_error_batch,
            batch_size=4,
        )
        .set_processing(**processing)
    )
    async with stream.executor() as executor:
        results = await asyncio.gather(
            *[executor.submit(item) for item in ["a", "bad", "c", "d"]],
            return_exceptions=True,
        )
        assert [type(result) for result in results] == [ValueError] * 4
        assert {
            str(result) for result in results if isinstance(result, ValueError)
        } == {"bad gpu batch"}
        results = await asyncio.gather(
            *[executor.submit(item) for item in ["e", "f", "g", "h"]],
            return_exceptions=True,
        )
        assert results == ["E", "F", "G", "H"]


@pytest.mark.anyio
async def test_executor_pipeline_errors():
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(fail_on_rule, name="rule")
    nlp.add_pipe(FailingBatchPipe(), name="batch")
    # One line per batch of 2 docs, with the text of each doc (None for a doc without
    # text, which the converter rejects) and what the executor gives back for it
    no_text = repr(InputConverterError("Expected an object with a `note_text` field"))
    batches = [
        # the rule fails on the 2nd doc only
        [("ok 1", "ok 1"), ("fail rule", "ValueError('rule error')")],
        # no doc is left for the batch pipe
        [(None, no_text), ("fail rule", "ValueError('rule error')")],
        # the batch pipe fails on both docs
        [
            ("ok 2", "ValueError('batch error')"),
            ("fail batch", "ValueError('batch error')"),
        ],
        # the stream is still running
        [("ok 3", "ok 3"), ("ok 4", "ok 4")],
    ]
    texts, expected = zip(*(pair for batch in batches for pair in batch))
    docs = [
        {"note_id": idx, **({} if text is None else {"note_text": text})}
        for idx, text in enumerate(texts)
    ]

    stream = edsnlp.data.from_queue(converter="omop").map_pipeline(nlp, batch_size=2)
    async with stream.executor() as executor:
        results = await asyncio.gather(
            *map(executor.submit, docs), return_exceptions=True
        )
    answers = [res.text if hasattr(res, "text") else repr(res) for res in results]
    assert answers == list(expected)

    # Without an executor, the same pipeline stops at the first exception, and a pipe
    # can then return several docs
    nlp.add_pipe(twice, name="twice", first=True)
    for bad, error in [(docs[2], InputConverterError), (docs[5], ValueError)]:
        stream = edsnlp.data.from_iterable([docs[0], bad], converter="omop")
        with pytest.raises(error):
            list(stream.map_pipeline(nlp, batch_size=2))
    stream = edsnlp.data.from_iterable(docs[-2:], converter="omop")
    texts = [doc.text for doc in stream.map_pipeline(nlp, batch_size=2)]
    assert texts == ["ok 3", "ok 3", "ok 4", "ok 4"]


def test_queue_stream_without_executor():
    stream = edsnlp.data.from_queue(batch_wait_timeout=0.01).map(str.split).flatten()
    reader = stream.reader
    assert copy(reader).queue is reader.queue

    def feed():
        reader.queue.put("a b")
        # longer than the batch timeout, so the reader tells the batchers to cut
        time.sleep(0.05)
        reader.queue.put("c")
        reader.close()

    threading.Thread(target=feed).start()
    assert list(stream) == ["a", "b", "c"]


@pytest.mark.anyio
async def test_executor_multiprocessing_batch_timeout_flushes_tail():
    stream = Stream(
        reader=edsnlp.data.from_queue().reader,
        ops=[
            BatchifyOp(10, batchify_by_length_sum),
            MapBatchesOp(
                Batchable(uppercase_batch),
                {},
                elementwise=True,
            ),
            UnbatchifyOp(),
        ],
    ).set_processing(
        backend="multiprocessing",
        num_cpu_workers=2,
        worker_assignment="dynamic",
    )

    async with stream.executor() as executor:
        futures = [executor.submit("aa") for _ in range(18)]
        results = await asyncio.wait_for(asyncio.gather(*futures), timeout=5.0)

    assert results == ["AA"] * 18


@pytest.mark.anyio
@pytest.mark.parametrize(
    "processing",
    [
        {},
        {"backend": "multiprocessing", "num_cpu_workers": 1},
        {
            "backend": "multiprocessing",
            "num_cpu_workers": 1,
            "worker_assignment": "static",
        },
    ],
    ids=["simple", "dynamic", "static"],
)
async def test_executor_batch_timeout_takes_waiting_values(processing):
    # Each value takes 20 ms to reach the batcher, so the 7 other values are already
    # waiting when the timeout of the first one (0 s) is over. They must fill batches
    # of 4 values instead of being cut one by one
    queue_stream = edsnlp.data.from_queue(batch_wait_timeout=0).map(wait_and_return)
    stream = Stream(
        reader=queue_stream.reader,
        ops=[
            *queue_stream.ops,
            BatchifyOp(8, batchify_by_length_sum),
            MapBatchesOp(Batchable(batch_sizes), {}, elementwise=True),
            UnbatchifyOp(),
        ],
    ).set_processing(**processing)

    async with stream.executor() as executor:
        futures = [executor.submit("aa") for _ in range(8)]
        results = await asyncio.wait_for(asyncio.gather(*futures), timeout=5.0)

    assert results == [4] * 8
