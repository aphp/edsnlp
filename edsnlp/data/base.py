import random
import time
import warnings
from queue import Empty, Queue
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
    Union,
)

from confit import VisibleDeprecationWarning, validate_arguments
from typing_extensions import Literal

from ..core.stream import Stream
from ..utils.batching import BATCH_TIMEOUT_SENTINEL
from ..utils.collections import flatten, shuffle
from ..utils.stream_sentinels import DatasetEndSentinel
from ..utils.typing import AsList
from .converters import FILENAME, get_dict2doc_converter, get_doc2dict_converter

QUEUE_STOP = object()


def validate_schema_overrides(columns, schema_overrides):
    """
    Reject dtype overrides for columns absent from the output
    """
    unknown = set(schema_overrides or ()) - set(columns)
    if unknown:
        raise ValueError(
            f"schema_overrides contains unknown columns: {sorted(unknown)}"
        )


def validate_schema(schema, schema_overrides, dtypes=None, dtypes_as="schema"):
    """
    Reject incompatible export options and warn when dtypes is used
    """
    if dtypes is not None:
        if schema is not None or schema_overrides is not None:
            raise ValueError("Cannot combine dtypes with schema or schema_overrides")
        warnings.warn(
            f"dtypes is deprecated, use {dtypes_as} instead",
            VisibleDeprecationWarning,
            stacklevel=3,
        )
    for types in (schema if isinstance(schema, dict) else {}, schema_overrides or {}):
        if None in types.values():
            raise ValueError("Use concrete types in schema and schema_overrides")
    if isinstance(schema, (list, dict)):
        if not schema or len(set(schema)) != len(schema):
            raise ValueError("schema must be nonempty and contain unique column names")


class BaseReader:
    DATA_FIELDS: Tuple[str] = ()
    read_in_worker: bool
    emitted_sentinels: set
    shuffle: Union[str, Literal[False]]
    rng: random.Random
    # Maximum time in seconds that a partial batch waits for more records, only set
    # on a reader whose source may stay empty for a while (see `QueueReader`)
    batch_wait_timeout: Optional[float] = None

    def read_records(self) -> Iterable[Any]:
        raise NotImplementedError()

    def read_tasks(self) -> Iterable[Any]:
        """
        Yield work descriptions expanded by :meth:`extract_task` in CPU workers
        """
        return self.read_records()

    def extract_task(self, item):
        return [item]

    def worker_copy(self):
        if self.read_in_worker:
            return self
        # new reader without data, this will not call __init__ since we use __dict__
        # to set the data
        reader = self.__class__.__new__(self.__class__)
        state = {
            k: v
            for k, v in self.__dict__.items()
            if k not in self.__class__.DATA_FIELDS
        }
        reader.__dict__ = state
        return reader


class FileBasedReader(BaseReader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read_in_worker = True

    def read_tasks(self) -> Iterable[Any]:
        while True:
            tasks = shuffle(self.files, self.rng) if self.shuffle else self.files
            yield from tasks
            yield DatasetEndSentinel()
            if not self.loop:
                break


class MemoryBasedReader(BaseReader):
    def __init__(self, read_in_worker: bool = False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read_in_worker = False

    def __repr__(self):
        return f"{self.__class__.__name__}(data={object.__repr__(self.data)})"


class BaseWriter:
    def handle_record(self, record: Union[Dict, List[Dict]]):
        for subitem in flatten(record):
            if isinstance(subitem, dict):
                subitem.pop(FILENAME, None)
        return record

    def consolidate(self, items: Iterable):
        raise NotImplementedError()


class BatchWriter(BaseWriter):
    batch_size: Optional[int] = None
    batch_fn: Callable
    write_in_worker: bool = False

    def handle_batch(self, batch):
        raise NotImplementedError()


class IterableReader(MemoryBasedReader):
    DATA_FIELDS = ("data",)

    def __init__(
        self,
        data: Iterable,
        read_in_worker: bool = False,
        shuffle: Literal["dataset", False] = False,
        seed: Optional[int] = None,
        loop: bool = False,
    ):
        super().__init__()
        self.shuffle = shuffle
        seed = seed if seed is not None else random.getrandbits(32)
        self.rng = random.Random(seed)
        self.emitted_sentinels = {"dataset"}
        self.loop = loop
        self.data = data
        self.read_in_worker = read_in_worker

    def read_records(self) -> Iterable[Any]:
        while True:
            data = self.data
            if self.shuffle == "dataset":
                data = list(data)
                self.rng.shuffle(data)
            yield from data
            yield DatasetEndSentinel()
            if not self.loop:
                break


class QueueReader(MemoryBasedReader):
    """
    The QueueReader is the source of a live stream: it gives the records put in its
    `queue`, for instance by a `StreamExecutor`, until `close` is called.

    Since new records may stop coming at any time, a record waits at most
    `batch_wait_timeout` seconds in a partial batch: once this time is over, the batch
    is cut as soon as no other record is available. The clock starts at the first
    record read after the previous timeout, so a partial batch that follows full
    batches may be cut sooner. The code that waits for the records in front of the
    batcher applies this rule:

    - with the simple backend, the batcher reads `queue` through
      `read_records_with_batch_timeout`
    - with the multiprocessing backend, the main process only passes the records
      along (`read_records`), and each CPU worker applies the rule on the queue it
      receives them from

    Parameters
    ----------
    queue
        Queue of the main process that contains the submitted records, absent from
        the copies of the reader in the CPU workers
    batch_wait_timeout
        Maximum time in seconds that a record waits in a partial batch, or None to
        wait until the batch is full
    """

    DATA_FIELDS = ("queue",)

    def __init__(
        self,
        queue: Optional[Queue] = None,
        batch_wait_timeout: Optional[float] = None,
    ):
        super().__init__()
        if batch_wait_timeout is not None and batch_wait_timeout < 0:
            raise ValueError("batch_wait_timeout must be greater than or equal to zero")
        self.queue = queue if queue is not None else Queue()
        self.batch_wait_timeout = batch_wait_timeout
        self.emitted_sentinels = set()
        self.shuffle = False

    def read_records(self) -> Iterable[Any]:
        """
        Yield the records of the queue as they come, with no batch timeout. The main
        process of the multiprocessing backend gives them to the CPU workers.
        """
        while True:
            item = self.queue.get()
            if item is QUEUE_STOP:
                break
            yield item

    def read_records_with_batch_timeout(self) -> Iterable[Any]:
        """
        Yield the records of the queue to a batcher of the same thread (simple
        backend), and a `BATCH_TIMEOUT_SENTINEL` when this batcher should cut its batch
        """
        deadline = None
        while True:
            # The clock starts at the first record read after the previous timeout.
            # Once it is over, we still take the records that are already in the
            # queue, and we only tell the batcher to cut when the queue is empty
            try:
                item = self.queue.get(
                    timeout=None
                    if deadline is None
                    else max(0, deadline - time.monotonic())
                )
            except Empty:
                yield BATCH_TIMEOUT_SENTINEL
                deadline = None
                continue

            if item is QUEUE_STOP:
                break
            if deadline is None:
                deadline = time.monotonic() + self.batch_wait_timeout
            yield item

    def close(self) -> None:
        self.queue.put(QUEUE_STOP)

    def __getstate__(self):
        # The queue stays in the main process, so the copy of the reader that a CPU
        # worker loads has none
        state = dict(self.__dict__)
        state["queue"] = None
        return state

    def __copy__(self):
        # `copy` would go through `__getstate__` and lose the queue, while a stream
        # derived from this one (eg with `map`) must read the same queue
        reader = self.__class__.__new__(self.__class__)
        reader.__dict__ = dict(self.__dict__)
        return reader

    def __repr__(self):
        return f"{self.__class__.__name__}(queue={object.__repr__(self.queue)})"


@validate_arguments
def from_iterable(
    data: Any,
    converter: Optional[AsList[Union[str, Callable]]] = None,
    read_in_worker: bool = False,
    shuffle: Literal["dataset", False] = False,
    seed: Optional[int] = None,
    loop: bool = False,
    **kwargs,
) -> Stream:
    """
    The IterableReader (or `edsnlp.data.from_iterable`) reads a list of Python objects (
    texts, dictionaries, ...) and yields documents by passing them through the
    `converter` if given, or returns them as is.

    Example
    -------
    ```{ .python .no-check }

    import edsnlp

    nlp = edsnlp.blank("eds")
    nlp.add_pipe(...)
    doc_iterator = edsnlp.data.from_iterable([{...}], nlp=nlp, converter=...)
    annotated_docs = nlp.pipe(doc_iterator)
    ```

    !!! note "Generator vs list"

        `edsnlp.data.from_iterable` returns a
        [Stream][edsnlp.core.stream.Stream].
        To iterate over the documents multiple times efficiently or to access them by
        index, you must convert it to a list

        ```{ .python .no-check }
        docs = list(edsnlp.data.from_iterable([{...}], converter=...)
        ```

    Parameters
    ----------
    data: Iterable
        The data to read
    converter: Optional[AsList[Union[str, Callable]]]
        Converters to use to convert the JSON rows of the data source to Doc objects
    read_in_worker: bool
        In multiprocessing mode, whether to read the data in the worker processes.
        If `True`, the data will be read in the worker processes, requires pickling the
        input iterable: this is mostly useful if the pickled iterable is smaller than
        the data itself (eg, an infinite generator of synthetic data). If `False`, the
        data will be read in the main process and distributed to the workers.
    kwargs:
        Additional keyword arguments to pass to the converter. These are documented
        on the [Converters](/data/converters) page.
    shuffle: Literal["dataset", False]
        Whether to shuffle the data. If "dataset", the whole dataset will be shuffled
        before starting iterating on it (at the start of every epoch if looping).
    seed: Optional[int]
        The seed to use for shuffling.
    loop: bool
        Whether to loop over the data indefinitely.

    Returns
    -------
    Stream
    """
    if not isinstance(data, Stream):
        data = Stream(
            IterableReader(
                data,
                read_in_worker=read_in_worker,
                shuffle=shuffle,
                seed=seed,
                loop=loop,
            )
        )
    if converter:
        for conv in converter:
            conv, kwargs = get_dict2doc_converter(conv, kwargs)
            data = data.map(conv, kwargs=kwargs)
    return data


@validate_arguments
def from_queue(
    queue: Optional[Queue] = None,
    converter: Optional[AsList[Union[str, Callable]]] = None,
    batch_wait_timeout: Optional[float] = 0.02,
    **kwargs,
) -> Stream:
    """
    Build a live stream from a queue.

    Items submitted to the queue are read once and processed in the order they arrive.
    The stream stops when its reader is closed. You should mostly use this when
    you wrap a stream in an executor (via `.executor()`)

    Parameters
    ----------
    queue
        Input queue, or a new in-process queue when omitted
    converter
        Converter applied to each submitted value before the stream operations
    batch_wait_timeout
        Maximum time, in seconds, that an item waits in a partial batch for more
        items. Once it is over, the batch is processed as soon as no other item
        is waiting. With None, a batch is only processed when it is full, so the
        last items wait until others are submitted.
    kwargs
        Options passed to the converter

    Returns
    -------
    Stream
        Live stream consumed by `Stream.executor`
    """
    data = Stream(QueueReader(queue=queue, batch_wait_timeout=batch_wait_timeout))
    for conv in converter or []:
        conv, kwargs = get_dict2doc_converter(conv, kwargs)
        data = data.map(conv, kwargs=kwargs)
    return data


def to_iterable(
    data: Union[Any, Stream],
    converter: Optional[Union[str, Callable]] = None,
    **kwargs,
):
    """
    `edsnlp.data.to_iterable` returns an iterator of documents, as converted by the
    `converter`. In comparison to just iterating over a Stream, this will
    also apply the `converter` to the documents, which can lower the data transfer
    overhead when using multiprocessing.

    Example
    -------
    ```{ .python .no-check }

    import edsnlp

    nlp = edsnlp.blank("eds")
    nlp.add_pipe(...)

    doc = nlp("My document with entities")

    edsnlp.data.to_iterable([doc], converter="omop")
    ```

    Parameters
    ----------
    data: Union[Any, Stream],
        The data to write (either a list of documents or a Stream).
    converter: Optional[Union[str, Callable]]
        Converter to use to convert the documents to dictionary objects.
    kwargs:
        Additional keyword arguments passed to the converter. These are documented
        on the [Converters](/data/converters) page.
    """
    data = Stream.ensure_stream(data)
    if converter:
        converter, kwargs = get_doc2dict_converter(converter, kwargs)
        data = data.map(converter, kwargs=kwargs)

    return data
