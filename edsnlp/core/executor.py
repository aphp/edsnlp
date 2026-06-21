from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future
from itertools import count

from edsnlp.core.stream import Stream, StreamRecord
from edsnlp.data.base import QueueReader


class StreamExecutor:
    """
    The StreamExecutor runs a stream built with `edsnlp.data.from_queue` in a
    background thread, and gives back one awaitable per submitted value, for
    instance to serve a pipeline behind an async web framework.

    Parameters
    ----------
    stream
        Stream that reads a queue, has no writer and only elementwise operations
    """

    def __init__(self, stream: Stream):
        if not isinstance(stream.reader, QueueReader):
            raise ValueError(
                "Executors require a stream built with edsnlp.data.from_queue"
            )
        if stream.writer is not None:
            raise ValueError("Executors do not support writers")
        if stream.backend == "spark":
            raise ValueError("Executors do not support the spark backend")
        if any(not op.elementwise for op in stream.ops):
            raise ValueError("Executors require an elementwise stream")

        self.reader = stream.reader
        self._task_ids = count()
        self._closed = False
        self._error = None
        self._lock = threading.Lock()
        self._futures = {}
        # Each result goes to the awaitable of its value, so the order of the outputs
        # does not matter, and `worker_assignment="auto"` then lets any free CPU worker
        # take the next value
        self.runner = Stream(
            reader=self.reader,
            ops=stream.ops,
            config={**stream.config, "preserve_output_order": False},
        ).execute()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, item) -> asyncio.Future:
        """
        Put one value in the queue of the stream and return an awaitable that gives
        the processed value, or raises the error of this value
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Executor is closed")
            if self._error is not None:  # pragma: no cover
                raise self._error
            task_id = next(self._task_ids)
            future = self._futures[task_id] = Future()
            self.reader.queue.put(StreamRecord(task_id, item))
        return asyncio.wrap_future(future)

    def close(self):
        """
        Wait for the values that were already submitted, then stop the stream and
        its workers
        """
        with self._lock:
            if self._closed:  # pragma: no cover
                return
            self._closed = True
            self.reader.close()
        self.thread.join()

    def run(self):
        """
        Give each record that leaves the stream to the future of its submitted value,
        as the target of the background thread
        """
        error = RuntimeError("Executor closed")
        try:
            for record in self.runner:
                with self._lock:
                    future = self._futures.pop(record.id)
                # if the caller cancelled the awaitable in the meantime, we drop the
                # record
                if future.done():  # pragma: no cover
                    continue
                if record.error is not None:
                    future.set_exception(record.error)
                else:
                    future.set_result(record.value)
        except BaseException as exc:  # noqa: BLE001  # pragma: no cover
            self._error = error = exc
        # the stream ended, after close() or after a crash, so we fail the values that
        # are still waiting
        with self._lock:
            futures, self._futures = self._futures, {}
        for future in futures.values():  # pragma: no cover
            if not future.done():
                future.set_exception(error)

    async def __aenter__(self) -> "StreamExecutor":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.close()
