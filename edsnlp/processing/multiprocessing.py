from __future__ import annotations

import copyreg
import io
import logging
import math
import mmap
import multiprocessing
import multiprocessing.reduction
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import warnings
import weakref
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from multiprocessing.connection import wait
from multiprocessing.queues import Empty, Full
from typing import (
    Dict,
    List,
    Sequence,
    TypeVar,
    Union,
)

import dill
from tqdm import tqdm

from edsnlp.core.stream import (
    Stage,
    Stream,
    StreamRecord,
    StreamSentinel,
    fail_stream_record_batch_,
    unwrap_stream_record,
    update_stream_record_batch_,
)
from edsnlp.core.torch_component import hash_batch
from edsnlp.data.base import BatchWriter
from edsnlp.reducers import pickler_dont_save_module_dict
from edsnlp.utils.batching import BATCH_TIMEOUT_SENTINEL, BatchTimeoutSentinel
from edsnlp.utils.collections import (
    batch_compress_dict,
    decompress_dict,
)

WORKER_STOP_CHECK_INTERVAL = 5.0  # seconds
GPU_PREFETCH = 4
DEFAULT_SHARED_CPU_INPUT_QUEUE_SIZE = 2
DEFAULT_DEDICATED_CPU_INPUT_QUEUE_SIZE = 64
CPU_OUTPUT_QUEUE_SIZE = 2
# Folders where we look for a tmpfs to exchange batches between CPU and GPU workers
SHM_DIRS = ("/dev/shm", "/tmp")
# Free bytes a tmpfs needs to be used, e.g. the default 64MB /dev/shm of a container
# is too small
SHM_MIN_FREE = 1 << 30


class StopType:
    # Singleton is important since the STOP objects may be passed to
    # other processes, i.e. pickled, unpickled, while they should
    # always be the same object.
    instance = None

    def __repr__(self):
        return "STOP"

    def __new__(cls, *args, **kwargs):
        if cls.instance is None:
            cls.instance = super().__new__(cls)
        return cls.instance


STOP = StopType()


@dataclass
class BytesTensor:
    data: object
    dtype: object
    shape: tuple
    stride: tuple
    storage_offset: int
    names: object = None


@dataclass
class BytesFoldedTensor(BytesTensor):
    lengths: object = None
    data_dims: object = None
    full_names: object = None
    indexer: object = None
    mask: object = None


def is_folded_tensor(value):
    return (
        value.__class__.__name__ == "FoldedTensor"
        and hasattr(value, "lengths")
        and hasattr(value, "data_dims")
        and hasattr(value, "full_names")
    )


def batch_to_bytes(value):
    import numpy as np
    import torch

    def tensor_to_bytes(tensor):
        tensor = tensor.detach().cpu()
        shape = tuple(tensor.shape)
        stride = tuple(tensor.stride())
        storage_offset = tensor.storage_offset()
        tensor_names = getattr(tensor, "names", None)
        names = tuple(tensor_names) if tensor_names and any(tensor_names) else None
        if tensor.numel():
            min_offset = max_offset = storage_offset
            for size, step in zip(shape, stride):
                extent = (size - 1) * step
                if extent >= 0:
                    max_offset += extent
                else:  # pragma: no cover - PyTorch generally rejects negative strides
                    min_offset += extent
            element_size = tensor.element_size()
            start = min_offset * element_size
            stop = (max_offset + 1) * element_size
            storage_offset -= min_offset
            storage_view = torch.empty(0, dtype=torch.uint8).set_(
                tensor.untyped_storage(),
                start,
                (stop - start,),
                (1,),
            )
            data = storage_view.numpy().copy()
        else:
            data = np.empty(0, dtype=np.uint8)
            storage_offset = 0
        return data, tensor.dtype, shape, stride, storage_offset, names

    if is_folded_tensor(value):
        data, dtype, shape, stride, storage_offset, names = tensor_to_bytes(
            value.as_tensor()
        )
        return BytesFoldedTensor(
            data=data,
            dtype=dtype,
            shape=shape,
            stride=stride,
            storage_offset=storage_offset,
            names=names,
            lengths=value.lengths,
            data_dims=value.data_dims,
            full_names=value.full_names,
            indexer=batch_to_bytes(value.indexer),
            mask=batch_to_bytes(value._mask),
        )
    if isinstance(value, torch.Tensor):
        return BytesTensor(*tensor_to_bytes(value))
    if isinstance(value, dict):
        return {key: batch_to_bytes(item) for key, item in value.items()}
    if isinstance(value, list):
        return [batch_to_bytes(item) for item in value]
    if isinstance(value, tuple):
        return tuple(batch_to_bytes(item) for item in value)
    return value


def batch_from_bytes(value):
    import torch

    def tensor_from_bytes(value):
        if len(value.data) == 0:
            tensor = torch.empty_strided(value.shape, value.stride, dtype=value.dtype)
        else:
            storage = torch.from_numpy(value.data).view(value.dtype)
            tensor = torch.as_strided(
                storage,
                size=value.shape,
                stride=value.stride,
                storage_offset=value.storage_offset,
            )
        if value.names is not None:  # pragma: no cover
            tensor = tensor.refine_names(*value.names)
        return tensor

    if isinstance(value, BytesFoldedTensor):
        import foldedtensor as ft

        return ft.FoldedTensor(
            data=tensor_from_bytes(value),
            lengths=value.lengths,
            data_dims=value.data_dims,
            full_names=value.full_names,
            indexer=batch_from_bytes(value.indexer),
            mask=batch_from_bytes(value.mask),
        )
    if isinstance(value, BytesTensor):
        return tensor_from_bytes(value)
    if isinstance(value, dict):
        return {key: batch_from_bytes(item) for key, item in value.items()}
    if isinstance(value, list):
        return [batch_from_bytes(item) for item in value]
    if isinstance(value, tuple):
        return tuple(batch_from_bytes(item) for item in value)
    return value


@dataclass
class ShmTensor:
    """
    The ShmTensor describes a tensor stored in the file of a `ShmBatch`, as `size`
    contiguous bytes that start `offset` bytes after the beginning of the file
    """

    offset: int
    size: int
    dtype: object
    shape: tuple
    names: object = None


@dataclass
class ShmFoldedTensor:
    """
    The ShmFoldedTensor describes a `FoldedTensor` stored in the file of a `ShmBatch`,
    with a `ShmTensor` in place of its data, indexer and mask
    """

    data: ShmTensor
    lengths: object
    data_dims: object
    full_names: object
    indexer: object
    mask: object


@dataclass
class ShmBatch:
    """
    The ShmBatch is what a worker puts in a queue in place of a batch of tensors,
    once `batch_to_shm` has copied these tensors into a file

    Attributes
    ----------
    path
        File that contains the tensors, in a folder in RAM
    tree
        The batch with a `ShmTensor` in place of each tensor
    """

    path: str
    tree: object


# Files that this process created, path -> mmap. The first byte of a file is 1 from
# the moment we write a batch in it until the other process has dropped its tensors
shm_pool = {}
# Files of the other workers that this process has already mapped, path -> mmap
shm_seen = {}
# The threads of the stages of a worker share `shm_pool` and `shm_seen`
shm_lock = threading.Lock()


def to_shm_tree(value, tensors):
    """
    Replace each tensor of a batch by a `ShmTensor` that tells where `batch_to_shm`
    will copy it in the file, and append the `(offset, tensor)` pairs to `tensors`
    """
    if is_folded_tensor(value):
        return ShmFoldedTensor(
            data=to_shm_tree(value.as_tensor(), tensors),
            lengths=value.lengths,
            data_dims=value.data_dims,
            full_names=value.full_names,
            indexer=to_shm_tree(value.indexer, tensors),
            mask=to_shm_tree(value._mask, tensors),
        )
    if isinstance(value, torch.Tensor):
        value = value.detach()
        names = getattr(value, "names", None)
        names = tuple(names) if names and any(names) else None
        if names is not None:  # pragma: no cover
            value = value.rename(None)
        # The first 16 bytes of the file are kept for the flag, and each tensor
        # starts at a multiple of 16 bytes, which fits the largest dtype
        offset = 16
        if tensors:
            offset, last = tensors[-1]
            offset += -(-last.numel() * last.element_size() // 16) * 16
        tensors.append((offset, value))
        size = value.numel() * value.element_size()
        return ShmTensor(offset, size, value.dtype, tuple(value.shape), names)
    if isinstance(value, dict):
        return {key: to_shm_tree(item, tensors) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_shm_tree(item, tensors) for item in value)
    return value


def from_shm_tree(value, data):
    """
    Rebuild the batch described by the `tree` of a `ShmBatch`, each tensor is a view
    of `data`, the uint8 tensor that maps the whole file
    """
    if isinstance(value, ShmFoldedTensor):
        import foldedtensor as ft

        return ft.FoldedTensor(
            data=from_shm_tree(value.data, data),
            lengths=value.lengths,
            data_dims=value.data_dims,
            full_names=value.full_names,
            indexer=from_shm_tree(value.indexer, data),
            mask=from_shm_tree(value.mask, data),
        )
    if isinstance(value, ShmTensor):
        tensor = data[value.offset : value.offset + value.size]
        tensor = tensor.view(value.dtype).view(value.shape)
        if value.names is not None:  # pragma: no cover
            tensor = tensor.refine_names(*value.names)
        return tensor
    if isinstance(value, dict):
        return {key: from_shm_tree(item, data) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(from_shm_tree(item, data) for item in value)
    return value


def map_shm_file(path):
    """
    Map a file of batches in the memory of this process, so that `batch_to_shm` and
    `batch_from_shm` write and read its tensors in place
    """
    fd = os.open(path, os.O_RDWR)
    try:
        # MAP_POPULATE maps every page now, otherwise each first access to a page
        # (i.e. the whole first batch) goes through a page fault
        return mmap.mmap(fd, 0, flags=mmap.MAP_SHARED | mmap.MAP_POPULATE)
    finally:
        os.close(fd)


def batch_to_shm(batch, shm_dir):
    """
    Prepare a batch to be put in a queue between a CPU worker and a GPU worker.

    With `batch_to_bytes`, the queue pickles the tensors and writes them into its
    pipe, then the other process reads the pipe and unpickles them, which copies
    each tensor several times. Here we copy the tensors once (straight from the GPU
    if they are there) into a file of `shm_dir`, a folder in RAM, and the queue only
    carries a `ShmBatch`, i.e. the path of this file and where each tensor is in it.
    The other process maps the file and reads the tensors in place with
    `batch_from_shm`.

    Since creating a file costs more than the copy, we reuse a file of `shm_pool`
    once the other process has dropped the tensors of the previous batch. If there
    is no `shm_dir` or no room left in it, we fall back to `batch_to_bytes`.

    Parameters
    ----------
    batch
        Nested dicts, lists and tuples of tensors, or anything else (e.g. an
        exception), which is returned as it is
    shm_dir
        Folder created by the `MultiprocessingStreamExecutor` in a tmpfs, or None
        if it found none

    Returns
    -------
    ShmBatch or object
        Value to put in the queue, that `batch_from_shm` turns back into a batch
    """
    if shm_dir is None:
        return batch_to_bytes(batch)
    tensors = []
    tree = to_shm_tree(batch, tensors)
    if not tensors:
        return batch
    offset, last = tensors[-1]
    size = offset + last.numel() * last.element_size()
    with shm_lock:
        path = next(
            (p for p, buf in shm_pool.items() if buf[0] == 0 and len(buf) >= size),
            None,
        )
        if path is None:
            path = f"{shm_dir}/{os.getpid()}-{len(shm_pool)}"
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            try:
                # We round the size up so that later batches fit in this file, and
                # we allocate it now since writing in a tmpfs that became full
                # would kill the process
                os.posix_fallocate(fd, 0, max(1 << 20, 1 << (size - 1).bit_length()))
            except OSError:
                os.unlink(path)
                return batch_to_bytes(batch)
            finally:
                os.close(fd)
            shm_pool[path] = map_shm_file(path)
        buf = shm_pool[path]
        buf[0] = 1
    data = torch.frombuffer(buf, dtype=torch.uint8)
    for offset, tensor in tensors:
        end = offset + tensor.numel() * tensor.element_size()
        data[offset:end].view(tensor.dtype).view(tensor.shape).copy_(tensor)
    return ShmBatch(path, tree)


def batch_from_shm(value):
    """
    Turn what `batch_to_shm` returned in another process back into a batch. The
    tensors of a `ShmBatch` are views of its file, which stays marked as used
    (its first byte) as long as one of these tensors is alive.
    """
    if not isinstance(value, ShmBatch):
        return batch_from_bytes(value)
    import numpy as np

    with shm_lock:
        if value.path not in shm_seen:
            shm_seen[value.path] = map_shm_file(value.path)
        buf = shm_seen[value.path]
    # torch keeps `array` alive while a tensor reads its memory, so its collection
    # tells us when to hand the file back to the process that wrote it
    array = np.frombuffer(buf, dtype=np.uint8)
    weakref.finalize(array, buf.__setitem__, 0, 0)
    return from_shm_tree(value.tree, torch.from_numpy(array))


class ForkingPickler(dill.Pickler):
    """
    ForkingPickler that uses dill instead of pickle to transfer objects between
    processes.
    """

    _extra_reducers = {}
    _copyreg_dispatch_table = copyreg.dispatch_table

    def __new__(cls, *args, **kwargs):
        result = dill.Pickler.__new__(ForkingPickler)
        # Python would not call __init__ if the original
        # multiprocessing.reduction.ForkingPickler called, leading to a call to this
        # monkey-patched __new__ method, because [original cls] != [type of result]
        # (see https://docs.python.org/3/reference/datamodel.html#basic-customization)
        # so we force the call to __init__ here
        kwargs = dict(recurse=True, byref=True, **kwargs)
        if not isinstance(result, cls):
            result.__init__(*args, **kwargs)
        return result

    def __init__(self, *args, **kwds):
        super().__init__(*args, **kwds)
        self.dispatch_table = self._copyreg_dispatch_table.copy()
        self.dispatch_table.update(self._extra_reducers)

    @classmethod
    def register(cls, type, reduce):
        """Register a reduce function for a type."""
        cls._extra_reducers[type] = reduce

    @classmethod
    def dumps(cls, obj, protocol=None, *args, **kwds):
        buf = io.BytesIO()
        cls(buf, protocol, *args, **kwds).dump(obj)
        return buf.getbuffer()

    loads = dill.loads


def replace_pickler():
    """
    Replace the default pickler used by multiprocessing with dill.
    "multiprocess" didn't work for obscure reasons (maybe the reducers / dispatchers
    are not propagated between multiprocessing and multiprocess => torch specific
    reducers might be missing ?), so this patches multiprocessing directly.
    directly.

    For some reason I do not explain, this has a massive impact on the performance of
    the multiprocessing backend. With the original pickler, the performance can be
    up to 2x slower than with our custom one.
    """
    old_pickler = multiprocessing.reduction.ForkingPickler

    before = (
        dict(ForkingPickler._extra_reducers),
        old_pickler.__new__,
        old_pickler.dumps,
        old_pickler.loads,
        old_pickler.register,
    )

    old_pickler.__new__ = ForkingPickler.__new__
    old_pickler.dumps = ForkingPickler.dumps
    old_pickler.loads = ForkingPickler.loads
    old_pickler.register = ForkingPickler.register
    ForkingPickler._extra_reducers.update(
        multiprocessing.reduction.ForkingPickler._extra_reducers  # noqa
    )

    def revert():
        (
            ForkingPickler._extra_reducers,
            old_pickler.__new__,
            old_pickler.dumps,
            old_pickler.loads,
            old_pickler.register,
        ) = before

    return revert


def cpu_count():  # pragma: no cover
    """
    Heavily inspired (partially copied) from joblib's loky
    (https://github.com/joblib/loky/blob/2c21e/loky/backend/context.py#L83)
    by Thomas Moreau and Olivier Grisel.

    Return the number of CPUs we can use to process data in parallel.

    The returned number of CPUs returns the minimum of:
     * `os.cpu_count()`
     * the CPU affinity settings
     * cgroup CPU bandwidth limit (share of total CPU time allowed in a given job)
       typically used in containerized environments like Docker

    Note that on Windows, the returned number of CPUs cannot exceed 61 (or 60 for
    Python < 3.10), see:
    https://bugs.python.org/issue26903.

    It is also always larger or equal to 1.
    """
    # Note: os.cpu_count() is allowed to return None in its docstring
    os_cpu_count = os.cpu_count() or 1
    if sys.platform == "win32":
        # Following loky's windows implementation

        _MAX_WINDOWS_WORKERS = 60
        if sys.version_info >= (3, 8):
            from concurrent.futures.process import _MAX_WINDOWS_WORKERS  # noqa

            if sys.version_info < (3, 10):
                _MAX_WINDOWS_WORKERS = _MAX_WINDOWS_WORKERS - 1
        os_cpu_count = min(os_cpu_count, _MAX_WINDOWS_WORKERS)

    cpu_count_affinity = os_cpu_count
    try:
        cpu_count_affinity = len(os.sched_getaffinity(0))
    except (NotImplementedError, AttributeError):
        pass

    # Cgroup CPU bandwidth limit available in Linux since 2.6 kernel
    cpu_count_cgroup = os_cpu_count
    cpu_max_fname = "/sys/fs/cgroup/cpu.max"
    cfs_quota_fname = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
    cfs_period_fname = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
    if os.path.exists(cpu_max_fname):
        # cgroup v2
        # https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html
        with open(cpu_max_fname) as fh:
            cpu_quota_us, cpu_period_us = fh.read().strip().split()
    elif os.path.exists(cfs_quota_fname) and os.path.exists(cfs_period_fname):
        # cgroup v1
        # https://www.kernel.org/doc/html/latest/scheduler/sched-bwc.html#management
        with open(cfs_quota_fname) as fh:
            cpu_quota_us = fh.read().strip()
        with open(cfs_period_fname) as fh:
            cpu_period_us = fh.read().strip()
    else:
        cpu_quota_us = "max"
        cpu_period_us = 100_000

    if cpu_quota_us != "max":
        cpu_quota_us = int(cpu_quota_us)
        cpu_period_us = int(cpu_period_us)
        if cpu_quota_us > 0 and cpu_period_us > 0:
            cpu_count_cgroup = math.ceil(cpu_quota_us / cpu_period_us)

    return max(1, min(os_cpu_count, cpu_count_affinity, cpu_count_cgroup))


def hdfs_or_jvm_loaded() -> bool:
    libs = ("libhdfs", "libhdfs3", "libhadoop", "libjvm")

    def loaded_libs():
        if sys.platform.startswith("linux"):
            try:
                with open("/proc/self/maps", "r") as f:
                    return re.findall(r"/[^\s]+\.so[^\s]*", f.read())
            except Exception:
                return []
        try:
            import psutil

            return [m.path for m in psutil.Process().memory_maps() if m.path]
        except Exception:
            return []

    try:
        loaded = loaded_libs()
    except Exception:
        return False
    return any(any(k in os.path.basename(p).lower() for k in libs) for p in loaded)


def get_multiprocessing_context(has_torch_pipes, process_start_method):
    methods = multiprocessing.get_all_start_methods()
    default_method = "fork" if "fork" in methods else "spawn"
    has_hdfs = hdfs_or_jvm_loaded()

    # Base choice, ie torch based pipes prefer spawn
    method = process_start_method or (
        "spawn" if has_torch_pipes or has_hdfs else default_method
    )

    # Warn for torch + fork
    if has_torch_pipes and method == "fork":
        warnings.warn(
            "Using fork start method with GPU workers may lead to deadlocks. "
            "Consider using process_start_method='spawn' instead."
        )

    # Avoid fork if HDFS/JVM already loaded
    if has_hdfs and method == "fork":
        safe = "forkserver" if "forkserver" in methods else "spawn"
        warnings.warn(
            "Using fork start method with HDFS may lead to deadlocks. "
            f"Consider using process_start_method='{safe}' instead."
        )
        method = safe

    if default_method != method:
        logging.info(f"Switching process start method to {method}")

    return multiprocessing.get_context(method)


# Should we check if the multiprocessing module of edsnlp
# is responsible for this child process before replacing the pickler ?
if (
    multiprocessing.current_process() != "MainProcess"
    or hasattr(multiprocessing, "parent_process")
    and multiprocessing.parent_process() is not None
):
    replace_pickler()


try:
    import torch.multiprocessing

    from edsnlp.utils.torch import dump, load

except (ImportError, AttributeError):  # pragma: no cover
    # noinspection PyUnusedLocal
    def load(file, *args, map_location=None, **kwargs):
        # check if path
        if isinstance(file, str):
            with open(file, "rb") as f:
                return dill.load(f, *args, **kwargs)
        return dill.load(file, *args, **kwargs)

    def dump(obj, file, skip_tensors=False, *args, **kwargs):
        old_settings = dict(dill.settings)
        try:
            dill.settings["recurse"] = False
            dill.settings["byref"] = True
            return dill.dump(obj, file, *args, **kwargs)
        finally:
            dill.settings.update(old_settings)


if os.environ.get("TORCH_SHARING_STRATEGY"):  # pragma: no cover
    try:
        torch.multiprocessing.set_sharing_strategy(os.environ["TORCH_SHARING_STRATEGY"])
    except NameError:
        pass

U = TypeVar("U")
T = TypeVar("T")


def get_dispatch_schedule(
    producer_idx: U,
    producers: Sequence[U],
    consumers: Sequence[T],
) -> List[T]:
    """
    To which consumer should a given worker/producer dispatch its data to. This
    function returns a list of consumers over a period to be determined by the
    function.

    This is actually a fun problem, because we want:
    - to distribute the data evenly between consumers
    - minimize the number of distinct unique producers sending data to the consumer
      (because we move the tensors to the GPU inside the producer, which
       creates takes a bit of VRAM for each producer)

    Parameters
    ----------
    producer_idx: U
        Index of the CPU worker
    producers: Sequence[U]
        Producers, ie workers
    consumers: Sequence[T]
        Consumers, ie devices

    Returns
    -------
    List[T]
    """
    if not (isinstance(consumers, range) and isinstance(producers, range)):
        p_range = range(len(producers))
        c_range = range(len(consumers))
        schedule = get_dispatch_schedule(
            producers.index(producer_idx), p_range, c_range
        )
        return [consumers[i] for i in schedule]

    base = []

    if consumers:
        if len(consumers) < len(producers):
            r = len(producers) % len(
                consumers
            )  # number of CPU without an easy to assign GPU
            R = producers[len(producers) - r :]
            if producer_idx not in R:
                idx = producers.index(producer_idx)
                base = [consumers[idx % len(consumers)]]
                base = base * (len(consumers) // len(base))
            else:
                base = get_dispatch_schedule(producer_idx, R, consumers)
        else:
            idx = producers.index(producer_idx)
            r = len(consumers) % len(producers)
            d = len(consumers) // len(producers)
            base = list(consumers[idx * d : (idx + 1) * d])
            base = base * len(producers)
            R = consumers[-r:]
            if r > 0:
                base = base + get_dispatch_schedule(producer_idx, producers, R)
    return base


class StopSignal(BaseException):
    pass


class Worker:
    def __init__(
        self,
        uid: str,
        num_cpu_workers: int,
        data_queues: Dict[str, multiprocessing.Queue],
        main_control_queue: multiprocessing.Queue,
        worker_control_queue: multiprocessing.Queue,
        final_barrier: multiprocessing.Barrier,
        stream_path: str,
        devices: Dict[str, Union[str, "torch.device"]],
        gpu_semaphores: Dict[str, multiprocessing.Semaphore],
        shm_dir: str | None,
    ):
        super(Worker, self).__init__()

        self.uid = uid
        self.num_cpu_workers = num_cpu_workers
        self.stream_path = stream_path
        self.stream: Stream = None  # will be assigned in run
        self.stages: List[Stage] = None  # will be assigned in run
        self.devices = devices
        self.shm_dir = shm_dir
        self.num_producers_alive = {}
        self.stop = False

        # Synchronization primitives
        self.data_queues = data_queues
        self.gpu_semaphores = gpu_semaphores
        self.main_control_queue = main_control_queue
        self.worker_control_queue = worker_control_queue
        self.final_barrier = final_barrier
        self.waiting_times = defaultdict(float)

    def on_stop(self):
        pass

    @property
    def stages_to_run(self):
        raise NotImplementedError()

    def consumer_queues(self, stage):
        raise NotImplementedError()

    def process_items(self, stage):
        raise NotImplementedError()

    def iter_tasks(self, stage, stop_mode=False):
        raise NotImplementedError()

    def run_stage_thread(self, stage):
        self.num_producers_alive[stage] = len(
            [
                name
                for name in self.data_queues
                if name.endswith(f"to-stage-{stage}_of-{self.uid}")
            ]
        )
        try:
            self.process_items(stage)
        except StopSignal:  # pragma: no cover
            if not self.stop:
                self.stop = True
                self.on_stop()
        except BaseException as e:
            if self.stop:  # pragma: no cover
                return
            self.stop = True
            self.on_stop()
            print(f"Error in {self.uid}/{stage}:\n{traceback.format_exc()}", flush=True)
            self.main_control_queue.put(e)
        finally:
            try:
                for _ in self.iter_tasks(stage=stage, stop_mode=True):
                    pass
            except StopSignal:
                pass
            for name, queue in self.consumer_queues(stage):
                queue.put(STOP)

    def run(self):
        threads = []
        try:
            device = self.devices.get(self.uid, "cpu")
            self.stream, self.stages = load(self.stream_path, map_location=device)
            self.stream.eval()
            stages_to_run = self.stages_to_run

            for stage_idx in stages_to_run:
                thread = threading.Thread(
                    target=self.run_stage_thread,
                    args=(stage_idx,),
                    daemon=True,
                    name=f"Worker-{self.uid}_stage-{stage_idx}",
                )
                threads.append(thread)
                thread.start()

            # Inform the main process that we are ready
            self.main_control_queue.put("READY")

            while not self.stop:
                try:
                    notification = self.worker_control_queue.get(
                        timeout=WORKER_STOP_CHECK_INTERVAL
                    )
                except Empty:  # pragma: no cover
                    continue
                if notification is STOP and not self.stop:
                    self.stop = True
                    self.on_stop()

        except BaseException as e:  # pragma: no cover
            if self.stop:
                return
            self.stop = True
            self.on_stop()

            # KeyboardInterrupt occurs in every process, so we don't want to print
            # it everywhere since it will be printed in the main process
            if not isinstance(e, KeyboardInterrupt):
                print(f"Error in {self.uid}:\n{traceback.format_exc()}", flush=True)
            self.main_control_queue.put(e)
        finally:
            for thread in threads:
                thread.join()
            for stage in self.stages_to_run:
                for name, queue in self.consumer_queues(stage):
                    queue.close()
                    if hasattr(queue, "join_thread"):
                        queue.join_thread()

            self.final_barrier.wait()


class CPUWorker(Worker):
    def __init__(self, *args, schedule, **kwargs):
        super().__init__(*args, **kwargs)
        self.active_batches = {}
        self.batch_devices = {}
        self.schedule = schedule
        self.stage_schedule = defaultdict(lambda: list(schedule))

    def on_stop(self):
        # Callback when stopping
        for name, sem in self.gpu_semaphores.items():
            # just unlock everything at this point
            # Ideally we shouldn't need this and let the threads finish
            # normally, but since we don't send data anymore to GPU when
            # stop is True, logically we won't receive the results from
            # the GPU and if the semaphore was just acquired before stop
            # was set to True, another thread can be stuck waiting for it
            # without any chance for the semaphore to be released.
            # So we just unlock everything here.
            sem.release()

    def process_items(self, stage):
        items = self.iter_tasks(stage)

        # If we have a torch pipe in the previous stage, we may need to postprocess the
        # results before applying subsequent ops
        if stage > 0:
            items = self.postprocess_after_forward(items, stage)

        # Apply the ops
        for op in self.stages[stage].cpu_ops:
            items = op(items)

        # If we have a torch pipe in the current stage, we need to preprocess the items
        # before sending them to the GPU workers and apply the forward pass
        if self.stages[stage].gpu_op is not None:
            self.preprocess_before_forward(items, stage)
        else:
            self.send_results(items)

    def iter_tasks(self, stage, stop_mode=False):
        if stop_mode and self.stop:
            return
        assignment = self.stream.config["resolved_worker_assignment"]
        read_tasks_in_main = self.stream.config.get("read_tasks_in_main", False)
        if self.stream.reader.read_in_worker and not read_tasks_in_main and stage == 0:
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            worker_idx = int(self.uid[3:]) + self.num_cpu_workers * local_rank
            pool_size = self.num_cpu_workers * world_size

            if stop_mode:
                return
            task_idx = 0
            for item in self.stream.reader.read_tasks():
                if self.stop:  # pragma: no cover
                    # I don't know why, sometimes when a KeyboardInterrupt is captured
                    # by the main process, and converted to a stop=True in the workers,
                    # this line is correctly reached, but the StopSignal exception is
                    # not bubbled up most of the time to `self.send_results(items)` in
                    # `CPUWorker.process_items` and therefore not caught in
                    # `self.process_items(stage)` in `Worker.run_stage_thread`.
                    # This makes the worker hang at the end instead of stopping.
                    # Simply wrapping this iter_tasks() generator in a try/except
                    # next(iterator) doesn't catch the exception when raised here, as if
                    # the exception bubbling mechanism was broken in these cases.
                    raise StopSignal()
                if isinstance(item, StreamSentinel):
                    yield item
                    continue
                if task_idx % pool_size == worker_idx:
                    for item in self.stream.reader.extract_task(item):
                        if self.stop:  # pragma: no cover
                            raise StopSignal()
                        yield item

                task_idx += 1
        else:
            last_task_idx = -1
            static = assignment == "static"
            schedule = self.stage_schedule[stage]
            # Only the first stage reads the records of the source. When this source
            # may stay empty for a while (ie a queue reader with `batch_wait_timeout`),
            # we start a clock at the first record read after the previous timeout.
            # Once it is over we still take the records that are already in the queue,
            # and we tell the batcher of this stage to cut when the queue is empty
            batch_wait = self.stream.reader.batch_wait_timeout if stage == 0 else None
            deadline = None

            while self.num_producers_alive[stage] > 0:
                if self.stop and not stop_mode:  # pragma: no cover
                    raise StopSignal()

                if stage > 0:
                    task_idx = (last_task_idx + 1) % len(schedule)
                    while schedule[task_idx] is None:  # pragma: no cover
                        task_idx = (task_idx + 1) % len(schedule)

                    if static:
                        prod = schedule[task_idx]
                    else:
                        rolled = schedule[task_idx:] + schedule[:task_idx]
                        producers = list(
                            dict.fromkeys(p for p in rolled if p is not None)
                        )
                        conns = [
                            self.data_queues[
                                f"from-{prod}_to-stage-{stage}_of-{self.uid}"
                            ]._reader
                            for prod in producers
                        ]
                        ready = wait(conns)[0]
                        prod = producers[conns.index(ready)]
                else:
                    prod = "main"

                name = f"from-{prod}_to-stage-{stage}_of-{self.uid}"
                queue = self.data_queues[name]
                timeout = WORKER_STOP_CHECK_INTERVAL
                if deadline is not None:
                    timeout = min(timeout, max(0, deadline - time.monotonic()))
                t = time.time()
                try:
                    item = queue.get(timeout=timeout)
                except Empty:
                    if deadline is not None and time.monotonic() >= deadline:
                        deadline = None
                        yield BATCH_TIMEOUT_SENTINEL
                    continue
                if stage > 0:
                    last_task_idx = task_idx
                self.waiting_times["get-" + name] += time.time() - t

                if item is STOP:
                    schedule[:] = [s if s != prod else None for s in schedule]
                    self.num_producers_alive[stage] -= 1
                    continue
                if batch_wait is not None and deadline is None:
                    deadline = time.monotonic() + batch_wait
                if (
                    stage == 0
                    and read_tasks_in_main
                    and not isinstance(item, StreamSentinel)
                ):
                    for record in self.stream.reader.extract_task(item):
                        if self.stop:  # pragma: no cover
                            raise StopSignal()
                        yield record
                else:
                    yield item

    def postprocess_after_forward(self, items, stage):
        postprocess = getattr(self.stages[stage - 1].gpu_op, "postprocess", None)
        preserve_output_order = self.stream.preserve_output_order
        for batch_id, result in items:
            result = batch_from_shm(result)
            x = self.active_batches[stage - 1]
            slot = next(s for s in x if s[0] == batch_id)
            _, docs, inputs, output, pending = slot
            has_records = docs and isinstance(docs[0], StreamRecord)
            if output is not None:  # pragma: no cover
                docs = output
            elif isinstance(result, Exception):
                if has_records:
                    docs = fail_stream_record_batch_(docs, result)
                else:
                    raise result
            else:
                unwrapped_docs = [unwrap_stream_record(doc) for doc in pending]
                try:
                    processed = (
                        result
                        if postprocess is None
                        else postprocess(unwrapped_docs, result, inputs)
                    )
                except Exception as exc:  # pragma: no cover
                    if has_records:
                        docs = fail_stream_record_batch_(docs, exc)
                    else:
                        raise
                else:
                    docs = update_stream_record_batch_(docs, processed)
            if self.stages[stage].gpu_op is not None and batch_id in self.batch_devices:
                next_batch_id = (
                    str(hash(tuple(id(x) for x in docs)))[-8:] + "-" + self.uid
                )
                self.batch_devices[next_batch_id] = self.batch_devices.pop(batch_id)
            slot[3] = docs
            if preserve_output_order:
                while x and x[0][3] is not None:
                    docs = x.pop(0)[3]
                    yield docs
            else:
                x.remove(slot)
                yield docs

            del docs, result, inputs, slot, x

    def preprocess_before_forward(self, items, stage):
        if stage not in self.active_batches:
            self.active_batches[stage] = []
        task_idx = 0
        torch_pipe = self.stages[stage].gpu_op
        for docs in items:
            if isinstance(docs, StreamSentinel):  # pragma: no cover
                self.active_batches[stage].append([None, None, None, docs, None])
                continue
            has_records = docs and isinstance(docs[0], StreamRecord)
            pending = [d for d in docs if d.error is None] if has_records else docs
            batch_id = str(hash(tuple(id(x) for x in docs)))[-8:] + "-" + self.uid
            if stage == 0:
                gpu_idx = self.schedule[task_idx % len(self.schedule)]
                self.batch_devices[batch_id] = gpu_idx
            else:
                # Ensure we send the batch to the same device as the previous stages.
                # Static assignment keeps this schedule stable. Dynamic assignment
                # can return batches in another order, so reuse the previous device
                gpu_idx = self.batch_devices[batch_id]
            task_idx += 1
            output = None
            if pending:
                torch_pipe.enable_cache(batch_id)
                unwrapped_docs = [unwrap_stream_record(doc) for doc in pending]
                try:
                    if hasattr(torch_pipe, "preprocess"):
                        inputs = [torch_pipe.preprocess(x) for x in unwrapped_docs]
                        batch = decompress_dict(list(batch_compress_dict(inputs)))
                        batch = torch_pipe.collate(batch)
                    else:
                        batch = torch_pipe.prepare_batch(unwrapped_docs, device=None)
                        inputs = None
                    hash_batch(batch)
                    batch = batch_to_shm(batch, self.shm_dir)
                except Exception as exc:  # pragma: no cover
                    if has_records:
                        output = fail_stream_record_batch_(docs, exc)
                        inputs = batch = None
                        pending = []
                    else:
                        raise
            else:  # pragma: no cover
                inputs = batch = None
                output = docs

            self.active_batches[stage].append([batch_id, docs, inputs, output, pending])

            if not pending:  # pragma: no cover
                name = f"from-{gpu_idx}_to-stage-{stage + 1}_of-{self.uid}"
                queue = self.data_queues[name]
                t = time.time()
                queue.put((batch_id, None))
                self.waiting_times["put-" + name] += time.time() - t
                if stage == len(self.stages) - 2:
                    torch_pipe.disable_cache(batch_id)
                    self.batch_devices.pop(batch_id, None)
                continue

            name = f"from-{self.uid}_to-stage-{stage}_of-{gpu_idx}"
            queue = self.data_queues[name]
            item = (self.uid, batch_id, batch)
            if not self.stop and stage == 0:
                sem = self.gpu_semaphores[gpu_idx]
                t = time.time()
                sem.acquire()

                self.waiting_times[f"semaphore-{gpu_idx}"] += time.time() - t
            t = time.time()
            queue.put(item)

            self.waiting_times["put-" + name] += time.time() - t

            del batch, inputs

            if stage == len(self.stages) - 2:
                torch_pipe.disable_cache(batch_id)
                self.batch_devices.pop(batch_id, None)

    def send_results(self, items):
        writer = self.stream.writer
        items = (item for item in items if not isinstance(item, BatchTimeoutSentinel))
        if writer is not None:
            items = (
                writer.handle_record(rec)
                if not isinstance(rec, StreamSentinel)
                else rec
                for rec in items
            )
        if getattr(writer, "write_in_worker", None) is True:
            items = writer.batch_fn(
                items,
                batch_size=writer.batch_size,
                sentinel_mode="drop",
            )
            items = (
                writer.handle_batch(b)
                for b in items
                if not isinstance(b, StreamSentinel)
            )
        else:
            items = (
                (x, 1) if not isinstance(x, StreamSentinel) else (x, 0) for x in items
            )

        name = f"from-{self.uid}_to-main"
        queue = self.data_queues[name]
        for item in items:
            item = batch_to_bytes(item)
            t = time.time()
            queue.put(item)

            self.waiting_times["put-" + name] += time.time() - t

    @property
    def stages_to_run(self):
        return range(len(self.stages))

    def consumer_queues(self, stage):
        if stage < len(self.stages) - 1:
            names = [
                f"from-{self.uid}_to-stage-{stage}_of-{gpu}"
                for gpu in set(self.schedule)
            ]
            return [(name, self.data_queues[name]) for name in names]
        else:
            name = f"from-{self.uid}_to-main"
            return [(name, self.data_queues[name])]


class GPUWorker(Worker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lock = threading.Lock()

    def process_items(self, stage):
        autocast = self.stream.autocast
        autocast_ctx = nullcontext()
        device = self.devices[self.uid]
        device_type = getattr(device, "type", device).split(":")[0]
        try:
            if autocast:
                autocast_ctx = torch.autocast(
                    device_type=device_type,
                    dtype=autocast if autocast is not True else None,
                )
        except RuntimeError:  # pragma: no cover
            pass

        with torch.no_grad(), autocast_ctx, torch.inference_mode():
            for item in self.iter_tasks(stage):
                with self.lock:
                    cpu_id, batch_id, batch = item

                    pipe = self.stages[stage].gpu_op
                    pipe.enable_cache(batch_id)
                    try:
                        batch = batch_from_shm(batch)
                        batch = pipe.batch_to_device(batch, device=device)
                        batch = pipe(batch)
                        batch = batch_to_shm(batch, self.shm_dir)
                    except Exception as exc:
                        batch = exc

                    # Put item into the queue
                    name = f"from-{self.uid}_to-stage-{stage + 1}_of-{cpu_id}"
                    queue = self.data_queues[name]
                    item = (batch_id, batch)

                # Do NOT put during lock, otherwise this may lead to a deadlock
                # in multi-stage (n + 1 where n > 1) scenarios where stage 1
                # must put in a queue that is full, and could only be emptied
                # if subsequent stages run, but forward in stage 2 cannot run
                # since we have acquired the lock.

                if stage == len(self.stages) - 2:  # Last GPU stage
                    pipe.disable_cache(batch_id)
                    self.gpu_semaphores[cpu_id].release()
                t = time.time()
                queue.put(item)

                self.waiting_times["put-" + name] += time.time() - t

                del batch, item

    def iter_tasks(self, stage, stop_mode=False):
        if stop_mode and self.stop:
            return
        queues = [
            key
            for key, q in self.data_queues.items()
            if key.endswith(f"-{stage}_of-{self.uid}")
        ]
        # Get items from the previous stage
        last_offset = -1
        while self.num_producers_alive[stage] > 0:
            if self.stop and not stop_mode:  # pragma: no cover
                raise StopSignal()

            offset = (last_offset + 1) % len(queues)
            while queues[offset] is None:  # pragma: no cover
                offset = (offset + 1) % len(queues)

            # Roll the queues to ensure we don't always get from the same queue
            names = [q for q in queues[offset:] + queues[:offset] if q is not None]
            conns = [self.data_queues[name]._reader for name in names]
            ready = wait(conns)[0]
            name = names[conns.index(ready)]
            queue = self.data_queues[name]
            t = time.time()
            try:
                item = queue.get(timeout=WORKER_STOP_CHECK_INTERVAL)
            except Empty:  # pragma: no cover
                continue
            else:
                last_offset = offset
                self.waiting_times["get-" + name] += time.time() - t

            if item is STOP:
                queues[:] = [s if s != name else None for s in queues]
                self.num_producers_alive[stage] -= 1
                continue
            yield item

    @property
    def stages_to_run(self):
        return range(len(self.stages) - 1)

    def consumer_queues(self, stage):
        names = [
            k
            for k, q in self.data_queues.items()
            if k.startswith(f"from-{self.uid}_to-stage-{stage + 1}_of-")
        ]
        return [(name, self.data_queues[name]) for name in names]


class MultiprocessingStreamExecutor:
    def __init__(self, stream):
        (
            num_cpu_workers,
            num_gpu_workers,
            cpu_worker_devices,
            gpu_worker_devices,
            has_torch_pipes,
        ) = self.adjust_num_workers(stream)
        self.stream = stream
        self.stages = stream._make_stages(split_torch_pipes=num_gpu_workers > 0)
        self.has_torch_pipes = has_torch_pipes
        self.assignment = stream.config["resolved_worker_assignment"]
        self.read_tasks_in_main = (
            stream.reader.read_in_worker and self.assignment == "dynamic"
        )
        self.feed_reader_in_main = (
            not stream.reader.read_in_worker or self.read_tasks_in_main
        )
        stream.config["read_tasks_in_main"] = self.read_tasks_in_main
        mp = get_multiprocessing_context(
            has_torch_pipes=has_torch_pipes,
            process_start_method=stream.process_start_method,
        )

        # Queues definition
        share_queues = self.assignment == "dynamic"

        self.cpu_worker_names = [f"cpu{i}" for i in range(num_cpu_workers)]
        self.gpu_worker_names = [f"gpu{i}" for i in range(num_gpu_workers)]
        self.all_worker_names = self.cpu_worker_names + self.gpu_worker_names

        self.cpu_to_gpu_schedules = {
            cpu: get_dispatch_schedule(
                cpu,
                self.cpu_worker_names,
                self.gpu_worker_names,
            )
            for cpu in self.cpu_worker_names
        }
        cpu_input_queue_size = (
            DEFAULT_SHARED_CPU_INPUT_QUEUE_SIZE
            if share_queues
            else DEFAULT_DEDICATED_CPU_INPUT_QUEUE_SIZE
        )
        self.main_control_queue = mp.Queue()
        self.worker_control_queues = {
            name: mp.Queue() for name in self.all_worker_names
        }
        self.final_barrier = mp.Barrier(num_cpu_workers + num_gpu_workers + 1)
        self.data_queues: Dict[str, multiprocessing.Queue] = {}
        self.gpu_semaphores = {}
        self.input_queue_names = []

        # Queues: for each N producers - 1 consumer situation, we don't create
        # one single shared queue but N bounded queues, one for each producer.
        # This is to avoid the situation where a single producer occupies all
        # slots, leading to congestions affecting the whole workers pool.

        # A dynamic worker-side reader receives lightweight tasks from the main process
        if self.feed_reader_in_main:
            queue = (
                mp.Queue(cpu_input_queue_size * num_cpu_workers)
                if share_queues
                else None
            )
            for cpu in self.cpu_worker_names:
                name = f"from-main_to-stage-0_of-{cpu}"
                if not share_queues:
                    queue = mp.Queue(cpu_input_queue_size)
                self.data_queues[name] = queue
                self.input_queue_names.append(name)

        for cpu in set(self.cpu_worker_names):
            for gpu in set(self.cpu_to_gpu_schedules[cpu]):
                # Control the number of active items for each CPU -> GPU pair
                self.gpu_semaphores[(cpu, gpu)] = mp.Semaphore(GPU_PREFETCH)

                for stage in range(0, len(self.stages) - 1):
                    # Queue to send data from CPU to GPU
                    name = f"from-{cpu}_to-stage-{stage}_of-{gpu}"
                    self.data_queues[name] = mp.Queue()

                    # Answer queue from GPU to CPU
                    name = f"from-{gpu}_to-stage-{stage + 1}_of-{cpu}"
                    self.data_queues[name] = mp.Queue()

            # Final output queue for each CPU worker
            name = f"from-{cpu}_to-main"
            self.data_queues[name] = mp.Queue(CPU_OUTPUT_QUEUE_SIZE)

        self.cpu_temp_file = self.gpu_temp_file = None
        if len(self.cpu_worker_names):
            self.cpu_temp_file = tempfile.NamedTemporaryFile(delete=False)
        if len(self.gpu_worker_names):
            self.gpu_temp_file = tempfile.NamedTemporaryFile(delete=False)

        # CPU and GPU workers exchange their batches through files, which is only
        # faster than the pipes of the queues if these files are in RAM, so we look
        # for a tmpfs with enough room (there is none outside Linux), and without
        # one `shm_dir` stays None and `batch_to_shm` sends bytes through the pipes
        self.shm_dir = None
        if len(self.gpu_worker_names) and os.path.exists("/proc/mounts"):
            with open("/proc/mounts") as f:
                tmpfs = {line.split()[1] for line in f if line.split()[2] == "tmpfs"}
            for path in SHM_DIRS:
                mount = os.path.realpath(path)
                while not os.path.ismount(mount):
                    mount = os.path.dirname(mount)
                if (
                    mount in tmpfs
                    and os.access(path, os.W_OK)
                    and shutil.disk_usage(path).free >= SHM_MIN_FREE
                ):
                    self.shm_dir = tempfile.mkdtemp(prefix="edsnlp-", dir=path)
                    break

        self.cpu_workers = []
        self.gpu_workers = []
        devices = {
            **(dict(zip(self.cpu_worker_names, cpu_worker_devices))),
            **(dict(zip(self.gpu_worker_names, gpu_worker_devices))),
        }
        for cpu in self.cpu_worker_names:
            worker = CPUWorker(
                uid=cpu,
                num_cpu_workers=num_cpu_workers,
                data_queues={k: q for k, q in self.data_queues.items() if cpu in k},
                main_control_queue=self.main_control_queue,
                worker_control_queue=self.worker_control_queues[cpu],
                final_barrier=self.final_barrier,
                schedule=self.cpu_to_gpu_schedules[cpu],
                stream_path=self.cpu_temp_file.name,
                devices=devices,
                gpu_semaphores={
                    gpu: sem
                    for (c, gpu), sem in self.gpu_semaphores.items()
                    if cpu == c
                },
                shm_dir=self.shm_dir,
            )
            self.cpu_workers.append(
                mp.Process(
                    target=worker.run,
                    name=f"CPUWorker-{cpu}",
                    daemon=True,
                )
            )
        for gpu in self.gpu_worker_names:
            worker = GPUWorker(
                uid=gpu,
                num_cpu_workers=num_cpu_workers,
                data_queues={k: q for k, q in self.data_queues.items() if gpu in k},
                main_control_queue=self.main_control_queue,
                worker_control_queue=self.worker_control_queues[gpu],
                final_barrier=self.final_barrier,
                stream_path=self.gpu_temp_file.name,
                devices=devices,
                gpu_semaphores={
                    cpu: sem
                    for (cpu, g), sem in self.gpu_semaphores.items()
                    if gpu == g
                },
                shm_dir=self.shm_dir,
            )
            self.gpu_workers.append(
                mp.Process(
                    target=worker.run,
                    name=f"GPUWorker-{gpu}",
                    daemon=True,
                )
            )
        self.stopped = False
        self.num_alive_workers = num_cpu_workers
        self.workers_status = [True] * num_cpu_workers
        self.current_worker_idx = 0
        self.error = None
        self.dequeue_notifications_thread = None
        self.queue_feeder_threads: List[threading.Thread] = []
        self.revert_environ = lambda: None
        self.revert_pickler = lambda: None
        self.tearing_down = False

        logging.debug(f"Main PID {os.getpid()}")
        logging.info(
            f"Running {num_cpu_workers} CPU workers and {num_gpu_workers} GPU "
            f"workers on {gpu_worker_devices} in {mp.get_start_method()} mode "
            f"to run {len(self.stages)} stage{'s' if len(self.stages) > 1 else ''}.",
        )
        if num_gpu_workers:
            logging.info(
                "CPU and GPU workers exchange batches through "
                + (f"files in {self.shm_dir}" if self.shm_dir else "pipes")
            )

    def run(self):
        self.revert_pickler = replace_pickler()
        self.revert_environ = self.setup_environ(
            self.stream.disable_implicit_parallelism
        )

        stream_to_dump = self.stream.worker_copy()
        with pickler_dont_save_module_dict():
            if self.cpu_temp_file:
                # If we have GPU workers, these will be responsible for the forward pass
                # and CPU workers will only perform preprocessing and postprocessing
                # so they don't need deep learning parameters
                # TODO: should we make this a stream set_processing option ?
                keep_tensors = self.has_torch_pipes and len(self.gpu_worker_names) == 0
                with self.cpu_temp_file as fp:
                    dump(
                        (stream_to_dump, self.stages),
                        fp,
                        skip_tensors=not keep_tensors,
                    )
                    fp.close()
            if self.gpu_temp_file:
                with self.gpu_temp_file as fp:
                    dump((stream_to_dump, self.stages), fp)
                    fp.close()

        del stream_to_dump
        for worker in (*self.cpu_workers, *self.gpu_workers):
            worker.start()

        # Wait for all workers to be ready before deleting the temp file
        # and starting the main loop
        for _ in range(len(self.cpu_workers) + len(self.gpu_workers)):
            outputs = self.main_control_queue.get()
            if isinstance(outputs, BaseException):  # pragma: no cover
                raise outputs

        if self.cpu_temp_file is not None:
            os.unlink(self.cpu_temp_file.name)
        if self.gpu_temp_file is not None:
            os.unlink(self.gpu_temp_file.name)

        # Start listening for notifications from workers
        self.dequeue_notifications_thread = threading.Thread(
            target=self.dequeue_notifications,
            name="Main-Notifications",
            daemon=True,
        )
        self.dequeue_notifications_thread.start()

        # Start enqueuing records or worker-side reader tasks
        if self.feed_reader_in_main:
            thread = threading.Thread(
                target=self.feed_input_queues,
                name="Main-Enqueue-Inputs",
                daemon=True,
            )
            thread.start()
            self.queue_feeder_threads.append(thread)

        # Create the main iterator
        items = self.dequeue_outputs()
        writer = self.stream.writer
        if getattr(writer, "write_in_worker", None) is False:
            writer: BatchWriter
            items = writer.batch_fn(items, writer.batch_size, sentinel_mode="drop")

            items = (
                writer.handle_batch(batch)[0]
                for batch in items
                if not isinstance(batch, StreamSentinel)
            )

        # If we are garbage collected, stop the execution
        weakref.finalize(items, self.teardown, garbage_collected=True)

        if writer is not None:
            items = writer.consolidate(items)

        return items

    def dequeue_outputs(self):
        try:
            bar = tqdm(
                smoothing=0.1,
                mininterval=1.0,
                disable=not self.stream.show_progress,
            )
            with bar:
                for item, count in self.iter_outputs():
                    bar.update(count)
                    yield item
        except StopSignal:
            if self.error:
                raise self.error
        except BaseException as e:
            self.error = e
            raise
        else:
            if self.error:
                raise self.error
        finally:
            self.teardown()

    def iter_outputs(self, stop_mode=False):
        preserve_order = self.stream.preserve_output_order
        requires_sentinel = (
            hasattr(self.stream.writer, "batch_fn")
            and getattr(self.stream.writer.batch_fn, "requires_sentinel", None)
            and not self.stream.writer.write_in_worker
        )
        missing_sentinels = len(self.cpu_worker_names) if requires_sentinel else 0
        buffer = []
        last_heartbeat = {name: time.time() for name in self.cpu_worker_names}
        while self.num_alive_workers > 0:
            if self.stopped and not stop_mode:  # pragma: no cover
                raise StopSignal()

            if preserve_order:
                worker_idx = self.current_worker_idx
            else:
                workers = [
                    *range(self.current_worker_idx, len(self.cpu_worker_names)),
                    *range(self.current_worker_idx),
                ]
                workers = [idx for idx in workers if self.workers_status[idx]]
                output_conns = [
                    self.data_queues[
                        f"from-{self.cpu_worker_names[idx]}_to-main"
                    ]._reader
                    for idx in workers
                ]
                pipe = wait(output_conns)[0]
                worker_idx = workers[output_conns.index(pipe)]

            name = f"from-{self.cpu_worker_names[worker_idx]}_to-main"
            queue = self.data_queues[name]

            try:
                out = queue.get(timeout=10)
            except Empty:  # pragma: no cover
                continue

            last_heartbeat[self.cpu_worker_names[worker_idx]] = time.time()
            self.current_worker_idx = (self.current_worker_idx + 1) % len(
                self.cpu_worker_names
            )
            while not self.workers_status[self.current_worker_idx]:
                self.current_worker_idx = (self.current_worker_idx + 1) % len(
                    self.cpu_worker_names
                )

            if out is STOP:
                self.num_alive_workers -= 1
                self.workers_status[worker_idx] = False
                continue
            out = batch_from_bytes(out)
            if isinstance(out[0], StreamSentinel):
                if out[0].kind == requires_sentinel:
                    missing_sentinels -= 1
                    if missing_sentinels == 0:
                        yield from buffer
                        yield out
                        buffer.clear()
                        missing_sentinels = len(self.cpu_worker_names)
                continue
            if requires_sentinel:
                buffer.append(out)
            else:
                yield out
        yield from buffer

    def feed_input_queues(self):
        """
        Enqueue reader records or tasks for CPU workers

        Static assignment uses one queue per worker. Dynamic assignment uses one shared
        queue
        """
        queues = [
            self.data_queues[f"from-main_to-stage-0_of-{cpu}"]
            for cpu in self.cpu_worker_names
        ]
        unique_queues = list(dict.fromkeys(queues))

        def enqueue(queue, value):
            while not self.stopped:
                try:
                    queue.put(value, timeout=WORKER_STOP_CHECK_INTERVAL)
                    break
                except Full:
                    pass

        try:
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))

            task_idx = 0
            source = (
                self.stream.reader.read_tasks()
                if self.read_tasks_in_main
                else self.stream.reader.read_records()
            )
            for item in source:
                if self.stopped:
                    break
                if isinstance(item, StreamSentinel):
                    if self.assignment == "static":
                        for queue in queues:
                            enqueue(queue, item)
                    continue
                # tasks:         [0, 1, 2, 3, 4, 5, 6, 7, 8, 9 ...]
                # world_size = 2
                # local_rank = 1
                # -> kept tasks: [   1,    3,    5,    7,    9, ...]
                # worker_idx = 1
                # num_cpu_workers = 3
                # -> kept tasks: [         3,                9, ...]
                if (task_idx % world_size) == local_rank:
                    queue = queues[(task_idx // world_size) % len(queues)]
                    enqueue(queue, item)
                task_idx += 1
        except BaseException as e:
            print(f"Error in input enqueueing:\n{traceback.format_exc()}", flush=True)
            self.main_control_queue.put(e)
        finally:
            if not self.stopped:
                for queue in queues:
                    enqueue(queue, STOP)
            for queue in unique_queues:
                if hasattr(queue, "close"):
                    queue.close()
                if self.stopped and hasattr(queue, "cancel_join_thread"):
                    queue.cancel_join_thread()
                elif hasattr(queue, "join_thread"):
                    queue.join_thread()

    def dequeue_notifications(self):
        while True:
            notification = self.main_control_queue.get()
            if notification is STOP:
                break
            if isinstance(notification, BaseException):
                self.error = notification
                self.send_stop_signals()

    def teardown(self, garbage_collected=False):
        if self.tearing_down:
            return
        self.tearing_down = True

        if self.error:
            warnings.warn(
                "An error occurred. Cleaning up resources, please hang tight...",
            )
        elif garbage_collected:
            warnings.warn(
                "Multiprocessing executor was garbage collected while still running. "
                "Cleaning up resources, please hang tight...",
            )

        self.send_stop_signals()

        self.revert_environ()
        self.revert_pickler()

        self.error = None
        for _ in self.iter_outputs(stop_mode=True):
            pass

        if self.dequeue_notifications_thread is not None:
            self.dequeue_notifications_thread.join()
        for thread in self.queue_feeder_threads:
            thread.join()
        self.final_barrier.wait()
        for worker in (*self.cpu_workers, *self.gpu_workers):
            worker.join()
        # The workers have exited, so nothing maps the files of the batches anymore
        if self.shm_dir is not None:
            shutil.rmtree(self.shm_dir, ignore_errors=True)

        queues = [
            self.main_control_queue,
            *self.worker_control_queues.values(),
            *self.data_queues.values(),
        ]
        seen_queues = set()
        for queue in queues:
            if id(queue) in seen_queues:
                continue
            seen_queues.add(id(queue))
            try:
                queue.close()
                if hasattr(queue, "join_thread"):
                    queue.join_thread()
            except (OSError, ValueError):  # pragma: no cover
                pass

    def send_stop_signals(self):
        if self.stopped:
            return

        self.stopped = True

        for uid in (*self.cpu_worker_names, *self.gpu_worker_names):
            self.worker_control_queues[uid].put(STOP)
        self.main_control_queue.put(STOP)

    @staticmethod
    def adjust_num_workers(stream: Stream):
        device = stream.device
        if device == "preserve":
            raise ValueError(
                "device='preserve' is only supported by the simple backend, "
                "multiprocessing workers reload the stream on explicit devices."
            )
        num_gpu_workers = (
            stream.num_gpu_workers
            if stream.num_gpu_workers is not None or stream.gpu_worker_devices is None
            else len(stream.gpu_worker_devices)
        )
        torch_components = list(stream.torch_components())
        has_torch_pipes = bool(torch_components)
        if device == "cpu":
            if num_gpu_workers is not None and num_gpu_workers > 0:
                raise ValueError(
                    "device='cpu' cannot be used with num_gpu_workers > 0."
                )
            num_gpu_workers = 0
        requires_gpu_workers = (
            has_torch_pipes
            and (
                num_gpu_workers is None
                or num_gpu_workers is not None
                and num_gpu_workers > 0
            )
            and device != "cpu"
        )
        num_cpus = int(os.environ.get("EDSNLP_MAX_CPU_WORKERS") or cpu_count())
        num_devices = 0
        device = str(device)
        explicit_cuda_device = (
            device.startswith("cuda:")
            and stream.gpu_worker_devices is None
            and requires_gpu_workers
        )
        if explicit_cuda_device:
            if num_gpu_workers is None:
                num_gpu_workers = 1
            elif num_gpu_workers != 1:
                raise ValueError(
                    "Set gpu_worker_devices to use multiple GPU workers with an "
                    "explicit CUDA device."
                )
        if requires_gpu_workers:
            import torch

            num_devices = torch.cuda.device_count()
            logging.debug(f"Number of available devices: {num_devices}")

            if num_gpu_workers is None:
                num_gpu_workers = min(num_devices, num_cpus // 2)
            if device.startswith("cuda") and num_devices == 0:
                raise ValueError(
                    f"Stream device {device!r} requires CUDA, but CUDA is not "
                    "available."
                )
        else:
            num_gpu_workers = 0

        max_cpu_workers = max(num_cpus - num_gpu_workers - 1, 0)
        if num_gpu_workers > 0:
            # Twelve CPU workers per GPU balance throughput
            # across GPU models and pipelines
            cpu_workers_for_gpu = num_gpu_workers * 12
            default_cpu_workers = max(
                min(max_cpu_workers, cpu_workers_for_gpu),
                1,
            )
        else:
            default_cpu_workers = max(max_cpu_workers, 1)
        num_cpu_workers = (
            default_cpu_workers
            if stream.num_cpu_workers is None
            else max_cpu_workers + stream.num_cpu_workers + 1
            if stream.num_cpu_workers < 0
            else stream.num_cpu_workers
        )

        gpu_worker_devices = (
            (
                [device]
                if explicit_cuda_device
                else [
                    f"cuda:{gpu_idx * num_devices // num_gpu_workers}"
                    for gpu_idx in range(num_gpu_workers)
                ]
                if stream.gpu_worker_devices is None
                else stream.gpu_worker_devices
            )
            if requires_gpu_workers
            else []
        )
        cpu_worker_devices = (
            ["cpu"] * num_cpu_workers
            if stream.cpu_worker_devices is None
            else stream.cpu_worker_devices
        )
        assert len(cpu_worker_devices) == num_cpu_workers
        assert len(gpu_worker_devices) == num_gpu_workers
        if num_cpu_workers == 0:  # pragma: no cover
            (
                num_cpu_workers,
                num_gpu_workers,
                cpu_worker_devices,
                gpu_worker_devices,
            ) = (num_gpu_workers, 0, gpu_worker_devices, [])

        if num_cpu_workers == 0:
            raise ValueError("At least one worker is required in multiprocessing mode.")

        num_cpu_workers: int
        num_gpu_workers: int
        cpu_worker_devices: List[str]
        gpu_worker_devices: List[str]
        has_torch_pipes: bool
        return (
            num_cpu_workers,
            num_gpu_workers,
            cpu_worker_devices,
            gpu_worker_devices,
            has_torch_pipes,
        )

    @staticmethod
    def setup_environ(disable_implicit_parallelism):
        old_environ = {
            k: os.environ[k]
            for k in (
                "TOKENIZERS_PARALLELISM",
                "OMP_NUM_THREADS",
                "TORCH_SHARING_STRATEGY",
            )
            if k in os.environ
        }
        if disable_implicit_parallelism:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            os.environ["OMP_NUM_THREADS"] = "1"

        if "torch" in sys.modules:
            try:
                import torch.multiprocessing

                os.environ["TORCH_SHARING_STRATEGY"] = (
                    torch.multiprocessing.get_sharing_strategy()
                )
            except ImportError:  # pragma: no cover
                pass

        def revert():
            os.environ.update(old_environ)

        return revert


def execute_multiprocessing_backend(stream: Stream):
    """
    If you have multiple CPU cores, and optionally multiple GPUs, we provide the
    `multiprocessing` backend that allows to run the inference on multiple
    processes.

    This accelerator dispatches the batches between multiple workers
    (data-parallelism), and distribute the computation of a given batch on one or two
    workers (model-parallelism):

    - a `CPUWorker` which handles the non deep-learning components and the
      preprocessing, collating and postprocessing of deep-learning components
    - a `GPUWorker` which handles the forward call of the deep-learning components

    If no GPU is available, no `GPUWorker` is started, and the `CPUWorkers` handle
    the forward call of the deep-learning components as well.

    The advantage of dedicating a worker to the deep-learning components is that it
    allows to prepare multiple batches in parallel in multiple `CPUWorker`, and ensure
    that the `GPUWorker` never wait for a batch to be ready.

    The overall architecture described in the following figure, for 3 CPU workers and 2
    GPU workers.

    <div style="text-align:center">
        <img src="/assets/images/multiprocessing.png" style="height:400px" />
    </div>

    Here is how a small pipeline with rule-based components and deep-learning components
    is distributed between the workers:

    <div style="text-align:center">
        <img src="/assets/images/model-parallelism.png" />
    </div>
    """
    executor = MultiprocessingStreamExecutor(stream)
    return executor.run()
