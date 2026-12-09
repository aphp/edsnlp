"""
HTTP server of a pipeline, on top of `Stream.executor()`: the docs of concurrent
requests are batched together, and processed by the workers of the stream.

    python -m edsnlp.serve --pipeline my_model --output_converter ents --port 8000

    POST /process   {"docs": [{"note_id": "doc-1", "note_text": "Pas de covid."}]}
    {"model": "my_model", "version": "1.2.0", "results": [[{"note_id": "doc-1", ...}]]}

    GET /health     {"status": "ok"}
    GET /status     {"model": "my_model", "docs_in_flight": 8, ...}

Each answer of `/process` has the header `x-docs`, the number of docs that the
pipeline processed for the request.

`results` has one item per doc of the request, in the same order: what the output
converter makes of the processed doc, e.g. its list of entities with `ents`.

When some docs of a request fail, the answer has the status 422 and the header
`x-failed-docs`, and the result of each failed doc is its error, so the client only
sends these again:

- `{"error": "invalid_doc", "message": "..."}` when the input converter raised an
  `InputConverterError`, whose message says what is wrong with the doc
- `{"error": "pipeline_error"}` for any other exception, which the server logs and
  does not send

When no doc has a result and at least one is a `pipeline_error`, the answer is 500
`{"error": "pipeline_error"}`.

The server only listens once a first doc went through the pipeline, so a server
that answers `/health` is ready. It exits when no request finishes for
`stall_timeout` seconds while docs are waiting, so that whatever started it (a
container runtime, a job) starts it again.

Two optional environment variables:

- `EDSNLP_SERVE_TOKEN`: `/process` and `/status` then require the header
  `Authorization: Bearer <token>`
- `EDSNLP_SERVE_VERSION`: version sent back in each response, e.g. the tag of the
  Docker image, set in its Dockerfile. Without it, the server uses the version of
  the `pipeline` package, and a pipeline loaded from a folder has no version.
"""

import asyncio
import collections
import contextlib
import importlib.metadata
import logging
import multiprocessing
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict

import uvicorn
from confit import Cli
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

import edsnlp
from edsnlp.data.converters import InputConverterError

logger = logging.getLogger("edsnlp.serve")
app = Cli(pretty_exceptions_show_locals=False)


def nvidia_smi(query):
    out = subprocess.run(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line.split(", ") for line in out.splitlines()]


def gpu_status(pids):
    """
    List the GPUs of the server for `/status`, as `nvidia-smi` sees them: the only
    GPU when there is one, otherwise those where the processes `pids` of the server
    hold memory.

    Returns
    -------
    List[Dict]
        One `{"uuid", "utilization", "memory_used_mb", "memory_total_mb",
        "process_memory_mb"}` per GPU. `process_memory_mb` is the memory of the
        server on this GPU, or None when `nvidia-smi` does not list its processes,
        e.g. in a container that has its own process ids.
    """
    if shutil.which("nvidia-smi") is None:
        return []
    gpus = nvidia_smi("--query-gpu=uuid,utilization.gpu,memory.used,memory.total")
    memory = collections.Counter()
    for uuid, pid, mb in nvidia_smi("--query-compute-apps=gpu_uuid,pid,used_memory"):
        if int(pid) in pids:
            memory[uuid] += int(mb)
    return [
        {
            "uuid": uuid,
            "utilization": int(utilization),
            "memory_used_mb": int(used_mb),
            "memory_total_mb": int(total_mb),
            "process_memory_mb": memory.get(uuid),
        }
        for uuid, utilization, used_mb, total_mb in gpus
        if len(gpus) == 1 or uuid in memory
    ]


@app.command(name="serve", registry=edsnlp.registry)
def serve(
    pipeline: str | Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    name: str | None = None,
    input_converter: str | Callable = "omop",
    input_options: Dict[str, Any] = {},
    output_converter: str | Callable,
    output_options: Dict[str, Any] = {},
    warm_up_doc: Dict[str, Any] | None = {
        "note_id": "warm-up",
        "note_text": "Warm up.",
    },
    batch_size: int | str | None = None,
    batch_wait_timeout: float = 0.02,
    num_cpu_workers: int | None = None,
    num_gpu_workers: int | None = None,
    stall_timeout: float = 60,
):
    """
    Serve a pipeline over HTTP until the process is stopped

    Parameters
    ----------
    pipeline: str | Path
        Folder, name of an installed package or model of the Hugging Face Hub, given
        to `edsnlp.load`
    host: str
        Address that the server listens on
    port: int
        Port that the server listens on
    name: str | None
        Name sent back as `model` in each response, the last part of `pipeline` by
        default
    input_converter: str | Callable
        Converter that turns each doc of a request into one `Doc`, e.g. `"omop"` for
        a note, or a function that the package of the model provides, for instance
        for a patient file with several notes
    input_options: Dict[str, Any]
        Options of the input converter, e.g. `span_setter`
    output_converter: str | Callable
        Converter that turns each processed `Doc` into its result in the response,
        e.g. `"ents"` for a list of entities without the text, or a function that
        the package of the model provides. There is no default, since the converter
        and its options (e.g. `span_getter`) depend on what the pipeline predicts.
    output_options: Dict[str, Any]
        Options of the output converter, e.g. `span_getter` or `span_attributes`
    warm_up_doc: Dict[str, Any] | None
        Doc sent through the pipeline before the server listens, in the format of
        the input converter. Without one the server listens at once, and the first
        requests wait for the workers to load the pipeline.
    batch_size: int | str | None
        Size of the batches of the stream, e.g. `"8000 words"`
    batch_wait_timeout: float
        Seconds that a doc waits in a partial batch for the docs of other requests
    num_cpu_workers: int | None
        Number of CPU workers of the stream. Without workers, the pipeline runs in
        a thread of the server.
    num_gpu_workers: int | None
        Number of GPU workers of the stream
    stall_timeout: float
        The server exits when docs are waiting and no request finished for this
        many seconds
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    name = name or Path(pipeline).name
    token = os.environ.get("EDSNLP_SERVE_TOKEN")
    version = os.environ.get("EDSNLP_SERVE_VERSION")
    if version is None:
        # a pipeline loaded from a folder is not a package and has no version
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            version = importlib.metadata.version(str(pipeline))
    executor = (
        edsnlp.data.from_queue(
            converter=input_converter,
            batch_wait_timeout=batch_wait_timeout,
            **input_options,
        )
        .map_pipeline(edsnlp.load(pipeline))
        .set_processing(
            batch_size=batch_size,
            num_cpu_workers=num_cpu_workers,
            num_gpu_workers=num_gpu_workers,
        )
        .executor(converter=output_converter, **output_options)
    )
    start_time = time.time()
    # `progress` is the last time a request finished, or arrived while no doc was
    # in flight
    state = {
        "docs_in_flight": 0,
        "docs_total": 0,
        "failed_requests_total": 0,
        "failed_docs_total": 0,
        "progress": time.monotonic(),
    }

    def kill_workers():
        # otherwise the workers outlive this process and keep their GPU memory
        for worker in multiprocessing.active_children():
            worker.kill()

    def authorized(request):
        return token is None or request.headers.get("authorization") == (
            f"Bearer {token}"
        )

    async def process(request):
        if not authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            docs = (await request.json())["docs"]
        except (ValueError, KeyError, TypeError):
            docs = None
        if not isinstance(docs, list):
            return JSONResponse(
                {"error": "bad_request", "expected": {"docs": [{"note_text": "..."}]}},
                status_code=400,
            )
        if not state["docs_in_flight"]:
            state["progress"] = time.monotonic()
        state["docs_in_flight"] += len(docs)
        # each doc is submitted on its own, so the batches mix the docs of all the
        # requests in flight
        results = await asyncio.gather(
            *(executor.submit(doc) for doc in docs), return_exceptions=True
        )
        state["docs_in_flight"] -= len(docs)
        state["progress"] = time.monotonic()
        errors = [res for res in results if isinstance(res, BaseException)]
        # An input converter raises `InputConverterError` on a doc that it cannot
        # read, with a message about this doc only, so we send it back. Any other
        # exception may quote the doc of another request (a failed batch gives its
        # exception to all its docs) or the internals of the server, so we only log it
        failed = [res for res in errors if not isinstance(res, InputConverterError)]
        if errors:
            state["failed_requests_total"] += 1
            state["failed_docs_total"] += len(errors)
        if failed:
            logger.error(
                "The pipeline failed on %d of %d docs: %r",
                len(failed),
                len(docs),
                failed[0],
                exc_info=failed[0],
            )
            # no doc has a result and the docs are not all invalid, so the same
            # request may pass on another server or later, which is what 500 tells
            if len(errors) == len(docs):
                return JSONResponse({"error": "pipeline_error"}, status_code=500)
        # Otherwise we still answer the processed docs, so the client only sends the
        # failed ones again. A failed doc keeps its place with its error instead of
        # its result, and the status is 422, so a client that only checks the status
        # does not read a failed doc as a doc without results
        results = [
            {"error": "invalid_doc", "message": str(res)}
            if isinstance(res, InputConverterError)
            else {"error": "pipeline_error"}
            if isinstance(res, BaseException)
            else res
            for res in results
        ]
        state["docs_total"] += len(docs) - len(errors)
        return JSONResponse(
            {"model": name, "version": version, "results": results},
            status_code=422 if errors else 200,
            headers={
                "x-docs": str(len(docs) - len(errors)),
                "x-failed-docs": str(len(errors)),
            },
        )

    async def health(request):
        return JSONResponse({"status": "ok"})

    async def status(request):
        if not authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        pids = {os.getpid(), *(p.pid for p in multiprocessing.active_children())}
        return JSONResponse(
            {
                "model": name,
                "version": version,
                "start_time": start_time,
                "docs_in_flight": state["docs_in_flight"],
                "docs_total": state["docs_total"],
                "failed_requests_total": state["failed_requests_total"],
                "failed_docs_total": state["failed_docs_total"],
                "gpus": await asyncio.to_thread(gpu_status, pids),
            }
        )

    async def watchdog():
        # The multiprocessing backend can hang when one of its workers dies, e.g. out
        # of GPU memory, while this process still answers. So when docs are in
        # flight and no request finished for `stall_timeout`, we exit
        while True:
            await asyncio.sleep(5)
            stalled_s = time.monotonic() - state["progress"]
            if state["docs_in_flight"] and stalled_s > stall_timeout:
                logger.error("No request finished for %ds, exiting", stalled_s)
                kill_workers()
                os._exit(1)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        # uvicorn listens after this startup, so the port opens once the workers
        # have loaded the pipeline
        if warm_up_doc is not None:
            await executor.submit(warm_up_doc)
        logger.info("%s %s is ready on port %d", name, version, port)
        task = asyncio.create_task(watchdog())
        try:
            yield
        finally:
            # after a signal, uvicorn ends the process right after this shutdown, so
            # this is where we stop the watchdog and the workers
            task.cancel()
            kill_workers()

    uvicorn.run(
        Starlette(
            routes=[
                Route("/process", process, methods=["POST"]),
                Route("/health", health),
                Route("/status", status),
            ],
            lifespan=lifespan,
        ),
        host=host,
        port=port,
        log_level="warning",
        timeout_keep_alive=75,
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    app()
