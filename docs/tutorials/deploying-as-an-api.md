# Deploying as an API

EDS-NLP can serve a pipeline over HTTP with one command. The documents of the requests that arrive at the same time are batched together, and processed by the CPU and GPU workers of the server:

```bash
pip install "edsnlp[ml,serve]"
python -m edsnlp.serve --pipeline AP-HP/dummy-ner --output_converter ents --port 8000 --num_gpu_workers 1
```

In this tutorial, we serve [`AP-HP/dummy-ner`](https://huggingface.co/AP-HP/dummy-ner), a small public deep-learning NER model made for demos, call it, and put it in a Docker image. The last section shows how to write a custom server when you need other routes or another format.

## Starting the server

```bash
python -m edsnlp.serve \
  --pipeline AP-HP/dummy-ner \
  --output_converter ents \
  --port 8000 \
  --num_cpu_workers 2 \
  --num_gpu_workers 1
```

`--pipeline` takes what `edsnlp.load` accepts: a folder (e.g. the `artifacts/model-last` of a [training](/tutorials/training-ner)), the name of an installed [model package](/concepts/pipeline#sharing-a-pipeline), or a model of the Hugging Face Hub as here. `--output_converter` has no default, since the format of the response depends on what the pipeline predicts: [`ents`](/data/converters#edsnlp.data.converters.EntsDoc2DictConverter) here gives the list of the entities of each document. The server only listens once its workers have loaded the pipeline and processed a first document, so a server that answers is ready.

Each document of a request is submitted by itself to a [stream executor](/concepts/inference#processing-documents-on-demand), which is what batches the documents of concurrent requests together and gives them to the workers.

### Parameters {: #edsnlp.serve.serve }

Each parameter is an option of the command, e.g. `--batch_size "8000 words"`:

::: edsnlp.serve.serve
    options:
        heading_level: 4
        only_parameters: no-header
        skip_parameters: []
        show_source: false
        show_toc: false

## Calling the API

`POST /process` takes the documents in the `docs` field of a JSON body. A document is whatever the input converter turns into one `Doc`: for instance a patient file with several notes, if the package of your model provides an input converter for it (`--input_converter`), or a note in the [OMOP format](/data/converters#omop) by default, as here:

```{ .python .no-check }
import requests

docs = [
    {"note_id": "doc-1", "note_text": "Le patient présente une toux et de la fièvre."},
    {"note_id": "doc-2", "note_text": "Il est traité par amoxicilline."},
]

r = requests.post("http://localhost:8000/process", json={"docs": docs})
r.json()
```

You should get one result per document, in the same order. With the `ents` output converter, the result of a document is the list of its entities:

```json
{
  "model": "dummy-ner",
  "version": null,
  "results": [
    [
      {
        "note_id": "doc-1",
        "start": 24,
        "end": 28,
        "label": "sosy",
        "lexical_variant": "toux",
        "span_type": "ents"
      },
      {
        "note_id": "doc-1",
        "start": 38,
        "end": 44,
        "label": "sosy",
        "lexical_variant": "fièvre",
        "span_type": "ents"
      }
    ],
    [
      {
        "note_id": "doc-2",
        "start": 18,
        "end": 30,
        "label": "substance",
        "lexical_variant": "amoxicilline",
        "span_type": "ents"
      }
    ]
  ]
}
```

To get another format, e.g. each document with its text and its entities with `--output_converter omop`, pass another [output converter](/data/converters) and its options, or a converter that the package of your model provides.

The server has three routes:

| Route           | Answer                                                                                                                                 |
|:----------------|:---------------------------------------------------------------------------------------------------------------------------------------|
| `POST /process` | One result per document, or 400 `bad_request` when the body is not `{"docs": [...]}`. The header `x-docs` gives the number of documents processed for the request. See below when a document fails |
| `GET /health`   | `{"status": "ok"}` once the pipeline is loaded                                                                                         |
| `GET /status`   | Name and version of the model, number of documents processed, number of documents being processed, memory and utilization of the GPUs of the server |

and reads two environment variables:

- `EDSNLP_SERVE_TOKEN`: when it is set, `/process` and `/status` require the header `Authorization: Bearer <token>`, and answer 401 `unauthorized` without it
- `EDSNLP_SERVE_VERSION`: version sent back in each response, e.g. the tag of the Docker image. Without it, the server sends the version of the `--pipeline` package, or `null` when the pipeline is not an installed package

When some documents of a request fail, the server still answers the other documents. The status is then 422 instead of 200, the header `x-failed-docs` gives the number of failed documents, and the result of each of them is its error:

```json
{
  "model": "dummy-ner",
  "version": null,
  "results": [
    [{"note_id": "doc-1", "start": 24, "end": 28, "label": "sosy", ...}, ...],
    {"error": "invalid_doc", "message": "Expected an object with a `note_text` field"},
    {"error": "pipeline_error"}
  ]
}
```

- `invalid_doc`: the input converter could not read the document, and `message` says why, here a document without `note_text`. Correct the document before you send it again.
- `pipeline_error`: the pipeline failed on the document or on the batch that contained it, e.g. with a GPU out of memory error. The exception is in the logs of the server and not in the answer, since it may quote a document of another request. You can send the document again.

The results stay in the order of the documents of the request, so you only need to look at the ones that have an `error`. When no document of the request has a result and at least one of them is a `pipeline_error`, the answer is 500 `{"error": "pipeline_error"}`.

The message of an `invalid_doc` is the one of an `InputConverterError` (in `edsnlp.data.converters`), the exception that an input converter raises on an object that it cannot read. The server hides every other exception, so raise an `InputConverterError` in your own input converter to tell a client what is wrong with its document.

## In a Docker image

The image contains the pipeline, so that the container starts without network. How you put it in the image depends on where the model comes from:

=== "From the Hugging Face Hub"

    `edsnlp.load` downloads the model into the Hugging Face cache of the user that builds the image (`/root/.cache/huggingface` here), and the server finds it there when the container starts, as long as the container runs as the same user.

    ```dockerfile title="Dockerfile"
    FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

    RUN pip install "edsnlp[ml,serve]"

    RUN python -c "import edsnlp; edsnlp.load('AP-HP/dummy-ner')"

    # Each response contains the tag of the image that produced it
    ARG IMAGE_VERSION
    ENV EDSNLP_SERVE_VERSION=$IMAGE_VERSION

    EXPOSE 8000
    ENTRYPOINT ["python", "-m", "edsnlp.serve", "--pipeline", "AP-HP/dummy-ner", "--output_converter", "ents"]
    CMD ["--port", "8000", "--num_cpu_workers", "2", "--num_gpu_workers", "1"]
    ```

=== "From a Python package"

    A [packaged model](/concepts/pipeline#sharing-a-pipeline) is installed with pip, from its Git repository as below or from a package index (e.g. `dummy-ner==0.1.0`), and `--pipeline` takes the name of its module. A model of the Hugging Face Hub keeps its weights in Git LFS, so the image needs `git-lfs` to install it from Git, otherwise pip installs small text files in place of the weights.

    ```dockerfile title="Dockerfile"
    FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

    RUN apt-get update && apt-get install -y --no-install-recommends git git-lfs \
        && git lfs install && rm -rf /var/lib/apt/lists/*

    RUN pip install "edsnlp[ml,serve]" "dummy-ner @ git+https://huggingface.co/AP-HP/dummy-ner"

    # Each response contains the tag of the image that produced it
    ARG IMAGE_VERSION
    ENV EDSNLP_SERVE_VERSION=$IMAGE_VERSION

    EXPOSE 8000
    ENTRYPOINT ["python", "-m", "edsnlp.serve", "--pipeline", "dummy_ner", "--output_converter", "ents"]
    CMD ["--port", "8000", "--num_cpu_workers", "2", "--num_gpu_workers", "1"]
    ```

=== "From a folder"

    A pipeline saved in a folder, e.g. the `artifacts/model-last` of a [training](/tutorials/training-ner), is copied into the image from the folder of the Dockerfile, and `--pipeline` takes its path in the image.

    ```dockerfile title="Dockerfile"
    FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

    RUN pip install "edsnlp[ml,serve]"

    COPY artifacts/model-last /opt/my-model

    # Each response contains the tag of the image that produced it
    ARG IMAGE_VERSION
    ENV EDSNLP_SERVE_VERSION=$IMAGE_VERSION

    EXPOSE 8000
    ENTRYPOINT ["python", "-m", "edsnlp.serve", "--pipeline", "/opt/my-model", "--output_converter", "ents"]
    CMD ["--port", "8000", "--num_cpu_workers", "2", "--num_gpu_workers", "1"]
    ```

```bash
docker build --build-arg IMAGE_VERSION=1.0.0 -t dummy-ner:1.0.0 .
docker run --gpus all --shm-size 2g -p 8000:8000 dummy-ner:1.0.0
```

The arguments that follow the name of the image replace its `CMD` and are added after its `ENTRYPOINT`, so you can change the settings of the server without building the image again (on Kubernetes, these are the `args` of the container):

```bash
docker run --gpus all --shm-size 2g -p 8000:8000 dummy-ner:1.0.0 --port 8000 --num_cpu_workers 8 --num_gpu_workers 1
```

Three things to know when you run this container, e.g. on Kubernetes:

- **Shared memory**: the workers exchange their batches through `/dev/shm` when it has at least 1 GB free, which is faster. A container only gets 64 MB by default, hence `--shm-size 2g` above (on Kubernetes, mount an `emptyDir` volume with `medium: Memory` on `/dev/shm`)
- **Readiness**: `/health` only answers once the pipeline is loaded, so it can be used as a readiness probe
- **Restart**: the server exits when documents are waiting and no request finished for `--stall_timeout` seconds (60 by default), e.g. after one of its workers was killed for lack of memory, so that the container is started again

## Customizing your own server

`python -m edsnlp.serve` decides the routes and the format of the requests. When you need something else, e.g. several pipelines in one server, a custom schema or a route that queries a database, you can use the same stream executor in the web framework of your choice. Here is the model above behind [FastAPI](https://fastapi.tiangolo.com/), with a custom schema for the notes and for the entities, each handled by a [custom converter](/data/converters#custom):

```{ .python .no-check title="app.py" }
import asyncio
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel

import edsnlp
from edsnlp.data.converters import get_current_tokenizer


class Note(BaseModel):
    id: str
    content: str


class Entity(BaseModel):
    start: int
    end: int
    label: str
    text: str


class NoteEntities(BaseModel):
    id: str
    entities: List[Entity]


def to_doc(note: Note):  # (1)!
    doc = get_current_tokenizer()(note.content)
    doc._.note_id = note.id
    return doc


def to_entities(doc):  # (2)!
    return {
        "id": doc._.note_id,
        "entities": [
            {
                "start": ent.start_char,
                "end": ent.end_char,
                "label": ent.label_,
                "text": ent.text,
            }
            for ent in doc.ents
        ],
    }


@asynccontextmanager
async def lifespan(app):
    stream = (
        edsnlp.data.from_queue(converter=to_doc)
        .map_pipeline(edsnlp.load("AP-HP/dummy-ner"))
        .set_processing(num_cpu_workers=2, num_gpu_workers=1)
    )
    async with stream.executor(converter=to_entities) as executor:  # (3)!
        app.state.executor = executor
        yield


app = FastAPI(title="dummy-ner", lifespan=lifespan)


@app.post("/ner", response_model=List[NoteEntities])
async def ner(notes: List[Note]):
    return await asyncio.gather(*map(app.state.executor.submit, notes))  # (4)!
```

1. The input converter receives what was given to `executor.submit`, here a `Note`, and returns the `Doc` that the pipeline will process. `get_current_tokenizer()` gives the tokenizer of the pipeline. To read a standard format instead, pass the name of a converter, e.g. `converter="omop"`.
2. The output converter, given to `stream.executor(converter=...)`, turns a processed `Doc` into the answer for its note. It runs in the workers too, so only small dictionaries come back to the server process.
3. The executor starts the workers when the server starts, and stops them when it stops.
4. Each note is submitted by itself, and `submit` returns an awaitable that gives the entities of this note.

```bash
pip install fastapi uvicorn
uvicorn app:app --port 8000
```

```{ .python .no-check }
import requests

notes = [
    {"id": "doc-1", "content": "Le patient présente une toux et de la fièvre."},
    {"id": "doc-2", "content": "Il est traité par amoxicilline."},
]

r = requests.post("http://localhost:8000/ner", json=notes)
r.json()
```

```json
[
  {
    "id": "doc-1",
    "entities": [
      {
        "start": 24,
        "end": 28,
        "label": "sosy",
        "text": "toux"
      },
      {
        "start": 38,
        "end": 44,
        "label": "sosy",
        "text": "fièvre"
      }
    ]
  },
  {
    "id": "doc-2",
    "entities": [
      {
        "start": 18,
        "end": 30,
        "label": "substance",
        "text": "amoxicilline"
      }
    ]
  }
]
```

The [inference page](/concepts/inference#processing-documents-on-demand) explains how the executor batches the documents, and what happens when one of them fails.
