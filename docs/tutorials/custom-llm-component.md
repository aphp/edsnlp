# Writing a custom LLM component

In this tutorial, we first see what the pre-built LLM components of EDS-NLP do, then write our own component with
[LlmRunner][edsnlp.utils.llm.LlmRunner] for a task they don't cover. The [LLMs in EDS-NLP](/concepts/llms) page explains
what the runner does.

All the examples need a model served with an OpenAI-compatible API, for instance with vLLM, and the URL of this
server in the `OPENAI_BASE_URL` environment variable of the Python process (the `default` LLM service, see
[LLM services](/concepts/llms#llm-services)):

```bash { data-md-color-scheme="slate" }
python -m vllm.entrypoints.openai.api_server --model mistral-small-24b-instruct-2501 --port 8080
export OPENAI_BASE_URL=http://localhost:8080/v1
```

## Pre-built components

Each pre-built component sends one request per doc, sentence or span, reads the reply and writes it on the doc:

<!-- blacken-docs:off -->

=== "Entities"

    [eds.llm_markup_extractor](/pipes/llm/llm-markup-extraction) asks the model to rewrite the text with tags, and turns
    the tags into spans.

    ```{ .python .no-check }
    nlp.add_pipe(
        eds.llm_markup_extractor(
            model="mistral-small-24b-instruct-2501",
            prompt="Rewrite the text and put <drug> tags around the treatments",
            context_getter="sents",
        )
    )
    # "Arrêt du <drug>Kardegic</drug>." → doc.ents == [Kardegic]
    ```

=== "Span attributes"

    [eds.llm_span_qualifier](/pipes/llm/llm-span-qualifier) asks one question per span, e.g. per entity found by a
    previous component, and sets the fields of the reply as span attributes.

    ```{ .python .no-check }
    class Status(BaseModel):
        stopped: bool

    nlp.add_pipe(
        eds.llm_span_qualifier(
            model="mistral-small-24b-instruct-2501",
            prompt="Is this treatment stopped?",
            span_getter="ents",
            context_getter="sent",
            output_schema=Status,
        )
    )
    # ent._.stopped == True
    ```

=== "Document attributes"

    [eds.llm_doc_qualifier](/pipes/llm/llm-doc-qualifier) asks one question per document, and sets the fields of the
    reply as doc attributes.

    ```{ .python .no-check }
    class Note(BaseModel):
        note_type: Literal["prescription", "discharge summary", "other"]

    nlp.add_pipe(
        eds.llm_doc_qualifier(
            model="mistral-small-24b-instruct-2501",
            prompt="What kind of note is this?",
            output_schema=Note,
        )
    )
    # doc._.note_type == "prescription"
    ```

<!-- blacken-docs:on -->

## A task that doesn't fit

We now want the treatments that a note says were stopped, each with the reason it was stopped:

```
Arrêt du Kardegic en raison d'une hémorragie digestive. Poursuite du Lasilix.
```

→ the span `Kardegic`, whose `span._.stop_reason` is the span `hémorragie digestive`.

The markup extractor can find both spans, and the span qualifier can tell that `Kardegic` was stopped, but neither can
link a span to another span of the note. We also want the model to quote the reason from the note rather than
paraphrase it, and to correct itself when it doesn't.

## The component

The component asks for a JSON list of `{"drug", "reason"}` pairs, checks the reply in `read`, and writes the spans in
`pipe`. The runner sends the requests, retries them and stores the replies in a cache:

```{ .python .no-check }
import json
from typing import Iterable

from spacy.tokens import Doc, Span

from edsnlp import registry
from edsnlp.pipes.base import BaseComponent
from edsnlp.utils.llm import Feedback, LlmInvalidReply, LlmRunner

PROMPT = """\
List the treatments that the note says were stopped, with the reason when the note gives one.
Answer with a JSON list like [{"drug": "...", "reason": "..."}]. Copy "drug" and "reason" word
for word from the note, and set "reason" to null when the note gives none."""


# The factory name lets `nlp.to_disk` save the component in the pipeline config
@registry.factory.register("my.stopped_drugs")
class StoppedDrugs(BaseComponent):
    """
    The StoppedDrugs component puts the treatments that a note says were stopped in
    `doc.spans["stopped_drugs"]`, and links each one to the span of its reason in
    `span._.stop_reason`
    """

    def __init__(self, nlp, name="stopped_drugs", *, runner: LlmRunner):
        super().__init__(nlp, name)
        self.runner = runner

    def set_extensions(self):
        super().set_extensions()
        if not Span.has_extension("stop_reason"):
            Span.set_extension("stop_reason", default=None)

    def pipe(self, docs: Iterable[Doc]) -> Iterable[Doc]:
        async def find(doc):
            def read(content):
                # A reply that isn't JSON raises here, so the runner asks again
                pairs = json.loads(content)
                quotes = [q for p in pairs for q in (p["drug"], p["reason"]) if q]
                missing = [q for q in quotes if q not in doc.text]
                if missing:
                    # The model sees its reply and this message, and answers again
                    raise Feedback(f"{missing} are not in the note, copy them word for word")
                return pairs

            try:
                return await self.runner.chat(system=PROMPT).ask(doc.text, validate=read)
            except LlmInvalidReply:
                return []  # no valid reply after `max_attempts` requests

        def span(doc, quote, label):
            start = doc.text.find(quote)
            return doc.char_span(start, start + len(quote), label=label, alignment_mode="expand")

        # map_docs runs `find` on many docs at once, and yields them in order
        for doc, pairs in self.runner.map_docs(docs, find):
            doc.spans["stopped_drugs"] = []
            for pair in pairs:
                drug = span(doc, pair["drug"], "drug")
                drug._.stop_reason = pair["reason"] and span(doc, pair["reason"], "reason")
                doc.spans["stopped_drugs"].append(drug)
            yield doc

    def __call__(self, doc: Doc) -> Doc:
        return next(iter(self.pipe([doc])))
```

We add it to a pipeline like any other component:

```{ .python .no-check }
import edsnlp

nlp = edsnlp.blank("eds")
nlp.add_pipe(
    StoppedDrugs(
        nlp,
        runner=LlmRunner(
            "mistral-small-24b-instruct-2501",
            params={"temperature": 0},
            # When a reply is rejected, we ask again with a higher temperature
            retry_params={"temperature": 0.7},
            cache="stopped_drugs.sqlite",
        ),
    )
)

doc = nlp("Arrêt du Kardegic en raison d'une hémorragie digestive. Poursuite du Lasilix.")
for drug in doc.spans["stopped_drugs"]:
    print(drug, "→", drug._.stop_reason)
# Out: Kardegic → hémorragie digestive
```

On a corpus, we use a stream as usual. Since the replies are stored in `stopped_drugs.sqlite` as they arrive, a run that
stops halfway only sends the requests of the remaining notes when we launch it again:

```{ .python .no-check }
docs = edsnlp.data.read_parquet("notes.parquet", converter="omop")
docs = docs.map_pipeline(nlp)
docs.write_parquet("stopped_drugs.parquet", converter="ents", span_getter="stopped_drugs")
```

## Saving and loading

`nlp.to_disk("stopped-drugs-model")` saves the runner settings in the pipeline config, but neither the URL nor the key
of its service, which the runner reads from the environment when it sends its first request:

```ini { title="stopped-drugs-model/config.cfg" }
[components.stopped_drugs]
@factory = "my.stopped_drugs"

[components.stopped_drugs.runner]
@misc = "eds.llm_runner"
model = "mistral-small-24b-instruct-2501"
cache = "stopped_drugs.sqlite"

[components.stopped_drugs.runner.params]
temperature = 0

[components.stopped_drugs.runner.retry_params]
temperature = 0.7
```

To run the pipeline with another server, e.g. in a Slurm job, we only change the environment:

```bash { data-md-color-scheme="slate" }
export OPENAI_BASE_URL=https://llm.example.org/v1
export OPENAI_API_KEY=...
```

Since `my.stopped_drugs` is a factory of our own code, this code must be imported before `edsnlp.load` (see
[Models with custom code](/concepts/pipeline#models-with-custom-code)):

```{ .python .no-check }
nlp = edsnlp.load("stopped-drugs-model")
```

With `LlmRunner(..., service="local")`, the runner would read `EDSNLP_LLM_LOCAL_URL` and `EDSNLP_LLM_LOCAL_API_KEY`
instead, so that another component of the same pipeline can call a second service.

## Going further

The same component can grow without new request code:

- a second `await chat.ask(...)` in the same chat asks a follow-up question that sees the first reply, e.g. who stopped
  each treatment
- `chat.copy().ask(..., seed=s)` with a few seeds samples several answers to compare or vote on
- `LlmRunner(tools=[search_terminology])` lets the model call a Python function, e.g. to look up a drug code
- `runner.stats` counts the requests sent, the replies read from the cache or rejected, and the tokens
