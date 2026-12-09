# LLMs in EDS-NLP

Many projects now use an LLM served behind an OpenAI-compatible API (e.g. vLLM) to label notes, either as a
component of their pipeline or to build training data for a smaller model. This page answers two questions:

> Why run LLM requests through EDS-NLP rather than a loop over the API?

> What does [LlmRunner][edsnlp.utils.llm.LlmRunner] do, and when should I write my own component with it?

See the [Custom LLM component](/tutorials/custom-llm-component) tutorial for a worked example.

## A loop is not enough

A loop that sends one request per note works on a few notes. On a corpus, the same loop also has to:

- send many requests at once, but no more than the server accepts, even when several steps of the pipeline call the
  same server
- ask again when a reply doesn't parse (invalid JSON, a quote that isn't in the note, a reply cut at `max_tokens`),
  with a higher temperature or with a message that tells the model what was wrong
- run the tools that the model calls and send their results back. Since recent models are trained as agents, they can
  look up a code or a date in a Python function before answering, and the API sends these calls in a standard format
- start again where a stopped job left off, without paying again for the replies it already got
- yield the results in the order of the notes, with the tokens they cost

When each project writes its own loop, each one handles part of this list in its own way, with its own output format.

## LLM components are pipeline components

In EDS-NLP, the requests to an LLM are sent by a pipeline component. Like the rule-based and trained components, an LLM
component reads `Doc` objects and writes spans and attributes on them, so its labels go through the same readers,
writers and metrics:

```{ .python .no-check }
import edsnlp, edsnlp.pipes as eds

nlp = edsnlp.blank("eds")
nlp.add_pipe(eds.sentences())
nlp.add_pipe(eds.llm_markup_extractor(model=..., prompt=..., context_getter="sents"))

docs = edsnlp.data.read_parquet("notes.parquet", converter="omop")
docs = docs.map_pipeline(nlp)
docs.write_parquet("llm_labels.parquet", converter="ents")
```

Three components cover the common cases:

| Component                                                       | Writes                             |
|-----------------------------------------------------------------|------------------------------------|
| [eds.llm_markup_extractor](/pipes/llm/llm-markup-extraction)    | Entities found in the text         |
| [eds.llm_span_qualifier](/pipes/llm/llm-span-qualifier)         | Attributes of existing spans       |
| [eds.llm_doc_qualifier](/pipes/llm/llm-doc-qualifier)           | Attributes of the whole document   |

## LlmRunner

The three components send their requests through an [LlmRunner][edsnlp.utils.llm.LlmRunner], and so can yours. A runner
holds the model and request settings, and gives a component three things:

| Method                           | What it does                                                                                                   |
|----------------------------------|----------------------------------------------------------------------------------------------------------------|
| `runner.map_docs(docs, fn)`      | Runs the async function `fn(doc)` on many docs at once, and yields the docs in order                           |
| `runner.chat(system=...)`        | Starts a conversation, which keeps the accepted turns so a second question can follow the first                |
| `chat.ask(prompt, validate=...)` | Sends a turn and returns what `validate` returns for the reply, asking again while `validate` raises           |

Around these, the runner handles the rest of the list above:

- **Retries**: when `validate` raises, the turn is asked again with `retry_params` (e.g. a higher temperature), and when
  it raises `Feedback("...")`, the model sees its reply and the message and answers again
- **Tools**: with `LlmRunner(tools=[fn])`, the model can call the Python function `fn`, whose schema comes from its
  signature and docstring, and the runner sends the result back to the model
- **Cache**: with `cache="labels.sqlite"`, the replies are stored by request, so a stopped or edited run only sends the
  requests that changed
- **Shared slots**: all the runners of a process that call the same server share `max_concurrency` request slots, and
  a free slot goes to the earliest doc, so a doc goes through all the LLM steps of a pipeline without waiting for the
  others
- **Counts**: `runner.stats` counts the requests, cached and rejected replies, and tokens

So a custom component only holds what is specific to the task: the prompts, how to read a reply, and where to write the
result on the doc. Write one when the pre-built components don't fit, for instance when a step depends on the reply of
the previous one, when a reply must be checked against the text, or when the model calls Python tools.

## LLM services

A component or runner names the LLM service it calls (`service="default"` unless set), not its address. Whoever runs
the pipeline gives the URL and key of each service in environment variables:

| Service                | URL                     | Key                         |
|------------------------|-------------------------|-----------------------------|
| `default`              | `OPENAI_BASE_URL`       | `OPENAI_API_KEY`            |
| any other, e.g. `local` | `EDSNLP_LLM_LOCAL_URL` | `EDSNLP_LLM_LOCAL_API_KEY`  |

Since neither the URL nor the key is saved with the pipeline, a pipeline loaded from someone else only calls the
servers that you defined, and stops before its first request when one of its services isn't defined. This also lets
one pipeline call two services, e.g. a local model to find entities and a hosted one to check them.
