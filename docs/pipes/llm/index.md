# LLM-based components {: #edsnlp.pipes.llm }

This section regroups components that use large language models (LLMs) deployed as external services
to perform various information extraction tasks.

## Available components

<!-- --8<-- [start:components] -->

| Component                  | Description                                               |
|----------------------------|-----------------------------------------------------------|
| `eds.llm_doc_qualifier`    | Predict attributes of full documents using LLMs.          |
| `eds.llm_markup_extractor` | Extract structured information using LLMs through markup. |
| `eds.llm_span_qualifier`   | Predict attributes of spans using LLMs.                   |

<!-- --8<-- [end:components] -->

These components send their requests through [LlmRunner][edsnlp.utils.llm.LlmRunner], which you can also use to write your own annotation flows (several phases, tools, feedback to the model), with retries, token counts and a cache to resume a stopped run. Each component calls the LLM service named by its `service` argument, whose URL and key come from environment variables (`OPENAI_BASE_URL` and `OPENAI_API_KEY` for the `default` service), see [LLM services](/concepts/llms#llm-services). Since the components that call the same server share its request slots, set `max_concurrent_requests` to about the number of requests that the server runs at once for you.
