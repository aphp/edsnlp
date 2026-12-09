import json
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

from pydantic import BaseModel
from spacy.tokens import Doc
from typing_extensions import Annotated, Literal

from edsnlp.core import PipelineProtocol
from edsnlp.pipes.base import BaseComponent
from edsnlp.utils.bindings import (
    BINDING_GETTERS,
    BINDING_SETTERS,
    AttributesArg,
    validate_attributes,
)
from edsnlp.utils.llm import LlmInvalidReply, LlmRunner


class LlmDocQualifier(BaseComponent):
    r"""
    The `eds.llm_doc_qualifier` component qualifies full documents using a
    Large Language Model (LLM) that returns structured JSON attributes.

    This component sends the full document text, or a formatted representation
    of the document, to an OpenAI-compatible chat completions API. The response
    is parsed as JSON, optionally validated with a Pydantic schema, and written
    back to document extensions such as `doc._.label`.

    !!! warning "Experimental"

        This component is experimental. The API and behavior may change in future
        versions. Make sure to pin your `edsnlp` version if you use it in a project.

    Examples
    --------
    With a model served by an OpenAI-compatible API such as vLLM, whose URL is in
    the `OPENAI_BASE_URL` environment variable, we predict the type of each note
    and whether it reports a surgery. The fields of the schema become the
    `doc._.note_type` and `doc._.has_surgery` attributes:

    ```python { .no-check }
    from typing import Literal

    from pydantic import BaseModel

    import edsnlp, edsnlp.pipes as eds


    class NoteSchema(BaseModel):
        note_type: Literal["prescription", "discharge summary", "other"]
        has_surgery: bool


    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        eds.llm_doc_qualifier(
            model="mistral-small-24b-instruct-2501",
            prompt="Give the type of the note and whether it reports a surgery.",
            output_schema=NoteSchema,
        )
    )

    doc = nlp("Compte rendu d'hospitalisation. Cholécystectomie le 12/03/2024.")
    doc._.note_type, doc._.has_surgery
    # Out: ('discharge summary', True)
    ```

    Parameters
    ----------
    nlp : PipelineProtocol
        Pipeline object
    name : str
        Component name
    model : str
        Model identifier exposed by the API
    service : str
        Name of the LLM service, whose URL and key the runner reads from the
        environment variables `OPENAI_BASE_URL` and `OPENAI_API_KEY` for the
        `default` service, or `EDSNLP_LLM_<NAME>_URL` and `EDSNLP_LLM_<NAME>_API_KEY`,
        see [LlmRunner][edsnlp.utils.llm.LlmRunner]. The URL is never saved with the
        pipeline
    prompt : Union[str, Callable[[Union[str, Doc], List[Tuple[Union[str, Doc], str]]], List[Dict[str, str]]]]
        Prompt used to control the model behavior. A string is used as the system
        prompt, followed by the few-shot examples as user and assistant messages.
        A callable receives the formatted document and the selected few-shot
        examples, and returns the chat messages
    context_formatter : Optional[Callable[[Doc], Union[str, Doc]]]
        Callable used to render the document passed to the LLM, defaults to
        `lambda doc: doc.text`
    attributes : Optional[AttributesArg]
        Document attributes to predict, written to `doc._.<name>` by default. When
        omitted, the attributes are the fields of the Pydantic `output_schema`
    output_schema : Optional[Union[Type[BaseModel], Type[Any], Annotated[Any, Any]]]
        Pydantic model class used to validate responses and serialize few-shot
        examples. If the schema is an object, it is also sent as `response_format`
        so that the model outputs a valid JSON object
    examples : Optional[Iterable[Doc]]
        Few-shot example documents used in prompts
    max_few_shot_examples : int
        Maximum number of few-shot examples per request, `-1` means all
    use_retriever : Optional[bool]
        Whether to select few-shot examples with BM25
    seed : Optional[int]
        Optional seed forwarded to the API
    max_concurrent_requests : Optional[int]
        Number of requests in flight at most to the URL of the service, over every LLM
        component of the process (the smallest value applies, 64 when none is set),
        see [LlmRunner][edsnlp.utils.llm.LlmRunner]
    api_kwargs : Dict[str, Any]
        Extra keyword arguments forwarded to `chat.completions.create`. With `n`
        above 1, the API samples `n` answers per document and each attribute is set
        to the list of the `n` values, `None` for an answer that cannot be parsed
    on_error : Literal["raise", "warn"]
        Error handling strategy when no answer of a document can be parsed
    timeout : Optional[float]
        Optional timeout in seconds for each LLM request
    default_headers : Optional[Dict[str, str]]
        Optional default headers for the API client
    max_attempts : int
        Number of requests per document at most, a retry asks again for the
        answers that failed or could not be parsed
    cache : Optional[str]
        Path of a SQLite file where answers are stored as they arrive, so that an
        interrupted run resumes without asking them again, see
        [LlmRunner][edsnlp.utils.llm.LlmRunner]
    """  # noqa: E501

    def __init__(
        self,
        nlp: PipelineProtocol,
        name: str = "llm_doc_qualifier",
        *,
        model: str,
        service: str = "default",
        prompt: Union[
            str,
            Callable[
                [Union[str, Doc], List[Tuple[Union[str, Doc], str]]],
                List[Dict[str, str]],
            ],
        ],
        context_formatter: Optional[Callable[[Doc], Union[str, Doc]]] = None,
        attributes: Optional[AttributesArg] = None,
        output_schema: Optional[
            Union[
                Type[BaseModel],
                Type[Any],
                Annotated[Any, Any],
            ]
        ] = None,
        examples: Optional[Iterable[Doc]] = None,
        max_few_shot_examples: int = -1,
        use_retriever: Optional[bool] = None,
        seed: Optional[int] = None,
        max_concurrent_requests: Optional[int] = None,
        api_kwargs: Optional[Dict[str, Any]] = None,
        on_error: Literal["raise", "warn"] = "raise",
        timeout: Optional[float] = None,
        default_headers: Optional[Dict[str, str]] = {"Connection": "close"},
        max_attempts: int = 1,
        cache: Optional[str] = None,
    ):
        self.lang = nlp.lang
        self.prompt = prompt
        self.context_formatter = context_formatter or (lambda doc: doc.text)
        self.api_kwargs = api_kwargs or {}
        self.on_error = on_error

        if attributes is None:
            if hasattr(output_schema, "model_fields"):
                attr_map = {name: True for name in output_schema.model_fields.keys()}
            else:
                raise ValueError(
                    "You must provide either `attributes` or a valid pydantic "
                    "`output_schema` for llm_doc_qualifier."
                )
        else:
            attr_map = validate_attributes(attributes)

        self.scalar_schema = False
        if output_schema is not None:
            try:
                self.scalar_schema = not issubclass(output_schema, BaseModel)
            except TypeError:
                self.scalar_schema = True

        if self.scalar_schema and output_schema is not None:
            if not attr_map or len(attr_map) != 1:
                raise ValueError(
                    "When the provided output schema is a scalar type, you must "
                    "provide exactly one attribute."
                )

            from pydantic import RootModel

            class Output(RootModel):
                root: output_schema  # type: ignore

            self.output_schema = Output  # type: ignore
        else:
            self.output_schema = output_schema

        output_aliases = {}
        if hasattr(self.output_schema, "model_fields"):
            output_aliases = {
                name: field.alias
                for name, field in self.output_schema.model_fields.items()
                if field.alias is not None
            }

        # (doc attribute path, key of the attribute in the JSON answers) of each
        # predicted attribute, used to read the examples and to set the answers
        self.bindings: List[Tuple[str, str]] = []
        for attr_name, enabled in attr_map.items():
            if enabled is False:
                continue
            attr_path = attr_name if attr_name.startswith("_.") else f"_.{attr_name}"
            self.bindings.append(
                (attr_path, output_aliases.get(attr_path[2:], attr_path[2:]))
            )

        self.examples: List[Tuple[Union[str, Doc], str]] = []
        for doc in examples or []:
            values = {key: BINDING_GETTERS[path](doc) for path, key in self.bindings}
            if self.scalar_schema:
                values = next(iter(values.values()))
            if self.output_schema is not None:
                try:
                    answer = self.output_schema.model_validate(values).model_dump_json(
                        exclude_none=True, by_alias=True
                    )
                except Exception:  # pragma: no cover
                    self.handle_err(
                        "[llm_doc_qualifier] Failed to validate example values "
                        f"against the output schema: {values!r}"
                    )
                    continue
            else:
                answer = json.dumps(values)
            self.examples.append((self.context_formatter(doc), answer))

        self.max_few_shot_examples = max_few_shot_examples
        self.retriever = None
        self.retriever_stemmer = None
        if self.max_few_shot_examples > 0 and use_retriever is not False:
            self.build_few_shot_retriever_(self.examples)

        # The API constrains the answers to the JSON schema of `output_schema`
        response_format = self.output_schema and {
            "type": "json_schema",
            "json_schema": {
                "name": self.output_schema.__name__.replace(" ", "_"),
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    **self.output_schema.model_json_schema(by_alias=True),
                },
            },
        }
        self.runner = LlmRunner(
            model,
            service=service,
            params={
                **({"response_format": response_format} if response_format else {}),
                **({"seed": seed} if seed is not None else {}),
                **self.api_kwargs,
            },
            max_concurrency=max_concurrent_requests,
            max_attempts=max_attempts,
            timeout=timeout,
            cache=cache,
            default_headers=default_headers,
        )

        super().__init__(nlp=nlp, name=name)

    def handle_err(self, msg):
        if self.on_error == "raise":
            raise RuntimeError(msg)
        warnings.warn(msg)

    def set_extensions(self) -> None:
        super().set_extensions()
        for attr_path, _ in self.bindings:
            ext_name = attr_path[2:].split(".")[0]
            if not Doc.has_extension(ext_name):
                Doc.set_extension(ext_name, default=None)

    def build_few_shot_retriever_(
        self, samples: List[Tuple[Union[str, Doc], str]]
    ) -> None:
        import bm25s
        import Stemmer

        lang = {"eds": "french"}.get(self.lang, self.lang)
        stemmer = Stemmer.Stemmer(lang)
        corpus = bm25s.tokenize(
            [
                sample.text if isinstance(sample, Doc) else sample
                for sample, _ in samples
            ],
            stemmer=stemmer,
            stopwords=lang,
        )
        retriever = bm25s.BM25()
        retriever.index(corpus)
        self.retriever = retriever
        self.retriever_stemmer = stemmer

    def build_prompt(self, formatted_context: Union[str, Doc]) -> List[Dict[str, str]]:
        """
        Build the chat messages of the request of a document, with its few-shot
        examples
        """
        if isinstance(formatted_context, Doc):
            context_text = formatted_context.text
        else:
            context_text = formatted_context

        if self.retriever is not None:
            import bm25s

            closest, _ = self.retriever.retrieve(
                bm25s.tokenize(
                    context_text,
                    stemmer=self.retriever_stemmer,
                    show_progress=False,
                ),
                k=self.max_few_shot_examples,
                show_progress=False,
            )
            # The closest example goes last, next to the document
            few_shot_examples = [
                self.examples[i] for i in closest[0][: self.max_few_shot_examples]
            ][::-1]
        elif self.max_few_shot_examples < 0:
            few_shot_examples = list(self.examples)
        else:
            few_shot_examples = self.examples[: self.max_few_shot_examples]

        if isinstance(self.prompt, str):
            messages = [{"role": "system", "content": self.prompt}]
            for ctx, ans in few_shot_examples:
                messages.append({"role": "user", "content": ctx})
                messages.append({"role": "assistant", "content": ans})
            messages.append({"role": "user", "content": context_text})
            return messages
        return self.prompt(formatted_context, few_shot_examples)

    def parse_response(self, text: str) -> Dict[str, Any]:
        """
        Parse one answer into the values of the document attributes keyed like the
        JSON answers, used by the runner which asks again for the answers that raise
        """
        text = text.strip()
        if not self.scalar_schema:
            if text.startswith("```"):
                text = text.strip("`").strip().removeprefix("json").strip()
            start, end = text.find("{"), text.rfind("}") + 1
            if start == -1 or end <= start:
                raise ValueError(f"No JSON object in the LLM response: {text!r}")
            text = text[start:end]
        if self.output_schema is None:
            return json.loads(text)
        try:
            data = self.output_schema.model_validate_json(text).model_dump(
                by_alias=True
            )
        except ValueError:
            # A scalar schema may get a bare string instead of a JSON one
            try:
                data = self.output_schema.model_validate_json(
                    json.dumps(text)
                ).model_dump(by_alias=True)
            except ValueError:
                raise ValueError(
                    f"The LLM response does not match the output schema: {text!r}"
                ) from None
        return {self.bindings[0][1]: data} if self.scalar_schema else data

    def pipe(self, docs: Iterable[Doc]) -> Iterable[Doc]:
        n = self.api_kwargs.get("n", 1)

        async def qualify(doc):
            *messages, prompt = self.build_prompt(self.context_formatter(doc))
            try:
                answers = await self.runner.chat(messages=messages).ask(
                    prompt["content"], validate=self.parse_response
                )
            except LlmInvalidReply as exc:
                # When n is above 1, we keep the answers that parsed and pad with None
                if not exc.values:
                    self.handle_err(
                        f"[llm_doc_qualifier] request failed for doc {doc._.note_id}: "
                        f"{exc}"
                    )
                answers = exc.values + [None] * (n - len(exc.values))
                answers = answers if n > 1 else answers[0]
            for path, key in self.bindings:
                BINDING_SETTERS[path](
                    doc,
                    [None if answer is None else answer.get(key) for answer in answers]
                    if n > 1
                    else None
                    if answers is None
                    else answers.get(key),
                )

        for doc, _ in self.runner.map_docs(docs, qualify):
            yield doc

    def __call__(self, doc: Doc) -> Doc:
        return next(iter(self.pipe([doc])))
