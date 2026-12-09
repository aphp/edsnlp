import asyncio
import contextvars
import functools
import hashlib
import heapq
import inspect
import json
import os
import sqlite3
import threading
import time
import warnings
import zlib
from collections import Counter
from queue import Queue
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
)
from weakref import WeakKeyDictionary

from pydantic import TypeAdapter

from edsnlp import registry
from edsnlp.utils.typing import Validated

# Process state shared by every runner, the event loop thread that sends the
# requests, the request slots of each API address and the connection of each cache
# file. A forked worker clears it and starts its own
SHARED: Dict[Any, Any] = {}
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=SHARED.clear)

# Index of the doc that `map_docs` is running, inherited by every request made for it
DOC_IDX = contextvars.ContextVar("DOC_IDX", default=0)


class Feedback(Exception):
    """
    Exception raised by a `validate` function to show its message to the model,
    which answers again after seeing its rejected reply
    """


class LlmInvalidReply(Exception):
    """
    The LlmInvalidReply is raised by `Chat.ask` when no reply passed `validate`
    within `max_attempts` requests, or when the API refused the request (e.g. a
    prompt longer than the context). It holds the `content` of the last rejected
    reply, and the accepted `values` when `n` is above 1
    """

    def __init__(self, error: str, content: Optional[str] = None, values=()):
        super().__init__(error)
        self.content, self.values = content, list(values)


class LlmServiceError(Exception):
    """
    The LlmServiceError is raised by `Chat.ask` when the API still fails at the last
    attempt (connection error, timeout, 429 or 5xx answers). Since the next docs
    would fail too, it stops `map_docs`, and a relaunch resumes from the cache
    """


@functools.lru_cache(maxsize=None)
def tool_spec(fn: Callable) -> Dict[str, Any]:
    """
    JSON schema of a Python tool function, sent in the `tools` of the requests
    """
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": inspect.getdoc(fn) or "",
            "parameters": TypeAdapter(fn).json_schema(),
        },
    }


@registry.misc.register("eds.llm_runner")
class LlmRunner(Validated):
    """
    The `LlmRunner` holds the settings of the requests that a component sends to an
    OpenAI-compatible API, such as a vLLM server, and runs the component's async
    function on many docs at once with `map_docs`. Inside that function,
    `runner.chat(...)` starts a conversation and `await chat.ask(prompt, validate)`
    sends one turn, retries it until `validate` accepts the reply, and returns the
    validated value. Replies can be stored in an optional SQLite cache, so that a
    stopped or edited run asks the model again only for the requests that changed.

    The runner names the `service` it calls rather than its address, so a saved
    pipeline never sends text to a server chosen by whoever saved it. The person who
    runs the pipeline gives the URL and key of each service in environment
    variables: `OPENAI_BASE_URL` and `OPENAI_API_KEY` for the `default` service, and
    `EDSNLP_LLM_<NAME>_URL` and `EDSNLP_LLM_<NAME>_API_KEY` for another service (e.g.
    `EDSNLP_LLM_LOCAL_URL` for `service="local"`). The key is optional, since local
    servers such as vLLM often have none.

    ```{ .python .no-check }
    import asyncio, json
    from edsnlp.utils.llm import Feedback, LlmRunner

    # Set before running, e.g. export EDSNLP_LLM_LOCAL_URL=http://localhost:8000/v1
    llm = LlmRunner(
        "my-model",
        service="local",
        params={"temperature": 0, "max_tokens": 4096},
        retry_params=lambda attempt: {"seed": attempt},
        cache="llm_cache.sqlite",
    )


    async def annotate(note):
        def read_events(content):
            events = json.loads(content)  # invalid JSON, so we ask this turn again
            if not events:
                # The model sees its reply and this message, and answers again
                raise Feedback("You found no event, look again")
            return events

        chat = llm.chat(system="Find the events of the note, as a JSON list")
        events = await chat.ask(note["text"], validate=read_events)
        # Two branches of the same conversation, with different seeds
        dates = await asyncio.gather(
            *(chat.copy().ask("Date each event", seed=seed) for seed in (1, 2))
        )
        return events, dates


    for note, (events, dates) in llm.map_docs(notes, annotate):
        ...
    ```

    Runners whose services have the same URL share its request slots, whichever
    component they belong to, and a free slot goes to the request of the earliest
    doc. Since
    the components of a pipeline read the same docs in the same order, a doc goes
    through every component without waiting for the later docs.

    The cache key of a request is the sha256 of the model, the messages and the
    params of its first attempt (`n` and the tool schemas included) serialized with
    `json.dumps(..., sort_keys=True, ensure_ascii=False, separators=(",", ":"))`.
    A `requests(key, outputs, usage, created)` table stores the zlib compressed JSON
    list of the accepted replies of each key, each with its `content`, `reasoning`,
    `finish_reason` and, when the chat has tools, the `tool_messages` that its tool
    rounds added, along with the requests and tokens they cost (`usage`). Since
    `validate` runs again on every cache hit, a fixed `validate` rebuilds its
    results from the cache without asking the model again.

    `stats` counts the `requests` sent, the replies read from the cache (`cached`)
    or rejected by `validate` (`rejected`), the asks that raised `LlmInvalidReply`
    (`failed`) and the `prompt_tokens` and `completion_tokens` of the requests sent.

    Parameters
    ----------
    model : str
        Model name exposed by the API
    service : str
        Name of the LLM service, whose URL and key are read from the environment
        variables above when the runner sends its first request
    params : Optional[Dict[str, Any]]
        Arguments of `chat.completions.create` sent with every request, e.g.
        `temperature`, `max_tokens`, `n`, `response_format` or `extra_body`.
        `runner.chat(...)` and `chat.ask(...)` can override them
    retry_params : Optional[Union[Dict[str, Any], Callable[[int], Dict[str, Any]]]]
        Arguments merged over the params when a turn is asked again after a rejected
        reply, e.g. a higher temperature so that the model does not repeat the same
        reply, or a function of the attempt number (from 1) that returns them
    max_concurrency : Optional[int]
        Number of requests in flight at most to the URL of the service, over every
        runner of the process. When runners set different values the smallest one
        applies, and 64 applies when none sets it
    max_attempts : int
        Number of requests per turn at most. A request is sent again when the API
        call fails, when the reply stopped at `max_tokens` or when `validate`
        raises, and each `Feedback` costs one more request
    retry_delay : float
        Seconds to wait after a failed API call, e.g. while the server restarts,
        doubled at each attempt
    timeout : Optional[float]
        Timeout of each API call in seconds
    max_retries : int
        Retries of the openai client itself on connection errors, 429 and 5xx answers
    cache : Optional[str]
        Path of the SQLite cache file, no cache when None. Since SQLite locks are not
        reliable on network disks (NFS, CephFS), only one process should write to a
        cache file at a time, so run LLM components with the simple backend (they
        are not CPU bound) or give each process its own file
    cache_only : bool
        Only read the cache, a turn missing from the cache raises `LlmInvalidReply`
    keep_reasoning : bool
        Store the reasoning of thinking models in the cache
    tools : List[Callable]
        Python functions the model can call in the chats of this runner. Their JSON
        schema comes from their signature, their docstring is their description, and
        their answer is sent back as is when it is a string or as JSON otherwise.
        Tools require `n=1`
    max_tool_rounds : int
        Rounds of tool calls per turn, after which `final_message` is sent and the
        model can no longer call tools
    final_message : str
        User message sent when the tool budget is spent
    default_headers : Optional[Dict[str, str]]
        Headers sent with every request
    """

    def __init__(
        self,
        model: str,
        *,
        service: str = "default",
        params: Optional[Dict[str, Any]] = None,
        retry_params: Optional[
            Union[Dict[str, Any], Callable[[int], Dict[str, Any]]]
        ] = None,
        max_concurrency: Optional[int] = None,
        max_attempts: int = 3,
        retry_delay: float = 10.0,
        timeout: Optional[float] = None,
        max_retries: int = 2,
        cache: Optional[str] = None,
        cache_only: bool = False,
        keep_reasoning: bool = True,
        tools: List[Callable] = (),
        max_tool_rounds: int = 4,
        final_message: str = "Answer now with what you found.",
        default_headers: Optional[Dict[str, str]] = None,
    ):
        self.model = model
        self.service = service
        # URL given by the deprecated `api_url` of the LLM components, used instead of
        # the service URL. It is not a parameter of the runner, so it is never saved
        self.api_url = None
        self.params = params or {}
        self.retry_params = retry_params or {}
        self.max_concurrency = max_concurrency
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.cache = cache
        self.cache_only = cache_only
        self.keep_reasoning = keep_reasoning
        self.tools = list(tools)
        self.max_tool_rounds = max_tool_rounds
        self.final_message = final_message
        self.default_headers = default_headers
        self.stats = Counter()
        # Process state, set by `start` on the first run and again in a new process
        self.loop = self.client = self.slots = self.db = None

    @classmethod
    def validate(cls, value, config=None):
        """
        Pydantic validator, so that a component parameter typed `LlmRunner` can be
        given as a dict of its arguments in a config
        """
        return cls(**value) if isinstance(value, dict) else value

    def __getstate__(self):
        return {
            **self.__dict__,
            "loop": None,
            "client": None,
            "slots": None,
            "db": None,
        }

    def start(self) -> int:
        """
        Read the URL and key of the service, create the shared event loop thread of
        the process, register the runner in the request slots of the URL and open its
        client and cache, on the first run of the process. Returns the number of
        slots, used by `map_docs`
        """
        if self.loop is not None and self.loop is SHARED.get("loop"):
            return self.slots["size"]
        prefix = (
            "OPENAI_BASE"
            if self.service == "default"
            else "EDSNLP_LLM_" + self.service.upper().replace("-", "_")
        )
        url = self.api_url or os.getenv(prefix + "_URL")
        # Since the openai client would fall back to api.openai.com, we refuse to
        # start before any text is sent
        if not url:
            raise LlmServiceError(
                f"The LLM service `{self.service}` of model `{self.model}` is not "
                f"defined, set its URL in the {prefix}_URL environment variable"
            )
        if "loop" not in SHARED:
            SHARED["loop"] = asyncio.new_event_loop()
            threading.Thread(target=SHARED["loop"].run_forever, daemon=True).start()
        import openai

        self.loop = SHARED["loop"]
        self.client = openai.AsyncOpenAI(
            base_url=url,
            # The client refuses an empty key, while local servers ignore it
            api_key=os.getenv(
                "OPENAI_API_KEY" if self.service == "default" else prefix + "_API_KEY",
                "EMPTY",
            ),
            timeout=self.timeout,
            max_retries=self.max_retries,
            default_headers=self.default_headers,
        )
        if self.cache is not None:
            if ("cache", self.cache) not in SHARED:
                # Only the loop thread uses the connection after this point. Since a
                # file lock on CephFS or NFS can take more than the default 5 s, we wait
                # up to 60 s for it, and since the replies quote the notes, we create
                # the file readable by its user only (SQLite gives its journal the same
                # mode)
                os.close(os.open(self.cache, os.O_CREAT | os.O_RDWR, 0o600))
                db = sqlite3.connect(self.cache, timeout=60, check_same_thread=False)
                db.executescript(
                    "PRAGMA user_version = 1;"
                    "CREATE TABLE IF NOT EXISTS requests (key TEXT PRIMARY KEY,"
                    " outputs BLOB NOT NULL, usage TEXT, created REAL NOT NULL);"
                )
                SHARED["cache", self.cache] = db
            self.db = SHARED["cache", self.cache]

        async def register():
            # Since requests of other runners may hold slots, we resize the slots in
            # the loop thread, from the limits of the live runners of the address
            slots = SHARED.setdefault(
                ("slots", url),
                {"size": 64, "free": 64, "waiting": [], "limits": WeakKeyDictionary()},
            )
            if self.max_concurrency is not None:
                slots["limits"][self] = self.max_concurrency
            limits = set(slots["limits"].values())
            if len(limits) > 1:
                warnings.warn(
                    f"LLM runners of {url} set different max_concurrency "
                    f"{sorted(limits)}, the smallest one applies"
                )
            size = min(limits, default=64)
            slots["free"] += size - slots["size"]
            slots["size"] = size
            # If the size grew, waiting requests get the new slots
            while slots["free"] > 0 and slots["waiting"]:
                slots["free"] -= 1
                heapq.heappop(slots["waiting"])[2].set_result(None)
            return slots

        self.slots = asyncio.run_coroutine_threadsafe(register(), self.loop).result()
        return self.slots["size"]

    def chat(
        self,
        system: Optional[str] = None,
        messages: Iterable[Dict[str, Any]] = (),
        tools: Optional[List[Callable]] = None,
        **params: Any,
    ) -> "Chat":
        """
        Start a conversation with an optional `system` message followed by earlier
        `messages`, e.g. few-shot examples

        Parameters
        ----------
        system : Optional[str]
            Content of the system message
        messages : Iterable[Dict[str, Any]]
            Chat messages sent before the first `ask`
        tools : Optional[List[Callable]]
            Tools of this chat, the tools of the runner when None
        params : Any
            Arguments merged over the runner `params` in every turn of the chat
        """
        tools = self.tools if tools is None else tools
        if tools:
            params["tools"] = [tool_spec(fn) for fn in tools]
        return Chat(
            self,
            [*([{"role": "system", "content": system}] if system else []), *messages],
            {fn.__name__: fn for fn in tools},
            params,
        )

    def map_docs(
        self, docs: Iterable[Any], fn: Callable[[Any], Awaitable[Any]]
    ) -> Iterator[Tuple[Any, Any]]:
        """
        Run the async function `fn(doc)` on many docs at once, and yield each doc with
        what `fn` returned, in the input order. LLM components call it in their `pipe`
        method. Since every request made by `fn(doc)` has the doc index as priority,
        a free request slot goes to the earliest doc.

        Parameters
        ----------
        docs : Iterable[Any]
            Docs, read lazily
        fn : Callable[[Any], Awaitable[Any]]
            Async function that annotates a doc, usually with `chat.ask`. An
            exception raised by `fn` comes out of `map_docs` at its doc

        Returns
        -------
        Iterator[Tuple[Any, Any]]
            Each doc with the result of `fn`
        """
        size = self.start()
        # Since the previous component only yields a doc once it is done, we read the
        # docs and start them in a thread, so that waiting for it doesn't keep us from
        # yielding our finished docs. We run up to twice as many docs as request slots,
        # but the queue of started docs has no size limit, so a slow doc only holds its
        # own requests while the finished docs after it wait in memory for their turn
        queue = Queue()  # (doc, future) of the started docs, in the input order
        window = threading.Semaphore(2 * size)
        closed = threading.Event()

        async def run(doc, idx):
            DOC_IDX.set(idx)
            return await fn(doc)

        def start_docs():
            try:
                for idx, doc in enumerate(docs):
                    # If the consumer stopped, e.g. on an error, we start no more docs
                    if closed.is_set():
                        return
                    window.acquire()
                    future = asyncio.run_coroutine_threadsafe(run(doc, idx), self.loop)
                    future.add_done_callback(lambda _: window.release())
                    queue.put((doc, future))
                queue.put(None)
            except BaseException as exc:
                queue.put(exc)

        threading.Thread(target=start_docs, daemon=True).start()
        try:
            while (item := queue.get()) is not None:
                if isinstance(item, BaseException):
                    raise item
                doc, future = item
                yield doc, future.result()
        finally:
            closed.set()

    async def request(
        self,
        messages: List[Dict[str, Any]],
        params: Dict[str, Any],
        tools: Dict[str, Callable],
        usage: Counter,
    ) -> List[Dict[str, Any]]:
        """
        Send one request in a free slot, and run its tool calls until the model
        answers without one, while counting the requests and tokens in `usage` and
        `stats`. Returns the replies of `Chat.ask`, each with its `content`,
        `reasoning`, `finish_reason` and, when the chat has tools, the
        `tool_messages` added by the tool rounds before the reply
        """
        tool_messages = []
        for round_idx in range(self.max_tool_rounds + 1):
            # A request waits for a free slot of its API address, and a released
            # slot goes to the waiting request of the earliest doc
            if self.slots["free"] > 0:
                self.slots["free"] -= 1
            else:
                slot = self.loop.create_future()
                heapq.heappush(self.slots["waiting"], (DOC_IDX.get(), id(slot), slot))
                await slot
            try:
                res = await self.client.chat.completions.create(
                    model=self.model, messages=[*messages, *tool_messages], **params
                )
            finally:
                self.slots["free"] += 1
                if self.slots["free"] > 0 and self.slots["waiting"]:
                    self.slots["free"] -= 1
                    heapq.heappop(self.slots["waiting"])[2].set_result(None)
            tokens = {"requests": 1}
            if res.usage is not None:
                tokens["prompt_tokens"] = res.usage.prompt_tokens
                tokens["completion_tokens"] = res.usage.completion_tokens
            usage.update(tokens)
            self.stats.update(tokens)
            msg = res.choices[0].message
            if not tools or not msg.tool_calls:
                break
            # The model asked for tools, so we run them in threads and send their
            # answers back
            tool_messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in msg.tool_calls
                    ],
                }
            )
            for call in msg.tool_calls:
                # A failed call (unknown tool, invalid JSON arguments, error in the
                # tool) answers with its error, so that the model can fix its call
                try:
                    answer = await asyncio.get_running_loop().run_in_executor(
                        None,
                        functools.partial(
                            tools[call.function.name],
                            **json.loads(call.function.arguments),
                        ),
                    )
                except Exception as exc:
                    answer = f"Error: {exc!r}"
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": answer
                        if isinstance(answer, str)
                        else json.dumps(answer, ensure_ascii=False),
                    }
                )
            if round_idx + 1 == self.max_tool_rounds:
                # The tool budget is spent, so we ask for the answer and stop
                # offering tools
                tool_messages.append({"role": "user", "content": self.final_message})
                params = {**params, "tool_choice": "none"}

        return [
            {
                "content": choice.message.content,
                # vLLM returns the thinking under one of these names, depending on
                # its version
                "reasoning": getattr(choice.message, "reasoning_content", None)
                or getattr(choice.message, "reasoning", None),
                "finish_reason": choice.finish_reason,
                **({"tool_messages": tool_messages} if tools else {}),
            }
            for choice in res.choices
        ]


class Chat:
    """
    A Chat is a conversation with the model of a runner, created by `runner.chat`.
    `messages` only holds the accepted turns, tool rounds included, since `ask` adds
    a turn once `validate` accepted its reply, and `copy` gives a branch of the
    conversation that can be continued separately.
    """

    def __init__(
        self,
        runner: LlmRunner,
        messages: List[Dict[str, Any]],
        tools: Dict[str, Callable],
        params: Dict[str, Any],
    ):
        self.runner = runner
        self.messages = messages
        self.tools = tools
        self.params = params
        self.busy = False

    def copy(self) -> "Chat":
        return Chat(self.runner, list(self.messages), self.tools, self.params)

    async def ask(
        self,
        prompt: Any,
        validate: Optional[Callable[[str], Any]] = None,
        **params: Any,
    ) -> Any:
        """
        Send `prompt` as a user message after the earlier turns, and return the value
        that `validate` returns for the reply.

        1. Read the replies of the request from the cache, or send it.
        2. Validate each reply. When `validate` raises `Feedback`, the reply and the
           feedback message join the conversation and the model answers again. When
           it raises another error, we ask the same messages again with
           `retry_params`.
        3. Store the accepted replies in the cache and add the turn to the chat.

        Parameters
        ----------
        prompt : Any
            Content of the user message, a string or a list of content parts
        validate : Optional[Callable[[str], Any]]
            Function of the reply content that returns the value of the turn, and
            raises to reject the reply. The content is returned as is when None
        params : Any
            Arguments merged over the chat params for this turn, e.g. `seed`

        Returns
        -------
        Any
            The validated value, or the list of the `n` values when `n` is above 1
            (the chat then keeps no turn, since there is no single reply to follow)
        """
        import openai

        llm = self.runner
        llm.start()
        # When called outside `map_docs` (e.g. `asyncio.run(chat.ask(...))`), we run
        # the turn in the loop thread, which holds the request slots, client and cache
        if asyncio.get_running_loop() is not llm.loop:
            return await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(
                    self.ask(prompt, validate, **params), llm.loop
                )
            )
        # Since `ask` adds a turn once its reply is accepted, two turns asked at once
        # would both start from the same messages
        assert not self.busy, "A chat runs one turn at a time, use chat.copy()"
        params = {"n": 1, **llm.params, **self.params, **params}
        n = params["n"]
        messages = [*self.messages, {"role": "user", "content": prompt}]
        values, attempt, error, content = [], 0, None, None
        key = None  # cache key of `messages`, reset when a feedback extends them
        self.busy = True
        try:
            while len(values) < n:
                # 1. Read the replies of the request from the cache, or send it
                if key is None:
                    key = hashlib.sha256(
                        json.dumps(
                            {
                                "model": llm.model,
                                "messages": messages,
                                "params": params,
                            },
                            sort_keys=True,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest()
                    row = (
                        llm.db
                        and llm.db.execute(
                            "SELECT outputs FROM requests WHERE key = ?", (key,)
                        ).fetchone()
                    )
                    # Accepted replies of the key, the usage of its requests, and
                    # whether it got a reply already or a feedback
                    kept, usage, replied, feedback = [], Counter(), False, None
                if row:
                    replies = json.loads(zlib.decompress(row[0]))
                    llm.stats["cached"] += len(replies)
                    row = None
                elif llm.cache_only or attempt == llm.max_attempts:
                    llm.stats["failed"] += 1
                    raise LlmInvalidReply(error or "No cached reply", content, values)
                else:
                    attempt += 1
                    # Once the messages got a reply, we ask them again with the retry
                    # params so that the model does not repeat it
                    retry = llm.retry_params if replied else {}
                    try:
                        replies = await llm.request(
                            messages,
                            {
                                **params,
                                **(retry(attempt) if callable(retry) else retry),
                                "n": n - len(values),
                            },
                            self.tools,
                            usage,
                        )
                    except openai.BadRequestError as exc:
                        llm.stats["failed"] += 1
                        raise LlmInvalidReply(repr(exc)) from exc
                    except openai.APIError as exc:
                        if attempt == llm.max_attempts:
                            raise LlmServiceError(repr(exc)) from exc
                        await asyncio.sleep(llm.retry_delay * 2 ** (attempt - 1))
                        continue
                replied = True

                # 2. Validate each reply
                for reply in replies:
                    try:
                        if reply["finish_reason"] == "length":
                            raise ValueError("The reply stopped at max_tokens")
                        value = (
                            validate(reply["content"]) if validate else reply["content"]
                        )
                    except Feedback as exc:
                        llm.stats["rejected"] += 1
                        kept.append(reply)
                        feedback = str(exc)
                        break
                    except Exception as exc:
                        llm.stats["rejected"] += 1
                        error, content = repr(exc), reply["content"]
                        continue
                    values.append(value)
                    kept.append(reply)

                # 3. Store the accepted replies of the key once it has `n` of them, or
                # the reply that got a feedback, which a replay needs to continue. If
                # the cache stays locked, we still return the reply and only a replay
                # misses it
                if llm.db and usage and (len(values) == n or feedback):
                    stored = [
                        reply if llm.keep_reasoning else {**reply, "reasoning": None}
                        for reply in kept
                    ]
                    try:
                        llm.db.execute(
                            "INSERT OR REPLACE INTO requests VALUES (?, ?, ?, ?)",
                            (
                                key,
                                zlib.compress(
                                    json.dumps(stored, ensure_ascii=False).encode()
                                ),
                                json.dumps(usage),
                                time.time(),
                            ),
                        )
                        llm.db.commit()
                    except sqlite3.OperationalError as exc:
                        warnings.warn(f"Could not write to {llm.cache}: {exc}")
                if len(values) < n and feedback:
                    # The model answers the feedback after its rejected reply
                    messages = [
                        *messages,
                        *kept[-1].get("tool_messages", []),
                        {"role": "assistant", "content": kept[-1]["content"]},
                        {"role": "user", "content": feedback},
                    ]
                    key = None
        finally:
            self.busy = False

        if n == 1:
            self.messages = [
                *messages,
                *kept[0].get("tool_messages", []),
                {"role": "assistant", "content": kept[0]["content"]},
            ]
        return values[0] if n == 1 else values
