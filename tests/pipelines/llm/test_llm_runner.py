import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest
from confit import VisibleDeprecationWarning
from mock_llm_service import mock_llm_service

from edsnlp.utils.llm import Feedback, LlmInvalidReply, LlmRunner, LlmServiceError

URL = "http://localhost:8080/v1"


def reply(*choices, tool_calls=None):
    """
    Build an API response with one choice per content, or per (content, finish_reason)
    """
    choices = [(c, "stop") if isinstance(c, str) else c for c in choices]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content, tool_calls=tool_calls, reasoning_content="hmm"
                ),
                finish_reason=finish_reason,
            )
            for content, finish_reason in choices
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def test_llm_runner_multi_phase_flow_replays_from_cache(tmp_path):
    def search(query: str) -> list:
        """
        Search concepts by name
        """
        return [query.upper()]

    sent = []

    def responder(*, messages, seed, tools=None, **_):
        last = messages[-1]
        sent.append((last["content"] if last["role"] == "user" else "tool", seed))
        if last["role"] == "tool":
            # With seed 1, the first answer after the tool call is not JSON
            return reply("oops" if seed == 1 else last["content"])
        if last["content"].startswith("Find"):
            call = SimpleNamespace(
                id=f"c{seed}",
                function=SimpleNamespace(name="search", arguments='{"query": "ic"}'),
            )
            return reply("", tool_calls=[call])
        return reply(
            {"Link": "{}", "Link IC": '{"IC": "C1"}'}.get(last["content"], "run 1")
        )

    def make_runner():
        return LlmRunner(
            "m",
            params={"temperature": 0},
            retry_params=lambda attempt: {"seed": 10 + attempt},
            retry_delay=0,
            cache=str(tmp_path / "cache.sqlite"),
        )

    async def annotate(llm, text):
        # Phase 1 with a tool, then phase 2 in the same chat, twice with different
        # seeds, then a judge in a new chat
        async def session(seed):
            def read_links(content):
                links = json.loads(content)
                if missing := [e for e in entities if e not in links]:
                    raise Feedback(f"Link {', '.join(missing)}")
                return links

            chat = llm.chat(system="find", tools=[search], seed=seed)
            entities = await chat.ask(f"Find in {text}", validate=json.loads)
            links = await chat.ask("Link", validate=read_links)
            return entities, links, [m["role"] for m in chat.messages]

        runs = await asyncio.gather(session(1), session(2))
        verdict = await llm.chat(system="judge", seed=0).ask(json.dumps(runs))
        return runs, verdict

    llm = make_runner()
    with mock_llm_service(responder=responder):
        [(_, result)] = llm.map_docs(["note"], lambda text: annotate(llm, text))

    # Phase 1 with its tool round, then phase 2 with the rejected links, the
    # feedback and the accepted links
    roles = ["system", "user", "assistant", "tool", "assistant"]
    roles += ["user", "assistant", "user", "assistant"]
    assert result == ([(["IC"], {"IC": "C1"}, roles)] * 2, "run 1")
    # The invalid reply of seed 1 is asked again with the retry seed, from the
    # start of the turn, and the incomplete links get a feedback
    assert [s for s in sent if s[1] in (1, 12)] == [
        ("Find in note", 1),
        ("tool", 1),
        ("Find in note", 12),
        ("tool", 12),
        ("Link", 1),
        ("Link IC", 1),
    ]
    assert llm.stats == {
        "requests": 11,
        "prompt_tokens": 110,
        "completion_tokens": 55,
        "rejected": 3,
    }
    # Since the cached replies quote the notes, only their user can read the file
    assert (tmp_path / "cache.sqlite").stat().st_mode & 0o777 == 0o600

    # A new runner on the same cache reads every turn from it without any request
    sent.clear()
    llm = make_runner()
    with mock_llm_service(responder=responder):
        [(_, replayed)] = llm.map_docs(["note"], lambda text: annotate(llm, text))
    assert (replayed, sent, llm.stats) == (result, [], {"cached": 7, "rejected": 2})


def test_llm_runner_errors_and_samples():
    request = httpx.Request("POST", URL)
    calls = []

    def responder(*, messages, model, **params):
        text = messages[-1]["content"]
        calls.append((text, params))
        if text == "down":
            raise openai.APIConnectionError(request=request)
        if text == "too long":
            raise openai.BadRequestError(
                "too long", response=httpx.Response(400, request=request), body=None
            )
        if text == "count":
            first = len(calls) == 1
            return reply("1", "x", ("2", "length")) if first else reply("3", "4")
        return reply("x")

    async def ask(text):
        try:
            return await llm.chat().ask(
                text, validate=int, n=3 if text == "count" else 1
            )
        except LlmInvalidReply as exc:
            return str(exc), exc.content

    llm = LlmRunner(
        "m",
        params={"temperature": 0},
        retry_params={"temperature": 0.6},
        max_attempts=2,
        retry_delay=0,
    )
    with mock_llm_service(responder=responder):
        (_, count), (_, bad), (_, long) = llm.map_docs(
            ["count", "bad", "too long"], ask
        )
        # A turn also runs outside `map_docs`, from another event loop
        with pytest.raises(LlmServiceError):
            asyncio.run(ask("down"))

    # The retry only asks for the 2 samples that failed, with the retry params
    assert count == [1, 3, 4]
    assert [params for text, params in calls if text == "count"] == [
        {"n": 3, "temperature": 0},
        {"n": 2, "temperature": 0.6},
    ]
    assert "invalid literal" in bad[0] and bad[1] == "x"
    assert "BadRequestError" in long[0]
    assert [text for text, _ in calls].count("down") == 2
    assert llm.stats == {
        "requests": 4,
        "prompt_tokens": 40,
        "completion_tokens": 20,
        "rejected": 4,
        "failed": 2,
    }


def test_llm_runner_map_docs_starts_docs_behind_a_slow_doc(monkeypatch):
    monkeypatch.setenv("EDSNLP_LLM_SLOW_URL", "http://slow/v1")
    sent = []
    sent_before_slow_reply = []

    async def responder(*, messages, **_):
        word = messages[-1]["content"]
        sent.append(word)
        if word == "slow":
            # The slow reply comes once every other doc was sent, or after 2 s
            for _ in range(200):
                if len(sent) == 41:
                    break
                await asyncio.sleep(0.01)
            sent_before_slow_reply.append(len(sent))
        return reply(word)

    llm = LlmRunner("m", service="slow", max_concurrency=2)
    docs = ["slow"] + [f"x{i}" for i in range(40)]
    with mock_llm_service(responder=responder, base_url=None):
        outputs = [
            doc for doc, _ in llm.map_docs(docs, lambda doc: llm.chat().ask(doc))
        ]

    assert outputs == docs
    assert sent_before_slow_reply == [41]


def test_llm_runner_map_docs_keeps_order_and_shares_slots(monkeypatch):
    monkeypatch.setenv("EDSNLP_LLM_CHAINED_URL", "http://chained/v1")
    in_flight = [0, 0]  # current and max number of requests in flight
    sent = []

    async def responder(*, messages, **_):
        word = messages[-1]["content"]
        sent.append(word)
        in_flight[0] += 1
        in_flight[1] = max(in_flight)
        await asyncio.sleep(0.01 * (sum(map(ord, word)) % 5))
        in_flight[0] -= 1
        return reply(word)

    def tagger(tag):
        llm = LlmRunner("m", service="chained", max_concurrency=4)

        async def ask_words(doc):
            return await asyncio.gather(
                *(
                    llm.chat().ask(tag + word, validate=str.upper)
                    for word in doc.split()
                )
            )

        return llm, ask_words

    docs = ["a bb ccc", "", "dddd e"] + [f"x{i}" for i in range(40)]
    with mock_llm_service(responder=responder, base_url=None):
        # Four chained components, whose runners share the 4 slots of their address
        for tag in "123":
            llm, ask_words = tagger(tag)
            docs = (doc for doc, _ in llm.map_docs(docs, ask_words))
        llm, ask_words = tagger("4")
        outputs = [
            (doc, words, len(sent)) for doc, words in llm.map_docs(docs, ask_words)
        ]

    assert [(doc, words) for doc, words, _ in outputs[:3]] == [
        ("a bb ccc", ["4A", "4BB", "4CCC"]),
        ("", []),
        ("dddd e", ["4DDDD", "4E"]),
    ]
    assert in_flight[1] == 4
    # Each doc comes out a few slot rounds after its 4 requests are sent, without
    # waiting for the windows of the 4 components
    assert max(n - 4 * i for i, (_, _, n) in enumerate(outputs)) < 52


def test_llm_services_are_read_from_the_environment(tmp_path, monkeypatch):
    import edsnlp
    import edsnlp.pipes as eds

    # Without a URL, the runner refuses to start, before any text is sent
    monkeypatch.delenv("OPENAI_BASE_URL")
    with pytest.raises(LlmServiceError, match="OPENAI_BASE_URL"):
        LlmRunner("m").start()

    # Two services in one pipeline, each with its own URL and key
    monkeypatch.setenv("OPENAI_BASE_URL", "http://local/v1")
    monkeypatch.setenv("EDSNLP_LLM_MY_API_URL", "http://remote/v1")
    monkeypatch.setenv("EDSNLP_LLM_MY_API_API_KEY", "secret")
    nlp = edsnlp.blank("eds")
    with pytest.warns(VisibleDeprecationWarning):
        nlp.add_pipe(
            eds.llm_markup_extractor(model="m", prompt="p", api_url="http://old/v1")
        )
    nlp.add_pipe(
        eds.llm_doc_qualifier(model="m", service="my-api", prompt="p", attributes=["x"])
    )

    def client(nlp, name):
        runner = nlp.get_pipe(name).runner
        runner.start()
        return str(runner.client.base_url), runner.client.api_key

    assert client(nlp, "llm_markup_extractor") == ("http://old/v1/", "EMPTY")
    assert client(nlp, "llm_doc_qualifier") == ("http://remote/v1/", "secret")

    # Neither the deprecated `api_url` nor the key are saved, so the loaded pipeline
    # calls the default service of the environment where it runs
    nlp.to_disk(tmp_path / "model")
    config = (tmp_path / "model" / "config.cfg").read_text()
    assert "old" not in config and "remote" not in config and "secret" not in config
    loaded = edsnlp.load(tmp_path / "model")
    assert client(loaded, "llm_markup_extractor") == ("http://local/v1/", "EMPTY")
