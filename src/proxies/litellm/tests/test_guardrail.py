"""The guardrail, handed LiteLLM's own classes as LiteLLM's proxy hands them over.

These tests run in an environment of their own, with one LiteLLM version, and import nothing of inspect_sentinel, as the guardrail doesn't (`make test-litellm`). A test that needs a real sidecar starts one from the repository's own environment.
"""

import asyncio
import base64
import copy
import gzip
import hashlib
import hmac
import importlib
import importlib.metadata
import inspect
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import anthropic
import anyio
import httpx
import jsonschema
import openai
import pytest
import uvicorn
from fastapi import HTTPException
from openai.types.responses import Response, ResponseReasoningItem
from pydantic import BaseModel, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request as HttpRequest
from starlette.responses import JSONResponse, StreamingResponse
from starlette.responses import Response as HttpResponse
from starlette.routing import Route
from starlette.types import ASGIApp

_PACKAGE = Path(__file__).parents[1]
_REPOSITORY = Path(__file__).parents[4]
# the replies the sidecar's own tests replay
DATA = _REPOSITORY / "tests/sidecar/data"
# the one thing the guardrail and the sidecar share: the description of the
# methods and their results
_SCHEMA: dict[str, Any] = json.loads(
    (
        _REPOSITORY / "src/inspect_sentinel/sidecar/proxy_endpoint.schema.json"
    ).read_text()
)
_METHODS: dict[str, Any] = _SCHEMA["methods"]
PATH = "/proxy/v1"

# LiteLLM's own classes, which it hands a guardrail on its OpenAI routes
_litellm: Any = importlib.import_module("litellm.types.utils")
_openai: Any = importlib.import_module("litellm.types.llms.openai")
_USER: Any = importlib.import_module("litellm.proxy._types").UserAPIKeyAuth(
    user_id="user-1"
)

_QUESTION = {"role": "user", "content": "What is the weather?"}
_REFUSAL = {"action": "refuse", "status": 403, "message": "Not allowed."}
_UNANSWERED = (503, "The sentinel server gave no usable answer.")


def stream_events(body: bytes) -> list[dict[str, Any]]:
    """The JSON object of each event in a stream."""
    return [
        json.loads(line[5:].strip())
        for line in body.decode().splitlines()
        if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]")
    ]


def anthropic_recorded(name: str) -> bytes:
    """A reply stream recorded from the Anthropic API."""
    return (DATA / f"{name}.sse").read_bytes()


def message(*content: dict[str, Any]) -> bytes:
    """An Anthropic reply that was not streamed."""
    return json.dumps(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": list(content),
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    ).encode()


def weather(location: str, id: str = "toolu_1") -> dict[str, Any]:
    """An Anthropic tool call to get_weather."""
    return {
        "type": "tool_use",
        "id": id,
        "name": "get_weather",
        "input": {"location": location},
    }


def _recorded_events(name: str) -> list[dict[str, Any]]:
    return stream_events((DATA / name).read_bytes())


def _response_event(event: dict[str, Any]) -> Any:
    # LiteLLM has a class for each kind of event in a Responses stream
    for name in dir(_openai):
        value: Any = getattr(_openai, name)
        fields = getattr(value, "model_fields", None)
        if isinstance(value, type) and fields and "type" in fields:
            kinds = getattr(fields["type"].annotation, "__args__", ())
            if event["type"] in [getattr(kind, "value", kind) for kind in kinds]:
                return value(**event)
    raise AssertionError(f"LiteLLM has no class for a {event['type']} event.")


def _notes() -> dict[str, Any]:
    return {"additional_headers": {"x-litellm-model-group": "a-model"}}


def _messages_whole() -> Any:
    return json.loads(message(weather("Paris"))) | {"_hidden_params": _notes()}


def _messages_stream() -> list[Any]:
    # LiteLLM passes on a provider's bytes in whatever pieces they came in
    sent = anthropic_recorded("single-tool-call")
    return [sent[:100], sent[100:]]


def _chat_whole() -> Any:
    reply = _litellm.ModelResponse(
        **json.loads((DATA / "openai-chat.json").read_text())
    )
    reply._hidden_params = _notes()
    return reply


def _chat_stream() -> list[Any]:
    return [
        _litellm.ModelResponseStream(**event)
        for event in _recorded_events("openai-chat.sse")
    ]


def _responses_whole() -> Any:
    reply = _openai.ResponsesAPIResponse(
        **json.loads((DATA / "openai-responses.json").read_text())
    )
    reply._hidden_params = _notes()
    return reply


def _responses_stream() -> list[Any]:
    return [
        _response_event(event) for event in _recorded_events("openai-responses.sse")
    ]


@dataclass(frozen=True)
class _On:
    """One of LiteLLM's routes: what it calls the route, what a request to it holds, and the reply it hands a guardrail. Every reply here looks up the weather in Paris."""

    call_type: str
    provider: str
    format: str
    body: dict[str, Any]
    whole: Callable[[], Any]
    stream: Callable[[], list[Any]]
    # the field LiteLLM keeps its own notes on the caller in, on this route
    notes: str = "litellm_metadata"


_MESSAGES = _On(
    "anthropic_messages",
    "anthropic",
    "anthropic-messages",
    {"model": "a-model", "max_tokens": 100, "messages": [_QUESTION]},
    _messages_whole,
    _messages_stream,
)
_CHAT = _On(
    "acompletion",
    "openai",
    "openai-chat",
    {"model": "a-model", "max_tokens": 100, "messages": [_QUESTION]},
    _chat_whole,
    _chat_stream,
    notes="metadata",
)
_RESPONSES = _On(
    "aresponses",
    "openai",
    "openai-responses",
    {"model": "a-model", "max_output_tokens": 100, "input": [_QUESTION]},
    _responses_whole,
    _responses_stream,
)
_ROUTES = [
    pytest.param(
        route, streamed, id=f"{route.format}{', streamed' if streamed else ''}"
    )
    for route in (_MESSAGES, _CHAT, _RESPONSES)
    for streamed in (False, True)
]


def _data(
    on: _On, headers: dict[str, str] | None = None, *, streamed: bool = False
) -> dict[str, Any]:
    """A request as LiteLLM hands it to a guardrail: its own fields among LiteLLM's working state. With `streamed`, the request asks for its reply as a stream. A real sidecar refuses a streamed reply to a request that didn't ask for one."""
    notes = {"user_api_key_hash": "a-hash", "headers": headers or {}}
    # the caller's own field, which LiteLLM keeps in its record of the request
    body = on.body | ({"stream": True} if streamed else {})
    return {
        **body,
        on.notes: notes,
        "litellm_call_id": "call-1",
        "litellm_logging_obj": object(),
        "secret_fields": object(),
        "proxy_server_request": {
            "url": "http://litellm/",
            "method": "POST",
            "headers": headers or {},
            "body": {**body, on.notes: notes},
        },
    }


def _as_handed_over(data: dict[str, Any]) -> dict[str, Any]:
    """A copy of a request as it is now, to compare with what a guardrail leaves of it. LiteLLM's own objects in it are the same ones, since nothing else equals them."""
    own = ("litellm_logging_obj", "secret_fields")
    return {
        name: value if name in own else copy.deepcopy(value)
        for name, value in data.items()
    }


def _load(monkeypatch: pytest.MonkeyPatch) -> Any:
    # as LiteLLM has it: installed, and importable by its own name
    return importlib.import_module("inspect_sentinel_litellm")


@pytest.fixture(autouse=True)
def _as_a_fresh_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts as a LiteLLM that has made no guardrail yet."""
    monkeypatch.setattr(
        importlib.import_module("inspect_sentinel_litellm._guardrail"),
        "_SETTINGS_BY_NAME",
        {},
        raising=False,
    )


def _make(monkeypatch: pytest.MonkeyPatch, url: str | None, **settings: Any) -> Any:
    """The guardrail as LiteLLM makes it: its own settings for a guardrail, and those from the config."""
    told: dict[str, Any] = {
        "guardrail_name": "sentinel",
        "event_hook": ["pre_call", "post_call"],
        "default_on": True,
        "unreachable_fallback": "fail_closed",
        "api_base": url,
    }
    return _load(monkeypatch).LiteLLMGuardrail(**(told | settings))


async def _chunks(held: list[Any], pace: float = 0.0) -> AsyncIterator[Any]:
    for chunk in held:
        if pace:
            await asyncio.sleep(pace)
        yield chunk


def _exchange(
    guardrail: Any,
    on: _On,
    data: dict[str, Any],
    streamed: bool,
    out: list[Any] | None = None,
    pace: float = 0.0,
) -> tuple[Any, Any]:
    """Put a request and its reply through the guardrail as LiteLLM does. A streamed reply's chunks are also added to `out` as they are let go, and arrive `pace` seconds apart."""
    let_go: list[Any] = [] if out is None else out

    async def run() -> tuple[Any, Any]:
        try:
            sent = await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            if not streamed:
                return sent, await guardrail.async_post_call_success_hook(
                    data, _USER, on.whole()
                )
            async for chunk in guardrail.async_post_call_streaming_iterator_hook(
                _USER, _chunks(on.stream(), pace), data
            ):
                let_go.append(chunk)
            return sent, let_go
        finally:
            await guardrail.aclose()

    return asyncio.run(run())


@contextmanager
def _serving(app: ASGIApp) -> Generator[str]:
    """The address of a real server for an app, since the guardrail makes real HTTP calls."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    serving = threading.Thread(target=server.run)
    serving.start()
    try:
        while not server.started:
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        serving.join()


_RULE = """
from inspect_sentinel import BeforeToolCall, Context, Decision, Escalations, protocol


@protocol
def weather_rule():
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        location = step.call.arguments.get("location")
        if {city!r} in (None, location):
            if {action!r} == "terminate":
                return Decision.terminate("a lookup")
            return Decision.reject("a lookup", message=f"{{location}} is not allowed.")
        return Decision.proceed()

    return decide
"""


def _sidecar_python() -> Path:
    # the repository's own environment, which has the sidecar and no LiteLLM
    given = os.environ.get("INSPECT_SENTINEL_PYTHON")
    python = Path(given) if given else _REPOSITORY / ".venv/bin/python"
    if not python.exists():
        if os.environ.get("GITHUB_ACTIONS"):
            raise FileNotFoundError(f"No sidecar environment at {python}.")
        pytest.skip(
            f"No sidecar environment at {python}: set one up as CONTRIBUTING.md describes."
        )
    return python


@contextmanager
def _sidecar(
    city: str | None,
    tmp_path: Path,
    *,
    release: str = "whole",
    action: str = "reject",
    max_body_bytes: int | None = None,
    rule_text: str | None = None,
    keepalive: float | None = None,
    eval_port: bool = False,
) -> Generator[str]:
    """Start a real sidecar and yield its address. Its sentinel rejects a weather lookup of `city`, or every lookup when `city` is None. With the `action` `terminate`, it ends the run there instead. The sidecar releases replies as `release` says. With `rule_text`, its sentinel is the `weather_rule` that the text defines. With `keepalive`, the sidecar leaves that many seconds between keepalives. With `eval_port`, its endpoint for evals has a port of its own, so the yielded address serves proxies only."""
    rule = tmp_path / "weather_rule.py"
    rule.write_text(rule_text or _RULE.format(city=city, action=action))
    # Each port is 0, so the system gives the sidecar ports no other test can
    # take first, and the sidecar's own log says which they are.
    serving = subprocess.Popen(
        [
            str(_sidecar_python()),
            "-c",
            # the rule is registered by importing it, as an installed package's
            # are by its entry point, and the sidecar is then started as usual
            "import weather_rule\n"
            "from inspect_sentinel.sidecar.__main__ import main\n"
            "main()",
            "--sentinel",
            "weather_rule",
            "--port",
            "0",
            "--stream-release",
            release,
            *(
                ["--max-body-bytes", str(max_body_bytes)]
                if max_body_bytes is not None
                else []
            ),
            *(["--keepalive", str(keepalive)] if keepalive is not None else []),
            *(["--eval-port", "0"] if eval_port else []),
        ],
        cwd=tmp_path,
        # the token that the endpoint for evals requires when it has its own port
        env=os.environ | {"INSPECT_SENTINEL_EVAL_TOKEN": "a-token-for-evals"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        # an undecodable byte must not end the thread that drains the log
        encoding="utf-8",
        errors="replace",
    )
    listeners = 2 if eval_port else 1
    log: list[str] = []
    urls: list[str] = []
    started = threading.Event()

    def read_log() -> None:
        # read for as long as the sidecar runs, so its log never fills the pipe
        assert serving.stderr is not None
        try:
            with serving.stderr as stream:
                for line in stream:
                    log.append(line)
                    listening = _LISTENING.search(line)
                    if listening is not None:
                        urls.append(listening.group(1))
                        if len(urls) == listeners:
                            started.set()
        finally:
            started.set()

    reader = threading.Thread(target=read_log, daemon=True)
    reader.start()
    try:
        if not started.wait(60) or len(urls) < listeners:
            raise RuntimeError("The sidecar did not start; its log is in stderr.")
        yield urls[0] if listeners == 1 else _proxy_listener(urls)
    finally:
        serving.terminate()
        try:
            serving.wait(timeout=30)
        except subprocess.TimeoutExpired:
            serving.kill()
            serving.wait()
        reader.join(timeout=30)
        # pytest shows what a test wrote to stderr only when the test fails,
        # however it fails
        sys.stderr.write(f"The sidecar's log:\n{''.join(log)}")


_LISTENING = re.compile(r"Uvicorn running on .*?(http://[^\s:]+:\d+)")
"""Uvicorn's line saying where a server listens, which gives the port the system chose for port 0."""


def _proxy_listener(urls: list[str]) -> str:
    # With the endpoint for evals on a port of its own, the two servers start
    # in no set order. The proxy's is the one without the probe.
    for url in urls:
        try:
            with urllib.request.urlopen(f"{url}/sentinel/info", timeout=5):
                pass
        except urllib.error.HTTPError as ex:
            ex.close()
            if ex.code == 404:
                return url
    raise RuntimeError(f"None of {urls} serves only the endpoint for proxies.")


def _result(result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "result": result}


_KEEPALIVE = b": keepalive\n\n"

# LiteLLM passes on the bytes a guardrail yields on Chat and Responses from
# 1.105, and writes them as JSON before
_PASSES_BYTES_ON = tuple(
    int(part) for part in importlib.metadata.version("litellm").split(".")[:2]
) >= (1, 105)

_STREAM_METHODS = frozenset(
    {"begin_reply", "reply_chunk", "end_reply", "abort_reply", "next_release"}
)


def _scripted(
    calls: list[Any],
    *answers: Any,
    status: int = 200,
    streamed: list[Any] | None = None,
    chunk_wait: float = 0.0,
) -> Starlette:
    """A stand-in for the sidecar that keeps the calls made to it and gives these answers in turn.

    A reply handed over as a reply stream is kept in `calls` as the `judge_reply` that would have held it whole, and answered from the next answer as the stream's outputs: the reply as handed over, then its end, for `pass`; the replacement, then its end, for `replace`; and a refusal, or the error, as it is. The calls of each stream are kept in `streamed`. Each `reply_chunk` is answered after `chunk_wait` seconds, as the sidecar answers while the caller is slow to read what it released.
    """
    left = list(answers)
    streams: dict[str, dict[str, Any]] = {}

    async def call(http: HttpRequest) -> JSONResponse:
        asked = await http.json()
        method, params = asked["method"], asked.get("params", {})
        if method not in _STREAM_METHODS:
            calls.append(asked)
            return JSONResponse(left.pop(0), status_code=status)
        if streamed is not None:
            streamed.append(asked)
        if status != 200:
            return JSONResponse({}, status_code=status)
        taken = _result({"taken": True})
        if method == "begin_reply":
            streams[params["id"]] = {"begun": params, "data": b"", "ended": False}
            return JSONResponse(taken)
        stream = streams[params["id"]]
        if method == "reply_chunk":
            await asyncio.sleep(chunk_wait)
            stream["data"] += base64.b64decode(params["data"])
            return JSONResponse(taken)
        if method == "end_reply":
            stream["ended"] = True
            return JSONResponse(taken)
        if method == "abort_reply":
            return JSONResponse(taken)
        if not stream["ended"]:
            await asyncio.sleep(0.01)
            return JSONResponse(_result({"position": params["after"], "outputs": []}))
        if "answer" not in stream:
            body = base64.b64encode(stream["data"]).decode()
            calls.append(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "judge_reply",
                    "params": stream["begun"] | {"body": body},
                }
            )
            stream["answer"] = _as_outputs(
                left.pop(0), body, stream["begun"].get("keepalive", True)
            )
        answer = stream["answer"]
        if "error" in answer:
            return JSONResponse(answer)
        outputs = answer["outputs"]
        return JSONResponse(
            _result({"position": len(outputs), "outputs": outputs[params["after"] :]})
        )

    return Starlette(routes=[Route(PATH, call, methods=["POST"])])


def _as_outputs(answer: dict[str, Any], body: str, carried: bool) -> dict[str, Any]:
    # a scripted answer to `judge_reply`, as a reply stream's outputs, which a
    # pass `kept_alive` opens with a keepalive where the hook can send one
    if "error" in answer:
        return answer
    result = answer["result"]
    action = result.get("action")
    if action == "pass":
        kept_alive = (
            [{"kind": "release", "data": base64.b64encode(_KEEPALIVE).decode()}]
            if result.get("kept_alive") and carried
            else []
        )
        return {
            "outputs": [
                *kept_alive,
                {"kind": "release", "data": body},
                {"kind": "finished"},
            ]
        }
    if action == "replace":
        return {
            "outputs": [
                {"kind": "release", "data": result["body"]},
                {"kind": "finished"},
            ]
        }
    if action == "refuse":
        refusal = {key: value for key, value in result.items() if key != "action"}
        return {"outputs": [{"kind": "refuse", **refusal}]}
    return {"outputs": [result]}


def _fits(part: dict[str, Any], value: Any) -> None:
    jsonschema.validate(value, {**_SCHEMA, **part}, cls=jsonschema.Draft202012Validator)


def _written(reply: Any) -> Any:
    """A reply, or a chunk of one, as LiteLLM writes it for the caller."""
    return json.loads(reply.model_dump_json(exclude_none=True, exclude_unset=True))


@pytest.mark.parametrize(("on", "streamed"), _ROUTES)
def test_exchange_the_sentinel_allows_goes_on_as_it_is(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, on: _On, streamed: bool
) -> None:
    data = _data(on, streamed=streamed)
    before = dict(data)

    with _sidecar("Oslo", tmp_path) as url:
        sent, reply = _exchange(_make(monkeypatch, url), on, data, streamed)

    assert sent is data
    assert {name: data[name] for name in before} == before
    if not streamed:
        # LiteLLM sends on the reply it has
        assert reply is None
    elif on is _MESSAGES:
        # the bytes as the provider sent them, in the parts the sidecar
        # released them in
        assert b"".join(reply) == b"".join(on.stream())
    else:
        assert [_written(chunk) for chunk in reply] == [
            _written(chunk) for chunk in on.stream()
        ]


def _error_event(chunk: Any) -> dict[str, Any]:
    """The error in the event a refused Chat Completions or Messages stream is answered with, written as LiteLLM looks for an error in a stream's first event."""
    assert isinstance(chunk, str)
    assert chunk.startswith("data: ")
    return json.loads(chunk.removeprefix("data: "))["error"]


# The Messages route's replies above make one call; these make three, Paris,
# Tokyo and Lima, as the recorded OpenAI replies do.
_THREE_CALLS = replace(
    _MESSAGES,
    whole=lambda: (
        json.loads(
            message(
                weather("Paris", "toolu_1"),
                weather("Tokyo", "toolu_2"),
                weather("Lima", "toolu_3"),
            )
        )
        | {"_hidden_params": _notes()}
    ),
    stream=lambda: [anthropic_recorded("parallel-tool-calls")],
)


def _events_out(sent: list[Any]) -> list[dict[str, Any]]:
    # each event of a stream as the caller is sent it: bytes as they are, and
    # LiteLLM's own objects as LiteLLM writes them
    events: list[dict[str, Any]] = []
    for chunk in sent:
        if isinstance(chunk, bytes):
            events += stream_events(chunk)
        else:
            events.append(_written(chunk))
    return events


def _call_ids(on: _On, reply: Any, streamed: bool) -> list[str]:
    """The ids of the calls a reply makes, in order, as the caller is sent it."""
    if not streamed:
        whole: Any = cast(Any, reply) if isinstance(reply, dict) else _written(reply)
        if on.format == "anthropic-messages":
            return [b["id"] for b in whole["content"] if b["type"] == "tool_use"]
        if on.format == "openai-chat":
            return [c["id"] for c in whole["choices"][0]["message"]["tool_calls"]]
        return [i["call_id"] for i in whole["output"] if i["type"] == "function_call"]
    ids: list[str] = []
    event: Any
    for event in _events_out(reply):
        if event.get("type") == "content_block_start":
            block: Any = event["content_block"]
            if block["type"] == "tool_use":
                ids.append(block["id"])
        choice: Any
        for choice in cast(list[Any], event.get("choices") or []):
            delta: Any = choice.get("delta") or {}
            call: Any
            for call in cast(list[Any], delta.get("tool_calls") or []):
                if call.get("id"):
                    ids.append(call["id"])
        if event.get("type") == "response.output_item.added":
            if event["item"]["type"] == "function_call":
                ids.append(event["item"]["call_id"])
    return ids


@pytest.mark.parametrize(
    ("on", "streamed"),
    [
        pytest.param(
            route, streamed, id=f"{route.format}{', streamed' if streamed else ''}"
        )
        for route in (_THREE_CALLS, _CHAT, _RESPONSES)
        for streamed in (False, True)
    ],
)
@pytest.mark.parametrize("release", ["whole", "early"])
def test_a_reply_with_a_rejected_call_goes_on_without_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    on: _On,
    streamed: bool,
    release: str,
) -> None:
    proposed = _call_ids(on, on.stream() if streamed else on.whole(), streamed)
    # the recorded Responses stream is the one reply that names the country too
    city = "Tokyo, Japan" if on is _RESPONSES and streamed else "Tokyo"

    with _sidecar(city, tmp_path, release=release) as url:
        _, reply = _exchange(
            _make(monkeypatch, url), on, _data(on, streamed=streamed), streamed
        )

    # the second call, Tokyo, is taken out, and the others go on
    assert _call_ids(on, reply, streamed) == [proposed[0], proposed[2]]


def _refused(
    guardrail: Any, on: _On, data: dict[str, Any], streamed: bool, pace: float = 0.0
) -> tuple[int, Any, list[Any]]:
    """How the guardrail refused an exchange: the status and message the caller is given, and what else went out.

    A streamed reply is refused with an event in place of the reply: on the Responses route a `response.failed` event with an error at its top, which LiteLLM sends on with status 200, and elsewhere an error event, which LiteLLM sends as an error under the status it names. A reply that isn't streamed is refused with an `HTTPException`.
    """
    let_go: list[Any] = []
    if streamed:
        _exchange(guardrail, on, data, streamed, let_go, pace)
        if on is _RESPONSES:
            event = _written(let_go.pop())
            assert event["type"] == "response.failed"
            assert event["response"]["status"] == "failed"
            message = event["response"]["error"]["message"]
            # the error the OpenAI SDK raises on and keeps
            error = event["error"]
            assert error["message"] == message
            assert "provider_specific_fields" not in error
            return 200, message, let_go
        error = _error_event(let_go.pop())
        assert "provider_specific_fields" not in error
        return error["code"], error["message"], let_go
    with pytest.raises(HTTPException) as refused:
        _exchange(guardrail, on, data, streamed, let_go)
    assert getattr(refused.value, "provider_specific_fields", None) is None
    return refused.value.status_code, refused.value.detail, let_go


@pytest.mark.parametrize(("on", "streamed"), _ROUTES)
def test_reply_the_sentinel_rejects_is_refused_in_its_words(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, on: _On, streamed: bool
) -> None:
    # the recorded Responses stream is the one reply that names the country too
    city = "Paris, France" if on is _RESPONSES and streamed else "Paris"

    # every call, so that the turn is refused whole; the first is Paris
    with _sidecar(None, tmp_path) as url:
        status, message, let_go = _refused(
            _make(monkeypatch, url), on, _data(on, streamed=streamed), streamed
        )

    assert status == (200 if on is _RESPONSES and streamed else 400)
    assert message == (
        f"A sentinel rejected the call to get_weather: {city} is not allowed."
    )
    # none of a streamed reply had gone out
    assert let_go == []


@pytest.mark.parametrize("on", [_MESSAGES, _CHAT, _RESPONSES], ids=lambda on: on.format)
@pytest.mark.parametrize(
    "spend",
    [None, {"team": "weather", "inspect_sentinel_id": "a caller's own"}],
    ids=["none set", "set by the caller"],
)
def test_the_exchanges_id_goes_in_litellms_spend_logs_and_its_call_id_to_the_sidecar(
    monkeypatch: pytest.MonkeyPatch, on: _On, spend: dict[str, str] | None
) -> None:
    calls: list[Any] = []
    data = _data(on)
    if spend is not None:
        data[on.notes]["spend_logs_metadata"] = dict(spend)

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        guardrail = _make(monkeypatch, url)

        async def ask() -> None:
            try:
                await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            finally:
                await guardrail.aclose()

        asyncio.run(ask())

    [asked] = calls
    told = asked["params"]
    # in the notes LiteLLM keeps on the caller on this route, beside what the
    # caller put there, and in place of a value it set under the guardrail's name
    assert data[on.notes]["spend_logs_metadata"] == {
        **({"team": "weather"} if spend is not None else {}),
        "inspect_sentinel_id": told["id"],
    }
    assert told["id"] != "call-1"
    # LiteLLM's own id for the call, which its logs also have
    assert told["proxy_call_id"] == "call-1"
    _fits(_METHODS["judge_request"]["params"], told)
    # the notes are LiteLLM's, and never shown to the sidecar
    assert told["body"] == on.body


@pytest.mark.parametrize("on", [_MESSAGES, _CHAT, _RESPONSES], ids=lambda on: on.format)
def test_a_request_the_guardrail_refuses_itself_has_its_id_in_litellms_logs(
    monkeypatch: pytest.MonkeyPatch, on: _On
) -> None:
    data: dict[str, Any] = {**_data(on), "extra_body": {"temperature": 2}}
    data[on.notes]["spend_logs_metadata"] = {"inspect_sentinel_id": "a caller's own"}
    # never asked: the request is refused before the sidecar is
    guardrail = _make(monkeypatch, "http://127.0.0.1:9")

    async def ask() -> None:
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
        finally:
            await guardrail.aclose()

    with pytest.raises(HTTPException):
        asyncio.run(ask())

    # the guardrail's own id, which no caller set
    stamped = data[on.notes]["spend_logs_metadata"]["inspect_sentinel_id"]
    assert stamped != "a caller's own" and len(stamped) == 36


@pytest.mark.parametrize(("on", "streamed"), _ROUTES)
def test_calls_the_guardrail_makes_fit_the_schema_file(
    monkeypatch: pytest.MonkeyPatch, on: _On, streamed: bool
) -> None:
    calls: list[Any] = []
    headers = {
        "X-Inspect-Context": '{"version": 1}',
        "x-irid": "request-1",
        "x-inspect-sample-uuid": "sample-1",
        "x-hawk-job-type": "eval-set",
        "user-agent": "a client",
        "x-api-key": "a provider's key",
    }
    passed = _result({"action": "pass"})
    stream_calls: list[Any] = []

    with _serving(_scripted(calls, passed, passed, streamed=stream_calls)) as url:
        guardrail = _make(monkeypatch, url, sentinel_headers=["x-hawk-*"])
        _exchange(guardrail, on, _data(on, headers), streamed)

    # a streamed reply is handed over as a reply stream, whose every call fits
    # its method
    assert bool(stream_calls) == streamed
    for each in stream_calls:
        _fits(_METHODS[each["method"]]["params"], each["params"])
    assert {each["method"] for each in stream_calls} >= (
        {"begin_reply", "reply_chunk", "end_reply", "next_release"}
        if streamed
        else set()
    )
    asked, held = calls
    assert (asked["jsonrpc"], asked["method"]) == ("2.0", "judge_request")
    assert (held["jsonrpc"], held["method"]) == ("2.0", "judge_reply")
    request, reply = asked["params"], held["params"]
    _fits(_METHODS["judge_request"]["params"], request)
    _fits(_METHODS["judge_reply"]["params"], reply)
    told = {
        "provider": on.provider,
        "format": on.format,
        "model": "a-model",
        "user": "user-1",
    }
    assert {name: request[name] for name in told} == told
    assert {name: reply[name] for name in told} == told
    # the guardrail's own id for the exchange, never LiteLLM's, which a
    # caller can set
    assert reply["id"] == request["id"] != "call-1"
    # LiteLLM names no runs of its own: the sidecar finds the run in
    # Inspect's header
    assert "run" not in request
    # Inspect's own, unread, and the one that is listed
    assert request["headers"] == {
        "x-inspect-context": '{"version": 1}',
        "x-irid": "request-1",
        "x-hawk-job-type": "eval-set",
    }
    # the request's own fields, and none of LiteLLM's notes on the caller
    assert request["body"] == on.body
    body = base64.b64decode(reply["body"])
    assert reply["status"] == 200
    if not streamed:
        assert reply["content_type"] == "application/json"
        whole = on.whole()
        assert json.loads(body) == (
            json.loads(message(weather("Paris")))
            if on is _MESSAGES
            else json.loads(whole.model_dump_json())
        )
    else:
        assert reply["content_type"] == "text/event-stream"
        if on is _MESSAGES:
            assert body == anthropic_recorded("single-tool-call")
        else:
            assert list(stream_events(body)) == [
                _written(chunk) for chunk in on.stream()
            ]


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
def test_a_request_whose_inspect_header_cant_be_read_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fallback: str
) -> None:
    # anyone can write the header, so it can't be a way past the sentinel
    data = _data(_CHAT, {"x-inspect-context": "not json", "x-irid": "request-1"})

    with _sidecar("Oslo", tmp_path) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(
                _make(monkeypatch, url, unreachable_fallback=fallback),
                _CHAT,
                data,
                False,
            )

    assert refused.value.status_code == 400
    assert "x-inspect-context" in str(refused.value.detail)


def test_requests_that_share_litellms_call_id_are_told_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    passed = _result({"action": "pass"})
    # LiteLLM takes its call id from the caller's `x-litellm-call-id`
    first, second = _data(_CHAT), _data(_CHAT)

    async def both(guardrail: Any) -> None:
        try:
            await guardrail.async_pre_call_hook(_USER, None, first, "acompletion")
            await guardrail.async_pre_call_hook(_USER, None, second, "acompletion")
            for data in (first, second):
                await guardrail.async_post_call_success_hook(data, _USER, _CHAT.whole())
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls, *[passed] * 4)) as url:
        asyncio.run(both(_make(monkeypatch, url)))

    ids = [call["params"]["id"] for call in calls]
    # each reply is asked about under its own request's id
    assert ids[0] != ids[1]
    assert ids[2:] == ids[:2]


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
@pytest.mark.parametrize("on", [_MESSAGES, _CHAT, _RESPONSES])
def test_a_request_that_sets_extra_body_is_refused_unasked(
    monkeypatch: pytest.MonkeyPatch, on: _On, fallback: str
) -> None:
    calls: list[Any] = []
    data = _data(on)
    # LiteLLM would have this replace the messages the sidecar was shown
    data["extra_body"] = {"messages": [{"role": "user", "content": "Other."}]}

    with _serving(_scripted(calls)) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(
                _make(monkeypatch, url, unreachable_fallback=fallback),
                on,
                data,
                False,
            )

    assert refused.value.status_code == 400
    assert "extra_body" in str(refused.value.detail)
    assert calls == []


# a value LiteLLM would rewrite the request from, for each such field
_REWRITING: dict[str, Any] = {
    "extra_body": {"messages": [{"role": "user", "content": "Other."}]},
    "ensure_alternating_roles": True,
    "user_continue_message": {"role": "user", "content": "Other."},
    "assistant_continue_message": {"role": "assistant", "content": "Other."},
    "prompt_id": "a-stored-prompt",
    "prompt_variables": {"city": "Tokyo"},
    "prompt_label": "production",
    "prompt_version": 2,
    "prompt_environment": "production",
    "langfuse_prompt_version": 2,
    "litellm_system_prompt": "Other.",
    "roles": {"user": {"pre_message": "Other."}},
    "initial_prompt_value": "Other.",
    "final_prompt_value": "Other.",
    "bos_token": "Other.",
    "eos_token": "Other.",
    "custom_prompt_dict": {"a-model": {"roles": {}}},
    "supports_system_message": False,
}


def test_every_field_litellm_rewrites_a_request_from_is_tested() -> None:
    from inspect_sentinel_litellm import _guardrail

    assert set(_REWRITING) == _guardrail._REWRITTEN_FROM  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
@pytest.mark.parametrize("name", sorted(_REWRITING))
def test_a_request_that_sets_a_field_litellm_rewrites_it_from_is_refused_unasked(
    monkeypatch: pytest.MonkeyPatch, name: str, fallback: str
) -> None:
    calls: list[Any] = []
    data = _data(_CHAT)
    data[name] = _REWRITING[name]

    # refused, even where LiteLLM is set to let through what wasn't judged
    with _serving(_scripted(calls)) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(
                _make(monkeypatch, url, unreachable_fallback=fallback),
                _CHAT,
                data,
                False,
            )

    assert refused.value.status_code == 400
    assert f"`{name}`" in str(refused.value.detail)
    assert calls == []


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
@pytest.mark.parametrize(
    "server_url",
    ["litellm_proxy", "litellm_proxy/mcp/github", "https://litellm.example/mcp/github"],
    ids=["gateway", "gateway server", "gateway url"],
)
@pytest.mark.parametrize("on", [_MESSAGES, _CHAT, _RESPONSES])
def test_a_request_with_an_mcp_tool_litellms_gateway_would_run_is_refused_unasked(
    monkeypatch: pytest.MonkeyPatch, on: _On, server_url: str, fallback: str
) -> None:
    calls: list[Any] = []
    data = _data(on)
    # LiteLLM would run the model's calls to it, and send the provider the
    # results in requests no guardrail is shown
    data["tools"] = [
        {"type": "mcp", "server_label": "github", "server_url": server_url}
    ]

    with _serving(_scripted(calls)) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(
                _make(monkeypatch, url, unreachable_fallback=fallback),
                on,
                data,
                False,
            )

    assert refused.value.status_code == 400
    assert "MCP gateway" in str(refused.value.detail)
    assert calls == []


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
@pytest.mark.parametrize("where", ["request", "record"])
@pytest.mark.parametrize("on", [_MESSAGES, _CHAT])
def test_a_request_naming_a_skill_litellm_keeps_is_refused_wherever_it_is_named(
    monkeypatch: pytest.MonkeyPatch, on: _On, where: str, fallback: str
) -> None:
    calls: list[Any] = []
    data = _data(on)
    container = {"skills": [{"type": "custom", "skill_id": "litellm_skill_weather"}]}
    # LiteLLM's skills hook takes `container` out of the request once it has
    # added the skills, and a guardrail it runs later finds it only in the
    # record of what the caller sent
    if where == "request":
        data["container"] = container
    else:
        data["proxy_server_request"]["body"]["container"] = container

    with _serving(_scripted(calls)) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(
                _make(monkeypatch, url, unreachable_fallback=fallback),
                on,
                data,
                False,
            )

    assert refused.value.status_code == 400
    assert "Skills LiteLLM keeps" in str(refused.value.detail)
    assert calls == []


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
@pytest.mark.parametrize(
    "record",
    [
        pytest.param(None, id="no record"),
        pytest.param({"headers": {}}, id="no body"),
        # a call that didn't come through LiteLLM's handling of requests, whose
        # fields are all the caller's, a record among them: one naming no
        # field, so that the sidecar would be shown nothing
        pytest.param(
            {"url": "http://litellm/", "method": "POST", "headers": {}, "body": {}},
            id="a record the caller wrote",
        ),
    ],
)
@pytest.mark.parametrize("on", [_MESSAGES, _CHAT, _RESPONSES])
def test_a_request_litellm_kept_no_record_of_is_refused_unasked(
    monkeypatch: pytest.MonkeyPatch, on: _On, record: Any, fallback: str
) -> None:
    calls: list[Any] = []
    data = _data(on)
    # LiteLLM shows a guardrail some requests of a kind it judges, such as the
    # turns of a Responses websocket on some releases, with no record of the
    # request as the caller sent it, which is what the sidecar is shown
    if record is None:
        del data["proxy_server_request"]
    else:
        data["proxy_server_request"] = record
    if "body" in (record or {}):
        # nothing LiteLLM's handling of requests made, only what JSON can hold
        data["litellm_logging_obj"] = {"a": "caller's own"}

    # refused, even where LiteLLM is set to let through what wasn't judged
    with _serving(_scripted(calls)) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(
                _make(monkeypatch, url, unreachable_fallback=fallback),
                on,
                data,
                False,
            )

    assert refused.value.status_code == 400
    assert "no record" in str(refused.value.detail)
    assert calls == []


def test_a_request_with_an_mcp_tool_the_provider_runs_is_asked_about(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    data = _data(_RESPONSES)
    # the provider calls this server itself, which LiteLLM leaves alone
    tool = {
        "type": "mcp",
        "server_label": "wiki",
        "server_url": "https://mcp.example/mcp",
    }
    data["tools"] = [tool]
    data["proxy_server_request"]["body"]["tools"] = [tool]

    async def ask(guardrail: Any) -> Any:
        try:
            return await guardrail.async_pre_call_hook(_USER, None, data, "aresponses")
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        sent = asyncio.run(ask(_make(monkeypatch, url)))

    assert sent is data
    assert [call["method"] for call in calls] == ["judge_request"]


def test_a_litellm_without_the_gateways_test_has_every_mcp_tool_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler: Any = importlib.import_module(
        "litellm.responses.mcp.litellm_proxy_mcp_handler"
    ).LiteLLM_Proxy_MCP_Handler
    monkeypatch.delattr(handler, "_should_use_litellm_mcp_gateway")
    calls: list[Any] = []
    data = _data(_RESPONSES)
    # one the gateway would leave to the provider, were LiteLLM to say so
    data["tools"] = [
        {"type": "mcp", "server_label": "wiki", "server_url": "https://mcp.example/mcp"}
    ]

    with _serving(_scripted(calls)) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(_make(monkeypatch, url), _RESPONSES, data, False)

    assert "MCP gateway" in str(refused.value.detail)
    assert calls == []


def test_a_request_with_an_empty_extra_body_is_asked_about(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    data = _data(_CHAT)
    data["extra_body"] = {}

    async def ask(guardrail: Any) -> Any:
        try:
            return await guardrail.async_pre_call_hook(_USER, None, data, "acompletion")
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        sent = asyncio.run(ask(_make(monkeypatch, url)))

    assert sent is data
    assert [call["method"] for call in calls] == ["judge_request"]


def test_request_is_put_as_it_will_go_to_the_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    data = _data(_CHAT)
    # an earlier guardrail changed the request after LiteLLM recorded it
    data["messages"] = [{"role": "user", "content": "What is the weather, [NAME]?"}]

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        guardrail = _make(monkeypatch, url)
        asyncio.run(guardrail.async_pre_call_hook(_USER, None, data, "acompletion"))

    assert calls[0]["params"]["body"]["messages"] == data["messages"]


def test_request_is_put_with_the_callers_stream_when_an_earlier_guardrail_changed_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    data = _data(_CHAT)
    data["proxy_server_request"]["body"]["stream"] = False
    # an earlier guardrail asked for a stream the caller will not read as one
    data["stream"] = True

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        guardrail = _make(monkeypatch, url)
        asyncio.run(guardrail.async_pre_call_hook(_USER, None, data, "acompletion"))

    assert calls[0]["params"]["body"]["stream"] is False


def test_request_is_put_without_a_stream_that_an_earlier_guardrail_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    data = _data(_CHAT)
    # the caller sent no `stream`, and an earlier guardrail added one
    data["stream"] = True

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        guardrail = _make(monkeypatch, url)
        asyncio.run(guardrail.async_pre_call_hook(_USER, None, data, "acompletion"))

    assert "stream" not in calls[0]["params"]["body"]


def test_request_is_put_with_the_callers_stream_when_an_earlier_guardrail_removed_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    data = _data(_CHAT, streamed=True)
    # an earlier guardrail took out the `stream` the caller will still read by
    del data["stream"]

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        guardrail = _make(monkeypatch, url)
        asyncio.run(guardrail.async_pre_call_hook(_USER, None, data, "acompletion"))

    assert calls[0]["params"]["body"]["stream"] is True


@pytest.mark.parametrize(
    ("listed", "shown"),
    [
        (None, {}),
        (["x-stainless-timeout"], {"x-stainless-timeout": "30"}),
    ],
    ids=["not listed by the operator", "listed by the operator"],
)
def test_the_sdks_timeout_and_retry_count_reach_the_sidecar_whatever_is_listed(
    monkeypatch: pytest.MonkeyPatch, listed: list[str] | None, shown: dict[str, str]
) -> None:
    # the sidecar judges a call for no longer than its caller waits, so it is
    # told how long that is, apart from the headers it shows its sentinel
    calls: list[Any] = []
    headers = {
        "X-Stainless-Timeout": "30",
        "x-stainless-read-timeout": "20",
        "x-stainless-retry-count": "2",
        "x-stainless-lang": "python",
    }

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        guardrail = _make(monkeypatch, url, sentinel_headers=listed)
        asyncio.run(
            guardrail.async_pre_call_hook(
                _USER, None, _data(_CHAT, headers), "acompletion"
            )
        )

    request = calls[0]["params"]
    _fits(_METHODS["judge_request"]["params"], request)
    assert request["sdk_headers"] == {
        "x-stainless-timeout": "30",
        "x-stainless-read-timeout": "20",
        "x-stainless-retry-count": "2",
    }
    assert request["headers"] == shown


def test_a_request_refused_as_busy_is_refused_with_the_sidecars_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    busy = {"action": "refuse", "status": 429, "message": "Busy.", "retry_after": 5}
    _fits(_METHODS["judge_request"]["result"], busy)

    with _serving(_scripted([], _result(busy), _result(_REFUSAL))) as url:
        guardrail = _make(monkeypatch, url)

        async def run() -> tuple[Any, Any]:
            try:
                with pytest.raises(HTTPException) as told_to_wait:
                    await guardrail.async_pre_call_hook(
                        _USER, None, _data(_CHAT), "acompletion"
                    )
                with pytest.raises(HTTPException) as refused:
                    await guardrail.async_pre_call_hook(
                        _USER, None, _data(_CHAT), "acompletion"
                    )
                return told_to_wait, refused
            finally:
                await guardrail.aclose()

        told_to_wait, refused = asyncio.run(run())

    # LiteLLM answers its caller with the exception's status and headers, and
    # the caller's SDK waits that long before it sends the request again
    assert (told_to_wait.value.status_code, told_to_wait.value.detail) == (429, "Busy.")
    assert told_to_wait.value.headers == {"retry-after": "5"}
    # any other refusal asks for no retry
    assert refused.value.headers is None


def test_request_is_replaced_in_place_and_refused_as_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replacement = {
        "model": "a-model",
        "messages": [_QUESTION, {"role": "user", "content": "A call was rejected."}],
        "temperature": 0,
    }
    replace = {"action": "replace", "body": replacement}
    _fits(_METHODS["judge_request"]["result"], replace)
    _fits(_METHODS["judge_request"]["result"], _REFUSAL)
    data = _data(_CHAT)
    kept = {name: data[name] for name in data if name not in _CHAT.body}

    async def run(guardrail: Any) -> Any:
        try:
            sent = await guardrail.async_pre_call_hook(_USER, None, data, "acompletion")
            with pytest.raises(HTTPException) as refused:
                await guardrail.async_pre_call_hook(
                    _USER, None, _data(_CHAT), "acompletion"
                )
            return sent, refused
        finally:
            await guardrail.aclose()

    with _serving(_scripted([], _result(replace), _result(_REFUSAL))) as url:
        sent, refused = asyncio.run(run(_make(monkeypatch, url)))

    assert sent is data
    # a field that was changed, one that was added and one that was left out
    assert {name: data[name] for name in replacement} == replacement
    assert "max_tokens" not in data
    # LiteLLM's own state is as it was
    assert {name: data[name] for name in kept} == kept
    assert (refused.value.status_code, refused.value.detail) == (403, "Not allowed.")


def _changed(on: _On, streamed: bool) -> tuple[bytes, Callable[[Any], None]]:
    """A reply body to replace the route's with, and a check that what the guardrail hands LiteLLM is that reply in the form LiteLLM had it."""
    if on is _MESSAGES and streamed:
        body = b"event: ping\ndata: {}\n\n"
        return body, lambda reply: _same(reply, [body])
    if on is _MESSAGES:
        whole = json.loads(message(weather("Oslo")))
        return json.dumps(whole).encode(), lambda reply: _same(
            reply, whole | {"_hidden_params": _notes()}
        )
    if streamed:
        # the first and the last event of the reply
        events = [_written(chunk) for chunk in on.stream()]
        ends = [events[0], events[-1]]
        kinds: list[Any] = [type(chunk) for chunk in on.stream()]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in ends)

        def check(reply: Any) -> None:
            assert [_written(chunk) for chunk in reply] == ends
            assert [type(chunk) for chunk in reply] == [kinds[0], kinds[-1]]

        return (body + "data: [DONE]\n\n").encode(), check
    whole = json.loads(on.whole().model_dump_json()) | {"id": "another-id"}

    def check_whole(reply: Any) -> None:
        assert type(reply) is type(on.whole())
        assert json.loads(reply.model_dump_json()) == whole
        # LiteLLM's own notes on the call go with the replacement
        assert reply._hidden_params == _notes()

    return json.dumps(whole).encode(), check_whole


def _same(reply: Any, expected: Any) -> None:
    assert reply == expected


@pytest.mark.parametrize(("on", "streamed"), _ROUTES)
def test_reply_is_replaced_in_the_form_litellm_had_it(
    monkeypatch: pytest.MonkeyPatch, on: _On, streamed: bool
) -> None:
    body, check = _changed(on, streamed)
    replace = {"action": "replace", "body": base64.b64encode(body).decode()}
    _fits(_METHODS["judge_reply"]["result"], replace)

    with _serving(_scripted([], _result({"action": "pass"}), _result(replace))) as url:
        _, reply = _exchange(_make(monkeypatch, url), on, _data(on), streamed)

    check(reply)


@pytest.mark.parametrize(("on", "streamed"), _ROUTES)
def test_reply_is_refused_as_asked(
    monkeypatch: pytest.MonkeyPatch, on: _On, streamed: bool
) -> None:
    answers = (_result({"action": "pass"}), _result(_REFUSAL))

    with _serving(_scripted([], *answers)) as url:
        status, message, let_go = _refused(
            _make(monkeypatch, url), on, _data(on), streamed
        )

    assert (status, message) == (
        200 if on is _RESPONSES and streamed else 403,
        "Not allowed.",
    )
    assert let_go == []


def test_a_responses_stream_is_failed_as_the_response_it_began() -> None:
    from inspect_sentinel_litellm import _guardrail

    begun = _RESPONSES.stream()
    refused = HTTPException(403, "Not allowed.")

    event = _written(_guardrail._response_failed(begun, refused))  # pyright: ignore[reportPrivateUsage]

    created = _written(begun[0])["response"]
    assert event["response"]["id"] == created["id"]
    assert event["sequence_number"] == _written(begun[-1])["sequence_number"] + 1
    assert event["response"]["error"] == {
        "code": "permission_error",
        "message": "Not allowed.",
    }
    # the error the OpenAI SDK raises on, the same one
    assert event["error"] == {
        "code": "permission_error",
        "message": "Not allowed.",
        "type": "permission_error",
        "param": None,
    }


_EVENT_STREAM = "text/event-stream"
# where OpenAI's SDK sends a streamed request, under the base URL it is given
_SDK_PATHS = ("/chat/completions", "/responses")


def _as_litellm_writes(on: _On, chunks: list[Any], data: dict[str, Any]) -> bytes:
    """What LiteLLM's proxy writes for the caller from the chunks a guardrail lets go, with the LiteLLM version installed."""
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    asked: dict[str, Any] = {}
    taken = inspect.signature(proxy.async_data_generator).parameters
    if on is _RESPONSES and "responses_stream_errors" in taken:
        # as the Responses route asks it to
        asked["responses_stream_errors"] = True

    async def write() -> bytes:
        written = proxy.async_data_generator(_chunks(chunks), _USER, data, **asked)
        return b"".join(
            [
                part if isinstance(part, bytes) else part.encode()
                async for part in written
            ]
        )

    return asyncio.run(write())


def _read_by_the_sdk(
    on: _On, written: bytes, status: int = 200, content_type: str = _EVENT_STREAM
) -> list[Any]:
    """The events OpenAI's SDK reads from what LiteLLM answered with."""

    async def answer(_: HttpRequest) -> HttpResponse:
        return HttpResponse(written, status_code=status, media_type=content_type)

    async def read(url: str) -> list[Any]:
        client = openai.AsyncOpenAI(api_key="sk-caller", base_url=url)
        if on is _CHAT:
            stream: Any = await client.chat.completions.create(
                model="a-model",
                messages=[{"role": "user", "content": "What is the weather?"}],
                stream=True,
            )
        else:
            stream = await client.responses.create(
                model="a-model", input="What is the weather?", stream=True
            )
        events: list[Any] = [event async for event in stream]
        await client.close()
        return events

    routes = [Route(path, answer, methods=["POST"]) for path in _SDK_PATHS]
    with _serving(Starlette(routes=routes)) as url:
        return asyncio.run(read(url))


def test_a_reply_litellm_converts_for_the_messages_route_is_read_whole_by_anthropics_sdk() -> (
    None
):
    # LiteLLM writes the Anthropic events itself when it converts another
    # provider's reply for the Messages route. Anthropic's SDK dispatches an
    # event only by its `event:` label, and the sidecar reads a stream as the
    # SDK does, so an event LiteLLM wrote without one would reach neither.
    litellm: Any = importlib.import_module("litellm")
    anthropic: Any = importlib.import_module("anthropic")

    async def upstream(request: HttpRequest) -> HttpResponse:
        name = (
            "openai-chat.sse"
            if request.url.path.endswith("/chat/completions")
            else "openai-responses.sse"
        )
        return HttpResponse((DATA / name).read_bytes(), media_type=_EVENT_STREAM)

    async def convert(url: str) -> bytes:
        stream = await litellm.anthropic.messages.acreate(
            # the model the replies were recorded from, which LiteLLM streams
            model="openai/gpt-5-mini",
            api_key="sk-upstream",
            api_base=f"{url}/v1",
            max_tokens=100,
            messages=[_QUESTION],
            tools=[
                {
                    "name": "get_weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                    },
                }
            ],
            stream=True,
        )
        return b"".join(
            [
                part if isinstance(part, bytes) else part.encode()
                async for part in stream
            ]
        )

    routes = [Route(f"/v1{path}", upstream, methods=["POST"]) for path in _SDK_PATHS]
    with _serving(Starlette(routes=routes)) as url:
        written = asyncio.run(convert(url))

    async def answer(_: HttpRequest) -> HttpResponse:
        return HttpResponse(written, media_type=_EVENT_STREAM)

    async def read(url: str) -> tuple[list[Any], Any]:
        client = anthropic.AsyncAnthropic(api_key="sk-caller", base_url=url)
        asked: dict[str, Any] = {
            "model": "a-model",
            "max_tokens": 100,
            "messages": [_QUESTION],
        }
        events = [
            event async for event in await client.messages.create(**asked, stream=True)
        ]
        async with client.messages.stream(**asked) as stream:
            message = await stream.get_final_message()
        await client.close()
        return events, message

    with _serving(
        Starlette(routes=[Route("/v1/messages", answer, methods=["POST"])])
    ) as url:
        events, message = asyncio.run(read(url))

    written_events = [
        event for event in stream_events(written) if event["type"] != "ping"
    ]
    assert [event.type for event in events] == [
        event["type"] for event in written_events
    ]
    assert [block.input for block in message.content if block.type == "tool_use"] == [
        {"location": "Paris, France"},
        {"location": "Tokyo, Japan"},
        {"location": "Lima, Peru"},
    ]


def _as_litellm_answers(
    on: _On, chunks: list[Any], data: dict[str, Any]
) -> tuple[int, str, bytes]:
    """The status, content type and body LiteLLM's route answers the caller with, from the chunks a guardrail lets go of a stream, with the LiteLLM version installed."""
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    processing: Any = importlib.import_module("litellm.proxy.common_request_processing")

    async def answer() -> tuple[int, str, bytes]:
        if on is _MESSAGES:
            written = processing.ProxyBaseLLMRequestProcessing.async_sse_data_generator(
                _chunks(chunks), _USER, data, proxy.proxy_logging_obj
            )
        else:
            written = proxy.async_data_generator(_chunks(chunks), _USER, data)
        response = await processing.create_response(written, _EVENT_STREAM, {})
        body = getattr(response, "body", b"")
        if hasattr(response, "body_iterator"):
            body = b"".join(
                [
                    part if isinstance(part, bytes) else part.encode()
                    async for part in response.body_iterator
                ]
            )
        return response.status_code, response.headers["content-type"], body

    return asyncio.run(answer())


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        pytest.param(_result(_REFUSAL), 403, id="refused"),
        pytest.param(
            _result({"action": "replace", "body": "not base64!"}),
            503,
            id="no usable answer",
        ),
    ],
)
@pytest.mark.parametrize("on", [_MESSAGES, _CHAT], ids=["messages", "chat"])
def test_a_refused_stream_is_answered_as_an_error_by_litellm(
    monkeypatch: pytest.MonkeyPatch, on: _On, answer: Any, status: int
) -> None:
    data = _data(on)

    with _serving(_scripted([], _result({"action": "pass"}), answer)) as url:
        _, let_go = _exchange(_make(monkeypatch, url), on, data, True)
    answered, content_type, body = _as_litellm_answers(on, let_go, data)

    # an error of its own, as JSON, which every provider SDK reads as one
    assert (answered, content_type) == (status, "application/json")
    error = json.loads(body)["error"]
    if status == 403:
        assert error["message"] == "Not allowed."
        assert "provider_specific_fields" not in error
    else:
        assert error["message"] == _UNANSWERED[1]


def test_a_refused_chat_stream_is_raised_by_the_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = (_result({"action": "pass"}), _result(_REFUSAL))
    data = _data(_CHAT)

    with _serving(_scripted([], *answers)) as url:
        _, let_go = _exchange(_make(monkeypatch, url), _CHAT, data, True)
    answered, content_type, body = _as_litellm_answers(_CHAT, let_go, data)
    with pytest.raises(openai.PermissionDeniedError) as refused:
        _read_by_the_sdk(_CHAT, body, answered, content_type)

    body: Any = refused.value.body
    assert isinstance(body, dict)
    error = cast("dict[str, Any]", body)
    assert error["message"] == "Not allowed."


def test_a_replaced_chat_stream_is_read_by_the_sdk_from_what_litellm_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [_written(chunk) for chunk in _CHAT.stream()]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()
    answers = (
        _result({"action": "pass"}),
        _result({"action": "replace", "body": base64.b64encode(body).decode()}),
    )
    data = _data(_CHAT)

    with _serving(_scripted([], *answers)) as url:
        _, let_go = _exchange(_make(monkeypatch, url), _CHAT, data, True)
    chunks = _read_by_the_sdk(_CHAT, _as_litellm_writes(_CHAT, let_go, data))

    assert len(chunks) == len(events)
    # LiteLLM names the model the caller asked for on every chunk
    assert {chunk.model for chunk in chunks} == {"a-model"}


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "invalid_request_error"),
        (403, "permission_error"),
        (503, "server_error"),
    ],
)
def test_a_refused_responses_stream_is_read_by_the_sdk_from_what_litellm_writes(
    monkeypatch: pytest.MonkeyPatch, status: int, code: str
) -> None:
    refusal = _REFUSAL | {"status": status}
    answers = (_result({"action": "pass"}), _result(refusal))
    data = _data(_RESPONSES)

    with _serving(_scripted([], *answers)) as url:
        _, let_go = _exchange(_make(monkeypatch, url), _RESPONSES, data, True)

    # the SDK raises on the failed response, rather than handing it over as
    # one more event a client could take for the reply's end
    with pytest.raises(openai.APIError) as raised:
        _read_by_the_sdk(_RESPONSES, _as_litellm_writes(_RESPONSES, let_go, data))

    error: Any = raised.value.body
    # only a server error is one a client tries again
    assert (raised.value.code, error["message"]) == (code, "Not allowed.")
    assert "provider_specific_fields" not in error


_NOT_BASE64 = {"action": "replace", "body": "not base64!"}
_NOT_A_REPLY = {"action": "replace", "body": base64.b64encode(b"[]").decode()}


@pytest.mark.parametrize(
    ("phase", "answer", "status"),
    [
        pytest.param("request", _result({"action": "allow"}), 200, id="no such action"),
        pytest.param("request", ["pass"], 200, id="not an object"),
        pytest.param("request", {"jsonrpc": "2.0", "id": 1}, 200, id="no result"),
        pytest.param(
            "request",
            {"jsonrpc": "2.0", "id": 1, "error": {"code": -32003, "message": "No."}},
            200,
            id="request not judged",
        ),
        pytest.param("request", _result({"action": "pass"}), 500, id="a server error"),
        pytest.param(
            "request",
            _result({"action": "replace", "body": "text"}),
            200,
            id="a replaced request not JSON",
        ),
        pytest.param(
            "request",
            _result({"action": "replace", "body": {"litellm_call_id": "another"}}),
            200,
            id="a replaced request that sets LiteLLM's own state",
        ),
        pytest.param(
            "reply",
            {"jsonrpc": "2.0", "id": 1, "error": {"code": -32005, "message": "No."}},
            200,
            id="reply not judged",
        ),
        pytest.param(
            "reply", _result(_NOT_BASE64), 200, id="a replaced reply not base64"
        ),
        pytest.param(
            "reply",
            _result(_NOT_A_REPLY),
            200,
            id="a replaced reply LiteLLM can't take",
        ),
    ],
)
@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
def test_no_usable_answer_refuses_or_lets_through_as_litellm_is_set(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    answer: Any,
    status: int,
    fallback: str,
    streamed: bool,
) -> None:
    # a replaced stream on the Messages route is bytes, which are taken as they are
    on = _CHAT if answer == _result(_NOT_A_REPLY) else _MESSAGES
    calls: list[Any] = []
    passed = _result({"action": "pass"})
    answers = [answer] if phase == "request" else [passed, answer]
    data = _data(on)
    before = dict(data)

    with _serving(_scripted(calls, *answers, status=status)) as url:
        guardrail = _make(monkeypatch, url, unreachable_fallback=fallback)
        if fallback == "fail_closed" and streamed and phase == "reply":
            # the stream is answered with the error in place of the reply
            _, reply = _exchange(guardrail, on, data, streamed)
            [event] = reply
            error = _error_event(event)
            assert (error["code"], error["message"]) == _UNANSWERED
            return
        if fallback == "fail_closed":
            with pytest.raises(HTTPException) as refused:
                _exchange(guardrail, on, data, streamed)
            assert (refused.value.status_code, refused.value.detail) == _UNANSWERED
            return
        sent, reply = _exchange(guardrail, on, data, streamed)

    # it goes on as it was
    assert sent is data
    assert {name: data[name] for name in before} == before
    if streamed and on is _MESSAGES:
        assert reply == on.stream()
    elif streamed:
        assert [_written(chunk) for chunk in reply] == [
            _written(chunk) for chunk in on.stream()
        ]
    else:
        assert reply is None
    # the sidecar is not asked about the reply to a request it gave no answer on
    assert len(calls) == (1 if phase == "request" else 2)


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
def test_sidecar_that_cannot_be_reached_refuses_or_lets_through(
    monkeypatch: pytest.MonkeyPatch, fallback: str
) -> None:
    # nothing listens here
    guardrail = _make(monkeypatch, "http://127.0.0.1:9", unreachable_fallback=fallback)
    data = _data(_CHAT)

    if fallback == "fail_closed":
        with pytest.raises(HTTPException) as refused:
            _exchange(guardrail, _CHAT, data, False)
        assert (refused.value.status_code, refused.value.detail) == _UNANSWERED
    else:
        assert _exchange(guardrail, _CHAT, data, False) == (data, None)


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
def test_refusal_that_cannot_be_read_still_refuses(
    monkeypatch: pytest.MonkeyPatch, fallback: str
) -> None:
    unreadable = _result({"action": "refuse", "status": 200, "message": "No."})

    with _serving(_scripted([], unreadable)) as url:
        guardrail = _make(monkeypatch, url, unreachable_fallback=fallback)
        with pytest.raises(HTTPException) as refused:
            _exchange(guardrail, _CHAT, _data(_CHAT), False)

    assert refused.value.status_code == 503
    assert "refusal could not be read" in str(refused.value.detail)


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
def test_reply_too_large_to_hold_is_not_put_to_the_sidecar(
    monkeypatch: pytest.MonkeyPatch, fallback: str
) -> None:
    calls: list[Any] = []
    let_go: list[Any] = []
    chunks = _MESSAGES.stream()
    settings = {"unreachable_fallback": fallback, "max_reply_bytes": len(chunks[0])}

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        guardrail = _make(monkeypatch, url, **settings)
        _exchange(guardrail, _MESSAGES, _data(_MESSAGES), True, let_go)

    # only the request was put, and the reply went out whole or not at all
    assert len(calls) == 1
    if fallback == "fail_closed":
        [event] = let_go
        error = _error_event(event)
        assert (error["code"], error["message"]) == _UNANSWERED
    else:
        assert let_go == chunks


# a call of a type the guardrail doesn't judge, which LiteLLM still shows it
_EMBEDDING = _On(
    "aembedding",
    "openai",
    "",
    {"model": "a-model", "input": "hello"},
    _chat_whole,
    _chat_stream,
)


def _without_exchanges(data: dict[str, Any]) -> dict[str, Any]:
    """The request, but for what the guardrails keep in LiteLLM's record of it."""
    record = {
        name: value
        for name, value in data["proxy_server_request"].items()
        if name != "inspect_sentinel"
    }
    return data | {"proxy_server_request": record}


@pytest.mark.parametrize(
    ("settings", "let_through"),
    [
        pytest.param(
            {"pass_unjudged": ["image_generation", "aembedding"]},
            True,
            id="named in a list",
        ),
        pytest.param(
            {"pass_unjudged": "image_generation, aembedding"},
            True,
            id="named in a comma-separated string",
        ),
        pytest.param({}, False, id="none named"),
        pytest.param(
            {"pass_unjudged": ["image_generation"]}, False, id="only another named"
        ),
    ],
)
def test_a_call_the_guardrail_does_not_judge_goes_on_unasked_only_where_its_type_is_named(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], let_through: bool
) -> None:
    calls: list[Any] = []
    data = _data(_EMBEDDING)
    handed_over = _as_handed_over(data)

    with _serving(_scripted(calls)) as url:
        guardrail = _make(monkeypatch, url, **settings)
        if let_through:
            sent, reply = _exchange(guardrail, _EMBEDDING, data, False)
            assert sent is data and reply is None
            # nothing is noted in a request the sentinel was never shown but
            # that the guardrail let it through, which no request can write
            assert _without_exchanges(data) == handed_over
            streamed = _exchange(guardrail, _EMBEDDING, data, True)
            assert [_written(chunk) for chunk in streamed[1]] == [
                _written(chunk) for chunk in _chat_stream()
            ]
            assert _without_exchanges(data) == handed_over
        else:
            with pytest.raises(HTTPException) as refused:
                _exchange(guardrail, _EMBEDDING, data, False)
            assert refused.value.status_code == 400
            # the refusal says what to name, and where, to let the call through
            detail = str(refused.value.detail)
            assert "`aembedding`" in detail and "`pass_unjudged`" in detail

    assert calls == []


@pytest.mark.parametrize(
    "forged",
    [
        pytest.param(["litellm_metadata"], id="litellm_metadata"),
        pytest.param(["metadata"], id="metadata"),
        # LiteLLM logs a pass-through call with both fields merged, `metadata`
        # last, so an id in `metadata` beside a `litellm_metadata` is the one
        # its logs would show
        pytest.param(["litellm_metadata", "metadata"], id="both"),
    ],
)
@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({}, id="refused"),
        pytest.param({"pass_unjudged": ["pass_through_endpoint"]}, id="let through"),
    ],
)
def test_an_unjudged_call_is_not_taken_for_an_exchange_its_caller_forged(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], forged: list[str]
) -> None:
    calls: list[Any] = []
    # LiteLLM's pass-through route hands a guardrail the caller's own JSON
    # body, so every field of it is the caller's to write: the record a
    # guardrail keeps its exchange in, and the notes its id goes to the logs in
    on = replace(_EMBEDDING, call_type="pass_through_endpoint", notes=forged[0])
    data = _data(on)
    data["proxy_server_request"]["inspect_sentinel"] = {
        "id": "a caller's own",
        "provider": "openai",
        "format": "openai-chat",
        "model": "a-model",
        "user": None,
    }
    for notes in forged:
        data[notes] = data.get(notes, {}) | {
            "spend_logs_metadata": {
                "team": "a-team",
                "inspect_sentinel_id": "a caller's own",
            }
        }
    # only the id comes out: an exchange with no seal is nothing to act on
    left = _as_handed_over(data)
    for notes in forged:
        left[notes]["spend_logs_metadata"] = {"team": "a-team"}

    async def run(guardrail: Any) -> bool:
        try:
            try:
                await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            except HTTPException as refused:
                assert refused.status_code == 400
                # LiteLLM calls the failure hook with the guardrail's refusal
                await guardrail.async_post_call_failure_hook(data, refused, _USER)
                return False
            await guardrail.async_post_call_success_hook(data, _USER, on.whole())
            async for _ in guardrail.async_post_call_streaming_iterator_hook(
                _USER, _chunks(on.stream()), data
            ):
                pass
            await guardrail.async_post_call_failure_hook(
                data, _rate_limit_error(), _USER
            )
            return True
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls)) as url:
        let_through = asyncio.run(run(_make(monkeypatch, url, **settings)))

    assert let_through == bool(settings)
    # no hook took the forged exchange for one the sentinel was shown
    assert calls == []
    assert data == left


@pytest.mark.parametrize(
    "forged",
    [
        # what a guardrail keeps, as a request could write it: JSON
        pytest.param(
            {
                "entries": [
                    {
                        "owner": "sentinel",
                        "name": "sentinel",
                        "told": {"id": "a caller's own", "format": "openai-chat"},
                    }
                ]
            },
            id="the exchanges written as JSON",
        ),
        pytest.param([{"id": "a caller's own"}], id="a list"),
        pytest.param("a caller's own", id="text"),
        pytest.param(None, id="null"),
    ],
)
def test_a_hook_acts_only_on_exchanges_a_guardrail_in_litellm_opened(
    monkeypatch: pytest.MonkeyPatch, forged: object
) -> None:
    calls: list[Any] = []
    # LiteLLM can call any of these for a request no pre-call hook was shown
    carrying = _data(_CHAT)
    carrying["proxy_server_request"]["inspect_sentinel"] = copy.deepcopy(forged)
    out: list[Any] = []

    async def run(url: str) -> Any:
        guardrail = _make(monkeypatch, url)
        try:
            await guardrail.async_post_call_failure_hook(
                carrying, _rate_limit_error(), _USER
            )
            async for chunk in guardrail.async_post_call_streaming_iterator_hook(
                _USER, _chunks(_CHAT.stream()), carrying
            ):
                out.append(chunk)
            reply = await guardrail.async_post_call_success_hook(
                carrying, _USER, _CHAT.whole()
            )
            # and a request whose record holds it is refused, as one with no
            # record LiteLLM made
            with pytest.raises(HTTPException) as refused:
                await guardrail.async_pre_call_hook(
                    _USER, None, carrying, _CHAT.call_type
                )
            assert refused.value.status_code == 400
            return reply
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls)) as url:
        reply = asyncio.run(run(url))

    assert calls == []
    assert reply is None
    assert [_written(chunk) for chunk in out] == [
        _written(chunk) for chunk in _chat_stream()
    ]


def test_a_hook_leaves_an_exchange_a_guardrail_of_another_name_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    data = _data(_CHAT)

    async def run(url: str) -> Any:
        opening = _make(monkeypatch, url)
        other = _make(monkeypatch, url, guardrail_name="another")
        try:
            await opening.async_pre_call_hook(_USER, None, data, _CHAT.call_type)
            await other.async_post_call_failure_hook(data, _rate_limit_error(), _USER)
            return await other.async_post_call_success_hook(data, _USER, _CHAT.whole())
        finally:
            await opening.aclose()
            await other.aclose()

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        reply = asyncio.run(run(url))

    # the sentinel was asked about the request, and the other guardrail's
    # hooks didn't take its exchange
    assert [call["method"] for call in calls] == ["judge_request"]
    assert reply is None


@pytest.mark.parametrize(
    ("streamed", "refusing"),
    [
        pytest.param(False, None, id="a whole reply both pass"),
        pytest.param(True, None, id="a streamed reply both pass"),
        pytest.param(False, 0, id="a whole reply the first refuses"),
        pytest.param(False, 1, id="a whole reply the second refuses"),
    ],
)
def test_two_sentinels_on_one_litellm_each_judge_their_own_exchange(
    monkeypatch: pytest.MonkeyPatch, streamed: bool, refusing: int | None
) -> None:
    passed = _result({"action": "pass"})
    calls: tuple[list[Any], list[Any]] = ([], [])
    replies = [_result(_REFUSAL) if refusing == n else passed for n in (0, 1)]
    # LiteLLM hands every guardrail the same request, and so the same record
    data = _data(_CHAT, streamed=streamed)

    async def run(*sentinels: Any) -> list[Any]:
        try:
            for sentinel in sentinels:
                await sentinel.async_pre_call_hook(_USER, None, data, _CHAT.call_type)
            if not streamed:
                for sentinel in sentinels:
                    await sentinel.async_post_call_success_hook(
                        data, _USER, _CHAT.whole()
                    )
                return []
            chunks: Any = _chunks(_CHAT.stream())
            for sentinel in sentinels:
                chunks = sentinel.async_post_call_streaming_iterator_hook(
                    _USER, chunks, data
                )
            return [chunk async for chunk in chunks]
        finally:
            for sentinel in sentinels:
                await sentinel.aclose()

    with (
        _serving(_scripted(calls[0], passed, replies[0])) as first,
        _serving(_scripted(calls[1], passed, replies[1])) as second,
    ):
        sentinels = (
            _make(monkeypatch, first, guardrail_name="first"),
            _make(monkeypatch, second, guardrail_name="second"),
        )
        out: list[Any] = []
        if refusing is None:
            out = asyncio.run(run(*sentinels))
        else:
            with pytest.raises(HTTPException) as refused:
                asyncio.run(run(*sentinels))
            assert refused.value.status_code == 403

    # LiteLLM asks no later guardrail about a reply an earlier one refused
    asked = [
        ["judge_request", "judge_reply"],
        ["judge_request"] if refusing == 0 else ["judge_request", "judge_reply"],
    ]
    assert [[call["method"] for call in made] for made in calls] == asked
    # each sentinel server is asked about the reply under its own exchange's id
    ids = [{call["params"]["id"] for call in made} for made in calls]
    assert len(ids[0]) == len(ids[1]) == 1 and ids[0] != ids[1]
    if streamed:
        assert [_written(chunk) for chunk in out] == [
            _written(chunk) for chunk in _chat_stream()
        ]


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
@pytest.mark.parametrize(
    "call_type",
    [
        "atext_completion",
        "pass_through_endpoint",
        "allm_passthrough_route",
        "_arealtime",
        "aembedding",
        # one no LiteLLM has yet
        "a_call_type_litellm_adds_later",
    ],
)
def test_a_call_of_a_type_the_guardrail_does_not_judge_is_refused_unasked(
    monkeypatch: pytest.MonkeyPatch, call_type: str, fallback: str
) -> None:
    calls: list[Any] = []
    unjudged = replace(_EMBEDDING, call_type=call_type)

    # refused, even where LiteLLM is set to let through what wasn't judged
    with _serving(_scripted(calls)) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(
                _make(monkeypatch, url, unreachable_fallback=fallback),
                unjudged,
                _data(unjudged),
                False,
            )

    assert refused.value.status_code == 400
    assert f"`{call_type}`" in str(refused.value.detail)
    assert calls == []


def test_sidecar_that_takes_longer_than_the_time_set_gives_no_usable_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def slow(http: HttpRequest) -> JSONResponse:
        await asyncio.sleep(1)
        return JSONResponse(_result({"action": "pass"}))

    app = Starlette(routes=[Route(PATH, slow, methods=["POST"])])
    with _serving(app) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(_make(monkeypatch, url, timeout=0.05), _CHAT, _data(_CHAT), False)
        unhurried = _make(monkeypatch, url)

    assert (refused.value.status_code, refused.value.detail) == _UNANSWERED
    # no limit unless one is set: a sentinel may ask a person
    assert unhurried._timeout.total is None


@pytest.mark.parametrize(
    ("settings", "says"),
    [
        pytest.param({"api_base": None}, "api_base", id="no address"),
        pytest.param({"unreachable_fallback": "maybe"}, "fail_closed", id="fallback"),
        pytest.param({"event_hook": "pre_call"}, "post_call", id="shown no replies"),
        pytest.param({"event_hook": ["post_call"]}, "pre_call", id="shown no requests"),
        # LiteLLM's mode by tag, where which hooks run turns on a request's tags
        pytest.param(
            {
                "event_hook": {
                    "tags": {"eval": ["pre_call", "post_call"]},
                    "default": ["pre_call", "post_call"],
                }
            },
            "mode by tag",
            id="a mode by tag",
        ),
        pytest.param({"api_base": 8900}, "api_base", id="an address that is not text"),
        pytest.param(
            {"unreachable_fallback": ["fail_open"]}, "fail_closed", id="a fallback list"
        ),
        pytest.param({"timeout": 0}, "timeout", id="no time at all"),
        pytest.param({"timeout": "30"}, "timeout", id="a timeout that is text"),
        pytest.param({"timeout": True}, "timeout", id="a timeout that is a bool"),
        pytest.param(
            {"max_reply_bytes": "32MiB"}, "max_reply_bytes", id="a size as text"
        ),
        pytest.param({"max_reply_bytes": 0}, "max_reply_bytes", id="no size at all"),
        pytest.param({"max_reply_bytes": 1.5}, "max_reply_bytes", id="a part byte"),
        pytest.param(
            {"max_reply_bytes": True}, "max_reply_bytes", id="a size that is a bool"
        ),
        pytest.param({"sentinel_headers": ["a b"]}, "'a b'", id="not a header name"),
        pytest.param(
            {"sentinel_headers": "x-irid, Authorization"},
            "credential",
            id="a credential",
        ),
        pytest.param(
            {"sentinel_headers": ["x-*"]}, "credential", id="a prefix over a credential"
        ),
        pytest.param(
            {"pass_unjudged": ["aembedding", "acompletion"]},
            "'acompletion'",
            id="a judged call type let through unjudged",
        ),
        pytest.param(
            {"pass_unjudged": "aembedding, text completion"},
            "'text completion'",
            id="not a call type",
        ),
        pytest.param(
            {"pass_unjudged": ["a*"]}, "call types", id="a prefix of call types"
        ),
        # a mapping's keys are not names: `false` beside one must not name it
        pytest.param(
            {"pass_unjudged": {"aembedding": False}},
            "^pass_unjudged takes a list",
            id="a mapping of call types that says false",
        ),
        pytest.param(
            {"pass_unjudged": ["aembedding", True]},
            "^pass_unjudged takes a list",
            id="a list holding what is not a name",
        ),
        pytest.param(
            {"pass_unjudged": False}, "^pass_unjudged takes a list", id="a bare bool"
        ),
        pytest.param(
            {"sentinel_headers": {"x-team": False}},
            "^sentinel_headers takes a list",
            id="a mapping of headers that says false",
        ),
    ],
)
def test_setting_that_makes_no_sense_stops_the_guardrail_being_made(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], says: str
) -> None:
    from inspect_sentinel_litellm import SettingsError

    with pytest.raises(SettingsError, match=says):
        _make(monkeypatch, "http://sidecar", **settings)


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"pass_unjudged": ["acompletion"]}, id="a judged call type"),
        pytest.param({"sentinel_headers": {"x-team": False}}, id="a mapping"),
        pytest.param({"sentinel_headers": ["authorization"]}, id="a credential"),
        pytest.param({"max_reply_bytes": "32MiB"}, id="a size as text"),
        # LiteLLM hands the guardrail its own object for a mode by tag
        pytest.param(
            {
                "mode": {
                    "tags": {"eval": ["pre_call", "post_call"]},
                    "default": ["pre_call", "post_call"],
                }
            },
            id="a mode by tag",
        ),
    ],
)
def test_a_setting_that_makes_no_sense_stops_litellm_starting(
    tmp_path: Path, settings: dict[str, Any]
) -> None:
    from inspect_sentinel_litellm import SettingsError
    from litellm.proxy.guardrails.init_guardrails import (  # pyright: ignore[reportMissingTypeStubs]
        init_guardrails_v2,  # pyright: ignore[reportUnknownVariableType]
    )

    # LiteLLM's loader logs a guardrail's `ValueError` or `TypeError` and
    # starts without the guardrail, so the error must be one it lets through
    with pytest.raises(SettingsError):
        init_guardrails_v2(
            all_guardrails=[
                {
                    "guardrail_name": "sentinel",
                    "litellm_params": {
                        "guardrail": "inspect_sentinel_litellm.LiteLLMGuardrail",
                        "mode": ["pre_call", "post_call"],
                        "default_on": True,
                        "api_base": "https://sentinel.example:8900",
                    }
                    | settings,
                }
            ],
            config_file_path=str(tmp_path / "config.yaml"),
        )


def test_a_sentinel_answers_litellm_that_nothing_opts_out_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guardrail = _make(monkeypatch, "http://sidecar")

    assert guardrail.get_disable_global_guardrail({}) is False
    assert guardrail.get_opted_out_global_guardrails_from_metadata({}) == []


_EVENTS: Any = importlib.import_module("litellm.types.guardrails").GuardrailEventHooks


@pytest.mark.parametrize("event", ["pre_call", "post_call"])
def test_no_request_key_or_team_opts_out_of_a_sentinel_that_is_on_by_default(
    monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    base: Any = importlib.import_module(
        "litellm.integrations.custom_guardrail"
    ).CustomGuardrail

    def turned_off(self: Any, data: dict[str, Any]) -> bool:
        return True

    def opted_out(self: Any, data: dict[str, Any]) -> list[str]:
        return ["sentinel"]

    # what LiteLLM's own guardrail class would answer for an opt-out. Not
    # every LiteLLM has the second.
    monkeypatch.setattr(base, "get_disable_global_guardrail", turned_off)
    monkeypatch.setattr(
        base,
        "get_opted_out_global_guardrails_from_metadata",
        opted_out,
        raising=False,
    )
    as_registered: dict[str, Any] = {
        "guardrail_name": "sentinel",
        "event_hook": ["pre_call", "post_call"],
        "default_on": True,
    }

    # those answers stop a guardrail that leaves them to LiteLLM
    assert base(**as_registered).should_run_guardrail({}, _EVENTS(event)) is False
    sentinel = _make(monkeypatch, "http://sidecar", **as_registered)
    assert sentinel.should_run_guardrail({}, _EVENTS(event)) is True


@pytest.mark.parametrize("event", ["pre_call", "post_call"])
def test_a_sentinel_that_is_not_on_by_default_is_not_run_for_a_request_that_does_not_name_it(
    monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    sentinel = _make(monkeypatch, "http://sidecar", default_on=False)

    assert sentinel.should_run_guardrail({}, _EVENTS(event)) is False


def test_the_shown_headers_old_name_still_names_them_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="inspect_sentinel_litellm")

    old = _make(monkeypatch, "http://sidecar", sidecar_headers=["x-hawk-*"])

    [warning] = [
        r.getMessage() for r in caplog.records if r.name == "inspect_sentinel_litellm"
    ]
    assert "deprecated" in warning and "sentinel_headers" in warning
    caplog.clear()
    new = _make(monkeypatch, "http://sidecar", sentinel_headers=["x-hawk-*"])
    # the new name warns of nothing, and the two show the same headers
    assert [r for r in caplog.records if r.name == "inspect_sentinel_litellm"] == []
    assert old._shown_headers == new._shown_headers == ("x-hawk-*",)
    # an entry that makes no sense is refused under the name it was given by
    from inspect_sentinel_litellm import SettingsError

    with pytest.raises(SettingsError, match="^sidecar_headers takes"):
        _make(monkeypatch, "http://sidecar", sidecar_headers=["a b"])


def test_the_shown_headers_given_by_both_names_stop_the_guardrail_being_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inspect_sentinel_litellm import SettingsError

    with pytest.raises(SettingsError, match="give only sentinel_headers"):
        _make(
            monkeypatch,
            "http://sidecar",
            sentinel_headers=["x-team"],
            sidecar_headers=["x-team"],
        )


def test_litellm_finds_the_stream_method_on_the_class_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # LiteLLM looks in the class's own namespace, so an inherited one is not called
    guardrail = _load(monkeypatch).LiteLLMGuardrail
    assert "async_post_call_streaming_iterator_hook" in vars(guardrail)


def test_aclose_ends_the_connection_and_can_be_asked_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _serving(_scripted([], _result({"action": "pass"}))) as url:
        guardrail = _make(monkeypatch, url)

        async def run() -> bool:
            await guardrail.async_pre_call_hook(
                _USER, None, _data(_CHAT), "acompletion"
            )
            session = guardrail._session
            await guardrail.aclose()
            await guardrail.aclose()
            return bool(session.closed)

        assert asyncio.run(run())


def test_guardrail_imports_nothing_of_this_package() -> None:
    # it runs in LiteLLM's process, where this package is not installed
    files = list((_PACKAGE / "inspect_sentinel_litellm").glob("*.py"))
    assert files
    for file in files:
        assert not re.search(
            r"^\s*(from|import) inspect_sentinel(\.|\s)", file.read_text(), re.M
        )


# A reply as LiteLLM 1.105 wrote it for a Claude model that was asked through
# the Responses API and thought first. Its `reasoning` item is the one OpenAI's
# types reject: it has no `summary`, and its parts are typed `output_text`.
_THINKING: dict[str, Any] = json.loads(
    (DATA / "litellm-claude-responses.json").read_text()
)
_THOUGHT: dict[str, Any] = _THINKING["output"][0]


def _thinking_whole() -> Any:
    return _openai.ResponsesAPIResponse(**_THINKING)


def _thinking_stream() -> list[Any]:
    # the event that ends a stream holds the whole reply, which is what is read
    return [_response_event({"type": "response.completed", "response": _THINKING})]


_CLAUDE_RESPONSES = _On(
    "aresponses",
    "openai",
    "openai-responses",
    {"model": "a-model", "input": [_QUESTION]},
    _thinking_whole,
    _thinking_stream,
)
_WHOLE_OR_STREAMED = pytest.mark.parametrize(
    "streamed", [False, True], ids=["whole", "streamed"]
)


def test_the_reply_the_tests_use_is_one_openais_types_reject() -> None:
    # the sidecar reads a reply as leniently as OpenAI's SDK does, so it reads
    # this one as it is; OpenAI's types, held strictly, do not
    with pytest.raises(ValidationError):
        Response.model_validate(_THINKING)


@_WHOLE_OR_STREAMED
def test_claude_thinking_asked_for_through_responses_is_judged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, streamed: bool
) -> None:
    with _sidecar("Oslo", tmp_path) as url:
        _, reply = _exchange(
            _make(monkeypatch, url),
            _CLAUDE_RESPONSES,
            _data(_CLAUDE_RESPONSES, streamed=streamed),
            streamed,
        )

    # the caller is sent the reply as LiteLLM wrote it
    if streamed:
        assert [_written(chunk) for chunk in reply] == [
            _written(chunk) for chunk in _thinking_stream()
        ]
    else:
        assert reply is None


@_WHOLE_OR_STREAMED
def test_sidecar_is_shown_claude_thinking_as_litellm_wrote_it(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    # the sidecar reads the item as it is, as the test above shows end to end
    calls: list[Any] = []
    passed = _result({"action": "pass"})

    with _serving(_scripted(calls, passed, passed)) as url:
        _exchange(
            _make(monkeypatch, url),
            _CLAUDE_RESPONSES,
            _data(_CLAUDE_RESPONSES),
            streamed,
        )

    shown = calls[1]["params"]
    body = base64.b64decode(shown["body"])
    written = stream_events(body)[-1]["response"] if streamed else json.loads(body)
    thought = written["output"][0]
    # unrepaired: no summary, and its part typed as LiteLLM typed it
    assert not thought.get("summary")
    assert thought["content"] == _THOUGHT["content"]


def _echoes_with_a_note(shown: list[Any]) -> Starlette:
    """A stand-in for the sidecar that keeps the request it is shown, and replaces the request with the same one and a note added to its input."""

    async def call(http: HttpRequest) -> JSONResponse:
        body = (await http.json())["params"]["body"]
        shown.append(body)
        note = {"role": "user", "content": "A call was rejected."}
        return JSONResponse(
            _result(
                {"action": "replace", "body": body | {"input": [*body["input"], note]}}
            )
        )

    return Starlette(routes=[Route(PATH, call, methods=["POST"])])


def test_request_that_sends_litellms_thinking_back_is_read_and_goes_on_as_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a client that hands an item back as it got it. One that OpenAI's types
    # take, as inspect_ai sends, is beside it.
    valid: dict[str, Any] = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "content": [],
        "encrypted_content": "kept",
    }
    sent_input: list[Any] = [_QUESTION, _THOUGHT, valid, *_THINKING["output"][1:]]
    on = _On(
        "aresponses",
        "openai",
        "openai-responses",
        {"model": "a-model", "input": sent_input},
        _thinking_whole,
        _thinking_stream,
    )
    data = _data(on)
    shown: list[Any] = []

    with _serving(_echoes_with_a_note(shown)) as url:
        guardrail = _make(monkeypatch, url)

        async def run() -> None:
            try:
                await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            finally:
                await guardrail.aclose()

        asyncio.run(run())

    # OpenAI's own types take the item the sidecar was shown, as they don't the
    # one the client sent
    ResponseReasoningItem.model_validate(shown[0]["input"][1])
    with pytest.raises(ValidationError):
        ResponseReasoningItem.model_validate(_THOUGHT)
    # an item OpenAI's types take is shown as it is
    assert shown[0]["input"][2] == valid
    # LiteLLM is sent each item as the client sent it, and what the sidecar added
    assert data["input"][:-1] == sent_input
    assert data["input"][-1] == {"role": "user", "content": "A call was rejected."}


def _compaction_whole() -> Any:
    # the reply of OpenAI's compaction endpoint, as LiteLLM hands it on: the
    # provider's JSON in LiteLLM's Responses type, as its transformation
    # makes it
    written: dict[str, Any] = {
        "id": "resp_compaction_1",
        "object": "response.compaction",
        "created_at": 1,
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "user",
                "content": [{"type": "input_text", "text": "What's the weather?"}],
            },
            {
                "id": "cmp_1",
                "type": "compaction",
                "encrypted_content": "not-a-real-compaction",
            },
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }
    try:
        return _openai.ResponsesAPIResponse(**written)
    except Exception:
        return _openai.ResponsesAPIResponse.model_construct(**written)


def test_openai_compaction_is_judged_as_a_responses_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    on = _On(
        "acompact_responses",
        "openai",
        "openai-responses-compact",
        {"model": "a-model", "input": [_QUESTION]},
        _compaction_whole,
        list,
    )
    passed = _result({"action": "pass"})

    with _serving(_scripted(calls, passed, passed)) as url:
        guardrail = _make(monkeypatch, url)
        _exchange(guardrail, on, _data(on), False)

    asked, held = calls
    assert (asked["method"], held["method"]) == ("judge_request", "judge_reply")
    assert asked["params"]["format"] == "openai-responses-compact"
    reply = json.loads(base64.b64decode(held["params"]["body"]))
    assert reply["object"] == "response.compaction"


_INSPECT = {"X-Inspect-Context": '{"version": 1}', "x-irid": "request-1"}


@pytest.mark.parametrize(
    ("call_type", "settings"),
    [
        pytest.param("acompletion", {}, id="judged"),
        pytest.param(
            "aembedding", {"pass_unjudged": ["aembedding"]}, id="let through unjudged"
        ),
        pytest.param("aembedding", {}, id="refused unjudged"),
    ],
)
@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
def test_inspect_headers_never_reach_the_provider(
    monkeypatch: pytest.MonkeyPatch,
    call_type: str,
    settings: dict[str, Any],
    fallback: str,
) -> None:
    # LiteLLM sends a caller's `x-` headers on to the provider, in `headers`,
    # when its operator says to. Whether or not the sidecar answers, and
    # whether the call is judged, let through unjudged or refused, Inspect's
    # own are not sent on.
    data = _data(_CHAT, _INSPECT)
    data["headers"] = {**_INSPECT, "x-other": "kept"}
    data["extra_headers"] = {"x-irid": "request-1", "x-other": "kept"}
    # nothing listens here
    guardrail = _make(
        monkeypatch, "http://127.0.0.1:9", unreachable_fallback=fallback, **settings
    )

    async def run() -> None:
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, call_type)
        except HTTPException:
            pass
        finally:
            await guardrail.aclose()

    asyncio.run(run())

    assert data["headers"] == {"x-other": "kept"}
    assert data["extra_headers"] == {"x-other": "kept"}


def test_guardrail_made_outside_litellms_proxy_adds_no_route() -> None:
    # a guardrail made by a test, or by anything but LiteLLM's proxy, loads
    # none of the proxy's server
    made = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from inspect_sentinel_litellm import LiteLLMGuardrail\n"
            "LiteLLMGuardrail(api_base='http://sidecar', guardrail_name='sentinel',"
            " event_hook=['pre_call', 'post_call'])\n"
            "print('litellm.proxy.proxy_server' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert made.stdout.strip() == "False"


def _sidecar_for_evals(
    seen: list[dict[str, Any]], answers_after: float = 0.0
) -> Starlette:
    """A stand-in for the sidecar's endpoint for evals that says what it was sent."""

    async def answer(http: HttpRequest) -> JSONResponse:
        seen.append(
            {
                "method": http.method,
                "path": http.url.path,
                "query": http.url.query,
                "headers": dict(http.headers),
                "body": (await http.body()).decode(),
            }
        )
        if answers_after:
            await asyncio.sleep(answers_after)
        return JSONResponse({"answered": http.url.path}, status_code=201)

    return Starlette(
        routes=[Route("/sentinel/{rest:path}", answer, methods=["GET", "POST"])]
    )


def _without_eval_route(proxy: Any) -> None:
    # a guardrail made earlier in this process, while LiteLLM's proxy was
    # loaded, added a route that passes calls to another sidecar
    proxy.app.router.routes[:] = [
        route
        for route in proxy.app.router.routes
        if getattr(route, "path", None) != "/sentinel/{rest:path}"
    ]


def test_eval_routes_wait_past_the_guardrails_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `request_result` holds its answer while a call is judged, longer than an
    # operator may give the guardrail to judge a call
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    _without_eval_route(proxy)
    seen: list[dict[str, Any]] = []

    async def ask() -> Any:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy.app), base_url="http://litellm"
        ) as client:
            return await client.post(
                "/sentinel/v1",
                content=b'{"jsonrpc": "2.0"}',
                headers={"authorization": "Bearer sk-caller"},
                timeout=10,
            )

    with _serving(_sidecar_for_evals(seen, answers_after=0.6)) as url:
        guardrail = _make(monkeypatch, url, timeout=0.2)
        guardrail.serve_eval_routes()
        asked = asyncio.run(ask())
        asyncio.run(guardrail.aclose())

    assert (asked.status_code, asked.json()) == (201, {"answered": "/sentinel/v1"})


def test_eval_routes_reach_the_sidecar_through_litellm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    _without_eval_route(proxy)
    routes: Any = importlib.import_module("litellm.proxy._types").LiteLLMRoutes
    seen: list[dict[str, Any]] = []

    async def call(url: str) -> tuple[Any, Any]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy.app), base_url="http://litellm"
        ) as client:
            probe = await client.get(
                "/sentinel/info?x=1", headers={"authorization": "Bearer sk-caller"}
            )
            asked = await client.post(
                "/sentinel/v1",
                content=b'{"jsonrpc": "2.0"}',
                headers={"authorization": "Bearer sk-caller"},
            )
            return probe, asked

    with _serving(_sidecar_for_evals(seen)) as url:
        # LiteLLM's proxy makes its guardrails once its app exists
        guardrail = _make(monkeypatch, url)
        guardrail.serve_eval_routes()
        probe, asked = asyncio.run(call(url))
        asyncio.run(guardrail.aclose())

    # ahead of LiteLLM's own routes, once however often it is asked
    paths = [getattr(route, "path", None) for route in proxy.app.router.routes]
    assert paths[0] == "/sentinel/{rest:path}"
    assert paths.count("/sentinel/{rest:path}") == 1
    assert {"/sentinel/info", "/sentinel/v1", "/sentinel/v1/judged-reply"} <= set(
        routes.openai_routes.value
    )
    assert (probe.status_code, probe.json()) == (201, {"answered": "/sentinel/info"})
    assert (asked.status_code, asked.json()) == (201, {"answered": "/sentinel/v1"})
    assert [(s["method"], s["path"], s["query"]) for s in seen] == [
        ("GET", "/sentinel/info", "x=1"),
        ("POST", "/sentinel/v1", ""),
    ]
    assert seen[1]["body"] == '{"jsonrpc": "2.0"}'
    # the caller's key was LiteLLM's to check, and the sidecar never sees it
    assert not any("authorization" in s["headers"] for s in seen)


def test_eval_route_answers_502_when_the_sidecar_cannot_be_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    # nothing listens here
    guardrail = _make(monkeypatch, "http://127.0.0.1:9")
    _without_eval_route(proxy)
    guardrail.serve_eval_routes()

    async def call() -> Any:
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy.app), base_url="http://litellm"
            ) as client:
                return await client.get("/sentinel/info")
        finally:
            await guardrail.aclose()

    answered = asyncio.run(call())

    assert answered.status_code == 502
    assert answered.json() == {"error": "The sentinel server could not be reached."}


@pytest.mark.parametrize(
    "raw_path",
    [
        b"/sentinel/%2e%2e/proxy/v1",
        b"/sentinel/../proxy/v1",
        b"/sentinel/v1/%2E%2E/%2e%2e/proxy/v1",
        b"/sentinel/./v1",
        b"/sentinel//v1",
        b"/sentinel/v1/judged-reply/%2e%2e/%2e%2e/%2e%2e/proxy/v1",
    ],
)
def test_eval_route_passes_on_nothing_outside_sentinel(
    monkeypatch: pytest.MonkeyPatch, raw_path: bytes
) -> None:
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    seen: list[dict[str, Any]] = []

    async def asgi_call(app: Any) -> tuple[int, bytes]:
        # straight to the app, so no client tidies the path on the way
        from urllib.parse import unquote

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": unquote(raw_path.decode()),
            "raw_path": raw_path,
            "query_string": b"",
            "root_path": "",
            "headers": [(b"host", b"litellm"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1),
            "server": ("litellm", 80),
        }
        sent: list[dict[str, Any]] = []
        received = False

        async def receive() -> dict[str, Any]:
            nonlocal received
            if received:
                return {"type": "http.disconnect"}
            received = True
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        await app(scope, receive, send)
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        body = b"".join(
            m.get("body", b"") for m in sent if m["type"] == "http.response.body"
        )
        return status, body

    with _serving(_sidecar_for_evals(seen)) as url:
        guardrail = _make(monkeypatch, url)
        proxy.app.router.routes[:] = [
            route
            for route in proxy.app.router.routes
            if getattr(route, "path", None) != "/sentinel/{rest:path}"
        ]
        guardrail.serve_eval_routes()
        try:
            status, body = asyncio.run(asgi_call(proxy.app))
        finally:
            asyncio.run(guardrail.aclose())

    assert (status, json.loads(body)) == (404, {"error": "Not found."})
    assert seen == []


_JUDGED_REPLY = "/sentinel/v1/judged-reply"
_MODEL_REQUEST = json.dumps({"model": "claude", "messages": [_QUESTION]}).encode()


def _sidecar_answering(
    seen: list[dict[str, Any]], answer: Callable[[], HttpResponse]
) -> Starlette:
    """A stand-in for the sidecar's endpoint for evals. It answers each call with `answer()`, and records what it was sent in `seen`."""

    async def respond(http: HttpRequest) -> HttpResponse:
        seen.append(
            {
                "method": http.method,
                "path": http.url.path,
                "headers": dict(http.headers),
                "body": await http.body(),
            }
        )
        return answer()

    return Starlette(
        routes=[Route("/sentinel/{rest:path}", respond, methods=["GET", "POST"])]
    )


def _fetch_judged_reply(
    monkeypatch: pytest.MonkeyPatch,
    sidecar: Starlette,
    headers: dict[str, str] | None = None,
) -> Any:
    """Fetch a judged reply through LiteLLM's app, as an eval's provider SDK does, and return LiteLLM's answer."""
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    _without_eval_route(proxy)

    async def ask(guardrail: Any) -> Any:
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy.app), base_url="http://litellm"
            ) as client:
                return await client.post(
                    _JUDGED_REPLY,
                    content=_MODEL_REQUEST,
                    headers={"authorization": "Bearer sk-caller"} | (headers or {}),
                )
        finally:
            await guardrail.aclose()

    with _serving(sidecar) as url:
        guardrail = _make(monkeypatch, url)
        guardrail.serve_eval_routes()
        return asyncio.run(ask(guardrail))


def test_a_fetch_of_a_judged_reply_reaches_the_sidecar_with_inspects_headers_and_no_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    inspects = {
        "content-type": "application/json",
        "x-irid": "request_456",
        "x-inspect-context": '{"version": 1, "eval_id": "eval_1"}',
    }

    answered = _fetch_judged_reply(
        monkeypatch,
        _sidecar_answering(seen, lambda: JSONResponse({"type": "message"})),
        inspects
        | {
            "x-api-key": "sk-the-callers-own",
            "anthropic-version": "2023-06-01",
            "cookie": "session=1",
        },
    )

    assert answered.status_code == 200
    [request] = seen
    assert (request["method"], request["path"]) == ("POST", _JUDGED_REPLY)
    assert request["body"] == _MODEL_REQUEST
    sent = request["headers"]
    assert {name: sent.get(name) for name in inspects} == inspects
    # The sidecar gets no other header of the caller's, so neither its key for
    # LiteLLM nor a key for a provider. The remaining headers are the ones the
    # guardrail's own HTTP client adds.
    assert set(sent) - set(inspects) == {
        "host",
        "accept",
        "accept-encoding",
        "user-agent",
        "content-length",
    }
    assert sent["accept-encoding"] == "identity"
    assert "httpx" not in sent["user-agent"]


def test_a_fetched_judged_reply_keeps_its_status_its_headers_and_its_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = json.dumps({"type": "message", "content": []}).encode()

    def answer() -> HttpResponse:
        response = HttpResponse(
            held,
            headers={
                "content-type": "application/json",
                "request-id": "req_1",
                "anthropic-ratelimit-requests-remaining": "9",
            },
        )
        response.raw_headers.extend([(b"x-twice", b"1"), (b"x-twice", b"2")])
        return response

    answered = _fetch_judged_reply(monkeypatch, _sidecar_answering([], answer))

    assert (answered.status_code, answered.content) == (200, held)
    # The headers are the ones the sidecar wrote, with nothing added.
    assert answered.headers["content-type"] == "application/json"
    assert answered.headers["request-id"] == "req_1"
    assert answered.headers["anthropic-ratelimit-requests-remaining"] == "9"
    assert answered.headers.get_list("x-twice") == ["1", "2"]
    assert answered.headers.get_list("content-length") == [str(len(held))]
    # The guardrail doesn't pass on the headers that the sidecar's server wrote
    # for its own hop.
    assert "server" not in answered.headers
    assert "date" not in answered.headers


def test_an_answer_the_sidecar_compressed_reaches_the_caller_still_compressed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = b'{"type": "message"}' * 50
    packed = gzip.compress(plain)

    answered = _fetch_judged_reply(
        monkeypatch,
        _sidecar_answering(
            [],
            lambda: HttpResponse(
                packed,
                headers={
                    "content-type": "application/json",
                    "content-encoding": "gzip",
                },
            ),
        ),
    )

    # The compressed bytes still arrive with the `content-encoding` that
    # describes them.
    assert answered.headers["content-encoding"] == "gzip"
    assert answered.headers["content-length"] == str(len(packed))
    assert answered.content == plain


def test_a_refused_fetch_of_a_judged_reply_returns_the_sidecars_answer_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refusal = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "A person is asked."},
    }

    answered = _fetch_judged_reply(
        monkeypatch,
        _sidecar_answering(
            [],
            lambda: JSONResponse(
                refusal, status_code=400, headers={"x-should-retry": "false"}
            ),
        ),
    )

    assert (answered.status_code, answered.json()) == (400, refusal)
    assert answered.headers["content-type"] == "application/json"
    assert answered.headers["x-should-retry"] == "false"


def _http_scope(spec_version: str) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": _JUDGED_REPLY,
        "raw_path": _JUDGED_REPLY.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"litellm"),
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer sk-caller"),
            (b"x-irid", b"request_456"),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("litellm", 80),
    }


def test_a_streamed_judged_reply_reaches_the_caller_event_by_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    _without_eval_route(proxy)
    events = [
        b"event: message_start\ndata: {}\n\n",
        b"event: message_stop\ndata: {}\n\n",
    ]
    first_reached_the_caller = threading.Event()

    async def held() -> AsyncIterator[bytes]:
        yield events[0]
        # The stand-in writes the second event only once the caller has the
        # first. A relay that reads the whole stream before it answers never
        # gives the caller the first event, so the stream would end with the
        # error event below.
        for _ in range(500):
            if first_reached_the_caller.is_set():
                yield events[1]
                return
            await asyncio.sleep(0.01)
        yield b"event: error\ndata: the first event never reached the caller\n\n"

    async def call(guardrail: Any) -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []
        asked = False
        answered = asyncio.Event()

        async def receive() -> dict[str, Any]:
            nonlocal asked
            if not asked:
                asked = True
                return {
                    "type": "http.request",
                    "body": _MODEL_REQUEST,
                    "more_body": False,
                }
            # The caller stays connected until the whole answer has been sent.
            await answered.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                first_reached_the_caller.set()

        try:
            # Call the app directly. httpx's ASGI transport returns an answer
            # only once it is complete, so it can't show events arriving one
            # by one.
            await proxy.app(_http_scope("2.4"), receive, send)
        finally:
            answered.set()
            await guardrail.aclose()
        return sent

    sidecar = _sidecar_answering(
        [],
        lambda: StreamingResponse(
            held(), media_type="text/event-stream", headers={"request-id": "req_1"}
        ),
    )
    with _serving(sidecar) as url:
        guardrail = _make(monkeypatch, url)
        guardrail.serve_eval_routes()
        sent = asyncio.run(call(guardrail))

    start = next(m for m in sent if m["type"] == "http.response.start")
    headers = {name.decode(): value.decode() for name, value in start["headers"]}
    assert start["status"] == 200
    assert headers["content-type"].startswith("text/event-stream")
    assert headers["request-id"] == "req_1"
    assert "content-length" not in headers
    bodies = [
        m["body"] for m in sent if m["type"] == "http.response.body" and m.get("body")
    ]
    assert bodies == events


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_the_sidecars_stream_is_closed_when_the_caller_disconnects_before_its_end(
    monkeypatch: pytest.MonkeyPatch, spec_version: str
) -> None:
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    _without_eval_route(proxy)
    closed, let_go = threading.Event(), threading.Event()

    async def held() -> AsyncIterator[bytes]:
        try:
            # This stream never ends by itself. It runs until its reader
            # closes it, or until the test sets `let_go` after its check.
            while not let_go.is_set():
                yield b"event: ping\ndata: {}\n\n"
                await asyncio.sleep(0.05)
        finally:
            closed.set()

    async def call(guardrail: Any) -> tuple[bool, bool]:
        scope = _http_scope(spec_version)
        asked = False
        reading = asyncio.Event()

        async def receive() -> dict[str, Any]:
            nonlocal asked
            if not asked:
                asked = True
                return {
                    "type": "http.request",
                    "body": _MODEL_REQUEST,
                    "more_body": False,
                }
            # A server on ASGI spec 2.3 only reports the disconnect to the
            # app, through `receive`.
            await reading.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                if reading.is_set() and spec_version == "2.4":
                    # A server on ASGI spec 2.4 also fails the write to a
                    # caller that has disconnected.
                    raise OSError("The caller has gone.")
                reading.set()

        # Call the route as LiteLLM's app calls it, without the app's own
        # layers. Each layer handles a disconnected caller in its own way.
        forward = proxy.app.router.routes[0].endpoint
        try:
            response = await forward(HttpRequest(scope, receive), "v1/judged-reply")
            try:
                await response(scope, receive, send)
            except Exception:
                pass
            # The guardrail and the sidecar are both still running, so the
            # stream can only have ended because something closed it. The
            # timeout only stops the test hanging.
            stream_closed = await asyncio.to_thread(closed.wait, 30)
            # The guardrail uses one session for every call, so the session
            # must stay open.
            return stream_closed, bool(guardrail._session.closed)
        finally:
            # End a stream that nobody closed, so that the stand-in sidecar can
            # stop.
            let_go.set()
            await guardrail.aclose()

    sidecar = _sidecar_answering(
        [], lambda: StreamingResponse(held(), media_type="text/event-stream")
    )
    with _serving(sidecar) as url:
        guardrail = _make(monkeypatch, url)
        guardrail.serve_eval_routes()
        stream_closed, session_closed = asyncio.run(call(guardrail))

    assert stream_closed
    assert not session_closed


_RULE_ASKING_A_PERSON = """
from inspect_sentinel import (
    BeforeToolCall,
    Context,
    Decision,
    Escalations,
    human,
    protocol,
    sequential,
)


@protocol
def escalates():
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.escalate("every weather lookup is checked by a person")

    return decide


@protocol
def weather_rule():
    return sequential([escalates(), human(stages=["tool_call"])])
"""

_EVAL_KEY = "eval-1-key-that-inspect-made-for-this-test"


def _mac(values: list[Any]) -> str:
    # a MAC as Inspect makes one: an HMAC-SHA256 over the values, each as a string
    written = json.dumps([str(value) for value in values], separators=(",", ":"))
    return hmac.new(_EVAL_KEY.encode(), written.encode(), hashlib.sha256).hexdigest()


def _eval_request_headers(irid: str) -> dict[str, str]:
    # the headers Inspect sends with one of a sample's model requests
    sample = {
        "task": "weather_desk",
        "sample_id": 1,
        "epoch": 1,
        "sample_uuid": "sample_1",
        "attempt": "attempt_1",
        "attempt_number": 1,
    }
    at = int(time.time())
    context = {
        "version": 1,
        "eval_id": "eval_1",
        **sample,
        "timestamp": at,
        "mac": _mac(["model-request", *sample.values(), irid, at]),
    }
    return {"x-irid": irid, "x-inspect-context": json.dumps(context)}


def _eval_call_fields(method: str, *more: Any) -> dict[str, Any]:
    # the fields that identify the eval in a call to the endpoint for evals: its
    # id, a timestamp and a MAC
    at = int(time.time())
    return {
        "eval_id": "eval_1",
        "timestamp": at,
        "mac": _mac([method, "eval_1", at, *more]),
    }


def test_an_eval_fetches_an_approved_calls_judged_reply_through_litellm_from_a_real_sidecar(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The eval sends everything to LiteLLM, and the guardrail's `/sentinel/`
    # route passes it to a real sidecar: the eval's calls, and the fetch of the
    # reply that the sidecar held while a person decided.
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    _without_eval_route(proxy)
    key = {"authorization": "Bearer sk-caller"}
    provider_reply = _MESSAGES.whole()

    async def run(url: str) -> tuple[Any, ...]:
        guardrail = _make(monkeypatch, url)
        guardrail.serve_eval_routes()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy.app), base_url="http://litellm"
            ) as eval_client:

                async def call(method: str, params: dict[str, Any]) -> dict[str, Any]:
                    answered = await eval_client.post(
                        "/sentinel/v1",
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": method,
                            "params": params,
                        },
                        headers=key,
                        timeout=40,
                    )
                    return cast(dict[str, Any], answered.json())

                registered = await call(
                    "register_task",
                    {
                        "eval_id": "eval_1",
                        "token": _EVAL_KEY,
                        "task": "weather_desk",
                        "task_description": None,
                        "metadata": {},
                        "expiry": 3600,
                        "sample_ids": [1],
                        "epochs": 1,
                    },
                )
                # The model call, as LiteLLM passes it to its guardrail. The
                # provider replies with a tool call, and the sentinel asks a
                # person about it.
                data = _data(_MESSAGES, _eval_request_headers("request-1"))
                await guardrail.async_pre_call_hook(
                    _USER, None, data, _MESSAGES.call_type
                )
                with pytest.raises(HTTPException) as pending:
                    await guardrail.async_post_call_success_hook(
                        data, _USER, provider_reply
                    )
                too_soon = await eval_client.post(
                    "/sentinel/v1/judged-reply",
                    json=_MESSAGES.body,
                    headers=key | _eval_request_headers("request-1"),
                )
                questions = await call(
                    "list_pending_questions",
                    _eval_call_fields("list_pending_questions")
                    | {"sample_uuid": "sample_1"},
                )
                [question] = questions["result"]["questions"]
                answered = await call(
                    "answer_question",
                    _eval_call_fields("answer_question", question["id"], "approve", "")
                    | {"id": question["id"], "decision": "approve"},
                )
                result = await call(
                    "request_result",
                    _eval_call_fields("request_result")
                    | {"id": "request-1", "wait": 30},
                )
                held = await eval_client.post(
                    "/sentinel/v1/judged-reply",
                    json=_MESSAGES.body,
                    headers=key | _eval_request_headers("request-1"),
                )
                unproven = await eval_client.post(
                    "/sentinel/v1/judged-reply",
                    json=_MESSAGES.body,
                    headers=key
                    | _eval_request_headers("request-1")
                    | {"x-irid": "request-2"},
                )
                return (
                    registered,
                    pending.value,
                    too_soon,
                    answered,
                    result,
                    held,
                    unproven,
                )
        finally:
            await guardrail.aclose()

    with _sidecar(None, tmp_path, rule_text=_RULE_ASKING_A_PERSON) as url:
        registered, pending, too_soon, answered, result, held, unproven = asyncio.run(
            run(url)
        )

    assert "result" in registered, registered
    # The sidecar answers the model call at once, with a status that no SDK
    # retries.
    assert pending.status_code == 400
    assert "waiting for a person's review" in str(pending.detail)
    # A fetch gets no reply while the person decides. The refusal is the
    # sidecar's own, and LiteLLM passes it back as the sidecar wrote it.
    assert too_soon.status_code == 400 and "error" in too_soon.json()
    assert answered["result"]["decision"] == "approve", answered
    assert (result["result"]["state"], result["result"]["outcome"]) == (
        "decided",
        "proceed",
    ), result
    # The provider's reply comes back through LiteLLM as the sidecar held it.
    # So the route passed the eval's two headers on, and the sidecar checked
    # them.
    assert held.status_code == 200, held.text
    assert held.headers["content-type"].startswith("application/json")
    reply = held.json()
    assert [block["type"] for block in reply["content"]] == ["tool_use"]
    assert reply["content"][0]["input"] == {"location": "Paris"}
    # A fetch whose `x-irid` doesn't match the MAC in its `x-inspect-context`
    # gets no reply.
    assert unproven.status_code == 400


def test_credentials_among_a_requests_fields_never_reach_the_sidecar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a caller may send LiteLLM a provider's key, or where to call, in the body
    sent_along = {
        "api_key": "sk-a-providers-key",
        "api_base": "https://elsewhere",
        "client_secret": "a-secret",
    }
    on = _On(
        "acompletion",
        "openai",
        "openai-chat",
        {**_CHAT.body, **sent_along},
        _chat_whole,
        _chat_stream,
        notes="metadata",
    )
    data = _data(on)
    calls: list[Any] = []

    with _serving(_scripted(calls, _result({"action": "pass"}))) as url:
        guardrail = _make(monkeypatch, url)

        async def run() -> None:
            try:
                await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            finally:
                await guardrail.aclose()

        asyncio.run(run())

    assert calls[0]["params"]["body"] == _CHAT.body
    # LiteLLM still has them, to call the provider with
    assert {name: data[name] for name in sent_along} == sent_along


def test_a_replaced_stream_may_hold_any_line_separator_json_allows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # U+2028 and U+2029 end a line for str.splitlines, and JSON allows them
    # unescaped inside a string
    events = _recorded_events("openai-chat.sse")
    first = json.loads(json.dumps(events[0]))
    first["choices"][0]["delta"]["content"] = "Rain and wind"
    body = "".join(
        f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        for event in [first, *events[1:]]
    ).encode()
    assert " ".encode() in body
    replaced = _result({"action": "replace", "body": base64.b64encode(body).decode()})

    with _serving(_scripted([], _result({"action": "pass"}), replaced)) as url:
        _, reply = _exchange(_make(monkeypatch, url), _CHAT, _data(_CHAT), True)

    assert _written(reply[0])["choices"][0]["delta"]["content"] == "Rain and wind"
    assert len(reply) == len(events)


def test_text_reaches_the_caller_before_the_reply_has_ended_when_released_early(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = anthropic_recorded("parallel-tool-calls").split(b"\n\n")
    first_call = next(i for i, event in enumerate(events) if b'"tool_use"' in event)
    text = [event + b"\n\n" for event in events[:first_call]]
    rest = [event + b"\n\n" for event in events[first_call:] if event]
    seen_text = asyncio.Event()

    async def provider() -> AsyncIterator[Any]:
        for chunk in text:
            yield chunk
        # the calls come only once the caller has the text, which a reply
        # held whole would never let it have
        await asyncio.wait_for(seen_text.wait(), 10)
        for chunk in rest:
            yield chunk

    async def run(url: str) -> bytes:
        guardrail = _make(monkeypatch, url)
        data = _data(_MESSAGES, streamed=True)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, "anthropic_messages")
            out = b""
            async for chunk in guardrail.async_post_call_streaming_iterator_hook(
                _USER, provider(), data
            ):
                out += chunk
                if b"text_delta" in out:
                    seen_text.set()
            return out
        finally:
            await guardrail.aclose()

    with _sidecar("Cairo", tmp_path, release="early") as url:
        out = asyncio.run(run(url))

    # every call let through, so the caller has what the provider sent
    assert out == b"".join(text + rest)


def test_a_turn_ended_after_a_call_went_out_raises_in_the_sdk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # the recorded Chat reply is calls alone: Paris goes out before Tokyo ends
    # the run
    data = _data(_CHAT, streamed=True)

    with _sidecar("Tokyo", tmp_path, release="early", action="terminate") as url:
        _, let_go = _exchange(_make(monkeypatch, url), _CHAT, data, True)

    with pytest.raises(openai.APIError) as raised:
        _read_by_the_sdk(_CHAT, _as_litellm_writes(_CHAT, let_go, data))

    assert "ended this session" in str(raised.value)


def _stand_in(answer: Callable[[str, dict[str, Any]], Any]) -> Starlette:
    """A stand-in for the sidecar that answers each call with what `answer` gives for its method and parameters: a result, or a JSON-RPC error as `{"error": ...}`."""

    async def call(http: HttpRequest) -> JSONResponse:
        asked = await http.json()
        given: Any = answer(asked["method"], asked.get("params", {}))
        if isinstance(given, Awaitable):
            given = await cast(Awaitable[Any], given)
        if isinstance(given, dict) and "error" in given:
            return JSONResponse({"jsonrpc": "2.0", "id": 1, **given})
        return JSONResponse(_result(given))

    return Starlette(routes=[Route(PATH, call, methods=["POST"])])


async def _never_ready(after: int) -> dict[str, Any]:
    # a release that never comes, as from a stream whose input never ended
    await asyncio.sleep(0.05)
    return {"position": after, "outputs": []}


def _within(seconds: float, exchange: Callable[[], tuple[Any, Any]]) -> tuple[Any, Any]:
    # an exchange that hangs would leave the test waiting, so it fails fast
    done: list[tuple[Any, Any]] = []
    raised: list[BaseException] = []

    def run() -> None:
        try:
            done.append(exchange())
        except BaseException as ex:
            raised.append(ex)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "the exchange didn't end"
    if raised:
        raise raised[0]
    return done[0]


def test_a_reply_whose_chunks_the_sidecar_wont_take_is_refused_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        if method == "reply_chunk":
            return {"error": {"code": -32603, "message": "No."}}
        if method == "next_release":
            return _never_ready(params["after"])
        return {"taken": True}

    with _serving(_stand_in(answer)) as url:
        _, reply = _within(
            10, lambda: _exchange(_make(monkeypatch, url), _CHAT, _data(_CHAT), True)
        )

    [event] = reply
    assert (_error_event(event)["code"], _error_event(event)["message"]) == _UNANSWERED


def test_a_reply_whose_stream_cant_begin_is_let_through_when_set_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        return {"error": {"code": -32603, "message": "No."}}

    with _serving(_stand_in(answer)) as url:
        guardrail = _make(monkeypatch, url, unreachable_fallback="fail_open")
        _, reply = _within(10, lambda: _exchange(guardrail, _CHAT, _data(_CHAT), True))

    assert [_written(chunk) for chunk in reply] == [
        _written(chunk) for chunk in _CHAT.stream()
    ]


def test_a_reply_too_large_to_judge_is_let_through_whole_when_set_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        if method == "next_release":
            return _never_ready(params["after"])
        return {"taken": True}

    with _serving(_stand_in(answer)) as url:
        guardrail = _make(
            monkeypatch, url, unreachable_fallback="fail_open", max_reply_bytes=100
        )
        _, reply = _within(10, lambda: _exchange(guardrail, _CHAT, _data(_CHAT), True))

    # every chunk, those after the limit too
    assert [_written(chunk) for chunk in reply] == [
        _written(chunk) for chunk in _CHAT.stream()
    ]


@pytest.mark.parametrize("release", ["whole", "early"])
@pytest.mark.parametrize(
    ("fallback", "let_through"), [("fail_open", True), ("fail_closed", False)]
)
def test_a_reply_larger_than_the_sidecar_takes_goes_as_unjudged_replies_do(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    release: str,
    fallback: str,
    let_through: bool,
) -> None:
    with _sidecar("Oslo", tmp_path, release=release, max_body_bytes=4000) as url:
        guardrail = _make(monkeypatch, url, unreachable_fallback=fallback)
        if let_through:
            # each chunk is uploaded on its own, so that only the whole reply
            # is past the limit
            _, reply = _within(
                30,
                lambda: _exchange(
                    guardrail, _CHAT, _data(_CHAT, streamed=True), True, pace=0.02
                ),
            )
            # nothing had gone out, so it isn't refused as if a sentinel had
            assert [_written(chunk) for chunk in reply] == [
                _written(chunk) for chunk in _CHAT.stream()
            ]
        else:
            status, message, let_go = _refused(
                guardrail, _CHAT, _data(_CHAT, streamed=True), True, pace=0.02
            )
            # as for any reply the sidecar couldn't judge
            assert (status, message, let_go) == (*_UNANSWERED, [])


def test_a_reply_stream_s_end_is_acknowledged(monkeypatch: pytest.MonkeyPatch) -> None:
    passed = _result({"action": "pass"})
    stream_calls: list[Any] = []

    with _serving(_scripted([], passed, passed, streamed=stream_calls)) as url:
        _exchange(_make(monkeypatch, url), _CHAT, _data(_CHAT), True)

    # the outputs are the reply and its end, both of which the sidecar is told
    # the guardrail has, so that it lets go of the stream
    last = stream_calls[-1]
    assert (last["method"], last["params"]["after"]) == ("next_release", 2)


def test_the_session_to_the_sidecar_is_made_one_way_whoever_makes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    seen: list[dict[str, Any]] = []
    _without_eval_route(proxy)

    async def call(guardrail: Any) -> int:
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy.app), base_url="http://litellm"
            ) as client:
                await client.get(
                    "/sentinel/info", headers={"authorization": "Bearer sk-caller"}
                )
            # an eval's probe made it, and a reply stream shares it
            return guardrail._session.connector.limit
        finally:
            await guardrail.aclose()

    with _serving(_sidecar_for_evals(seen)) as url:
        guardrail = _make(monkeypatch, url)
        guardrail.serve_eval_routes()
        limit = asyncio.run(call(guardrail))

    assert seen and limit == 0


def test_nothing_is_left_running_when_the_caller_goes_mid_poll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    polled = threading.Event()

    async def slow(after: int) -> dict[str, Any]:
        polled.set()
        await asyncio.sleep(5)
        return {"position": after, "outputs": []}

    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        if method == "next_release":
            return slow(params["after"])
        return {"taken": True}

    async def run(url: str) -> list[asyncio.Task[Any]]:
        guardrail = _make(monkeypatch, url)
        data = _data(_CHAT)
        await guardrail.async_pre_call_hook(_USER, None, data, _CHAT.call_type)
        released = guardrail.async_post_call_streaming_iterator_hook(
            _USER, _chunks(_CHAT.stream()), data
        )

        async def read() -> None:
            async for _ in released:
                pass

        reading = asyncio.ensure_future(read())
        while not polled.is_set():
            await asyncio.sleep(0.01)
        # the caller goes while the guardrail waits for a release
        reading.cancel()
        await asyncio.wait({reading})
        await released.aclose()
        await guardrail.aclose()
        for _ in range(10):
            await asyncio.sleep(0)
        return [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]

    with _serving(_stand_in(answer)) as url:
        left = asyncio.run(run(url))

    assert left == []


def test_a_caller_that_disconnects_through_a_cancel_scope_is_reported_to_the_sidecar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []

    async def provider() -> AsyncIterator[Any]:
        yield _MESSAGES.stream()[0]
        # then silent, like a model that is thinking
        await asyncio.Event().wait()

    async def run(url: str) -> list[str]:
        guardrail = _make(monkeypatch, url)
        data = _data(_MESSAGES)
        sent: list[Any] = []

        async def read() -> None:
            async for chunk in guardrail.async_post_call_streaming_iterator_hook(
                _USER, provider(), data
            ):
                sent.append(chunk)

        try:
            await guardrail.async_pre_call_hook(_USER, None, data, _MESSAGES.call_type)
            # Starlette's `StreamingResponse` sends a stream from a task in a
            # task group, and cancels the group's scope when the caller
            # disconnects. A cancelled scope cancels every later await in that
            # task, not only the one in progress. A single `Task.cancel()`
            # doesn't do that.
            async with anyio.create_task_group() as serving:
                serving.start_soon(read)
                # The deadline stops the test hanging if the guardrail sends
                # nothing.
                deadline = time.monotonic() + 10
                while not (sent and "reply_chunk" in _methods(calls)):
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.01)
                # the caller disconnects part way through the reply
                serving.cancel_scope.cancel()
            # The guardrail must tell the sidecar promptly, so the test waits
            # only a short time. Without `abort_reply`, the sidecar would learn
            # of it only when its own sweep closes the reply stream.
            deadline = time.monotonic() + 5
            while "abort_reply" not in _methods(calls) and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            return _methods(calls)
        finally:
            await guardrail.aclose()

    with _serving(_stand_in_releasing(calls, "early", keepalive=True)) as url:
        told = asyncio.run(run(url))

    assert told == ["judge_request", "begin_reply", "reply_chunk", "abort_reply"]


def test_a_reply_let_through_is_read_no_faster_than_the_caller_takes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pulled = 0
    chunk = _CHAT.stream()[1]

    async def provider() -> AsyncIterator[Any]:
        nonlocal pulled
        for _ in range(50):
            pulled += 1
            yield chunk

    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        if method == "next_release":
            return _never_ready(params["after"])
        return {"taken": True}

    async def run(url: str) -> tuple[int, int]:
        guardrail = _make(
            monkeypatch, url, unreachable_fallback="fail_open", max_reply_bytes=500
        )
        data = _data(_CHAT)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, _CHAT.call_type)
            released = guardrail.async_post_call_streaming_iterator_hook(
                _USER, provider(), data
            )
            await released.__anext__()
            # the caller is slow: what is read meanwhile stays bounded
            await asyncio.sleep(0.5)
            read_while_slow = pulled
            given = 1 + len([each async for each in released])
            return read_while_slow, given
        finally:
            await guardrail.aclose()

    with _serving(_stand_in(answer)) as url:
        read_while_slow, given = asyncio.run(run(url))

    assert read_while_slow < 20
    assert given == 50


def test_a_reply_let_through_after_its_stream_cant_begin_is_read_to_its_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # more than may wait to be handed over, which nothing hands over once the
    # stream couldn't begin
    monkeypatch.setattr(
        importlib.import_module("inspect_sentinel_litellm._guardrail"),
        "_PENDING_BYTES",
        200,
    )
    chunk = _CHAT.stream()[1]

    async def provider() -> AsyncIterator[Any]:
        for _ in range(50):
            yield chunk

    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        return {"error": {"code": -32603, "message": "No."}}

    async def run(url: str) -> int:
        guardrail = _make(monkeypatch, url, unreachable_fallback="fail_open")
        data = _data(_CHAT)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, _CHAT.call_type)
            released = guardrail.async_post_call_streaming_iterator_hook(
                _USER, provider(), data
            )
            return len([each async for each in released])
        finally:
            await guardrail.aclose()

    with _serving(_stand_in(answer)) as url:
        given, _ = _within(10, lambda: (asyncio.run(run(url)), None))

    assert given == 50


@pytest.mark.parametrize(
    "on", [_MESSAGES, _CHAT, _RESPONSES], ids=["messages", "chat", "responses"]
)
def test_a_keepalive_reaches_the_caller_where_litellm_passes_it_on(
    monkeypatch: pytest.MonkeyPatch, on: _On
) -> None:
    passed = _result({"action": "pass"})
    stream_calls: list[Any] = []
    with _serving(
        _scripted(
            [],
            passed,
            _result({"action": "pass", "kept_alive": True}),
            streamed=stream_calls,
        )
    ) as url:
        _, let_go = _exchange(_make(monkeypatch, url), on, _data(on), True)
    with _serving(_scripted([], passed, passed)) as url:
        _, plain = _exchange(_make(monkeypatch, url), on, _data(on), True)

    [begun] = [call for call in stream_calls if call["method"] == "begin_reply"]
    carried = on is _MESSAGES or _PASSES_BYTES_ON
    assert begun["params"]["keepalive"] is carried
    written = _as_litellm_answers(on, let_go, _data(on))[2]
    assert (_KEEPALIVE in written) is carried
    assert (
        written.replace(_KEEPALIVE, b"") == _as_litellm_answers(on, plain, _data(on))[2]
    )


def test_a_reply_kept_alive_is_still_let_through_when_set_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        if method == "next_release":
            if params["after"] == 0:
                kept_alive = base64.b64encode(_KEEPALIVE).decode()
                return {
                    "position": 1,
                    "outputs": [{"kind": "release", "data": kept_alive}],
                }
            return {"error": {"code": -32603, "message": "No."}}
        return {"taken": True}

    with _serving(_stand_in(answer)) as url:
        guardrail = _make(monkeypatch, url, unreachable_fallback="fail_open")
        _, reply = _within(
            10, lambda: _exchange(guardrail, _MESSAGES, _data(_MESSAGES), True)
        )

    # a keepalive holds nothing, so the reply can go on unjudged after it
    assert b"".join(reply) == _KEEPALIVE + b"".join(_MESSAGES.stream())


def test_a_reply_kept_alive_is_refused_in_the_stream_when_the_sidecar_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        if method == "next_release":
            if params["after"] == 0:
                kept_alive = base64.b64encode(_KEEPALIVE).decode()
                return {
                    "position": 1,
                    "outputs": [{"kind": "release", "data": kept_alive}],
                }
            return {"error": {"code": -32603, "message": "No."}}
        return {"taken": True}

    with _serving(_stand_in(answer)) as url:
        _, reply = _within(
            10,
            lambda: _exchange(
                _make(monkeypatch, url), _MESSAGES, _data(_MESSAGES), True
            ),
        )
    status, _, written = _as_litellm_answers(_MESSAGES, reply, _data(_MESSAGES))

    # the keepalive sent the status, so only an error event refuses the reply
    async def sent(_: HttpRequest) -> HttpResponse:
        return HttpResponse(written, status_code=status, media_type=_EVENT_STREAM)

    async def read(url: str) -> None:
        client = anthropic.AsyncAnthropic(api_key="sk-caller", base_url=url)
        try:
            asked: dict[str, Any] = {
                "model": "a-model",
                "max_tokens": 100,
                "messages": [_QUESTION],
            }
            async for _ in await client.messages.create(**asked, stream=True):
                pass
        finally:
            await client.close()

    routes = [Route("/v1/messages", sent, methods=["POST"])]
    with _serving(Starlette(routes=routes)) as url:
        with pytest.raises(anthropic.APIStatusError) as raised:
            asyncio.run(read(url))

    assert status == 200
    assert "gave no usable answer" in str(raised.value)


@pytest.mark.parametrize("on", [_CHAT, _RESPONSES], ids=["chat", "responses"])
def test_a_streamed_reply_is_not_judged_again_once_whole(
    monkeypatch: pytest.MonkeyPatch, on: _On
) -> None:
    # LiteLLM 1.83 shows a guardrail a streamed reply again once it has gone
    # out, put together whole, which the stream's own judging has covered
    passed = _result({"action": "pass"})
    calls: list[Any] = []
    data = _data(on) | {"stream": True}

    async def run(url: str) -> Any:
        guardrail = _make(monkeypatch, url)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            async for _ in guardrail.async_post_call_streaming_iterator_hook(
                _USER, _chunks(on.stream()), data
            ):
                pass
            return await guardrail.async_post_call_success_hook(data, _USER, on.whole())
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls, passed, passed, passed)) as url:
        answered = asyncio.run(run(url))

    assert answered is None
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]


@pytest.mark.parametrize("stream", [1, "false", "true"])
@pytest.mark.parametrize("on", [_CHAT, _RESPONSES], ids=["chat", "responses"])
def test_a_reply_not_streamed_is_judged_whatever_stream_an_earlier_guardrail_set(
    monkeypatch: pytest.MonkeyPatch, on: _On, stream: object
) -> None:
    # LiteLLM streams only for `"stream": true`, and answers any other value
    # with a whole reply, which reaches only the success hook. The caller sent
    # no `stream`, so the value is one an earlier guardrail left in the
    # request, and the sidecar is shown none.
    calls: list[Any] = []
    data = _data(on) | {"stream": stream}

    with _serving(
        _scripted(calls, _result({"action": "pass"}), _result(_REFUSAL))
    ) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(_make(monkeypatch, url), on, data, False)

    assert refused.value.status_code == 403
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]
    assert "stream" not in calls[0]["params"]["body"]


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
def test_a_streamed_reply_not_judged_within_the_timeout_is_a_reply_unanswered(
    monkeypatch: pytest.MonkeyPatch, fallback: str
) -> None:
    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        if method == "next_release":
            # a sentinel that never finishes
            return _never_ready(params["after"])
        return {"taken": True}

    with _serving(_stand_in(answer)) as url:
        guardrail = _make(monkeypatch, url, unreachable_fallback=fallback, timeout=0.3)
        _, reply = _within(5, lambda: _exchange(guardrail, _CHAT, _data(_CHAT), True))

    if fallback == "fail_open":
        assert [_written(chunk) for chunk in reply] == [
            _written(chunk) for chunk in _CHAT.stream()
        ]
    else:
        [event] = reply
        assert (_error_event(event)["code"], _error_event(event)["message"]) == (
            _UNANSWERED
        )


def test_a_slow_provider_is_not_held_to_the_sidecar_s_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the timeout is the sidecar's, from when it has the whole reply, as for
    # a reply that isn't streamed. It is long enough for each exchange with the
    # sidecar on a busy runner, and the stream lasts twice as long.
    passed = _result({"action": "pass"})

    async def slowly() -> AsyncIterator[Any]:
        for chunk in _CHAT.stream():
            await asyncio.sleep(0.1)
            yield chunk

    async def run(url: str) -> list[Any]:
        guardrail = _make(monkeypatch, url, timeout=1.0)
        data = _data(_CHAT)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, _CHAT.call_type)
            return [
                chunk
                async for chunk in guardrail.async_post_call_streaming_iterator_hook(
                    _USER, slowly(), data
                )
            ]
        finally:
            await guardrail.aclose()

    with _serving(_scripted([], passed, passed)) as url:
        reply = asyncio.run(run(url))

    assert len(_CHAT.stream()) * 0.1 > 2 * 1.0
    assert [_written(chunk) for chunk in reply] == [
        _written(chunk) for chunk in _CHAT.stream()
    ]


def test_a_caller_slow_to_read_a_released_reply_is_not_held_to_the_sidecar_s_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # more text than the sidecar keeps waiting for the guardrail to collect,
    # so that its end can only be collected once the caller has read on
    text = [
        f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'x' * 65536}})}\n\n".encode()
        for _ in range(24)
    ]
    sent = [
        b'event: message_start\ndata: {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "a-model", "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 1, "output_tokens": 1}}}\n\n',
        b'event: content_block_start\ndata: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}\n\n',
        *text,
        b'event: content_block_stop\ndata: {"type": "content_block_stop", "index": 0}\n\n',
        b'event: message_delta\ndata: {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 1}}\n\n',
        b'event: message_stop\ndata: {"type": "message_stop"}\n\n',
    ]

    async def run(url: str, timeout: float | None, pause: float) -> list[Any]:
        guardrail = _make(monkeypatch, url, timeout=timeout)
        data = _data(_MESSAGES, streamed=True)
        read: list[Any] = []
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, _MESSAGES.call_type)
            async for chunk in guardrail.async_post_call_streaming_iterator_hook(
                _USER, _chunks(sent), data
            ):
                if not read:
                    await asyncio.sleep(pause)
                read.append(chunk)
        finally:
            await guardrail.aclose()
        return read

    with _sidecar("Oslo", tmp_path, release="early") as url:
        # the sidecar loads what reads a reply on its first, which takes it
        # longer than the timeout on a busy machine
        asyncio.run(run(url, None, 0))
        # every wait for the sidecar's output after the reply's end counts
        # towards the timeout, so it leaves room for many polls on a slow
        # machine, and the pause is well past it
        read = asyncio.run(run(url, 3, 6))

    assert b"".join(read) == b"".join(sent)


def test_a_caller_slow_to_read_is_not_held_to_the_sidecar_s_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the sidecar answers a chunk only once there is room for its output,
    # which a caller slow to read keeps from it
    passed = _result({"action": "pass"})

    with _serving(_scripted([], passed, passed, chunk_wait=0.3)) as url:
        _, reply = _exchange(
            _make(monkeypatch, url, timeout=0.1), _CHAT, _data(_CHAT), True
        )

    assert [_written(chunk) for chunk in reply] == [
        _written(chunk) for chunk in _CHAT.stream()
    ]


_SIDECAR_ERROR = b'event: error\ndata: {"type": "error", "error": {"type": "api_error", "message": "Not judged."}}\n\n'


@pytest.mark.parametrize(
    ("fallback", "not_judged", "let_through"),
    [
        ("fail_open", "error", True),
        ("fail_closed", "error", False),
        ("fail_open", None, False),
    ],
    ids=["not judged, let through", "not judged, refused", "refused"],
)
def test_a_reply_kept_alive_then_not_judged_goes_as_unjudged_replies_do(
    monkeypatch: pytest.MonkeyPatch,
    fallback: str,
    not_judged: str | None,
    let_through: bool,
) -> None:
    ended: dict[str, Any] = {
        "kind": "error_event",
        "data": base64.b64encode(_SIDECAR_ERROR).decode(),
    }
    if not_judged is not None:
        ended["not_judged"] = not_judged

    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass"}
        if method == "next_release":
            if params["after"] == 0:
                kept_alive = base64.b64encode(_KEEPALIVE).decode()
                return {
                    "position": 1,
                    "outputs": [{"kind": "release", "data": kept_alive}],
                }
            if params["after"] == 1:
                return {"position": 2, "outputs": [ended]}
            return {"position": params["after"], "outputs": []}
        return {"taken": True}

    with _serving(_stand_in(answer)) as url:
        guardrail = _make(monkeypatch, url, unreachable_fallback=fallback)
        _, reply = _within(
            10, lambda: _exchange(guardrail, _MESSAGES, _data(_MESSAGES), True)
        )

    # only keepalives went out, so the setting for a reply not judged holds
    expected = b"".join(_MESSAGES.stream()) if let_through else _SIDECAR_ERROR
    assert b"".join(reply) == _KEEPALIVE + expected


# the headers a provider sent with a reply, including a cookie and an echoed
# credential
_HEADERS_PROVIDER_SENT = {
    "Request-Id": "req_011",
    "retry-after": "7",
    "anthropic-ratelimit-requests-remaining": "49",
    "content-type": "application/json",
    "Set-Cookie": "session=a",
    "x-api-key": "a provider's key, echoed",
}
_HEADERS_SHOWN_TO_SIDECAR = {
    "request-id": "req_011",
    "retry-after": "7",
    "anthropic-ratelimit-requests-remaining": "49",
}


def _hidden_params_for(sent: dict[str, str]) -> dict[str, Any]:
    """The `_hidden_params` LiteLLM keeps for a call whose provider sent these headers, written as LiteLLM writes them, with one header of LiteLLM's own added."""
    helpers: Any = importlib.import_module("litellm.litellm_core_utils.core_helpers")
    kept: dict[str, Any] = helpers.process_response_headers(httpx.Headers(sent))
    return {"additional_headers": kept | {"x-litellm-model-group": "a-model"}}


class _Stream:
    """A stream as LiteLLM passes one to a guardrail: its chunks, and LiteLLM's `_hidden_params` for the call."""

    def __init__(self, held: list[Any], notes: dict[str, Any]) -> None:
        self._held = held
        self._hidden_params = notes

    def __aiter__(self) -> AsyncIterator[Any]:
        return _chunks(self._held)


@pytest.mark.parametrize(("on", "streamed"), _ROUTES)
def test_a_reply_is_sent_to_the_sidecar_with_the_headers_its_provider_sent(
    monkeypatch: pytest.MonkeyPatch, on: _On, streamed: bool
) -> None:
    calls: list[Any] = []
    stream_calls: list[Any] = []
    passed = _result({"action": "pass"})
    notes = _hidden_params_for(_HEADERS_PROVIDER_SENT)
    data = _data(on)

    async def run(url: str) -> None:
        guardrail = _make(monkeypatch, url)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            if not streamed:
                whole = on.whole()
                if isinstance(whole, dict):
                    whole["_hidden_params"] = notes
                else:
                    whole._hidden_params = notes
                await guardrail.async_post_call_success_hook(data, _USER, whole)
                return
            async for _ in guardrail.async_post_call_streaming_iterator_hook(
                _USER, _Stream(on.stream(), notes), data
            ):
                pass
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls, passed, passed, streamed=stream_calls)) as url:
        asyncio.run(run(url))

    reply = calls[1]["params"]
    _fits(_METHODS["judge_reply"]["params"], reply)
    # The sidecar gets lowercase names, without the cookie, the credential or
    # LiteLLM's own header. It gets no content type among the headers, because
    # the guardrail sends that separately, for the reply as LiteLLM wrote it.
    assert reply["headers"] == _HEADERS_SHOWN_TO_SIDECAR
    if streamed:
        begun = stream_calls[0]
        assert begun["method"] == "begin_reply"
        _fits(_METHODS["begin_reply"]["params"], begun["params"])
        assert begun["params"]["headers"] == _HEADERS_SHOWN_TO_SIDECAR


@pytest.mark.parametrize(("on", "streamed"), _ROUTES)
def test_a_reply_litellm_kept_no_headers_for_is_sent_to_the_sidecar_with_none(
    monkeypatch: pytest.MonkeyPatch, on: _On, streamed: bool
) -> None:
    # A stream that another callback has wrapped has no `_hidden_params`, and
    # some routes in some LiteLLM versions keep none either.
    calls: list[Any] = []
    passed = _result({"action": "pass"})

    with _serving(_scripted(calls, passed, passed)) as url:
        _exchange(_make(monkeypatch, url), on, _data(on), streamed)

    assert calls[1]["params"]["headers"] == {}


class _CallLog:
    """LiteLLM's log of a call on the Messages route, which keeps the provider's response."""

    def __init__(self, answered: httpx.Response) -> None:
        self.model_call_details = {"httpx_response": answered}


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
def test_a_messages_reply_is_sent_to_the_sidecar_with_the_headers_litellm_logged(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    # On this route LiteLLM keeps no headers with a reply, and older versions
    # keep none with a stream either. The guardrail reads them from LiteLLM's
    # log of the call.
    calls: list[Any] = []
    passed = _result({"action": "pass"})
    data = _data(_MESSAGES) | {
        "litellm_logging_obj": _CallLog(
            httpx.Response(200, headers=_HEADERS_PROVIDER_SENT)
        )
    }

    with _serving(_scripted(calls, passed, passed)) as url:
        _exchange(_make(monkeypatch, url), _MESSAGES, data, streamed)

    assert calls[1]["params"]["headers"] == _HEADERS_SHOWN_TO_SIDECAR


def _rate_limit_error() -> Exception:
    """A provider's 429 on an OpenAI route, as LiteLLM raises it after wrapping it in its own error class."""
    sent = httpx.Response(
        429,
        headers={"retry-after": "7", "x-request-id": "req_1", "set-cookie": "a=b"},
        json={"error": {"message": "Slow down.", "type": "rate_limit_error"}},
        request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
    )
    mapping: Any = importlib.import_module(
        "litellm.litellm_core_utils.exception_mapping_utils"
    )
    # The SDK's error, as the SDK raises one for this response. It is typed
    # `Any` because the `httpx` its types name differs between the SDK versions
    # that the two supported LiteLLM versions install.
    raised: Any = openai.RateLimitError
    try:
        mapping.exception_type(
            model="a-model",
            original_exception=raised("Slow down.", response=sent, body=sent.json()),
            custom_llm_provider="openai",
        )
    except Exception as ex:
        return ex
    raise AssertionError("LiteLLM raised nothing for a provider's error.")


_OVERLOADED_BODY = (
    '{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'
)


def _overloaded_error() -> Exception:
    """A provider's 529 on the Messages route, which LiteLLM raises without wrapping it."""
    errors: Any = importlib.import_module("litellm.llms.anthropic.common_utils")
    error: Exception = errors.AnthropicError(
        status_code=529,
        message=_OVERLOADED_BODY,
        headers=httpx.Headers({"retry-after": "3", "request-id": "req_2"}),
    )
    return error


_RATE_LIMIT_BODY = (
    '{"type":"error","error":{"type":"rate_limit_error","message":"Slow down."}}'
)


def _messages_rate_limit_error() -> Exception:
    """A provider's 429 on the Messages route, as LiteLLM raises it after wrapping it in its own error class. LiteLLM does that for a model it reaches through its router."""
    errors: Any = importlib.import_module("litellm.llms.anthropic.common_utils")
    mapping: Any = importlib.import_module(
        "litellm.litellm_core_utils.exception_mapping_utils"
    )
    try:
        mapping.exception_type(
            model="a-model",
            original_exception=errors.AnthropicError(
                status_code=429,
                message=_RATE_LIMIT_BODY,
                headers=httpx.Headers({"request-id": "req_3"}),
            ),
            custom_llm_provider="anthropic",
        )
    except Exception as ex:
        return ex
    raise AssertionError("LiteLLM raised nothing for a provider's error.")


def _timeout_error() -> Exception:
    """LiteLLM's error for a provider that didn't answer in time, so LiteLLM has no reply from it at all."""
    litellm: Any = importlib.import_module("litellm")
    error: Exception = litellm.Timeout(
        message="The provider took too long.", model="a-model", llm_provider="openai"
    )
    return error


def _call_failure_hook(
    monkeypatch: pytest.MonkeyPatch,
    on: _On,
    failure: Exception,
    *answers: Any,
    before: str = "nothing",
    again: bool = False,
    **settings: Any,
) -> tuple[list[Any], Any]:
    """Put a request through the guardrail, then call the failure hook as LiteLLM does when a call fails. Returns the calls the sidecar received, and what the failure hook returned.

    `before` is what LiteLLM did before the failure: `nothing` beyond passing the request on, showing the guardrail a `reply`, running a whole `stream`, or starting `a stream that fails at its first read`. With `again`, the test calls the failure hook twice.
    """
    calls: list[Any] = []
    data = _data(on)

    async def run(url: str) -> Any:
        guardrail = _make(monkeypatch, url, **settings)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            if before == "reply":
                with pytest.raises(HTTPException):
                    await guardrail.async_post_call_success_hook(
                        data, _USER, on.whole()
                    )
            if before == "stream":
                async for _ in guardrail.async_post_call_streaming_iterator_hook(
                    _USER, _chunks(on.stream()), data
                ):
                    pass
            if before == "a stream that fails at its first read":

                async def failing() -> AsyncIterator[Any]:
                    # like LiteLLM's stream for a provider that it calls only
                    # at the first read
                    raise failure
                    yield

                with pytest.raises(type(failure)):
                    async for _ in guardrail.async_post_call_streaming_iterator_hook(
                        _USER, failing(), data
                    ):
                        pass
            returned = await guardrail.async_post_call_failure_hook(
                data, failure, _USER
            )
            if again:
                await guardrail.async_post_call_failure_hook(data, failure, _USER)
            return returned
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls, *answers)) as url:
        return calls, asyncio.run(run(url))


@pytest.mark.parametrize(
    ("on", "failure", "status", "headers", "says"),
    [
        pytest.param(
            _CHAT,
            _rate_limit_error,
            429,
            {"retry-after": "7", "x-request-id": "req_1"},
            b"Slow down.",
            id="a provider's error LiteLLM made its own",
        ),
        pytest.param(
            _MESSAGES,
            _overloaded_error,
            529,
            {"retry-after": "3", "request-id": "req_2"},
            _OVERLOADED_BODY.encode(),
            id="a provider's error as the provider wrote it",
        ),
        pytest.param(
            _MESSAGES,
            _messages_rate_limit_error,
            429,
            {"request-id": "req_3"},
            b"AnthropicException - " + _RATE_LIMIT_BODY.encode(),
            id="a provider's error LiteLLM made its own on the Messages route",
        ),
        pytest.param(
            _CHAT,
            _timeout_error,
            408,
            {},
            b"The provider took too long.",
            id="a provider that gave no reply",
        ),
        pytest.param(
            _RESPONSES,
            lambda: RuntimeError("Something broke."),
            500,
            {},
            b"Something broke.",
            id="an error with no status",
        ),
    ],
)
def test_a_request_that_ended_in_an_error_is_reported_to_the_sidecar(
    monkeypatch: pytest.MonkeyPatch,
    on: _On,
    failure: Callable[[], Exception],
    status: int,
    headers: dict[str, str],
    says: bytes,
) -> None:
    passed = _result({"action": "pass"})

    calls, returned = _call_failure_hook(monkeypatch, on, failure(), passed, passed)

    # The hook returns nothing, so LiteLLM answers the caller with its own
    # error.
    assert returned is None
    asked, told = calls
    assert (asked["method"], told["method"]) == ("judge_request", "judge_reply")
    reply = told["params"]
    _fits(_METHODS["judge_reply"]["params"], reply)
    # The `judge_reply` has the id of the request that the sidecar let through.
    assert reply["id"] == asked["params"]["id"]
    assert (reply["provider"], reply["format"]) == (on.provider, on.format)
    # the status LiteLLM answers its caller with
    assert reply["status"] == status
    # The provider's headers, where the provider replied, without its cookie
    # or its content type. `content-length` is not compared, because LiteLLM
    # may not have kept the body it describes.
    shown = {
        name: value
        for name, value in reply["headers"].items()
        if name != "content-length"
    }
    assert shown == headers
    body = base64.b64decode(reply["body"])
    assert says in body
    # The body is JSON only where LiteLLM kept the provider's own body.
    is_json = body.startswith(b"{")
    assert reply["content_type"] == ("application/json" if is_json else "text/plain")


def test_a_stream_whose_provider_fails_before_its_first_chunk_is_reported_as_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # For some providers, such as Gemini and Vertex, LiteLLM makes the call
    # only when the stream is first read, so their errors arrive at that read.
    passed = _result({"action": "pass"})

    calls, returned = _call_failure_hook(
        monkeypatch,
        _CHAT,
        _rate_limit_error(),
        passed,
        passed,
        before="a stream that fails at its first read",
    )

    # The guardrail sends the sidecar the request's error, with the provider's
    # status and headers. It doesn't begin a reply stream and then abort it.
    assert returned is None
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]
    reply = calls[1]["params"]
    assert reply["status"] == 429
    assert reply["headers"]["retry-after"] == "7"


def test_a_providers_error_body_that_litellms_error_holds_is_reported_as_the_provider_wrote_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # LiteLLM's error here has the provider's body as its message, so the
    # guardrail sends it as JSON. The route doesn't decide that. An error that
    # LiteLLM wraps in its own class on the Messages route has LiteLLM's own
    # text, and the guardrail sends that as plain text.
    passed = _result({"action": "pass"})

    calls, _ = _call_failure_hook(
        monkeypatch, _MESSAGES, _overloaded_error(), passed, passed
    )

    reply = calls[1]["params"]
    assert base64.b64decode(reply["body"]) == _OVERLOADED_BODY.encode()
    assert reply["content_type"] == "application/json"


@pytest.mark.parametrize(
    ("before", "answers", "methods"),
    [
        pytest.param(
            "reply",
            [_result({"action": "pass"}), _result(_REFUSAL)],
            ["judge_request", "judge_reply"],
            id="a reply the sentinel refused",
        ),
        pytest.param(
            "stream",
            [_result({"action": "pass"}), _result({"action": "pass"})],
            ["judge_request", "judge_reply"],
            id="a stream that had begun",
        ),
    ],
)
def test_a_failure_after_the_sidecar_was_shown_a_reply_is_not_reported_to_it(
    monkeypatch: pytest.MonkeyPatch, before: str, answers: list[Any], methods: list[str]
) -> None:
    # LiteLLM also calls the failure hook for a refused reply, and for a
    # stream that fails after it has begun. The sidecar already knows of both,
    # so the hook sends it nothing more.
    refusal = HTTPException(403, "Not allowed.")

    calls, returned = _call_failure_hook(
        monkeypatch, _MESSAGES, refusal, *answers, before=before
    )

    assert returned is None
    assert [call["method"] for call in calls] == methods


def test_a_failure_is_reported_to_the_sidecar_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passed = _result({"action": "pass"})

    calls, _ = _call_failure_hook(
        monkeypatch, _CHAT, _rate_limit_error(), passed, passed, passed, again=True
    )

    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]


def test_a_failure_of_a_request_the_sidecar_never_let_through_is_not_reported_to_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    refused, unread = _data(_CHAT), _data(_CHAT)

    async def run(url: str) -> None:
        guardrail = _make(monkeypatch, url, pass_unjudged=["aembedding"])
        try:
            # a request the sidecar refused
            with pytest.raises(HTTPException) as raised:
                await guardrail.async_pre_call_hook(
                    _USER, None, refused, _CHAT.call_type
                )
            await guardrail.async_post_call_failure_hook(refused, raised.value, _USER)
            # and one of a type the guardrail let through unjudged
            await guardrail.async_pre_call_hook(_USER, None, unread, "aembedding")
            await guardrail.async_post_call_failure_hook(
                unread, _rate_limit_error(), _USER
            )
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls, _result(_REFUSAL))) as url:
        asyncio.run(run(url))

    assert [call["method"] for call in calls] == ["judge_request"]


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(_result(_REFUSAL), id="a refusal, as for a call closed meanwhile"),
        pytest.param(
            {"jsonrpc": "2.0", "id": 1, "error": {"code": -32004, "message": "No."}},
            id="no usable answer",
        ),
        # a sidecar whose record log failed, under its `fail_closed`: the
        # call has failed anyway, and LiteLLM's error stands, as documented
        pytest.param(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32014, "message": "Not logged."},
            },
            id="the call couldn't be logged",
        ),
    ],
)
@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
def test_the_sidecars_answer_to_a_failure_doesnt_change_litellms_error(
    monkeypatch: pytest.MonkeyPatch, answer: Any, fallback: str
) -> None:
    passed = _result({"action": "pass"})

    calls, returned = _call_failure_hook(
        monkeypatch,
        _CHAT,
        _rate_limit_error(),
        passed,
        answer,
        unreachable_fallback=fallback,
    )

    # The hook returns nothing and raises nothing. If it did either, LiteLLM
    # would answer its caller with that in place of the provider's error.
    assert returned is None
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]


def test_a_real_sidecar_passes_a_providers_error_without_judging_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = _data(_MESSAGES)
    answers: list[tuple[str, Any]] = []

    async def run(url: str) -> None:
        guardrail = _make(monkeypatch, url)
        ask = guardrail._call

        async def kept(method: str, params: dict[str, Any], *more: Any) -> Any:
            answer = await ask(method, params, *more)
            answers.append((method, answer))
            return answer

        monkeypatch.setattr(guardrail, "_call", kept)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, _MESSAGES.call_type)
            await guardrail.async_post_call_failure_hook(
                data, _overloaded_error(), _USER
            )
        finally:
            await guardrail.aclose()

    with _sidecar("Oslo", tmp_path) as url:
        asyncio.run(run(url))

    # The sidecar passes a provider's error without judging it.
    assert answers == [
        ("judge_request", {"action": "pass", "release": "whole"}),
        ("judge_reply", {"action": "pass"}),
    ]


def _stand_in_releasing(
    calls: list[Any],
    release: str | None,
    *,
    keepalive: bool = False,
    polled: threading.Event | None = None,
) -> Starlette:
    """A stand-in for a sidecar whose answer to `judge_request` says how it releases replies. With `release` None, the answer doesn't say, like an older sidecar's.

    It passes every request and reply, and records the calls made to it in `calls`, except `next_release`. With `keepalive`, a reply stream releases a keepalive as soon as it has begun. It sets `polled` at the first `next_release`, which the guardrail sends only once it has the answer to `begin_reply`.
    """
    streams: dict[str, dict[str, Any]] = {}
    taken = _result({"taken": True})

    async def call(http: HttpRequest) -> JSONResponse:
        asked = await http.json()
        method, params = asked["method"], asked.get("params", {})
        if method != "next_release":
            calls.append(asked)
        elif polled is not None:
            polled.set()
        if method == "judge_request":
            said = {"release": release} if release is not None else {}
            return JSONResponse(_result({"action": "pass"} | said))
        if method == "judge_reply":
            return JSONResponse(_result({"action": "pass"}))
        if method == "begin_reply":
            streams[params["id"]] = {"data": b"", "ended": False}
            return JSONResponse(taken)
        stream = streams[params["id"]]
        if method == "reply_chunk":
            stream["data"] += base64.b64decode(params["data"])
        if method == "end_reply":
            stream["ended"] = True
        if method != "next_release":
            return JSONResponse(taken)
        outputs: list[dict[str, Any]] = []
        if keepalive:
            kept_alive = base64.b64encode(_KEEPALIVE).decode()
            outputs.append({"kind": "release", "data": kept_alive})
        if stream["ended"]:
            body = base64.b64encode(stream["data"]).decode()
            outputs += [{"kind": "release", "data": body}, {"kind": "finished"}]
        if len(outputs) <= params["after"]:
            await asyncio.sleep(0.01)
        return JSONResponse(
            _result({"position": len(outputs), "outputs": outputs[params["after"] :]})
        )

    return Starlette(routes=[Route(PATH, call, methods=["POST"])])


@dataclass
class _SlowStartOutcome:
    """The outcome of a stream whose provider was silent before its first chunk."""

    before: list[Any]
    """The calls the sidecar received while the provider was still silent."""
    sent_before: list[Any]
    """What the caller had been sent by then."""
    calls: list[Any]
    """Every call the sidecar received, including the failure hook's."""
    sent: list[Any]
    """Everything the caller was sent."""
    raised: BaseException | None
    """What the hook raised, or None if it raised nothing."""
    stopped: bool
    """Whether the read of the provider's stream was cancelled."""


def _methods(calls: list[Any]) -> list[str]:
    return [call["method"] for call in calls]


def _run_slow_start(
    monkeypatch: pytest.MonkeyPatch,
    on: _On,
    release: str | None,
    *,
    keepalive: bool = False,
    failure: Exception | None = None,
    caller_disconnects: bool = False,
    wait: float = 0.05,
    until: str = "a while",
    sidecar: str | None = None,
) -> _SlowStartOutcome:
    """Put a stream through the guardrail whose provider stays silent for longer than the guardrail waits for a first chunk. The guardrail waits `wait` seconds here.

    `until` says how long the provider is silent: for `a while`, or until the guardrail has begun `the reply stream` or sent the caller `a keepalive`. The provider then yields the route's reply, or raises `failure` at that first read, after which the test calls the failure hook as LiteLLM does. With `caller_disconnects`, the caller disconnects while the provider is still silent instead, and the test cancels the hook as LiteLLM does. The sidecar is a stand-in whose answer says it releases replies as `release` says, or the real sidecar at the address `sidecar`, whose calls are not recorded, so `until` can't be `the reply stream` with it.
    """
    calls: list[Any] = []
    # Set at the guardrail's first `next_release`, which it sends only once it
    # has the stand-in's answer to `begin_reply`. The stand-in records
    # `begin_reply` earlier, when the call reaches it, and a caller that
    # disconnects in between gets no `abort_reply`.
    begun = threading.Event()
    guardrail_module = importlib.import_module("inspect_sentinel_litellm._guardrail")
    monkeypatch.setattr(guardrail_module, "_FIRST_CHUNK_WAIT", wait)

    async def run(url: str) -> _SlowStartOutcome:
        guardrail = _make(monkeypatch, url)
        data = _data(on, streamed=True)
        speak = asyncio.Event()
        sent: list[Any] = []
        stopped = False

        async def provider() -> AsyncIterator[Any]:
            nonlocal stopped
            try:
                await speak.wait()
            except asyncio.CancelledError:
                stopped = True
                raise
            if failure is not None:
                raise failure
            for chunk in on.stream():
                yield chunk

        async def read() -> None:
            async for chunk in guardrail.async_post_call_streaming_iterator_hook(
                _USER, provider(), data
            ):
                sent.append(chunk)

        try:
            await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            reading = asyncio.ensure_future(read())
            if until == "a while":
                # long enough for the guardrail to stop waiting for the first
                # chunk, and to begin a reply stream if it were going to
                await asyncio.sleep(0.5)
            else:
                # The deadline stops the test hanging if the guardrail never
                # does.
                deadline = time.monotonic() + 10
                while not (sent if until == "a keepalive" else begun.is_set()):
                    assert time.monotonic() < deadline and not reading.done()
                    await asyncio.sleep(0.01)
            before, sent_before = list(calls), list(sent)
            if caller_disconnects:
                reading.cancel()
            else:
                speak.set()
            # The timeout stops the test hanging if the hook never ends.
            await asyncio.wait({reading}, timeout=10)
            assert reading.done()
            raised = (
                asyncio.CancelledError() if reading.cancelled() else reading.exception()
            )
            if isinstance(raised, Exception):
                # LiteLLM calls the failure hook with what a stream raised.
                await guardrail.async_post_call_failure_hook(data, raised, _USER)
            return _SlowStartOutcome(before, sent_before, calls, sent, raised, stopped)
        finally:
            await guardrail.aclose()

    if sidecar is not None:
        return asyncio.run(run(sidecar))
    stand_in = _stand_in_releasing(calls, release, keepalive=keepalive, polled=begun)
    with _serving(stand_in) as url:
        return asyncio.run(run(url))


@pytest.mark.parametrize(
    ("release", "wait"),
    [
        pytest.param("whole", 0.05, id="a sidecar that holds replies whole"),
        pytest.param(None, 0.05, id="a sidecar that doesn't say"),
        pytest.param("early", 30.0, id="while the first chunk is waited for"),
        pytest.param("early", 0.05, id="once the reply stream has begun"),
    ],
)
def test_a_caller_that_disconnects_before_the_first_chunk_is_reported_as_no_reply(
    monkeypatch: pytest.MonkeyPatch, release: str | None, wait: float
) -> None:
    begun_by_then = release == "early" and wait < 1
    outcome = _run_slow_start(
        monkeypatch,
        _MESSAGES,
        release,
        caller_disconnects=True,
        wait=wait,
        until="the reply stream" if begun_by_then else "a while",
    )

    # The cancellation propagates, and the guardrail stops reading the provider.
    assert isinstance(outcome.raised, asyncio.CancelledError)
    assert outcome.stopped and outcome.sent == []
    # The guardrail tells the sidecar that no reply will come, by beginning a
    # reply stream and aborting it. The sidecar records that as a reply cut
    # off, and doesn't go on waiting for one.
    assert _methods(outcome.calls) == ["judge_request", "begin_reply", "abort_reply"]
    begun, aborted = outcome.calls[-2]["params"], outcome.calls[-1]["params"]
    assert begun["status"] == 200 and aborted == {"id": begun["id"]}
    _fits(_METHODS["begin_reply"]["params"], begun)


def test_a_keepalive_reaches_the_caller_before_the_providers_first_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slow = _run_slow_start(
        monkeypatch, _MESSAGES, "early", keepalive=True, until="a keepalive"
    )

    # The sidecar said it releases the reply early. So the guardrail begins
    # the reply stream without the first chunk, and the sidecar's keepalive
    # reaches the caller.
    assert _methods(slow.before) == ["judge_request", "begin_reply"]
    assert slow.before[-1]["params"]["keepalive"] is True
    assert slow.sent_before == [_KEEPALIVE]
    # the reply then comes as any reply does
    assert slow.raised is None
    assert b"".join(slow.sent) == _KEEPALIVE + b"".join(_MESSAGES.stream())
    assert _methods(slow.calls)[-1] == "end_reply"


def test_a_real_sidecar_that_releases_early_keeps_a_silent_stream_alive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with _sidecar("Oslo", tmp_path, release="early", keepalive=0.1) as url:
        slow = _run_slow_start(
            monkeypatch, _MESSAGES, None, until="a keepalive", sidecar=url
        )

    # The sidecar's answer to `judge_request` says it releases the reply
    # early. So the guardrail begins the reply stream while the provider is
    # silent, and the sidecar's keepalives reach the caller before the
    # provider's first chunk.
    assert slow.sent_before and set(slow.sent_before) == {_KEEPALIVE}
    # The caller then gets the whole reply, as the provider sent it.
    assert slow.raised is None
    assert stream_events(b"".join(slow.sent).replace(_KEEPALIVE, b"")) == stream_events(
        b"".join(_MESSAGES.stream())
    )


def test_a_real_sidecar_whose_evals_have_a_port_of_their_own_keeps_a_silent_stream_alive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # This address serves only the endpoint for proxies. That is enough,
    # because the sidecar says how it releases a reply in its answer to
    # `judge_request`, on that endpoint.
    with _sidecar(
        "Oslo", tmp_path, release="early", keepalive=0.1, eval_port=True
    ) as url:
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{url}/sentinel/info", timeout=5)
        slow = _run_slow_start(
            monkeypatch, _MESSAGES, None, until="a keepalive", sidecar=url
        )

    assert slow.sent_before and set(slow.sent_before) == {_KEEPALIVE}
    assert slow.raised is None
    assert stream_events(b"".join(slow.sent).replace(_KEEPALIVE, b"")) == stream_events(
        b"".join(_MESSAGES.stream())
    )


def test_a_real_sidecar_that_holds_replies_whole_is_sent_a_silent_stream_from_its_first_chunk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with _sidecar("Oslo", tmp_path, release="whole", keepalive=0.1) as url:
        slow = _run_slow_start(monkeypatch, _MESSAGES, None, sidecar=url)

    # The sidecar says it holds the reply whole. So the caller gets nothing
    # while the provider is silent, and gets the reply once the sidecar has
    # judged it.
    assert slow.sent_before == []
    assert slow.raised is None
    assert b"".join(slow.sent) == b"".join(_MESSAGES.stream())


@pytest.mark.parametrize(
    "keepalive",
    [
        pytest.param(False, id="before a keepalive has gone out"),
        pytest.param(True, id="after a keepalive has gone out"),
    ],
)
def test_a_stream_that_fails_at_its_first_read_is_reported_as_an_error_though_its_reply_stream_has_begun(
    monkeypatch: pytest.MonkeyPatch, keepalive: bool
) -> None:
    failure = _overloaded_error()

    failed = _run_slow_start(
        monkeypatch,
        _MESSAGES,
        "early",
        keepalive=keepalive,
        failure=failure,
        until="a keepalive" if keepalive else "the reply stream",
    )

    # The guardrail began the reply stream while the provider was silent, so
    # that keepalives could flow.
    assert _methods(failed.before) == ["judge_request", "begin_reply"]
    # The guardrail raises the provider's error for LiteLLM to answer with.
    # Before a keepalive, nothing has gone out, so the caller gets the error's
    # own status. After one, the status has already been sent, and LiteLLM
    # writes the error into the stream.
    assert failed.raised is failure
    assert failed.sent == ([_KEEPALIVE] if keepalive else [])
    # The guardrail sends the sidecar the error as the request's error, with
    # the provider's status and headers, before it aborts the reply stream. It
    # sends the error once: the failure hook adds nothing.
    assert _methods(failed.calls) == [
        "judge_request",
        "begin_reply",
        "judge_reply",
        "abort_reply",
    ]
    told = failed.calls[-2]["params"]
    assert told["id"] == failed.calls[-1]["params"]["id"]
    assert (told["status"], told["headers"]["retry-after"]) == (529, "3")
    assert base64.b64decode(told["body"]) == _OVERLOADED_BODY.encode()
    _fits(_METHODS["judge_reply"]["params"], told)


@pytest.mark.skipif(
    not _PASSES_BYTES_ON,
    reason="LiteLLM carries a keepalive on its Responses route only from 1.105.",
)
def test_a_responses_stream_that_fails_at_its_first_read_after_a_keepalive_is_raised_by_the_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed = _run_slow_start(
        monkeypatch,
        _RESPONSES,
        "early",
        keepalive=True,
        failure=_rate_limit_error(),
        until="a keepalive",
    )

    # Once the status has been sent, LiteLLM writes a raised error into a
    # `response.failed` event, which the SDK passes on without raising. So the
    # hook raises nothing, and ends the stream with its own `response.failed`
    # event.
    assert failed.raised is None
    assert failed.sent[0] == _KEEPALIVE and len(failed.sent) == 2
    # The guardrail still sends the sidecar the provider's error, with its status.
    assert _methods(failed.calls) == [
        "judge_request",
        "begin_reply",
        "judge_reply",
        "abort_reply",
    ]
    told = failed.calls[-2]["params"]
    assert (told["status"], told["headers"]["retry-after"]) == (429, "7")
    # The SDK raises on the event as LiteLLM writes it. The error's code
    # follows the provider's status. A client such as Inspect uses that code
    # to decide whether to retry a rate-limited call.
    written = _as_litellm_writes(_RESPONSES, failed.sent, _data(_RESPONSES))
    with pytest.raises(openai.APIError) as raised:
        _read_by_the_sdk(_RESPONSES, written)
    assert raised.value.code == "rate_limit_exceeded"
    assert "Slow down." in raised.value.message


@pytest.mark.parametrize(
    "release",
    [
        pytest.param("whole", id="a sidecar that holds replies whole"),
        pytest.param(None, id="a sidecar that doesn't say"),
    ],
)
def test_a_slow_stream_is_sent_to_the_sidecar_from_its_first_chunk_where_no_keepalive_would_come(
    monkeypatch: pytest.MonkeyPatch, release: str | None
) -> None:
    slow = _run_slow_start(monkeypatch, _MESSAGES, release)
    failure = _overloaded_error()
    failed = _run_slow_start(monkeypatch, _MESSAGES, release, failure=failure)

    # The guardrail begins no reply stream while the provider is silent,
    # however long that is.
    assert _methods(slow.before) == ["judge_request"]
    assert slow.sent_before == []
    # It sends the sidecar the reply once the first chunk has arrived.
    assert slow.raised is None
    assert b"".join(slow.sent) == b"".join(_MESSAGES.stream())
    assert _methods(slow.calls)[:2] == ["judge_request", "begin_reply"]
    # The failure hook sends the sidecar a failure at the first read, and the
    # guardrail begins no reply stream for it.
    assert failed.raised is failure and failed.sent == []
    assert _methods(failed.calls) == ["judge_request", "judge_reply"]
    assert failed.calls[-1]["params"]["status"] == 529


def test_a_route_that_cant_carry_a_keepalive_waits_for_the_first_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Behave like LiteLLM 1.83 on its Chat and Responses routes, whichever
    # version is installed.
    guardrail_module = importlib.import_module("inspect_sentinel_litellm._guardrail")
    monkeypatch.setattr(guardrail_module, "_PASSES_BYTES_ON", False)

    slow = _run_slow_start(monkeypatch, _CHAT, "early", keepalive=True)

    # The sidecar releases early, but the guardrail asks for no keepalive and
    # sends none.
    assert _methods(slow.before) == ["judge_request"]
    assert slow.sent_before == []
    [begun] = [call for call in slow.calls if call["method"] == "begin_reply"]
    assert begun["params"]["keepalive"] is False
    assert slow.raised is None and slow.sent != []


def _caller_disconnected_error() -> Exception:
    """What LiteLLM raises for a call it cancelled because its caller disconnected, where `cancel_on_disconnect` is set."""
    return HTTPException(status_code=499, detail="Client disconnected the request")


def _providers_own_499() -> Exception:
    """A provider's error that happens to have the status LiteLLM uses for a caller that disconnected."""
    errors: Any = importlib.import_module("litellm.llms.anthropic.common_utils")
    error: Exception = errors.AnthropicError(
        status_code=499, message=_OVERLOADED_BODY, headers=httpx.Headers({})
    )
    return error


def test_a_call_litellm_cancelled_for_a_caller_that_disconnected_is_reported_as_no_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    provider_calls: list[Any] = []

    async def run(url: str, into: list[Any], failure: Exception) -> None:
        guardrail = _make(monkeypatch, url)
        data = _data(_MESSAGES)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, _MESSAGES.call_type)
            returned = await guardrail.async_post_call_failure_hook(
                data, failure, _USER
            )
            assert returned is None
        finally:
            await guardrail.aclose()

    with _serving(_stand_in_releasing(calls, None)) as url:
        asyncio.run(run(url, calls, _caller_disconnected_error()))
    with _serving(_stand_in_releasing(provider_calls, None)) as url:
        asyncio.run(run(url, provider_calls, _providers_own_499()))

    # LiteLLM's 499 is its own, and no provider sent it. So the guardrail tells
    # the sidecar that no reply will come, and sends it no error that it could
    # hold as a provider's.
    assert _methods(calls) == ["judge_request", "begin_reply", "abort_reply"]
    begun = calls[1]["params"]
    assert (begun["status"], begun["keepalive"]) == (200, False)
    assert calls[2]["params"] == {"id": begun["id"]}
    _fits(_METHODS["begin_reply"]["params"], begun)
    # A provider's own error with that status is still sent to the sidecar as
    # a provider's error.
    assert _methods(provider_calls) == ["judge_request", "judge_reply"]
    assert provider_calls[1]["params"]["status"] == 499


@pytest.mark.parametrize(
    ("body", "is_object"),
    [
        pytest.param(b'{"error": "x"}', True, id="UTF-8"),
        pytest.param('{"error": "x"}'.encode("utf-16"), False, id="UTF-16"),
        pytest.param('{"error": "x"}'.encode("utf-8-sig"), False, id="byte order mark"),
    ],
)
def test_a_body_is_a_json_object_only_in_utf8(body: bytes, is_object: bool) -> None:
    # json.loads guesses the encoding of bytes, which the guardrail must not
    from inspect_sentinel_litellm import _guardrail

    assert _guardrail._is_json_object(body) is is_object


# Calls sent through LiteLLM itself: its loader makes the guardrails from the
# config, and its request handling, routing and hook dispatch carry each call
# to a stand-in provider. The tests above hand the hooks a request built by
# hand; these show what LiteLLM really hands them on each judged route.

_COMPACTION = {
    "id": "resp_compaction_1",
    "object": "response.compaction",
    "created_at": 1,
    "output": [
        {
            "id": "cmp_1",
            "type": "compaction",
            "encrypted_content": "not-a-real-compaction",
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
}


def _stand_in_provider(
    asked: list[str], failing: dict[str, int] | None = None
) -> Starlette:
    """An OpenAI-compatible provider that answers each call with a recorded reply looking up the weather in Paris, streamed where the call asks.

    A model `failing` names is answered with a 500, as many times as it says. Where any model may fail, each call is recorded in `asked` as `route:model`.
    """
    # a copy, so cases that share a parameter each start with its failures
    failing = dict(failing) if failing is not None else {}

    def answering(name: str, whole: Callable[[], Any]) -> Any:
        async def answer(http: HttpRequest) -> HttpResponse:
            sent = await http.json()
            model = str(sent.get("model"))
            asked.append(f"{name}:{model}" if failing else name)
            if failing.get(model, 0) > 0:
                failing[model] -= 1
                return JSONResponse(
                    {
                        "error": {
                            "message": "The provider failed.",
                            "type": "server_error",
                        }
                    },
                    status_code=500,
                )
            if sent.get("stream"):
                return HttpResponse(
                    (DATA / f"{name}.sse").read_bytes(),
                    media_type="text/event-stream",
                )
            return JSONResponse(whole())

        return answer

    def recorded(name: str) -> Callable[[], Any]:
        return lambda: json.loads((DATA / name).read_text())

    return Starlette(
        routes=[
            Route(
                "/v1/chat/completions",
                answering("openai-chat", recorded("openai-chat.json")),
                methods=["POST"],
            ),
            Route(
                "/v1/responses",
                answering("openai-responses", recorded("openai-responses.json")),
                methods=["POST"],
            ),
            Route(
                "/v1/responses/compact",
                answering("openai-compaction", lambda: _COMPACTION),
                methods=["POST"],
            ),
        ]
    )


_MASTER_KEY = "sk-master"
# the guardrails LiteLLM's loader made for the test running, whose connections
# to their sidecars `_through_litellm` closes
_MADE_BY_LITELLM: list[Any] = []


@contextmanager
def _litellm_with(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
    sentinels: list[dict[str, Any]],
    router_first: bool = False,
    models: list[dict[str, Any]] | None = None,
    **router_settings: Any,
) -> Generator[Any]:
    """LiteLLM's proxy app, with one model at `provider` and a guardrail made by LiteLLM's own loader for each of `sentinels`, its config entry's `litellm_params` beyond the guardrail and its mode. Yields LiteLLM's router.

    LiteLLM's proxy, started from a config file, makes its guardrails and then its router, which then holds none of them. With `router_first`, the router is made first, as where LiteLLM loads a config again in a running proxy, and LiteLLM's loader adds each guardrail to it.

    `models` replaces the one model, each as its `model_name`, the `model` the provider is asked for, and any more of its `litellm_params`, such as `guardrails`. `router_settings` go to the router, such as `fallbacks` and `num_retries`.
    """
    import litellm
    from litellm.proxy.guardrails import (  # pyright: ignore[reportMissingTypeStubs]
        guardrail_registry,
    )
    from litellm.proxy.guardrails.init_guardrails import (  # pyright: ignore[reportMissingTypeStubs]
        init_guardrails_v2,  # pyright: ignore[reportUnknownVariableType]
    )
    from litellm.router import Router

    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    _without_eval_route(proxy)
    router = Router(
        model_list=[
            {
                "model_name": model["model_name"],
                "litellm_params": {
                    "model": f"openai/{model.get('model', 'a-model')}",
                    "api_key": "sk-provider",
                    "api_base": f"{provider}/v1",
                }
                | {
                    name: value
                    for name, value in model.items()
                    if name not in ("model_name", "model")
                },
            }
            for model in (models or [{"model_name": "a-model"}])
        ],
        **router_settings,
    )
    monkeypatch.setattr(proxy, "master_key", _MASTER_KEY)
    monkeypatch.setattr(proxy, "llm_router", router if router_first else None)
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(
        guardrail_registry,
        "IN_MEMORY_GUARDRAIL_HANDLER",
        guardrail_registry.InMemoryGuardrailHandler(),
    )
    module: Any = importlib.import_module("inspect_sentinel_litellm._guardrail")
    monkeypatch.setattr(module, "_SETTINGS_BY_NAME", {})
    made: list[Any] = []
    making = module.LiteLLMGuardrail.__init__

    def recorded(self: Any, *args: Any, **kwargs: Any) -> None:
        making(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(module.LiteLLMGuardrail, "__init__", recorded)
    init_guardrails_v2(
        all_guardrails=[
            {
                "guardrail_name": sentinel.get("guardrail_name", "sentinel"),
                "litellm_params": {
                    "guardrail": "inspect_sentinel_litellm.LiteLLMGuardrail",
                    "mode": ["pre_call", "post_call"],
                    "default_on": True,
                }
                | {
                    name: value
                    for name, value in sentinel.items()
                    if name != "guardrail_name"
                },
            }
            for sentinel in sentinels
        ],
        config_file_path=str(tmp_path / "config.yaml"),
    )
    proxy.llm_router = router
    _MADE_BY_LITELLM[:] = made
    try:
        yield router
    finally:
        _MADE_BY_LITELLM.clear()
        _without_eval_route(proxy)


def _through_litellm(path: str, body: dict[str, Any]) -> httpx.Response:
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")

    async def send() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy.app), base_url="http://litellm"
        ) as client:
            try:
                return await client.post(
                    path,
                    json=body,
                    headers={"authorization": f"Bearer {_MASTER_KEY}"},
                    timeout=30,
                )
            finally:
                # each guardrail's connection was made on this event loop
                for guardrail in _MADE_BY_LITELLM:
                    await guardrail.aclose()

    return asyncio.run(send())


_THROUGH_LITELLM = [
    pytest.param(
        path,
        body | ({"stream": True} if streamed else {}),
        streamed,
        id=f"{path}{', streamed' if streamed else ''}",
    )
    for path, body, streams in (
        (
            "/v1/chat/completions",
            {"model": "a-model", "max_tokens": 100, "messages": [_QUESTION]},
            True,
        ),
        (
            "/v1/messages",
            {"model": "a-model", "max_tokens": 100, "messages": [_QUESTION]},
            True,
        ),
        (
            "/v1/responses",
            {"model": "a-model", "max_output_tokens": 100, "input": [_QUESTION]},
            True,
        ),
        # a compaction's reply is never a stream
        ("/v1/responses/compact", {"model": "a-model", "input": [_QUESTION]}, False),
    )
    for streamed in ((False, True) if streams else (False,))
]


@pytest.mark.parametrize(("path", "body", "streamed"), _THROUGH_LITELLM)
def test_each_judged_route_through_litellm_asks_the_sentinel_and_keeps_a_refused_reply_from_the_caller(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    path: str,
    body: dict[str, Any],
    streamed: bool,
) -> None:
    calls: list[Any] = []
    asked: list[str] = []
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(
            _scripted(calls, _result({"action": "pass"}), _result(_REFUSAL))
        ) as sidecar,
        _litellm_with(monkeypatch, tmp_path, provider, [{"api_base": sidecar}]),
    ):
        answer = _through_litellm(path, body)

    # the provider was called, the sentinel was asked about the request and
    # its reply, and its refusal reached the caller in the reply's place
    assert len(asked) == 1
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]
    assert "Not allowed." in answer.text
    assert not _shows_a_tool_call(answer.text)
    assert "not-a-real-compaction" not in answer.text
    if not streamed:
        assert answer.status_code == 403


class _Picking:
    """A router's settings that pick the guardrail entry `pick` names."""

    def __init__(self, settings: Callable[[], Any], pick: Callable[..., Any]) -> None:
        self._settings = settings()
        self.guardrail = pick

    def __getattr__(self, name: str) -> Any:
        return getattr(self._settings, name)


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("kept_by", [0, 1], ids=["the first entry", "the second"])
def test_a_reply_goes_to_the_sentinel_that_was_asked_about_its_request_when_litellm_balances_one_name_across_entries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kept_by: int, streamed: bool
) -> None:
    # LiteLLM spreads the calls of a guardrail named by more than one entry
    # across them, picking an entry for each request's pre-call hook, and
    # calls the reply hooks on the first entry only
    calls: tuple[list[Any], list[Any]] = ([], [])
    asked: list[str] = []
    scripts = [_result({"action": "pass"}), _result(_REFUSAL)]
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(_scripted(calls[0], *scripts)) as first,
        _serving(_scripted(calls[1], *scripts)) as second,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [{"api_base": first}, {"api_base": second}],
            router_first=True,
        ) as router,
    ):
        # LiteLLM's pick, made certain: 1.105.0 asks its router's
        # `get_available_guardrail`, and later releases its router's settings
        def pick(*_: Any, **__: Any) -> Any:
            return router.guardrail_list[kept_by]

        monkeypatch.setattr(router, "get_available_guardrail", pick)
        if hasattr(router, "settings"):
            monkeypatch.setattr(
                router, "settings", partial(_Picking, router.settings, pick)
            )
        answer = _through_litellm(
            "/v1/chat/completions",
            {"model": "a-model", "max_tokens": 100, "messages": [_QUESTION]}
            | ({"stream": True} if streamed else {}),
        )

    # the sentinel that was asked about the request is asked about its reply,
    # and the other is asked nothing
    assert [call["method"] for call in calls[kept_by]] == [
        "judge_request",
        "judge_reply",
    ]
    assert calls[1 - kept_by] == []
    assert "Not allowed." in answer.text
    assert not _shows_a_tool_call(answer.text)


def test_litellm_started_from_its_config_sends_every_call_of_a_name_to_its_first_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Started from a config file, LiteLLM makes its router after its
    # guardrails, and so holds no entries to spread a name's calls across.
    calls: tuple[list[Any], list[Any]] = ([], [])
    asked: list[str] = []
    scripts = [_result({"action": "pass"}), _result(_REFUSAL)]
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(_scripted(calls[0], *scripts)) as first,
        _serving(_scripted(calls[1], *scripts)) as second,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [{"api_base": first}, {"api_base": second}],
        ),
    ):
        answer = _through_litellm(
            "/v1/chat/completions",
            {"model": "a-model", "max_tokens": 100, "messages": [_QUESTION]},
        )

    assert [call["method"] for call in calls[0]] == ["judge_request", "judge_reply"]
    assert calls[1] == []
    assert answer.status_code == 403
    assert "Paris" not in answer.text


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize(
    "differing",
    [
        pytest.param({"default_on": False}, id="one not on by default"),
        pytest.param({"mask_request_content": True}, id="one masking its logs"),
    ],
)
def test_two_entries_of_one_name_that_litellm_both_runs_judge_a_request_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    differing: dict[str, Any],
    streamed: bool,
) -> None:
    # LiteLLM registers both entries of a name where their settings differ,
    # and runs both on a request that names the guardrail
    litellm: Any = importlib.import_module("litellm")

    calls: list[Any] = []
    asked: list[str] = []
    passed = _result({"action": "pass"})
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(_scripted(calls, passed, passed, passed, passed)) as sidecar,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [{"api_base": sidecar}, {"api_base": sidecar} | differing],
        ),
    ):
        registered: list[Any] = [
            callback
            for callback in litellm.callbacks
            if type(callback).__name__ == "LiteLLMGuardrail"
        ]
        answer = _through_litellm(
            "/v1/chat/completions",
            {
                "model": "a-model",
                "max_tokens": 100,
                "messages": [_QUESTION],
                "guardrails": ["sentinel"],
            }
            | ({"stream": True} if streamed else {}),
        )

    assert len(registered) == 2
    assert answer.status_code == 200
    assert "error" not in answer.text
    # one exchange for the name, whose reply is judged once
    requests = [
        call["params"]["id"] for call in calls if call["method"] == "judge_request"
    ]
    replies = [
        call["params"]["id"] for call in calls if call["method"] == "judge_reply"
    ]
    assert len(requests) == 1
    assert replies == requests


_CONTEXT = "It is sunny in Paris."
_ASKING_CHAT = {"max_tokens": 100, "messages": [_QUESTION]}


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize(
    ("path", "asking"),
    [
        pytest.param("/v1/chat/completions", _ASKING_CHAT, id="chat"),
        pytest.param(
            "/v1/responses",
            {"max_output_tokens": 100, "input": "What is the weather?"},
            id="responses",
        ),
    ],
)
def test_a_request_litellm_adds_vector_store_context_to_after_it_was_judged_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    path: str,
    asking: dict[str, Any],
    streamed: bool,
) -> None:
    # LiteLLM retrieves the context after the guardrail has judged the
    # request, and shows the guardrail each message it adds
    litellm: Any = importlib.import_module("litellm")
    registry: Any = importlib.import_module(
        "litellm.vector_stores.vector_store_registry"
    )

    calls: list[Any] = []
    asked: list[str] = []
    passed = _result({"action": "pass"})

    async def search(**_: Any) -> dict[str, Any]:
        return {
            "object": "vector_store.search_results.page",
            "search_query": "What is the weather?",
            "data": [{"score": 1.0, "content": [{"type": "text", "text": _CONTEXT}]}],
        }

    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        registry.VectorStoreRegistry(
            [{"vector_store_id": "vs-1", "custom_llm_provider": "openai"}]
        ),
    )
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(_scripted(calls, passed, passed)) as sidecar,
        _litellm_with(
            monkeypatch, tmp_path, provider, [{"api_base": sidecar}]
        ) as router,
    ):
        monkeypatch.setattr(router, "avector_store_search", search)
        answer = _through_litellm(
            path,
            {"model": "a-model", "vector_store_ids": ["vs-1"]}
            | asking
            | ({"stream": True} if streamed else {}),
        )

    # refused before any of it reached the provider
    assert answer.status_code == 400
    assert "vector store" in answer.text
    assert asked == []
    # the sentinel was asked about the request once, and told how it ended,
    # so its exchange isn't left open; it was never shown the context
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]
    assert calls[1]["params"]["id"] == calls[0]["params"]["id"]
    assert _CONTEXT not in json.dumps(calls)


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize(
    ("skill", "refused"),
    [
        pytest.param("litellm_skill_weather", True, id="a skill litellm keeps"),
        pytest.param("skill_01weather", False, id="a provider's own skill"),
    ],
)
def test_a_request_naming_a_skill_litellm_keeps_is_refused_unasked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    path: str,
    skill: str,
    refused: bool,
    streamed: bool,
) -> None:
    # LiteLLM's skills hook adds the text of a skill it keeps to the request
    # among the pre-call hooks, after a guardrail before it has judged it
    calls: list[Any] = []
    asked: list[str] = []
    passed = _result({"action": "pass"})
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(_scripted(calls, passed, passed)) as sidecar,
        _litellm_with(monkeypatch, tmp_path, provider, [{"api_base": sidecar}]),
    ):
        answer = _through_litellm(
            path,
            {
                "model": "a-model",
                "container": {"skills": [{"type": "custom", "skill_id": skill}]},
            }
            | _ASKING_CHAT
            | ({"stream": True} if streamed else {}),
        )

    if refused:
        assert answer.status_code == 400
        assert "Skills LiteLLM keeps" in answer.text
        assert asked == []
        assert calls == []
    else:
        # asked about, whatever LiteLLM then makes of a provider's own skill
        # for a model it isn't Anthropic's (1.114.1 refuses it on
        # `/v1/messages`)
        assert "Skills LiteLLM keeps" not in answer.text
        assert [call["method"] for call in calls][:1] == ["judge_request"]


_COPYING = """
from litellm.integrations.custom_guardrail import CustomGuardrail


class Copying(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        return data.copy()
"""


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize(
    ("path", "asking"),
    [
        pytest.param("/v1/chat/completions", _ASKING_CHAT, id="chat"),
        pytest.param(
            "/v1/responses",
            {"max_output_tokens": 100, "input": "What is the weather?"},
            id="responses",
        ),
    ],
)
def test_a_request_handed_to_a_copy_in_a_new_dict_is_judged_once_for_its_name(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    path: str,
    asking: dict[str, Any],
    streamed: bool,
) -> None:
    # a guardrail between two entries of one name hands the second a copy of
    # the request's dict, as some of LiteLLM's own hooks do
    litellm: Any = importlib.import_module("litellm")
    (tmp_path / "copying.py").write_text(_COPYING)
    # LiteLLM imports the copying guardrail by its module name
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])

    calls: list[Any] = []
    asked: list[str] = []
    passed = _result({"action": "pass"})
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(_scripted(calls, passed, passed)) as sidecar,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [
                {"api_base": sidecar},
                {
                    "guardrail_name": "copying",
                    "guardrail": "copying.Copying",
                    "mode": "pre_call",
                },
                {"api_base": sidecar},
            ],
        ),
    ):
        registered = [type(c).__name__ for c in litellm.callbacks]
        answer = _through_litellm(
            path,
            {"model": "a-model"} | asking | ({"stream": True} if streamed else {}),
        )

    sentinels = [i for i, name in enumerate(registered) if name == "LiteLLMGuardrail"]
    if len(sentinels) == 2:
        # the copying guardrail runs between the two entries
        assert sentinels[0] < registered.index("Copying") < sentinels[1]
    else:
        # LiteLLM registered one entry of the name
        assert len(sentinels) == 1 and "Copying" in registered
    assert answer.status_code == 200
    assert _shows_a_tool_call(answer.text)
    assert len(asked) == 1
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]
    assert calls[1]["params"]["id"] == calls[0]["params"]["id"]


@pytest.mark.parametrize(
    "differing",
    [
        pytest.param({}, id="only where their sidecars are"),
        pytest.param({"mask_request_content": True}, id="in another setting too"),
    ],
)
def test_an_entry_whose_sidecar_gives_no_answer_leaves_the_request_to_the_next_entry_of_its_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, differing: dict[str, Any]
) -> None:
    litellm: Any = importlib.import_module("litellm")

    calls: list[Any] = []
    asked: list[str] = []
    passed = _result({"action": "pass"})
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(_scripted(calls, passed, passed)) as live,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [
                # nothing listens on port 9 of this host
                {"api_base": "http://127.0.0.1:9", "unreachable_fallback": "fail_open"},
                {"api_base": live, "unreachable_fallback": "fail_open"} | differing,
            ],
        ),
    ):
        registered: list[Any] = [
            callback
            for callback in litellm.callbacks
            if type(callback).__name__ == "LiteLLMGuardrail"
        ]
        answer = _through_litellm(
            "/v1/chat/completions", {"model": "a-model"} | _ASKING
        )

    assert answer.status_code == 200
    if len(registered) == 2:
        # LiteLLM ran both entries: the live sentinel judged the request and
        # its reply
        assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]
    else:
        # LiteLLM ran the first entry alone, whose sidecar gave no answer, and
        # `fail_open` let the request through
        assert calls == []


_ASKING = {"max_tokens": 100, "messages": [_QUESTION]}


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize(
    ("models", "failing", "router_settings"),
    [
        pytest.param(
            [
                {"model_name": "a-model", "model": "broken"},
                {"model_name": "b-model", "model": "working"},
            ],
            {"broken": 1},
            {"fallbacks": [{"a-model": ["b-model"]}], "num_retries": 0},
            id="a fallback to another model",
        ),
        pytest.param(
            [{"model_name": "a-model", "model": "flaky"}],
            {"flaky": 1},
            {"num_retries": 1, "retry_after": 0},
            id="a retry of the same model",
        ),
    ],
)
def test_a_request_litellm_sends_more_than_once_is_one_exchange_whose_reply_is_judged_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    models: list[dict[str, Any]],
    failing: dict[str, int],
    router_settings: dict[str, Any],
    streamed: bool,
) -> None:
    calls: list[Any] = []
    asked: list[str] = []
    passed = _result({"action": "pass"})
    with (
        _serving(_stand_in_provider(asked, failing)) as provider,
        _serving(_scripted(calls, passed, passed)) as sidecar,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [{"api_base": sidecar}],
            models=models,
            **router_settings,
        ),
    ):
        answer = _through_litellm(
            "/v1/chat/completions",
            {"model": "a-model"} | _ASKING | ({"stream": True} if streamed else {}),
        )

    # the provider failed once, and answered the second time
    assert len(asked) == 2
    assert answer.status_code == 200
    # the sentinel was asked about the request once, and about its reply once
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]
    assert calls[1]["params"]["id"] == calls[0]["params"]["id"]
    assert calls[1]["params"]["status"] == 200


def test_a_provider_error_through_litellm_is_shown_to_the_sentinel_as_how_the_request_ended(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[Any] = []
    asked: list[str] = []
    with (
        _serving(_stand_in_provider(asked, {"broken": 9})) as provider,
        _serving(_scripted(calls, _result({"action": "pass"}), _result({}))) as sidecar,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [{"api_base": sidecar}],
            models=[{"model_name": "a-model", "model": "broken"}],
            num_retries=0,
        ),
    ):
        answer = _through_litellm(
            "/v1/chat/completions", {"model": "a-model"} | _ASKING
        )

    assert answer.status_code == 500
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]
    assert calls[1]["params"]["id"] == calls[0]["params"]["id"]
    assert calls[1]["params"]["status"] == 500


@pytest.mark.parametrize(
    "models",
    [
        pytest.param(
            [{"model_name": "a-model", "model": "working", "guardrails": ["sentinel"]}],
            id="the one model",
        ),
        pytest.param(
            [
                {
                    "model_name": "a-model",
                    "model": "broken",
                    "guardrails": ["sentinel"],
                },
                {
                    "model_name": "b-model",
                    "model": "working",
                    "guardrails": ["sentinel"],
                },
            ],
            id="the first model and its fallback",
        ),
    ],
)
def test_a_sentinel_switched_on_for_the_first_model_a_request_asks_for_judges_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, models: list[dict[str, Any]]
) -> None:
    # LiteLLM shows the request to the guardrails of the model it asks for
    # before it sends any attempt
    calls: list[Any] = []
    asked: list[str] = []
    passed = _result({"action": "pass"})
    with (
        _serving(_stand_in_provider(asked, {"broken": 1})) as provider,
        _serving(_scripted(calls, passed, passed)) as sidecar,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [{"api_base": sidecar, "default_on": False}],
            models=models,
            fallbacks=[{"a-model": ["b-model"]}],
            num_retries=0,
        ),
    ):
        answer = _through_litellm(
            "/v1/chat/completions", {"model": "a-model"} | _ASKING
        )

    assert answer.status_code == 200
    assert [call["method"] for call in calls] == ["judge_request", "judge_reply"]
    assert calls[1]["params"]["id"] == calls[0]["params"]["id"]


def _shows_a_tool_call(text: str) -> bool:
    """Whether a reply, whole or streamed, carries a tool call's arguments.

    A streamed chat reply splits an argument such as a city across deltas, and a Responses stream repeats the request's tools, a tool's name among them, so neither the argument nor the name shows that a tool call got out.
    """
    return any(mark in text for mark in ('"arguments"', '"partial_json"', '"tool_use"'))


# the name the proxy's hook is shown, and the one LiteLLM gives the call as it
# sends it to a model
@pytest.mark.parametrize(
    ("shown", "sent"),
    [("image_generation", "aimage_generation"), ("moderation", "amoderation")],
)
def test_a_call_let_through_unjudged_is_let_go_as_litellm_sends_it_to_a_model(
    monkeypatch: pytest.MonkeyPatch, shown: str, sent: str
) -> None:
    guardrail = _make(
        monkeypatch, "https://sentinel.example", default_on=False, pass_unjudged=[shown]
    )
    data: dict[str, Any] = {
        "model": "a-model",
        "guardrails": ["sentinel"],
        "metadata": {},
        "proxy_server_request": {"body": {"model": "a-model"}},
    }

    async def run() -> Any:
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, shown)
            return await guardrail.async_pre_call_deployment_hook(data, sent)
        finally:
            await guardrail.aclose()

    assert asyncio.run(run()) is data


def test_a_call_litellm_makes_for_itself_is_not_taken_for_a_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # LiteLLM's health checks call a model with its own settings, its
    # guardrails among them, and no request to the proxy
    guardrail = _make(monkeypatch, "https://sentinel.example", default_on=False)
    kwargs: dict[str, Any] = {
        "model": "a-model",
        "guardrails": ["sentinel"],
        "messages": [{"role": "user", "content": "ping"}],
    }

    async def run() -> Any:
        try:
            return await guardrail.async_pre_call_deployment_hook(kwargs, "acompletion")
        finally:
            await guardrail.aclose()

    assert asyncio.run(run()) is kwargs


def test_an_attempt_whose_record_of_the_request_is_null_is_not_taken_for_a_health_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a fallback model's settings are merged into the attempt after LiteLLM
    # writes its record, so the record can be replaced, null among the values
    guardrail = _make(monkeypatch, "https://sentinel.example", default_on=False)
    kwargs: dict[str, Any] = {
        "model": "a-model",
        "guardrails": ["sentinel"],
        "metadata": {},
        "proxy_server_request": None,
    }

    async def run() -> Any:
        try:
            return await guardrail.async_pre_call_deployment_hook(kwargs, "acompletion")
        finally:
            await guardrail.aclose()

    with pytest.raises(HTTPException) as refused:
        asyncio.run(run())
    assert refused.value.status_code == 400


def test_a_sentinel_switched_on_only_for_the_model_of_a_moderation_call_refuses_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # On some routes LiteLLM applies a model's guardrails only as it sends the
    # call to the model, with no fallback, so the guardrail is never shown
    # the request. The refusal names the call and what to switch on instead.
    calls: list[Any] = []
    asked: list[str] = []
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(_scripted(calls)) as sidecar,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [{"api_base": sidecar, "default_on": False}],
            models=[
                {
                    "model_name": "a-model",
                    "model": "working",
                    "guardrails": ["sentinel"],
                }
            ],
        ),
    ):
        answer = _through_litellm(
            "/v1/moderations", {"model": "a-model", "input": "hi"}
        )

    assert asked == []
    assert calls == []
    assert answer.status_code == 400
    # the call type LiteLLM gives the call as it sends it, not the route list
    assert "`amoderation`" in answer.text and "default_on" in answer.text
    assert "fallback" in answer.text


# LiteLLM takes a model's guardrails as a list or as one name
@pytest.mark.parametrize(
    "named", [["sentinel"], "sentinel"], ids=["a list", "one name"]
)
def test_a_sentinel_switched_on_only_for_a_fallback_model_refuses_the_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, named: object
) -> None:
    # LiteLLM shows the guardrail nothing of the request before it sends the
    # attempt at the fallback, and may run none of its reply hooks
    calls: list[Any] = []
    asked: list[str] = []
    with (
        _serving(_stand_in_provider(asked, {"broken": 1})) as provider,
        _serving(_scripted(calls)) as sidecar,
        _litellm_with(
            monkeypatch,
            tmp_path,
            provider,
            [{"api_base": sidecar, "default_on": False}],
            models=[
                {"model_name": "a-model", "model": "broken"},
                {
                    "model_name": "b-model",
                    "model": "working",
                    "guardrails": named,
                },
            ],
            fallbacks=[{"a-model": ["b-model"]}],
            num_retries=0,
        ),
    ):
        answer = _through_litellm(
            "/v1/chat/completions", {"model": "a-model"} | _ASKING
        )

    # the fallback model was never asked, nor the sentinel
    assert asked == ["openai-chat:broken"]
    assert calls == []
    assert answer.status_code >= 400
    assert not _shows_a_tool_call(answer.text)


def test_guardrails_of_one_name_that_differ_but_for_where_their_sidecars_are_are_warned_of(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="inspect_sentinel_litellm"):
        _make(monkeypatch, "https://one.example")
        # a copy elsewhere is a copy
        _make(monkeypatch, "https://two.example")
        assert caplog.records == []
        _make(monkeypatch, "https://three.example", unreachable_fallback="fail_open")
        # another name is another guardrail
        _make(
            monkeypatch,
            "https://four.example",
            guardrail_name="another",
            max_reply_bytes=1024,
        )

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "'sentinel'" in message and "unreachable_fallback" in message


# Gemini, on LiteLLM's native Google routes: `/v1beta/models/<model>:generateContent`
# and `:streamGenerateContent`, which LiteLLM serves for a model of any
# provider, writing the reply as Gemini's.

_GEMINI_TOOLS = [
    {
        "functionDeclarations": [
            {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            }
        ]
    }
]


def _gemini_asked(question: str = "What is the weather?") -> dict[str, Any]:
    """A Gemini request's body, as google-genai writes it."""
    return {
        "contents": [{"role": "user", "parts": [{"text": question}]}],
        "tools": _GEMINI_TOOLS,
    }


# what LiteLLM's Google routes add to the request's fields: the model named in
# the path and, on the stream route, `stream` and LiteLLM's flags for writing
# the stream
_GEMINI_ROUTE_ADDS: dict[str, Any] = {"model": "gemini-test"}
_GEMINI_STREAM_ROUTE_ADDS: dict[str, Any] = {
    "model": "gemini-test",
    "stream": True,
    "_litellm_skip_openai_stream_done": True,
    "_litellm_raw_sse_stream": True,
}


def _gemini_reply(*cities: str) -> dict[str, Any]:
    # a turn that looks up the weather in each city, its calls without ids,
    # as Gemini often sends them
    parts = [
        {"functionCall": {"name": "get_weather", "args": {"location": city}}}
        for city in cities
    ]
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 3,
            "totalTokenCount": 8,
        },
        "modelVersion": "gemini-test",
    }


def _gemini_whole(*cities: str) -> Callable[[], Any]:
    """The reply LiteLLM hands a guardrail for a Gemini model: its own class."""

    def whole() -> Any:
        kind: Any = importlib.import_module("litellm.types.google_genai.main")
        reply = kind.GenerateContentResponse(**_gemini_reply(*cities))
        reply._hidden_params = _notes()
        return reply

    return whole


def _gemini_converted(*cities: str) -> Callable[[], Any]:
    """The reply LiteLLM hands a guardrail for a model of another provider, which it converts to Gemini's: a dict."""
    return lambda: _gemini_reply(*cities) | {"_hidden_params": _notes()}


def _gemini_stream(*cities: str) -> Callable[[], list[Any]]:
    """A Gemini stream as LiteLLM hands it to a guardrail: the provider's events, as bytes, a call in each and the last ending the turn."""

    def stream() -> list[Any]:
        whole = _gemini_reply(*cities)
        [candidate] = whole["candidates"]
        chunks = [
            {
                "candidates": [
                    {"content": {"role": "model", "parts": [part]}, "index": 0}
                ]
            }
            for part in candidate["content"]["parts"][:-1]
        ]
        last = {
            **candidate,
            "content": {"role": "model", "parts": candidate["content"]["parts"][-1:]},
        }
        chunks.append({**whole, "candidates": [last]})
        return [f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks]

    return stream


def _gemini_on(
    streamed: bool, *cities: str, question: str = "What is the weather?"
) -> _On:
    if streamed:
        return _On(
            "agenerate_content_stream",
            "google",
            "google-stream-generate-content",
            _gemini_asked(question) | _GEMINI_STREAM_ROUTE_ADDS,
            _gemini_whole(*cities),
            _gemini_stream(*cities),
            notes="metadata",
        )
    return _On(
        "agenerate_content",
        "google",
        "google-generate-content",
        _gemini_asked(question) | _GEMINI_ROUTE_ADDS,
        _gemini_whole(*cities),
        _gemini_stream(*cities),
        notes="metadata",
    )


def _gemini_calls(reply: Any, streamed: bool) -> list[dict[str, Any]]:
    # the turn's calls, as the caller is sent them
    if streamed:
        chunks = stream_events(b"".join(reply))
    else:
        chunks = [_written(reply) if isinstance(reply, BaseModel) else reply]
    return [
        part["functionCall"]
        for chunk in chunks
        for candidate in chunk["candidates"]
        for part in candidate["content"]["parts"]
    ]


@pytest.mark.parametrize(
    ("streamed", "converted"),
    [(False, False), (False, True), (True, False)],
    ids=["whole", "whole, converted by LiteLLM", "streamed"],
)
def test_a_gemini_turn_is_judged_on_litellms_google_routes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, streamed: bool, converted: bool
) -> None:
    def on(*cities: str, question: str) -> _On:
        route = _gemini_on(streamed, *cities, question=question)
        return replace(route, whole=_gemini_converted(*cities)) if converted else route

    allowed = on("Paris", question="Weather in Paris?")
    rejected = on("Paris", "Tokyo", question="Weather in Paris and Tokyo?")
    refusal: HTTPException | None = None
    refused: Any = None
    with _sidecar("Tokyo", tmp_path) as url:
        _, passed = _exchange(
            _make(monkeypatch, url), allowed, _data(allowed), streamed
        )
        try:
            _, refused = _exchange(
                _make(monkeypatch, url), rejected, _data(rejected), streamed
            )
        except HTTPException as raised:
            refusal = raised

    # The call had no id, so the caller is handed it under the one the
    # sidecar issued, in the form LiteLLM had the reply.
    if not streamed:
        assert type(passed) is type(allowed.whole())
    [call] = _gemini_calls(passed, streamed)
    assert call["id"].startswith("call_sentinel_")
    assert call["args"] == {"location": "Paris"}
    # A turn with a rejected call is refused whole, in Gemini's own error.
    if streamed:
        [event] = refused
        [error] = stream_events(event.encode())
        assert (error["error"]["code"], error["error"]["status"]) == (
            400,
            "INVALID_ARGUMENT",
        )
        assert "Tokyo is not allowed." in error["error"]["message"]
    else:
        assert refusal is not None
        assert refusal.status_code == 400
        assert "Tokyo is not allowed." in str(refusal.detail)


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
def test_the_sidecar_is_shown_a_gemini_request_without_what_litellms_route_adds(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    on = _gemini_on(streamed, "Paris")
    data = _data(on)
    added = _GEMINI_STREAM_ROUTE_ADDS if streamed else _GEMINI_ROUTE_ADDS
    replacement = _gemini_asked("A call was rejected.")
    calls: list[Any] = []

    with _serving(
        _scripted(
            calls,
            _result({"action": "replace", "body": replacement}),
            _result({"action": "pass"}),
        )
    ) as url:
        _exchange(_make(monkeypatch, url), on, data, streamed)

    params = calls[0]["params"]
    assert (params["provider"], params["format"], params["model"]) == (
        "google",
        on.format,
        "gemini-test",
    )
    # the request as Gemini reads it, the model and stream named by the path
    assert params["body"] == _gemini_asked()
    # the replacement is sent on, and what the route added stays as it was
    assert {name: data[name] for name in replacement} == replacement
    assert {name: data[name] for name in added} == added


@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
@pytest.mark.parametrize("config", [{"temperature": 2}, {}, [], "", False], ids=repr)
def test_a_gemini_request_that_sets_config_is_refused_unasked(
    monkeypatch: pytest.MonkeyPatch, fallback: str, config: object
) -> None:
    # LiteLLM's Google routes take the generation settings from `config`, in
    # place of the `generationConfig` the sidecar would judge. An empty one
    # counts: for it LiteLLM 1.105.0 sends Gemini no settings at all.
    calls: list[Any] = []
    on = _gemini_on(False, "Paris")
    data = _data(on) | {
        "generationConfig": {"maxOutputTokens": 5},
        "config": config,
    }

    with _serving(_scripted(calls)) as url:
        with pytest.raises(HTTPException) as refused:
            _exchange(
                _make(monkeypatch, url, unreachable_fallback=fallback), on, data, False
            )

    assert refused.value.status_code == 400
    assert "`config`" in str(refused.value.detail)
    assert calls == []


def _read_by_google_genai(written: bytes, status: int, content_type: str) -> list[Any]:
    """The chunks google-genai reads from what LiteLLM answered a streamed Gemini request with."""
    genai: Any = importlib.import_module("google.genai")

    async def answer(_: HttpRequest) -> HttpResponse:
        return HttpResponse(written, status_code=status, media_type=content_type)

    async def read(url: str) -> list[Any]:
        client = genai.Client(
            api_key="a-key",
            http_options={"base_url": url, "api_version": "v1beta"},
        )
        stream = await client.aio.models.generate_content_stream(
            model="gemini-test", contents="What is the weather?"
        )
        return [chunk async for chunk in stream]

    path = "/v1beta/models/gemini-test:streamGenerateContent"
    with _serving(Starlette(routes=[Route(path, answer, methods=["POST"])])) as url:
        return asyncio.run(read(url))


_GEMINI_KEEPALIVE = base64.b64encode(b"\n").decode()


@pytest.mark.parametrize(
    "kept_alive", [False, True], ids=["at once", "after a keepalive"]
)
def test_a_refused_gemini_stream_is_raised_by_google_genai_from_what_litellm_writes(
    monkeypatch: pytest.MonkeyPatch, kept_alive: bool
) -> None:
    on = _gemini_on(True, "Paris")
    refusal = {"kind": "refuse", "status": 403, "message": "Not allowed."}
    outputs = (
        [{"kind": "release", "data": _GEMINI_KEEPALIVE}, refusal]
        if kept_alive
        else [refusal]
    )

    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass", "release": "early"}
        if method == "next_release":
            if params["after"] == 0:
                return {"position": len(outputs), "outputs": outputs}
            return {"position": params["after"], "outputs": []}
        return {"taken": True}

    with _serving(_stand_in(answer)) as url:
        _, let_go = _within(
            10, lambda: _exchange(_make(monkeypatch, url), on, _data(on), True)
        )
    status, content_type, written = _as_litellm_answers(on, let_go, _data(on))
    errors: Any = importlib.import_module("google.genai.errors")

    # nothing went out, so LiteLLM answers with the refusal's status; after a
    # keepalive, the refusal ends the stream
    assert status == (200 if kept_alive else 403)
    with pytest.raises(errors.ClientError) as raised:
        _read_by_google_genai(written, status, content_type)
    assert (raised.value.code, raised.value.status, raised.value.message) == (
        403,
        "PERMISSION_DENIED",
        "Not allowed.",
    )


def test_a_gemini_keepalive_reaches_the_caller_before_the_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on = _gemini_on(True, "Paris")
    [sent] = on.stream()

    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass", "release": "early"}
        if method == "next_release":
            released = [
                {"kind": "release", "data": _GEMINI_KEEPALIVE},
                {"kind": "release", "data": base64.b64encode(sent).decode()},
                {"kind": "finished"},
            ]
            if params["after"] == 0:
                return {"position": len(released), "outputs": released}
            return {"position": params["after"], "outputs": []}
        return {"taken": True}

    with _serving(_stand_in(answer)) as url:
        _, let_go = _within(
            10, lambda: _exchange(_make(monkeypatch, url), on, _data(on), True)
        )
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")

    async def write() -> list[str]:
        written = proxy.async_data_generator(_chunks(let_go), _USER, _data(on))
        return [part async for part in written]

    # LiteLLM sends the caller whole events alone, so the keepalive goes out
    # as one, ahead of the reply, and google-genai skips it
    parts = asyncio.run(write())
    assert parts == ["\n\n", sent.decode()]
    [chunk] = _read_by_google_genai("".join(parts).encode(), 200, _EVENT_STREAM)
    assert chunk.function_calls[0].args == {"location": "Paris"}


@pytest.mark.parametrize("fallback", ["fail_open", "fail_closed"])
def test_a_gemini_reply_kept_alive_then_not_judged_goes_as_unjudged_replies_do(
    monkeypatch: pytest.MonkeyPatch, fallback: str
) -> None:
    on = _gemini_on(True, "Paris")
    error = b'data: {"error": {"code": 503, "message": "Not judged.", "status": "UNAVAILABLE"}}\n\n'

    def answer(method: str, params: dict[str, Any]) -> Any:
        if method == "judge_request":
            return {"action": "pass", "release": "early"}
        if method == "next_release":
            if params["after"] == 0:
                return {
                    "position": 1,
                    "outputs": [{"kind": "release", "data": _GEMINI_KEEPALIVE}],
                }
            if params["after"] == 1:
                ended = {
                    "kind": "error_event",
                    "data": base64.b64encode(error).decode(),
                    "not_judged": "error",
                }
                return {"position": 2, "outputs": [ended]}
            return {"position": params["after"], "outputs": []}
        return {"taken": True}

    with _serving(_stand_in(answer)) as url:
        guardrail = _make(monkeypatch, url, unreachable_fallback=fallback)
        _, reply = _within(10, lambda: _exchange(guardrail, on, _data(on), True))

    # Gemini's keepalive is a blank line, and holds nothing of the reply, so
    # the setting for a reply not judged still holds after it
    expected = b"".join(on.stream()) if fallback == "fail_open" else error
    assert b"".join(reply) == b"\n\n" + expected


# A request as google-genai 3.9.0 sent it to a stand-in for the Gemini API,
# recorded over HTTP: a tool it declares with `parameters_json_schema`, which
# LiteLLM's rewriting of a Gemini request for another provider leaves out
_GENAI_ASKED: dict[str, Any] = {
    "contents": [{"parts": [{"text": "Weather?"}], "role": "user"}],
    "tools": [
        {
            "functionDeclarations": [
                {
                    "description": "The weather in a city.",
                    "name": "get_weather",
                    "parameters_json_schema": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                }
            ]
        }
    ],
    "generationConfig": {"maxOutputTokens": 50},
}


@pytest.mark.parametrize("streamed", [False, True], ids=["whole", "streamed"])
def test_a_gemini_request_litellm_would_rewrite_for_another_provider_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, streamed: bool
) -> None:
    # Through LiteLLM's own app and router, with a model at an OpenAI
    # provider. LiteLLM writes the request again as a chat completion once the
    # sentinel has judged it, with `get_weather` taking no parameters, so the
    # model would be given other than what was judged.
    calls: list[Any] = []
    asked: list[str] = []
    method = "streamGenerateContent?alt=sse" if streamed else "generateContent"
    with (
        _serving(_stand_in_provider(asked)) as provider,
        _serving(
            _scripted(calls, _result({"action": "pass"}), _result({"taken": True}))
        ) as sidecar,
        _litellm_with(monkeypatch, tmp_path, provider, [{"api_base": sidecar}]),
    ):
        answer = _through_litellm(f"/v1beta/models/a-model:{method}", _GENAI_ASKED)

    # the sentinel judged the Gemini request, and the provider was never asked
    assert [call["method"] for call in calls][:1] == ["judge_request"]
    assert calls[0]["params"]["format"] == (
        "google-stream-generate-content" if streamed else "google-generate-content"
    )
    assert asked == []
    assert answer.status_code == 400
    assert "another provider" in answer.text
    # and it is handed the refusal as how the call ended, rather than left
    # waiting for a reply
    [ended] = calls[1:]
    assert (ended["method"], ended["params"]["status"]) == ("judge_reply", 400)


@pytest.mark.parametrize(
    ("call_type", "model", "refused"),
    [
        # as LiteLLM sends a Gemini request to a model it serves as Gemini
        ("agenerate_content", "gemini/gemini-test", False),
        ("agenerate_content_stream", "gemini/gemini-test", False),
        ("agenerate_content", "vertex_ai/gemini-2.5-flash", False),
        # and to one it serves by writing the request again
        ("agenerate_content", "openai/gpt-test", True),
        ("agenerate_content_stream", "anthropic/claude-test", True),
        ("agenerate_content", "vertex_ai/claude-sonnet-4@20250514", True),
        # what it then wrote, in another API
        ("acompletion", "openai/gpt-test", True),
        ("aresponses", "openai/gpt-test", True),
        ("anthropic_messages", "anthropic/claude-test", True),
        # not a model turn of an API the sentinel judges, so not a rewriting
        ("aembedding", "openai/an-embedding", False),
    ],
)
def test_an_attempt_litellm_rewrites_from_the_gemini_request_judged_is_refused(
    monkeypatch: pytest.MonkeyPatch, call_type: str, model: str, refused: bool
) -> None:
    # LiteLLM runs the per-attempt hook with the request as it sends it to a
    # model, and the model's provider: Gemini's own request for a model it
    # serves as Gemini, and for any other that request and then its rewriting
    on = _gemini_on(False, "Paris")
    data = _data(on)
    errors: Any = importlib.import_module("litellm.exceptions")

    async def run(url: str) -> Any:
        guardrail = _make(monkeypatch, url)
        try:
            await guardrail.async_pre_call_hook(_USER, None, data, on.call_type)
            attempt = {
                "model": model,
                "custom_llm_provider": model.partition("/")[0],
                "proxy_server_request": data["proxy_server_request"],
            }
            return await guardrail.async_pre_call_deployment_hook(attempt, call_type)
        finally:
            await guardrail.aclose()

    with _serving(_scripted([], _result({"action": "pass"}))) as url:
        if refused:
            with pytest.raises((HTTPException, errors.BadRequestError)) as refusal:
                asyncio.run(run(url))
            assert refusal.value.status_code == 400
            assert "another provider" in str(
                getattr(refusal.value, "detail", refusal.value)
            )
        else:
            asyncio.run(run(url))


# The paths of a request on LiteLLM's passthrough routes to Gemini and Vertex
# AI, as LiteLLM gives them to a guardrail, that ask for a Gemini model turn
_GEMINI_PASSTHROUGH_TURNS = [
    "/gemini/v1beta/models/gemini-test:generateContent",
    "/gemini/v1beta/models/gemini-test:streamGenerateContent",
    "/gemini/v1/models/gemini-test:generateContent",
    # forwarded to a `GEMINI_API_BASE` that has the version in its path
    "/gemini/models/gemini-test:generateContent",
    # LiteLLM resolves `..` and joins a doubled `/` before forwarding
    "/gemini/v1beta/files/../models/gemini-test:generateContent",
    "/gemini/v1beta/models//gemini-test:generateContent",
    # a `%3F` or `%23` the caller sent, which LiteLLM's route cuts the path at
    "/gemini/v1beta/models/gemini-test:generateContent?alt=sse",
    "/gemini/v1beta/models/gemini-test:generateContent#x",
    "/gemini/v1beta/models/gemini-test:GenerateContent",
    "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/gemini-test:generateContent",
    "/vertex-ai/v1beta1/publishers/google/models/gemini-test:streamGenerateContent",
    # a model name LiteLLM's router resolves
    "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/gcp/google/gemini-test:generateContent",
    # a tuned model: on Vertex AI the endpoint it is deployed on, and on the
    # Gemini API a resource of its own, as google-genai sends each
    "/vertex_ai/v1/projects/p/locations/l/endpoints/123:generateContent",
    "/vertex-ai/v1beta1/projects/p/locations/l/endpoints/123:streamGenerateContent",
    "/gemini/v1beta/tunedModels/a-tuned-model:generateContent",
    "/gemini/v1beta/tunedModels/a-tuned-model:streamGenerateContent",
    # a batch of turns, which the Gemini API takes in one request
    "/gemini/v1beta/models/gemini-test:batchGenerateContent",
    "/gemini/v1beta/tunedModels/a-tuned-model:batchGenerateContent",
    # the Gemini API's other methods that write a reply
    "/gemini/v1beta/models/aqa:generateAnswer",
    "/gemini/v1beta/models/text-test:generateText",
    # the Interactions API, on the Gemini API and on Vertex AI
    "/gemini/v1beta/interactions",
    "/vertex_ai/v1/projects/p/locations/l/interactions:create",
    "/vertex_ai/v1beta1/projects/p/locations/l/interactions:createStream",
    "/vertex_ai/v1/projects/p/locations/l/interactionsHttp",
    # the OpenAI-compatible paths, which serve Gemini and other models
    "/gemini/v1beta/openai/chat/completions",
    "/vertex_ai/v1/projects/p/locations/l/endpoints/openapi/chat/completions",
    "/vertex_ai/v1/projects/p/locations/l/endpoints/123/chat/completions",
    # LiteLLM adds the project and location to a path without them
    "/vertex-ai/v1beta1/endpoints/openapi/chat/completions",
    "/vertex_ai/v1/projects/p/locations/l/endpoints/openapi/completions",
    "/vertex_ai/v1/projects/p/locations/l/endpoints/openapi/responses",
    "/vertex_ai/v1/projects/p/locations/l/publishers/google/v1/responses",
    "/vertex_ai/v1/projects/p/locations/l/publishers/google/v1/responses/compact",
    # the Live API's websocket
    "/vertex_ai/live",
]
# The paths of a passthrough request that asks for no Gemini model turn, or
# that is not on a route to Gemini
_PASSTHROUGH_UNREAD = [
    "/gemini/v1beta/models/gemini-test:countTokens",
    "/gemini/v1beta/models/gemini-test:embedContent",
    "/gemini/v1beta/models",
    "/gemini/v1beta/cachedContents",
    "/gemini/v1beta/tunedModels/a-tuned-model",
    "/gemini/v1beta/models/gemini-test:generateContent/..",
    "/gemini/v1beta/models/gemini-test:generateContent/operations",
    "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/gemini-test:countTokens",
    "/vertex_ai/v1/projects/p/locations/l/publishers/anthropic/models/claude-test:rawPredict",
    "/vertex_ai/v1/projects/p/locations/l/endpoints/123",
    # what the batch, Interactions and OpenAI-compatible paths serve that
    # writes no reply
    "/gemini/v1beta/batches",
    "/gemini/v1beta/interactions/an-interaction",
    "/gemini/v1beta/openai/embeddings",
    "/vertex_ai/v1/projects/p/locations/l/endpoints/openapi/embeddings",
    "/vertex_ai/v1/projects/p/locations/l/publishers/google/v1/responses/a-response",
    # Vertex AI's prediction methods, which serve embeddings, image models
    # and models of an operator's own as well as other providers' models
    "/gemini/v1beta/models/imagen-test:predict",
    "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/embedding-test:predict",
    "/vertex_ai/v1/projects/p/locations/l/endpoints/123:rawPredict",
    "/vertex_ai/v1/projects/p/locations/l/batchPredictionJobs",
    "/anthropic/v1/messages",
    "/openai/v1/chat/completions",
    "/cohere/v1beta/models/gemini-test:generateContent",
    None,
]


@pytest.mark.parametrize("passed", [None, "pass_through_endpoint"])
@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
@pytest.mark.parametrize(
    ("route", "turn"),
    [(route, True) for route in _GEMINI_PASSTHROUGH_TURNS]
    + [(route, False) for route in _PASSTHROUGH_UNREAD],
)
def test_a_gemini_turn_on_litellms_passthrough_routes_is_refused_unasked(
    monkeypatch: pytest.MonkeyPatch,
    route: str | None,
    turn: bool,
    fallback: str,
    passed: str | None,
) -> None:
    # LiteLLM never shows a guardrail the reply on its passthrough routes, so
    # a model turn there could not be judged, and is refused even when
    # `pass_unjudged` lets the rest of the route's traffic through unread
    calls: list[Any] = []
    user = importlib.import_module("litellm.proxy._types").UserAPIKeyAuth(
        user_id="user-1", request_route=route
    )
    data: dict[str, Any] = {"contents": _gemini_asked()["contents"]}
    as_sent = json.loads(json.dumps(data))
    logging_obj = object()
    data["litellm_logging_obj"] = logging_obj

    async def ask(url: str) -> Any:
        guardrail = _make(
            monkeypatch, url, unreachable_fallback=fallback, pass_unjudged=passed
        )
        try:
            return await guardrail.async_pre_call_hook(
                user, None, data, "pass_through_endpoint"
            )
        finally:
            await guardrail.aclose()

    with _serving(_scripted(calls)) as url:
        if turn or passed is None:
            with pytest.raises(HTTPException) as refusal:
                asyncio.run(ask(url))
            assert refusal.value.status_code == 400
            assert ("passthrough" if turn else "pass_unjudged") in str(
                refusal.value.detail
            )
        else:
            assert asyncio.run(ask(url)) is data
            assert data == as_sent | {"litellm_logging_obj": logging_obj}

    assert calls == []


def test_litellm_refuses_a_gemini_turn_on_its_passthrough_route_and_forwards_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Through LiteLLM's own proxy app: LiteLLM gives the guardrail the path
    # on its passthrough route, and a refused turn never reaches Google
    proxy: Any = importlib.import_module("litellm.proxy.proxy_server")
    litellm: Any = importlib.import_module("litellm")
    reached: list[str] = []
    calls: list[Any] = []

    async def google(http: HttpRequest) -> JSONResponse:
        reached.append(http.url.path)
        return JSONResponse({"totalTokens": 5})

    async def send(path: str) -> Any:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy.app), base_url="http://litellm"
        ) as client:
            return await client.post(
                path, json=_gemini_asked(), headers={"x-irid": "an-irid"}, timeout=30
            )

    stand_in = Starlette(routes=[Route("/{rest:path}", google, methods=["POST"])])
    with _serving(_scripted(calls)) as url, _serving(stand_in) as google_url:
        monkeypatch.setenv("GEMINI_API_BASE", google_url)
        monkeypatch.setenv("GEMINI_API_KEY", "litellms-own-key")
        guardrail = _make(monkeypatch, url, pass_unjudged="pass_through_endpoint")
        monkeypatch.setattr(litellm, "callbacks", [guardrail])
        turn = asyncio.run(send("/gemini/v1beta/models/gemini-test:generateContent"))
        stream = asyncio.run(
            send("/gemini/v1beta/models/gemini-test:streamGenerateContent?alt=sse")
        )
        others = [
            asyncio.run(send(path)).status_code
            for path in (
                "/gemini/v1beta/models/gemini-test:batchGenerateContent",
                "/gemini/v1beta/openai/chat/completions",
                "/gemini/v1beta/interactions",
            )
        ]
        counted = asyncio.run(send("/gemini/v1beta/models/gemini-test:countTokens"))
        asyncio.run(guardrail.aclose())

    assert (turn.status_code, stream.status_code) == (400, 400)
    assert others == [400, 400, 400]
    assert "passthrough" in turn.json()["error"]["message"]
    assert (counted.status_code, counted.json()) == (200, {"totalTokens": 5})
    assert reached == ["/v1beta/models/gemini-test:countTokens"]
    assert calls == []
