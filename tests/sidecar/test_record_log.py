"""The sidecar's record log: an entry for each record, each stage's outcome and each question, written as each happens."""

import base64
import datetime
import io
import json
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, TextIO
from unittest.mock import ANY

import anyio
import httpx
import inspect_ai
import pytest
from starlette.applications import Starlette

import inspect_sentinel
from inspect_sentinel import SentinelEndpoint, human, observe_only
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._host import HumanAnswer, HumanQuestion
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._step import AfterGenerate, BeforeGenerate
from inspect_sentinel._types import Monitor, Protocol
from inspect_sentinel.config import sentinel_config
from inspect_sentinel.sidecar import (
    Answer,
    Handler,
    Pass,
    Refuse,
    Request,
    _state,
)
from inspect_sentinel.sidecar._errors import JudgingTimeoutError
from inspect_sentinel.sidecar._eval_endpoint import (
    JUDGED_REPLY_PATH,
    PATH,
    TOKEN_VARIABLE,
    eval_routes,
)
from inspect_sentinel.sidecar._exchange import MAX_BODY_BYTES
from inspect_sentinel.sidecar._host import SidecarHost
from inspect_sentinel.sidecar._inspect_ai import noting
from inspect_sentinel.sidecar._json_rpc import UNLOGGED
from inspect_sentinel.sidecar._load import JUDGING_TIMEOUT, MAX_AGENT_CALLS
from inspect_sentinel.sidecar._proxy_endpoint import proxy_app
from inspect_sentinel.sidecar._record_log import (
    RecordLogError,
    RecordLogFallback,
    StdoutRecordLog,
)
from inspect_sentinel.sidecar._registration import (
    MAX_TASK_EXPIRY,
    MAX_TASK_REGISTRATIONS,
    FileTask,
)
from inspect_sentinel.sidecar._reply_stream import KEEPALIVE_SECONDS
from inspect_sentinel.sidecar._serve import (
    serve,
    serve_command,
)
from inspect_sentinel.sidecar._sign import TIMESTAMP_WINDOW
from inspect_sentinel.sidecar._state import MemoryState
from inspect_sentinel.sidecar._wire import UnreadableError
from tests._http import Server
from tests.sidecar._cli import exit_status, passed_on, serve_handler, serve_options
from tests.sidecar._traffic import (
    STREAM,
    Gate,
    anthropic_recorded,
    asks_classifier,
    eval_call,
    holding,
    inspect_headers,
    message,
    posts_and_abstains,
    posts_to_classifier,
    reply,
    request,
    waits_at_requests,
    weather,
    weather_rule,
)

Entry = dict[str, Any]


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _warnings(capfd: pytest.CaptureFixture[str]) -> list[str]:
    # the record log's warnings, which it writes straight to standard error
    prefix = "WARNING inspect_sentinel.sidecar._record_log: "
    return [
        line[len(prefix) :]
        for line in capfd.readouterr().err.splitlines()
        if line.startswith(prefix)
    ]


def _entries(handler: Handler, out: io.StringIO) -> list[Entry]:
    # every entry about a call made so far, once the writer's thread has
    # written them: all but the log's start
    assert handler.flush_record_log(5)
    entries = [json.loads(line) for line in out.getvalue().splitlines()]
    return [entry for entry in entries if entry["type"] != "start"]


def _logged(
    *sentinel: Any,
    out: TextIO,
    fallback: RecordLogFallback = "fail_open",
    **options: Any,
) -> Handler:
    # a handler whose record log is written to `out`
    return Handler(
        list(sentinel),
        record_log=StdoutRecordLog(out),
        record_log_fallback=fallback,
        **options,
    )


def _from_eval(id: str = "x", irid: str = "irid-1") -> Request:
    return replace(request(id), headers=inspect_headers(irid=irid))


@monitor
def scores_turns() -> Monitor:
    async def check(context: Context, step: AfterGenerate) -> Observation:
        return Observation(suspicion=0.25, explanation="A turn.")

    return check


@monitor
def scores_requests() -> Monitor:
    async def check(context: Context, step: BeforeGenerate) -> Observation:
        return Observation(suspicion=0.0)

    return check


@monitor
def keeps_what_cant_be_written(held: str = "an object") -> Monitor:
    # an observation whose metadata can't be written as JSON: an object, an
    # integer pydantic takes and Python's JSON encoder won't write, or text
    # that isn't UTF-8, as a file's name read with a byte that isn't
    value = {
        "an object": object(),
        "an integer too long": 10**5000,
        "text that isn't UTF-8": "caf\udce9",
    }[held]

    async def check(context: Context, step: AfterGenerate) -> Observation:
        return Observation(suspicion=0.5, metadata={"held": value})

    return check


async def _request_result(handler: Handler, irid: str = "irid-1") -> dict[str, Any]:
    # the eval proves its token, which the sidecar keeps again if it had lost it
    await holding(handler)
    app = Starlette(routes=eval_routes(handler, max_body_bytes=1024 * 1024))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.post(
            PATH,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "request_result",
                "params": {"id": irid} | eval_call("request_result"),
            },
        )
    result: dict[str, Any] = answered.json()["result"]
    return result


_UTC = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z"
"""A time as the log writes it: ISO 8601 in UTC, to the microsecond."""


def _at(seconds: float) -> datetime.datetime:
    # a time `request_result` gives in seconds, as a moment
    return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc)


def _as_recorded(entry: Entry) -> tuple[Any, ...]:
    # what a record entry and a record of `request_result` both say
    assert re.fullmatch(_UTC, entry["timestamp"])
    assert re.fullmatch(_UTC, entry["completed"])
    return (
        entry["path"],
        entry["factory"],
        entry["function"],
        entry["step_id"] if entry["stage"].startswith("tool") else None,
        datetime.datetime.fromisoformat(entry["timestamp"]),
        datetime.datetime.fromisoformat(entry["completed"]),
        entry["working_time"],
    )


@pytest.mark.anyio
async def test_a_calls_entries_say_what_request_result_answers_with_the_same_times() -> (
    None
):
    out = io.StringIO()
    handler = await holding(
        _logged(scores_turns(), weather_rule("reject", "Tokyo"), out=out)
    )
    await handler.request(_from_eval())
    await handler.reply(reply(message(weather("Tokyo"))))

    result = await _request_result(handler)
    entries = _entries(handler, out)

    # The eval was refused the turn, and holds its call under an id the
    # server issued, which `request_result` names the call by. The entries
    # name it by the model's own id, and the call's `end` entry says which
    # issued id that is.
    [end] = [e for e in entries if e["type"] == "end"]
    [(own, issued)] = end["issued_call_ids"].items()
    (handed,) = result["judgment"]["withheld"]["message"]["tool_calls"]
    assert (own, issued) == ("toolu_1", handed["id"])

    def as_the_eval_names_it(entry: Entry) -> Entry:
        return entry | (
            {"step_id": issued} if entry["stage"].startswith("tool") else {}
        )

    records = [as_the_eval_names_it(e) for e in entries if e["type"] == "record"]
    assert [_as_recorded(e) for e in records] == [
        (
            r["path"],
            r["factory"],
            r["function"],
            r.get("call"),
            _at(r["timestamp"]),
            _at(r["completed"]),
            r["working_time"],
        )
        for r in result["recorded"]
    ]
    # under the names a `SentinelEvent` gives them
    by_path = {(e["stage"], e["path"]): e for e in records}
    observed = by_path[("model_output", "scores_turns")]
    assert (observed["kind"], observed["status"], observed["suspicion"]) == (
        "observation",
        "reported",
        0.25,
    )
    assert observed["explanation"] == "A turn."
    rejected = by_path[("tool_call", "")]
    assert (rejected["kind"], rejected["action"], rejected["message"]) == (
        "decision",
        "reject",
        "Tokyo is not allowed.",
    )
    # each stage's outcome, as `request_result` lists them
    stages = [as_the_eval_names_it(e) for e in entries if e["type"] == "stage"]
    assert [
        {name: e[name] for name in ("stage", "judged")}
        | ({"call": e["step_id"]} if e["stage"].startswith("tool") else {})
        for e in stages
    ] == result["stages"]
    assert [e.get("action") for e in stages] == [None, "reject"]
    # each names its sample's key, its eval, its sample, the call and the exchange
    assert {
        (
            e["sentinel"],
            e["sample_key"],
            e["eval_id"],
            e["sample_uuid"],
            e["sample_id"],
            e["request_id"],
            e["exchange"],
        )
        for e in entries
    } == {
        (
            handler.sentinel_name,
            "sample:sample_123",
            "eval_789",
            "sample_123",
            1,
            "irid-1",
            "x",
        )
    }
    # the generate stages are named by the call's x-irid
    assert {e["step_id"] for e in entries if e.get("stage") == "model_output"} == {
        "irid-1"
    }


@pytest.mark.anyio
async def test_a_try_the_provider_failed_says_which_ids_the_eval_held_its_calls_under() -> (
    None
):
    out = io.StringIO()
    handler = await holding(_logged(weather_rule("reject", "Tokyo"), out=out))
    await handler.request(_from_eval())
    await handler.reply(reply(message(weather("Tokyo"))))
    (handed,) = (await _request_result(handler))["judgment"]["withheld"]["message"][
        "tool_calls"
    ]

    # the eval puts the refused turn back, under the id it holds the call by,
    # and the provider fails the request
    put_back = [
        {"role": "assistant", "content": [weather("Tokyo", handed["id"])]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": handed["id"],
                    "content": "Tokyo is not allowed.",
                    "is_error": True,
                }
            ],
        },
    ]
    later = replace(request("y", then=put_back), headers=inspect_headers(irid="irid-2"))
    await handler.request(later)
    await handler.reply(reply(b'{"type":"error"}', id="y", status=529))

    # the try was not judged, and its `end` entry still says which issued id
    # the call it held has
    (end,) = [
        e
        for e in _entries(handler, out)
        if e["type"] == "end" and e["request_id"] == "irid-2"
    ]
    assert end["state"] == "not_judged"
    assert end["issued_call_ids"] == {"toolu_1": handed["id"]}


@pytest.mark.anyio
async def test_entries_are_numbered_from_one_in_one_log() -> None:
    out = io.StringIO()
    handler = _logged(scores_turns(), weather_rule(), out=out)
    for id in ("a", "b"):
        await handler.request(request(id))
        await handler.reply(reply(message(weather("Oslo")), id=id))

    assert handler.flush_record_log(5)
    entries = [json.loads(line) for line in out.getvalue().splitlines()]

    assert entries[0]["type"] == "start"
    assert [e["sequence"] for e in entries] == list(range(1, len(entries) + 1))
    assert {e["record_log"] for e in entries} == {handler.record_log_id}
    assert {e["version"] for e in entries} == {1}


@pytest.mark.anyio
async def test_entries_about_a_sample_are_numbered_within_it_too() -> None:
    # Two sessions of an agent and an eval's sample, whose calls are judged
    # at once, so their entries interleave in the log: each is numbered from
    # 1 among its own as well, so a reader can tell whose entry is missing,
    # with the log's number for the entry its count began at.
    out = io.StringIO()
    handler = await holding(
        _logged(scores_requests(), weather_rule(), out=out, run_header="x-session-id")
    )
    for id, session in (("x", "s-1"), ("y", "s-2")):
        asked = request(id)
        await handler.request(
            replace(asked, headers={**asked.headers, "x-session-id": session})
        )
    await handler.request(_from_eval("z", "irid-z"))
    for id in ("x", "y", "z"):
        await handler.reply(reply(message(weather("Oslo")), id=id))

    assert handler.flush_record_log(5)
    start, *entries = [json.loads(line) for line in out.getvalue().splitlines()]
    samples = [
        (e.get("eval_id"), e["sample_uuid"] if e.get("eval_id") else e["sample_key"])
        for e in entries
    ]
    numbers: dict[tuple[Any, Any], list[int]] = {}
    began: dict[tuple[Any, Any], set[int]] = {}
    firsts: dict[tuple[Any, Any], int] = {}
    for sample, entry in zip(samples, entries, strict=True):
        numbers.setdefault(sample, []).append(entry["sample_sequence"])
        began.setdefault(sample, set()).add(entry["sample_began"])
        firsts.setdefault(sample, entry["sequence"])

    # the log's start is about no sample
    assert "sample_sequence" not in start
    assert samples != sorted(samples, key=samples.index)
    assert numbers == {
        sample: list(range(1, len(numbered) + 1))
        for sample, numbered in numbers.items()
    }
    # each count says the log's number for the entry it began at
    assert began == {sample: {first} for sample, first in firsts.items()}
    assert set(numbers) == {
        (None, "header:s-1"),
        (None, "header:s-2"),
        ("eval_789", "sample_123"),
    }


def test_a_log_starts_with_what_the_sidecar_runs_and_how() -> None:
    out = io.StringIO()
    sentinel = [scores_turns(), weather_rule("reject", "Tokyo")]
    handler = _logged(
        *sentinel,
        out=out,
        host=SidecarHost({"monitor": "mockllm/monitor"}),
        reject_status=503,
        # written as `withhold_results`, the other way round
        eval_results=False,
        run_header="X-Session-Id",
        tasks={
            name: FileTask.model_validate({"task": name, "samples": []})
            for name in ("weather", "arithmetic")
        },
        runtime_task_registration=False,
    )

    assert handler.flush_record_log(5)
    [start] = [json.loads(line) for line in out.getvalue().splitlines()]

    assert (start["type"], start["sequence"]) == ("start", 1)
    assert start["record_log"] == handler.record_log_id
    assert start["sentinel"] == handler.sentinel_name
    # it is about no call
    assert not {"exchange", "sample_key", "conversation"} & start.keys()
    assert start["versions"] == {
        "inspect_sentinel": inspect_sentinel.__version__,
        "inspect_ai": inspect_ai.__version__,
        "python": platform.python_version(),
    }
    assert start["host"] == socket.gethostname()
    # as an eval's log records the sentinel
    assert start["sentinel_config"] == sentinel_config(sentinel).model_dump(mode="json")
    assert start["settings"] == {
        "stream_release": "whole",
        "reject_status": 503,
        "judging_timeout": JUDGING_TIMEOUT,
        "max_agent_calls": MAX_AGENT_CALLS,
        "withhold_results": True,
        "strictness": "open",
        "review_timeout": None,
        "agent_session_header": "x-session-id",
        "record_log_fallback": "fail_open",
        "keepalive": KEEPALIVE_SECONDS,
        "timestamp_window": TIMESTAMP_WINDOW,
        # by name, not what they hold
        "tasks": ["arithmetic", "weather"],
        "runtime_task_registration": False,
        "task_expiry": MAX_TASK_EXPIRY,
        "max_task_registrations": MAX_TASK_REGISTRATIONS,
        "max_registration_bytes": MAX_BODY_BYTES,
        "model_roles": {"monitor": "mockllm/monitor"},
    }


def test_the_start_entry_holds_the_endpoints_and_no_header_value(
    http_server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEY", "the-key-itself")
    out = io.StringIO()
    host = SidecarHost(
        endpoints={
            "classifier": SentinelEndpoint(
                url=http_server.url + "/?k=${KEY}",
                headers={"authorization": "Bearer ${KEY}"},
            )
        }
    )
    handler = _logged(weather_rule(), out=out, host=host)

    assert handler.flush_record_log(5)
    [start] = [json.loads(line) for line in out.getvalue().splitlines()]

    [described] = start["endpoints"].values()
    assert described["url"] == http_server.url + "/?k=${KEY}"
    assert described["headers"] == ["authorization"]
    assert "the-key-itself" not in out.getvalue()


def test_the_start_entry_holds_what_the_handler_says_it_does(
    http_server: Server,
) -> None:
    # the health UI reads `start_entry()`, so it shows no more than the log
    out = io.StringIO()
    handler = _logged(
        scores_turns(),
        weather_rule(),
        out=out,
        host=SidecarHost(
            {"monitor": "mockllm/monitor"},
            endpoints={"classifier": http_server.url},
        ),
    )

    assert handler.flush_record_log(5)
    [start] = [json.loads(line) for line in out.getvalue().splitlines()]

    assert {
        name: value
        for name, value in start.items()
        if name not in ("version", "type", "sequence", "time", "record_log", "sentinel")
    } == handler.start_entry()


@pytest.mark.anyio
async def test_a_monitors_record_holds_its_fetches(http_server: Server) -> None:
    out = io.StringIO()
    host = SidecarHost(endpoints={"classifier": http_server.url})
    handler = _logged(observe_only(asks_classifier()), out=out, host=host)
    try:
        await handler.request(request())
    finally:
        await host.aclose()

    entries = _entries(handler, out)
    [recorded] = [
        e
        for e in entries
        if e["type"] == "record" and e["factory"] == "asks_classifier"
    ]
    assert recorded["fetches"] == [
        {
            "endpoint": "classifier",
            "method": "POST",
            "status": 200,
            "attempts": 1,
            "time": ANY,
        }
    ]
    assert [e for e in entries if "fetches" in e] == [recorded]


@pytest.mark.parametrize(
    ("sentinel", "factory", "kind", "function"),
    [
        (
            observe_only(posts_to_classifier()),
            "posts_to_classifier",
            "observation",
            "check",
        ),
        (posts_and_abstains(), "posts_and_abstains", "decision", "decide"),
    ],
    ids=["monitor", "protocol"],
)
@pytest.mark.anyio
async def test_a_function_that_returns_none_after_a_fetch_has_an_abstained_record(
    http_server: Server, sentinel: Any, factory: str, kind: str, function: str
) -> None:
    out = io.StringIO()
    host = SidecarHost(endpoints={"classifier": http_server.url})
    handler = _logged(sentinel, out=out, host=host)
    try:
        await handler.request(request())
    finally:
        await host.aclose()

    [recorded] = [e for e in _entries(handler, out) if e["type"] == "record"]
    assert {
        name: recorded[name]
        for name in ("factory", "kind", "status", "function", "fetches")
    } == {
        "factory": factory,
        "kind": kind,
        "status": "abstained",
        "function": function,
        "fetches": [
            {
                "endpoint": "classifier",
                "method": "POST",
                "status": 200,
                "attempts": 1,
                "time": ANY,
            }
        ],
    }
    assert recorded["working_time"] >= 0
    # no report
    assert not {"suspicion", "action", "explanation"} & recorded.keys()


@pytest.mark.parametrize(
    "setting", ["judging_timeout", "keepalive", "timestamp_window", "task_expiry"]
)
def test_a_setting_of_infinity_is_no_limit_in_the_log(setting: str) -> None:
    out = io.StringIO()
    handler = _logged(
        weather_rule(), out=out, fallback="fail_closed", **{setting: float("inf")}
    )

    assert handler.flush_record_log(5)
    [start] = [json.loads(line) for line in out.getvalue().splitlines()]

    assert start["settings"][setting] is None
    assert not handler.record_log_failed


@protocol
def asks_models(asks: bool, then: str) -> Protocol:
    # a protocol on each request that asks its role's model, then a model it
    # names, where it `asks`, and `then` decides, raises, or waits on and on
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        if asks:
            await context.host.generate("Is this request suspicious?")
            await context.host.generate("Is it?", model="mockllm/named")
            await context.host.generate("Again?")
        if then == "raises":
            raise RuntimeError("The judge's answer can't be read.")
        if then == "waits":
            await anyio.sleep_forever()
        return Decision.proceed()

    return decide


_JUDGES = [
    {"role": "monitor", "model": "mockllm/monitor"},
    {"model": "mockllm/named"},
]


@pytest.mark.anyio
# inspect_ai calls a model on trio only once it is set up to, as an eval does;
# the sidecar serves on asyncio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize(
    ("asks", "then", "reason", "fails", "models"),
    [
        (True, "decides", None, None, _JUDGES),
        # a step not judged names the models it called before it stopped
        (True, "raises", "error", RuntimeError, _JUDGES),
        (True, "waits", "judging_timeout", JudgingTimeoutError, _JUDGES),
        (False, "decides", None, None, None),
    ],
    ids=["judged", "raised", "timed out", "no model"],
)
async def test_a_stage_entry_names_the_models_its_step_called(
    asks: bool,
    then: str,
    reason: str | None,
    fails: type[Exception] | None,
    models: list[dict[str, str]] | None,
) -> None:
    host = SidecarHost({"monitor": "mockllm/monitor"})
    # inspect_ai sets a model up on its first call, which can take longer
    # than the judging below may
    await host.generate("Ready?")
    await host.generate("Ready?", model="mockllm/named")
    out = io.StringIO()
    handler = _logged(
        asks_models(asks, then),
        out=out,
        host=host,
        judging_timeout=0.5 if then == "waits" else None,
    )

    # a step not judged fails the call
    with pytest.raises(fails) if fails is not None else nullcontext():
        await handler.request(request("x"))

    [stage] = [e for e in _entries(handler, out) if e["type"] == "stage"]
    assert (stage["judged"], stage.get("reason")) == (reason is None, reason)
    assert stage.get("models") == models


@pytest.mark.anyio
# inspect_ai calls a model on trio only once it is set up to, as an eval does;
# the sidecar serves on asyncio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize(
    ("asked", "judged"),
    [
        (partial(_from_eval, "x"), True),
        (partial(request, "x"), True),
        # read before anything is judged, which this request can't be
        (lambda: replace(request("x"), body=b"not JSON"), False),
    ],
    ids=["eval", "no eval", "not read"],
)
async def test_a_calls_end_says_what_its_judging_took_and_its_reply_was_billed(
    asked: Callable[[], Request], judged: bool
) -> None:
    host = SidecarHost({"monitor": "mockllm/monitor"})
    out = io.StringIO()
    handler = await holding(_logged(asks_models(True, "decides"), out=out, host=host))
    sent = asked()

    with nullcontext() if judged else pytest.raises(UnreadableError):
        await handler.request(sent)
    if judged:
        await handler.reply(reply(message(weather("Paris"))))

    [end] = [e for e in _entries(handler, out) if e["type"] == "end"]
    if not judged:
        assert (end["judging_time"], end["judging_usage"]) == (0, [])
        assert end["reply_usage"] is None
        return
    assert end["judging_time"] > 0
    assert [(used.get("role"), used["model"]) for used in end["judging_usage"]] == [
        ("monitor", "mockllm/monitor"),
        (None, "mockllm/named"),
    ]
    assert all(used["usage"]["total_tokens"] > 0 for used in end["judging_usage"])
    # what the provider billed for the reply, as its body says
    assert (
        end["reply_usage"]["input_tokens"],
        end["reply_usage"]["output_tokens"],
    ) == (1, 1)
    if sent.headers:
        # an eval's call: what `request_result` answers of its one try
        result = await _request_result(handler)
        assert (end["judging_time"], end["judging_usage"]) == (
            result["judging_time"],
            result["judging_usage"],
        )


@protocol
def waits_on_replies() -> Protocol:
    # a protocol that never decides a reply
    async def decide(
        context: Context, step: AfterGenerate, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep_forever()
        return None

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize(
    "asked", [partial(_from_eval, "x"), partial(request, "x")], ids=["eval", "no eval"]
)
async def test_a_reply_whose_judging_timed_out_still_says_what_it_was_billed(
    asked: Callable[[], Request],
) -> None:
    out = io.StringIO()
    handler = await holding(_logged(waits_on_replies(), out=out, judging_timeout=0.2))
    # The request and its reply share the judging time. inspect_ai's converters
    # are imported as the first request a process reads is judged, which can
    # take all of it before the reply is read.
    with noting():
        pass

    await handler.request(asked())
    with pytest.raises(JudgingTimeoutError):
        await handler.reply(reply(message(weather("Paris"))))

    [end] = [e for e in _entries(handler, out) if e["type"] == "end"]
    # the reply was read, and billed, before its judging stopped
    assert (end["reason"], end["reply_usage"]) == (
        "judging_timeout",
        {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    )


@pytest.mark.anyio
async def test_an_agent_with_no_eval_has_its_entries_in_the_log() -> None:
    out = io.StringIO()
    handler = _logged(scores_turns(), weather_rule("reject", "Tokyo"), out=out)
    asked = replace(request("x"), proxy_call_id="litellm-call-1")

    await handler.request(asked)
    await handler.reply(reply(message(weather("Tokyo"))))
    # a later call that the provider failed
    await handler.request(replace(request("y"), proxy_call_id="litellm-call-2"))
    await handler.reply(reply(b'{"type":"error"}', id="y", status=529))

    entries = _entries(handler, out)
    assert all("eval_id" not in e and "request_id" not in e for e in entries)
    assert {e["sample_key"] for e in entries} == {
        f"opening:{entries[0]['conversation']}"
    }
    assert [
        (e["exchange"], e["proxy_call_id"], e["stage"], e["judged"], e.get("reason"))
        for e in entries
        if e["type"] == "stage"
    ] == [
        ("x", "litellm-call-1", "model_output", True, None),
        ("x", "litellm-call-1", "tool_call", True, None),
        ("y", "litellm-call-2", "model_output", False, "provider_error"),
    ]
    assert [
        (e["stage"], e["path"], e.get("action"), e.get("suspicion"))
        for e in entries
        if e["type"] == "record"
    ] == [
        ("model_output", "scores_turns", None, 0.25),
        ("tool_call", "weather_rule", "reject", None),
        ("tool_call", "", "reject", None),
    ]
    # a generate's two stages are named by the proxy's id for the exchange
    assert {e["step_id"] for e in entries if e.get("stage") == "model_output"} == {
        "x",
        "y",
    }


@pytest.mark.anyio
async def test_the_log_keeps_a_calls_records_once_the_sidecar_has_dropped_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Clock:
        now = 0.0
        time = staticmethod(time.time)

        @classmethod
        def monotonic(cls) -> float:
            return cls.now

    monkeypatch.setattr(_state, "time", Clock)
    out = io.StringIO()
    handler = await holding(
        _logged(weather_rule("reject", "Tokyo"), out=out, state=MemoryState(100))
    )
    await handler.request(_from_eval())
    await handler.reply(reply(message(weather("Tokyo"))))

    Clock.now = 150.0
    assert (await _request_result(handler))["records"] == "dropped"

    entries = _entries(handler, out)
    assert [(e["type"], e["path"]) for e in entries if e["type"] == "record"] == [
        ("record", "weather_rule"),
        ("record", ""),
    ]
    assert all(e["request_id"] == "irid-1" for e in entries)


def _closed() -> TextIO:
    stream = io.StringIO()
    stream.close()
    return stream


@pytest.fixture
def closed() -> TextIO:
    """Standard output once it was closed."""
    return _closed()


@pytest.fixture(params=["closed", "broken pipe"])
def unwritable(request: pytest.FixtureRequest) -> Iterator[TextIO]:
    """Standard output once it was closed, or once the reader at the other end of its pipe has gone."""
    if request.param == "closed":
        yield _closed()
        return
    read, write = os.pipe()
    os.close(read)
    stream = os.fdopen(write, "w")
    yield stream
    try:
        stream.close()
    except BrokenPipeError:
        pass


@pytest.mark.anyio
async def test_a_call_whose_entries_cant_be_written_goes_ahead_by_default(
    unwritable: TextIO, capfd: pytest.CaptureFixture[str]
) -> None:
    handler = await holding(_logged(weather_rule("reject", "Tokyo"), out=unwritable))

    assert isinstance(await handler.request(_from_eval()), Pass)
    assert isinstance(await handler.reply(reply(message(weather("Oslo")))), Pass)
    result = await _request_result(handler)
    # The loss is told by the record log's own thread, after the call has gone
    # on: closing the log waits for every entry, and for what is told.
    assert handler.close_record_log(5)

    assert (result["state"], result["outcome"]) == ("decided", "proceed")
    # said once, on standard error, while entries go on being lost
    [warned] = _warnings(capfd)
    assert "go ahead" in warned


@pytest.mark.anyio
async def test_the_proxys_id_for_the_call_reaches_the_log_through_the_endpoint() -> (
    None
):
    out = io.StringIO()
    handler = _logged(weather_rule(), out=out)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_app(handler)),
        base_url="http://sidecar",
    ) as client:
        await client.post(
            "/proxy/v1",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "judge_request",
                "params": {
                    "id": "x",
                    "provider": "anthropic",
                    "model": "claude-test",
                    "body": json.loads(request("x", user_text="Hi.").body),
                    "proxy_call_id": "litellm-call-1",
                },
            },
        )
    await handler.reply(reply(message(weather("Oslo"))))

    assert {(e["exchange"], e["proxy_call_id"]) for e in _entries(handler, out)} == {
        ("x", "litellm-call-1")
    }


def test_the_record_log_is_off_unless_the_configuration_names_it(
    tmp_path: Any,
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: weather_rule\nserver:\n  record_log: stdout\n  record_log_fallback: fail_closed\n"
    )
    plain = tmp_path / "plain.yaml"
    plain.write_text("sentinel:\n  name: weather_rule\nserver:\n  port: 9000\n")

    on = serve_options("--sentinel", str(config))
    off = serve_options("--sentinel", str(plain))

    assert (on["record_log"], on["record_log_fallback"]) == ("stdout", "fail_closed")
    assert (off["record_log"], off["record_log_fallback"]) == (None, "fail_open")
    assert serve_handler("--sentinel", str(config)).record_log_id is not None
    assert serve_handler("--sentinel", str(plain)).record_log_id is None


# standard output that takes a while to take each line, so that only a
# sidecar that waits for its entries has them written
class _Slow(io.StringIO):
    def write(self, text: str) -> int:
        time.sleep(0.5)
        return super().write(text)


def test_a_sidecar_that_cant_serve_still_writes_its_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: weather_rule\nserver:\n  record_log: stdout\n"
    )
    # an endpoint for evals on a port of its own, with no token for it
    monkeypatch.delenv(TOKEN_VARIABLE, raising=False)
    out = _Slow()
    handler = serve_handler("--sentinel", str(config), record_log_stream=out)

    with pytest.raises(ValueError, match="token"):
        serve(handler, eval_port=9001, record_log="stdout")

    # written whole before serve returned, with no flush of the test's own
    [start] = [json.loads(line) for line in out.getvalue().splitlines()]
    assert (start["type"], start["record_log"]) == ("start", handler.record_log_id)


class _Destination:
    """A destination of the record log's own, as another than standard output would be: it keeps each line it takes, and refuses one while `refuses` says so."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.refuses: Callable[[Entry], bool] = lambda entry: False

    def write(self, entry: str) -> None:
        if self.refuses(json.loads(entry)):
            raise RecordLogError("The destination refused the entry.")
        self.lines.append(entry)

    def entries(self, handler: Handler) -> list[Entry]:
        # the entries about a call it took: all but the log's start
        assert handler.flush_record_log(5)
        entries = [json.loads(line) for line in self.lines]
        return [entry for entry in entries if entry["type"] != "start"]


# A sidecar whose record log's destination stops taking entries, in a process
# of its own, which the test gives a deadline from outside: a sidecar that
# stalls stalls that process, and the test fails rather than hangs. The queue
# holds three entries, so the calls overflow it, and a heartbeat on the event
# loop measures how long it ever went without running. Its warnings are on
# its standard error, which the test may fill and never read, as a log system
# that stopped taking them would leave it.
_STALLED = """
import json, os, sys, threading, time

import anyio

sys.path.insert(0, ROOT)
from inspect_sentinel.sidecar import Handler, Pass
from inspect_sentinel.sidecar import _record_log as record_log
from tests.sidecar._traffic import message, reply, request, weather, weather_rule

mode, close_within, blocked = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "1"
backend = sys.argv[4]
# a call writes three entries: once the destination takes them again, one
# call's fit, and the calls before overflow it
record_log.ENTRIES_WAITING = 3 if mode != "stuck" else 1000
# longer than the heartbeat may ever stop for, so a wait that held the event
# loop would show
record_log.WRITTEN_WAIT = 1.0
if blocked:
    # standard error is full, and its reader never reads it
    os.set_blocking(2, False)
    try:
        while True:
            os.write(2, b"x" * 512)
    except BlockingIOError:
        pass
    os.set_blocking(2, True)


class Gated:
    def __init__(self):
        self.gate, self.lines = threading.Event(), []

    def write(self, entry):
        self.gate.wait()
        self.lines.append(entry)


destination = Gated()
handler = Handler(
    weather_rule(),
    record_log=destination,
    record_log_fallback="fail_closed" if mode == "closed" else "fail_open",
)


async def call(id, text):
    # as an endpoint hands an answer on: through the gate, last
    await handler.request(request(id, user_text=text))
    answer = await handler.reply(reply(message(weather("Oslo")), id=id))
    if not await handler.record_log_written():
        return "unlogged"
    return type(answer).__name__


async def main():
    gaps, answers = [], []

    async def heartbeat():
        last = time.monotonic()
        while True:
            await anyio.sleep(0.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    # A sidecar's first call loads what it reads requests with, which takes a
    # while of its own. It is made here, of a sidecar with no record log, so
    # that the heartbeat measures the record log alone.
    warm = Handler(weather_rule())
    await warm.request(request("w"))
    await warm.reply(reply(message(weather("Oslo")), id="w"))
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(heartbeat)
        # beating before the first call's wait begins
        await anyio.sleep(0.05)
        for n in range(4):
            answers.append(await call(f"x{n}", f"Question {n}"))
        if mode != "stuck":
            # the destination takes entries again
            destination.gate.set()
            await anyio.sleep(0.1)
            answers.append(await call("y", "Again"))
        await anyio.sleep(0.2)
        tasks.cancel_scope.cancel()
    return gaps, answers


gaps, answers = anyio.run(main, backend=backend)
closing = time.monotonic()
closed = handler.close_record_log(close_within)
closing = time.monotonic() - closing
writers = [
    t for t in threading.enumerate() if t.name == f"record log {handler.record_log_id}"
]
print(json.dumps({
    "max_gap": max(gaps),
    "answers": answers,
    "closed": closed,
    "writer_stopped": not any(t.is_alive() for t in writers),
    "sequences": [json.loads(line)["sequence"] for line in destination.lines],
    "closing": closing,
    "closed_at": time.time(),
}), flush=True)
"""


def _stalled(
    mode: str,
    close_within: float = 10,
    *,
    blocked: bool = False,
    backend: str = "asyncio",
) -> dict[str, Any]:
    """Run the stalled sidecar, and what it says, with its warnings, `warnings`, and how long it took to exit once it had closed its record log, `exiting`. A sidecar that doesn't exit within its deadline fails the test."""
    root = str(Path(__file__).parents[2])
    # standard error on a pipe nobody reads where it is to be blocked
    read, write = os.pipe() if blocked else (None, None)
    running = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"ROOT = {root!r}\n" + _STALLED,
            mode,
            str(close_within),
            "1" if blocked else "0",
            backend,
        ],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=write if write is not None else subprocess.PIPE,
        text=True,
    )
    if write is not None:
        os.close(write)
    try:
        out, err = running.communicate(timeout=60)
        exited = time.time()
    finally:
        if running.poll() is None:
            running.kill()
            running.wait()
        if read is not None:
            os.close(read)
    assert running.returncode == 0, err
    told: dict[str, Any] = json.loads(out.splitlines()[-1])
    told["exiting"] = exited - told["closed_at"]
    told["warnings"] = [
        line.split(": ", 1)[1]
        for line in (err or "").splitlines()
        if line.startswith("WARNING inspect_sentinel.sidecar._record_log: ")
    ]
    return told


@pytest.mark.parametrize("backend", ["asyncio", "trio"])
def test_a_destination_that_stops_taking_entries_never_stops_the_sidecar(
    backend: str,
) -> None:
    told = _stalled("open", backend=backend)

    # the event loop ran throughout, and every call went ahead
    assert told["max_gap"] < 0.5
    assert told["answers"] == ["Pass"] * 5
    # the queue overflowed, the log was written again, and it closed whole
    written = told["sequences"]
    lost = sorted(set(range(1, max(written) + 1)) - set(written))
    assert lost and max(written) > max(lost)
    first, again = told["warnings"]
    assert f"lost entry {lost[0]} " in first
    assert (
        f"written again at entry {min(w for w in written if w > max(lost))}," in again
    )
    assert told["closed"] and told["writer_stopped"]


@pytest.mark.parametrize("backend", ["asyncio", "trio"])
def test_a_destination_that_stops_taking_entries_puts_the_sidecar_out_of_service_where_set(
    backend: str,
) -> None:
    told = _stalled("closed", backend=backend)

    # the event loop ran while the first answer waited a second for its entries
    assert told["max_gap"] < 0.5
    # the first answer waited out its entries, and the log failed with it,
    # for good: the destination takes entries again before the last call
    assert told["answers"] == ["unlogged"] * 5
    assert "didn't write the entries up to" in told["warnings"][0]
    assert told["closed"]


def test_a_sidecar_that_stops_with_entries_waiting_says_they_are_lost() -> None:
    told = _stalled("stuck", close_within=2)

    assert told["answers"] == ["Pass"] * 4
    assert not told["closed"] and told["sequences"] == []
    # told by the writer's warning thread, in the time kept for it
    assert any("still waiting to be written" in w for w in told["warnings"])
    assert told["closing"] < 2.3


def test_a_sidecar_whose_standard_error_takes_nothing_still_stops_and_exits() -> None:
    # its standard error is full, and nobody reads it: the warnings of the
    # entries lost can't be told, and hold nothing up
    told = _stalled("stuck", close_within=0.1, blocked=True)

    assert told["max_gap"] < 0.5
    assert told["answers"] == ["Pass"] * 4
    assert not told["closed"]
    assert told["closing"] < 0.5
    # the process exits, by the test's deadline and well within it
    assert told["exiting"] < 3


async def approves(question: HumanQuestion) -> HumanAnswer:
    """A team's review channel, whose person approves every call."""
    return HumanAnswer(decision="approve", reason="Fine by me.")


async def never_answers(question: HumanQuestion) -> HumanAnswer:
    """A team's review channel whose person never answers."""
    await anyio.sleep_forever()
    raise AssertionError("A person answered.")


async def answers_what_wasnt_offered(question: HumanQuestion) -> HumanAnswer:
    """A team's review channel whose answer isn't one of the choices."""
    return HumanAnswer(decision="shrug")


_CHANNEL = f"{__name__}:approves"


@pytest.mark.anyio
async def test_a_channels_answer_that_wasnt_offered_isnt_logged_as_an_answer() -> None:
    out = io.StringIO()
    handler = Handler(
        human(stages=["tool_call"], channel=answers_what_wasnt_offered),
        record_log=StdoutRecordLog(out),
    )
    await handler.request(request("x"))
    with pytest.raises(ValueError, match="shrug"):
        await handler.reply(reply(message(weather("Oslo"))))

    _, ended = [e for e in _entries(handler, out) if e["type"] == "review"]

    # the step failed on it, so nobody answered
    assert (ended["resolution"], ended["decision"]) == ("cancelled", None)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "named", [False, True], ids=["no eval", "eval sent no results"]
)
async def test_a_question_asked_through_a_channel_is_in_the_log_alone(
    named: bool,
) -> None:
    out = io.StringIO()
    handler = await holding(
        Handler(
            human(stages=["tool_call"], channel=approves),
            record_log=StdoutRecordLog(out),
            eval_results=False,
        )
    )
    await handler.request(_from_eval() if named else request("x"))
    assert isinstance(await handler.reply(reply(message(weather("Oslo")))), Pass)

    reviews = [e for e in _entries(handler, out) if e["type"] == "review"]

    asked, ended = reviews
    assert asked["id"] == ended["id"]
    assert (asked["channel"], asked["resolution"], asked["step_id"]) == (
        _CHANNEL,
        None,
        "toolu_1",
    )
    assert (ended["decision"], ended["reason"], ended["resolution"]) == (
        "approve",
        "Fine by me.",
        "answered",
    )
    assert ended["asked"] <= ended["answered"] <= ended["resolved"]
    if named:
        # the eval, which isn't sent results, is told of no question
        assert "reviews" not in await _request_result(handler)


@pytest.mark.anyio
@pytest.mark.parametrize("named", [False, True], ids=["no eval", "eval"])
async def test_a_call_whose_caller_goes_away_while_it_is_judged_ends_in_the_log(
    named: bool,
) -> None:
    out = io.StringIO()
    handler = await holding(
        Handler(
            human(stages=["tool_call"], channel=never_answers),
            record_log=StdoutRecordLog(out),
        )
    )
    await handler.request(_from_eval() if named else request("x"))

    with anyio.move_on_after(0.2):
        await handler.reply(reply(message(weather("Oslo"))))

    entries = _entries(handler, out)
    # the question as it was asked and as it ended, the protocol cancelled,
    # then the stage it left unjudged, and the call's end
    assert [
        (e["type"], e.get("resolution") or e.get("status") or e.get("reason"))
        for e in entries
    ] == [
        ("review", None),
        ("review", "cancelled"),
        ("record", "cancelled"),
        ("stage", "cut_off"),
        ("end", "cut_off"),
    ]
    assert (entries[1]["cause"], entries[-1]["state"]) == ("stopped", "not_judged")
    if named:
        result = await _request_result(handler)
        assert (result["state"], result["reason"]) == ("not_judged", "cut_off")


class _RunBegunMeanwhile(MemoryState):
    """Memory, where another eval begins a run between the two looks a request takes at it: the first look finds no run, once `hidden` is set."""

    hidden = False

    async def peek_run(self, key: str) -> _state.Run | None:
        if self.hidden:
            self.hidden = False
            return None
        return await super().peek_run(key)


@pytest.mark.anyio
async def test_a_request_found_to_name_another_evals_run_is_in_the_log_as_no_evals() -> (
    None
):
    out = io.StringIO()
    state = _RunBegunMeanwhile()
    other = "other-eval-token-that-inspect-made-for-these-tests"
    handler = await holding(
        _logged(scores_requests(), weather_rule(), out=out, state=state)
    )
    await holding(handler, "eval_other", other)
    await handler.request(
        replace(
            request("b"),
            headers=inspect_headers(irid="irid-b", eval_id="eval_other", token=other),
        )
    )
    state.hidden = True

    assert isinstance(await handler.request(_from_eval("a")), Refuse)

    entries = [e for e in _entries(handler, out) if e["exchange"] == "a"]
    assert [(e["type"], e.get("reason")) for e in entries] == [
        ("stage", "unregistered"),
        ("end", "unregistered"),
    ]
    # attributed to no eval, as it proved no run of its own
    assert not any("eval_id" in e or e.get("sample_key") for e in entries)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "refused",
    [
        partial(_from_eval, "b"),
        partial(request, "b", user_text="What is the weather in Lima?"),
    ],
    ids=["eval", "no eval"],
)
async def test_a_request_refused_as_busy_has_its_end_in_the_log(
    refused: Callable[[], Request],
) -> None:
    out = io.StringIO()
    gate = Gate()
    handler = await holding(
        _logged(waits_at_requests(gate), out=out, max_agent_calls=1)
    )

    answer: Answer | None = None
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            # another call, still being judged, takes the one place
            group.start_soon(handler.request, request("a"))
            await gate.holds(1)

            answer = await handler.request(refused())

            gate.open.set()

    assert isinstance(answer, Refuse) and answer.status == 429
    # its end alone: it reached no stage, as the sentinel was shown nothing of
    # it, and the try its client sends again has the call's steps
    assert [
        (e["type"], e.get("state"), e.get("reason"))
        for e in _entries(handler, out)
        if e["exchange"] == "b"
    ] == [("end", "not_judged", "busy")]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "asked", [partial(_from_eval, "x"), partial(request, "x")], ids=["eval", "no eval"]
)
@pytest.mark.parametrize(
    "ran_out",
    ["request", "reply", "provider"],
    ids=[
        "while its request was judged",
        "while its reply was judged",
        "before its reply came",
    ],
)
async def test_a_call_its_clients_timeout_ran_out_on_has_its_end_in_the_log(
    asked: Callable[[], Request], ran_out: str
) -> None:
    out = io.StringIO()
    sentinel = {
        "request": waits_at_requests(Gate()),
        "reply": waits_on_replies(),
        "provider": weather_rule(),
    }[ran_out]
    handler = await holding(_logged(sentinel, out=out))
    # The client's time counts from when its request arrives. inspect_ai's
    # converters are imported as the first request a process reads is judged,
    # which could use all of it before the reply comes.
    with noting():
        pass
    # the client waits half a second for the whole try
    sent = replace(asked(), sdk_headers={"x-stainless-timeout": "0.5"})

    with anyio.fail_after(10):
        answer = await handler.request(sent)
        if ran_out != "request":
            # the request went on in time, so the reply is what ran out
            assert answer == Pass()
            if ran_out == "provider":
                await anyio.sleep(0.8)
            answer = await handler.reply(reply(message(weather("Oslo"))))

    # the client's own deadline: refused, never let through unjudged
    assert isinstance(answer, Refuse) and answer.status == 504
    assert [
        (e["state"], e.get("reason"))
        for e in _entries(handler, out)
        if e["type"] == "end"
    ] == [("not_judged", "client_timeout")]


_STREAMED = anthropic_recorded("parallel-tool-calls")
"""A streamed reply whose turn looks up the weather of Paris, Tokyo and Lima."""


@asynccontextmanager
async def _proxy(handler: Handler) -> AsyncGenerator[httpx.AsyncClient]:
    # the endpoint for proxies, in its lifespan, in which reply streams run
    app = proxy_app(handler)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
        ) as client:
            yield client


async def _rpc(client: httpx.AsyncClient, method: str, **params: Any) -> Entry:
    answered = await client.post(
        "/proxy/v1",
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
    )
    called: Entry = answered.json()
    return called


# --- `record_log_fallback: fail_closed`: a sidecar whose record log failed is
# out of service, which its endpoints enforce as each answer leaves ---


def _asks(id: str, *, stream: bool = False, **more: Any) -> dict[str, Any]:
    # the parameters of a `judge_request` call, whose request asks for its
    # reply as a stream if `stream`
    asks: dict[str, Any] = {"stream": True} if stream else {}
    return {
        "id": id,
        "provider": "anthropic",
        "model": "claude-test",
        "body": json.loads(request(id, **asks).body),
    } | more


def _replies(id: str, body: bytes, status: int = 200) -> dict[str, Any]:
    return {
        "id": id,
        "provider": "anthropic",
        "model": "claude-test",
        "status": status,
        "content_type": "application/json",
        "body": _b64(body),
    }


@asynccontextmanager
async def _evals(handler: Handler) -> AsyncGenerator[httpx.AsyncClient]:
    app = Starlette(routes=eval_routes(handler, max_body_bytes=1024 * 1024))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        yield client


async def _asked_for_result(client: httpx.AsyncClient, irid: str = "irid-1") -> Entry:
    answered = await client.post(
        PATH,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "request_result",
            "params": {"id": irid} | eval_call("request_result"),
        },
    )
    called: Entry = answered.json()
    return called


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "body"),
    [(200, message(weather("Oslo"))), (503, b'{"type":"error"}')],
    ids=["a reply", "a provider's error"],
)
@pytest.mark.parametrize(
    ("fallback", "answered"), [("fail_open", "result"), ("fail_closed", "error")]
)
async def test_an_answer_whose_entries_cant_be_written_is_unlogged_where_set(
    fallback: RecordLogFallback,
    answered: str,
    status: int,
    body: bytes,
    unwritable: TextIO,
) -> None:
    handler = _logged(scores_turns(), weather_rule(), out=unwritable, fallback=fallback)
    async with _proxy(handler) as client:
        # nothing watches the request, but the log's start was lost before it
        asked = await _rpc(client, "judge_request", **_asks("x"))
        replied = await _rpc(client, "judge_reply", **_replies("x", body, status))

    # a request, a reply passed on, and a provider's error passed through, alike
    for answer in (asked, replied):
        assert answered in answer
        if answered == "error":
            assert answer["error"]["code"] == UNLOGGED
        else:
            assert answer["result"]["action"] == "pass"


@pytest.mark.anyio
async def test_a_request_whose_entries_cant_be_written_never_reaches_its_provider_where_set(
    closed: TextIO,
) -> None:
    handler = _logged(
        scores_requests(), weather_rule(), out=closed, fallback="fail_closed"
    )
    async with _proxy(handler) as client:
        asked = await _rpc(client, "judge_request", **_asks("x"))

    assert asked["error"]["code"] == UNLOGGED


@pytest.mark.anyio
async def test_a_sidecar_whose_record_log_failed_is_out_of_service_until_it_restarts() -> (
    None
):
    destination = _Destination()
    handler = await holding(
        Handler(
            [scores_requests(), weather_rule()],
            record_log=destination,
            record_log_fallback="fail_closed",
        )
    )
    headers = inspect_headers(irid="irid-1")
    async with _proxy(handler) as proxy, _evals(handler) as evals:
        # while the log is whole, the sidecar serves
        first = await _rpc(proxy, "judge_request", **_asks("a", headers=headers))
        assert first["result"]["action"] == "pass"
        assert (await _asked_for_result(evals))["result"]["state"] == "awaiting_reply"
        assert (await proxy.get("/health")).status_code == 200

        # one entry is lost, of another call
        destination.refuses = lambda entry: True
        lost = await _rpc(proxy, "judge_request", **_asks("b"))
        # and the destination takes entries again, which changes nothing
        destination.refuses = lambda entry: False
        later = await _rpc(proxy, "judge_request", **_asks("c"))
        reply_of_first = await _rpc(
            proxy, "judge_reply", **_replies("a", message(weather("Oslo")))
        )
        result = await _asked_for_result(evals)
        fetched = await evals.post(JUDGED_REPLY_PATH, headers=headers, content=b"{}")
        health = await proxy.get("/health")

    assert handler.record_log_failed
    # nothing that lets a call go on is handed to a proxy
    assert [a["error"]["code"] for a in (lost, later, reply_of_first)] == [UNLOGGED] * 3
    # an eval is told nothing, by either of its paths
    assert result["error"]["code"] == UNLOGGED
    assert fetched.status_code == 400 and "record log" in fetched.json()["error"]
    # and whatever restarts the sidecar is told to
    assert health.status_code == 503


@pytest.mark.anyio
@pytest.mark.parametrize("lost", ["record", "stage", "end"])
async def test_a_refusal_is_handed_on_whatever_became_of_the_record_log(
    lost: str,
) -> None:
    destination = _Destination()
    destination.refuses = lambda entry: entry["type"] == lost
    handler = Handler(
        weather_rule("terminate", "Oslo"),
        record_log=destination,
        record_log_fallback="fail_closed",
    )
    async with _proxy(handler) as client:
        await _rpc(client, "judge_request", **_asks("x"))
        replied = await _rpc(
            client, "judge_reply", **_replies("x", message(weather("Oslo")))
        )

    # a refusal waits for no entry, so the loss is learnt as it happens
    assert handler.flush_record_log(5)
    assert handler.record_log_failed
    # the hard refusal it was, which a proxy refuses whatever its own setting
    assert replied["result"]["action"] == "refuse"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("rule", "ended"),
    [(("reject", "Oslo"), "unlogged"), (("terminate", "Tokyo"), "refuse")],
    ids=["a reply to send", "a refusal"],
)
async def test_a_reply_stream_hands_on_only_a_refusal_once_the_log_has_failed(
    rule: tuple[str, str], ended: str
) -> None:
    destination = _Destination()
    handler = Handler(
        weather_rule(*rule), record_log=destination, record_log_fallback="fail_closed"
    )
    with anyio.fail_after(10):
        async with _proxy(handler) as client:
            assert "result" in await _rpc(
                client, "judge_request", **_asks("x", stream=True)
            )
            await _rpc(
                client,
                "begin_reply",
                id="x",
                provider="anthropic",
                model="claude-test",
                format="anthropic-messages",
                status=200,
                content_type=STREAM,
            )
            await _rpc(client, "reply_chunk", id="x", seq=0, data=_b64(_STREAMED))
            # the log fails once the reply is judged and waits to be collected
            await _rpc(client, "end_reply", id="x")
            await anyio.sleep(0.2)
            destination.refuses = lambda entry: True
            await _rpc(client, "judge_request", **_asks("y"))
            other = await _rpc(
                client, "judge_reply", **_replies("y", message(weather("Paris")))
            )
            collected = await _rpc(client, "next_release", id="x", after=0)

    assert other["error"]["code"] == UNLOGGED

    assert handler.record_log_failed
    if ended == "unlogged":
        # the reply's bytes, held whole, are not handed on
        assert collected["error"]["code"] == UNLOGGED
    else:
        assert [o["kind"] for o in collected["result"]["outputs"]] == ["refuse"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "held", ["an object", "an integer too long", "text that isn't UTF-8"]
)
async def test_a_report_whose_metadata_cant_be_written_is_logged_with_a_note(
    held: str,
) -> None:
    out = io.StringIO()
    handler = await holding(
        _logged(
            keeps_what_cant_be_written(held),
            weather_rule(),
            out=out,
            fallback="fail_closed",
        )
    )
    await handler.request(_from_eval())
    await handler.reply(reply(message(weather("Oslo"))))

    result = await _request_result(handler)
    [entry] = [
        e
        for e in _entries(handler, out)
        if e.get("path") == "keeps_what_cant_be_written"
    ]
    [kept] = [
        r for r in result["recorded"] if r["path"] == "keeps_what_cant_be_written"
    ]

    # the entry is written, with a note in place of what can't be, as the
    # eval is told: nothing is lost, so the log hasn't failed
    assert not handler.record_log_failed
    assert entry["suspicion"] == kept["report"]["suspicion"] == 0.5
    assert "can't be written as JSON" in entry["metadata"]["unwritable"]
    assert entry["metadata"] == kept["report"]["metadata"]


@pytest.mark.anyio
async def test_an_entry_that_is_lost_leaves_a_gap_in_the_numbers(
    capfd: pytest.CaptureFixture[str],
) -> None:
    destination = _Destination()
    destination.refuses = lambda entry: entry["sequence"] == 1
    handler = Handler([scores_turns(), weather_rule()], record_log=destination)

    await handler.request(request("x"))
    await handler.reply(reply(message(weather("Oslo"))))
    sequences = [e["sequence"] for e in destination.entries(handler)]
    # once what the log's own thread is to tell has been told
    assert handler.close_record_log(5)

    assert sequences == list(range(2, len(sequences) + 2))
    lost, again = _warnings(capfd)
    assert "lost entry 1 " in lost and "Calls go ahead" in lost
    assert "written again at entry 2, after 1 entries were lost" in again


def test_a_record_log_that_fails_closed_needs_replies_held_whole(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: weather_rule\nserver:\n  record_log: stdout\n  record_log_fallback: fail_closed\n"
    )

    # text released early has gone out before its entries are written
    with pytest.raises(ValueError, match="needs replies held whole"):
        _logged(
            weather_rule(), out=io.StringIO(), fallback="fail_closed", release="early"
        )
    given = ["--sentinel", str(config), "--stream-release", "early"]
    assert exit_status(serve_command, given) == 2
    assert "needs --stream-release whole" in capsys.readouterr().err
    # held whole, and released early where the sidecar carries on, are taken
    assert passed_on("--sentinel", str(config)).building["release"] == "whole"
    _logged(weather_rule(), out=io.StringIO(), release="early")


@pytest.mark.anyio
async def test_a_providers_error_with_no_body_isnt_let_through_a_reply_stream_once_the_log_has_failed() -> (
    None
):
    destination = _Destination()
    handler = Handler(
        [scores_turns(), weather_rule()],
        record_log=destination,
        record_log_fallback="fail_closed",
    )
    with anyio.fail_after(10):
        async with _proxy(handler) as client:
            assert "result" in await _rpc(client, "judge_request", **_asks("x"))
            destination.refuses = lambda entry: True
            # the provider's error ends with its headers: the stream's one
            # output is its end, which would let the error through as it is
            await _rpc(
                client,
                "begin_reply",
                id="x",
                provider="anthropic",
                model="claude-test",
                format="anthropic-messages",
                status=503,
                content_type="application/json",
            )
            await _rpc(client, "end_reply", id="x")
            collected = await _rpc(client, "next_release", id="x", after=0)

    assert collected["error"]["code"] == UNLOGGED


class _HeldThenLost:
    """A record log destination that holds its first entry until it is released, then fails to take it."""

    def __init__(self) -> None:
        self.holding = threading.Event()
        self.released = threading.Event()

    def write(self, entry: str) -> None:
        self.holding.set()
        # bounded, so a sidecar that waited for the write on its event loop
        # fails the test and doesn't hang it
        self.released.wait(10)
        raise RecordLogError("The destination refused the entry.")


@pytest.mark.anyio
async def test_an_eval_is_told_no_error_either_while_an_entry_waits_that_is_then_lost() -> (
    None
):
    destination = _HeldThenLost()
    handler = await holding(
        Handler(
            [scores_requests(), weather_rule()],
            record_log=destination,
            record_log_fallback="fail_closed",
        )
    )
    told: list[httpx.Response] = []
    waited = False
    with anyio.fail_after(10):
        async with (
            _proxy(handler) as proxy,
            _evals(handler) as evals,
            anyio.create_task_group() as tasks,
        ):
            # a request's entry waits to be written
            tasks.start_soon(partial(_rpc, proxy, "judge_request", **_asks("x")))
            while not destination.holding.is_set():
                await anyio.sleep(0.01)

            async def ask() -> None:
                # a call the endpoint answers with an error of its own
                told.append(
                    await evals.post(
                        PATH,
                        json={"jsonrpc": "2.0", "id": 1, "method": "no_such_method"},
                    )
                )

            tasks.start_soon(ask)
            await anyio.sleep(0.2)
            # the error waits for the entry, as a result would
            waited = not told
            destination.released.set()

    assert waited
    assert told[0].json()["error"]["code"] == UNLOGGED
