"""The sidecar's record log: an entry for each record, each stage's outcome and each question, written as each happens."""

import base64
import io
import json
import logging
import os
import time
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, TextIO

import httpx
import pytest
from starlette.applications import Starlette

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor
from inspect_sentinel._report import Observation
from inspect_sentinel._step import AfterGenerate, BeforeGenerate
from inspect_sentinel._types import Monitor
from inspect_sentinel.sidecar import Handler, Pass, Request, UnreadableError, _state
from inspect_sentinel.sidecar._eval_endpoint import PATH, eval_routes
from inspect_sentinel.sidecar._json_rpc import UNLOGGED
from inspect_sentinel.sidecar._proxy_endpoint import proxy_app
from inspect_sentinel.sidecar._record_log import (
    RecordLogError,
    RecordLogFallback,
    StdoutRecordLog,
)
from inspect_sentinel.sidecar._serve import handler_from_arguments, parse_arguments
from inspect_sentinel.sidecar._state import MemoryState
from tests.sidecar._traffic import (
    eval_call,
    holding,
    inspect_headers,
    message,
    reply,
    request,
    weather,
    weather_rule,
)

Entry = dict[str, Any]


def _entries(out: io.StringIO) -> list[Entry]:
    return [json.loads(line) for line in out.getvalue().splitlines()]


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
def keeps_what_cant_be_written() -> Monitor:
    # an observation whose metadata isn't JSON, so its entry can't be written
    async def check(context: Context, step: AfterGenerate) -> Observation:
        return Observation(suspicion=0.5, metadata={"held": object()})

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


def _as_recorded(entry: Entry) -> tuple[Any, ...]:
    # what a record entry and a record of `request_result` both say
    return (
        entry["path"],
        entry["factory"],
        entry["function"],
        entry["step_id"] if entry["stage"].startswith("tool") else None,
        entry["timestamp"],
        entry["completed"],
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
    entries = _entries(out)

    records = [e for e in entries if e["type"] == "record"]
    assert [_as_recorded(e) for e in records] == [
        (
            r["path"],
            r["factory"],
            r["function"],
            r.get("call"),
            r["timestamp"],
            r["completed"],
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
    stages = [e for e in entries if e["type"] == "stage"]
    assert [
        {name: e[name] for name in ("stage", "judged")}
        | ({"call": e["step_id"]} if e["stage"].startswith("tool") else {})
        for e in stages
    ] == result["stages"]
    assert [e.get("action") for e in stages] == [None, "reject"]
    # each names its run, its eval, its sample, the call and the exchange
    assert {
        (
            e["sentinel"],
            e["run"],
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
    assert {e["step_id"] for e in entries if e["stage"] == "model_output"} == {"irid-1"}


@pytest.mark.anyio
async def test_entries_are_numbered_from_one_in_one_log() -> None:
    out = io.StringIO()
    handler = _logged(scores_turns(), weather_rule(), out=out)
    for id in ("a", "b"):
        await handler.request(request(id))
        await handler.reply(reply(message(weather("Oslo")), id=id))

    entries = _entries(out)

    assert [e["sequence"] for e in entries] == list(range(1, len(entries) + 1))
    assert {e["record_log"] for e in entries} == {handler.record_log_id}
    assert {e["version"] for e in entries} == {1}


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

    entries = _entries(out)
    assert all("eval_id" not in e and "request_id" not in e for e in entries)
    assert {e["run"] for e in entries} == {f"opening:{entries[0]['conversation']}"}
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
    assert {e["step_id"] for e in entries if e["stage"] == "model_output"} == {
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

    entries = _entries(out)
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
    unwritable: TextIO, caplog: Any
) -> None:
    handler = await holding(_logged(weather_rule("reject", "Tokyo"), out=unwritable))

    with caplog.at_level(logging.WARNING):
        assert isinstance(await handler.request(_from_eval()), Pass)
        assert isinstance(await handler.reply(reply(message(weather("Oslo")))), Pass)

    result = await _request_result(handler)
    assert (result["state"], result["outcome"]) == ("decided", "proceed")
    # said once, while entries go on being lost
    [warned] = [r for r in caplog.records if "record log" in r.getMessage()]
    assert "go ahead" in warned.getMessage()


@pytest.mark.anyio
async def test_a_call_whose_entries_cant_be_written_is_refused_where_set(
    unwritable: TextIO,
) -> None:
    handler = await holding(
        _logged(weather_rule("reject", "Tokyo"), out=unwritable, fallback="fail_closed")
    )

    assert isinstance(await handler.request(_from_eval()), Pass)
    with pytest.raises(RecordLogError):
        await handler.reply(reply(message(weather("Oslo"))))

    result = await _request_result(handler)
    assert (result["state"], result["reason"]) == ("not_judged", "unlogged")


@pytest.mark.anyio
async def test_a_request_whose_entries_cant_be_written_is_refused_before_its_provider(
    closed: TextIO,
) -> None:
    handler = await holding(
        _logged(scores_requests(), weather_rule(), out=closed, fallback="fail_closed")
    )

    with pytest.raises(RecordLogError):
        await handler.request(_from_eval())

    result = await _request_result(handler)
    assert (result["state"], result["reason"]) == ("not_judged", "unlogged")
    # the request isn't held for a reply that won't come
    with pytest.raises(UnreadableError):
        await handler.reply(reply(message(weather("Oslo"))))


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("fallback", "answered"),
    [("fail_open", "result"), ("fail_closed", "error")],
)
async def test_the_endpoint_for_proxies_says_a_call_wasnt_logged(
    fallback: RecordLogFallback, answered: str, closed: TextIO
) -> None:
    handler = _logged(weather_rule(), out=closed, fallback=fallback)
    app = proxy_app(handler)
    body = json.loads(message(weather("Oslo")))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        asked = await client.post(
            "/proxy/v1",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "judge_request",
                "params": {
                    "id": "x",
                    "provider": "anthropic",
                    "model": "claude-test",
                    "body": json.loads(request("x").body),
                },
            },
        )
        assert asked.json()["result"]["action"] == "pass"
        replied = await client.post(
            "/proxy/v1",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "judge_reply",
                "params": {
                    "id": "x",
                    "provider": "anthropic",
                    "model": "claude-test",
                    "status": 200,
                    "content_type": "application/json",
                    "body": base64.b64encode(json.dumps(body).encode()).decode(),
                },
            },
        )

    assert answered in replied.json()
    if answered == "error":
        assert replied.json()["error"]["code"] == UNLOGGED


@pytest.mark.anyio
async def test_an_entry_that_cant_be_written_leaves_a_gap_in_the_numbers(
    caplog: Any,
) -> None:
    out = io.StringIO()
    handler = _logged(keeps_what_cant_be_written(), weather_rule(), out=out)

    with caplog.at_level(logging.WARNING):
        await handler.request(request("x"))
        await handler.reply(reply(message(weather("Oslo"))))

    sequences = [e["sequence"] for e in _entries(out)]
    # the monitor's record was the first entry, and was lost
    assert sequences == list(range(2, len(sequences) + 2))
    lost, again = [r.getMessage() for r in caplog.records]
    assert "from entry 1 on" in lost
    assert "Entries 1 to 1 were lost" in again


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

    assert {(e["exchange"], e["proxy_call_id"]) for e in _entries(out)} == {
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

    on = parse_arguments(["--sentinel", str(config)])
    off = parse_arguments(["--sentinel", str(plain)])

    assert (on.record_log, on.record_log_fallback) == ("stdout", "fail_closed")
    assert (off.record_log, off.record_log_fallback) == (None, "fail_open")
    assert handler_from_arguments(on).record_log_id is not None
    assert handler_from_arguments(off).record_log_id is None
