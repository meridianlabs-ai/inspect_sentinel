"""The sidecar's record log: an entry for each record, each stage's outcome and each question, written as each happens."""

import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO, cast

import anyio
import httpx
import pytest
from starlette.applications import Starlette

from inspect_sentinel import human
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor
from inspect_sentinel._host import HumanAnswer, HumanQuestion
from inspect_sentinel._report import Observation
from inspect_sentinel._step import AfterGenerate, AfterToolCall, BeforeGenerate
from inspect_sentinel._types import Monitor
from inspect_sentinel.analysis import read_record_log, sentinel_steps
from inspect_sentinel.sidecar import (
    Handler,
    Pass,
    Refuse,
    ReplyStart,
    Request,
    UnreadableError,
    _state,
)
from inspect_sentinel.sidecar import _record_log as record_log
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
    STREAM,
    anthropic_recorded,
    eval_call,
    holding,
    inspect_headers,
    message,
    ran,
    reply,
    request,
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
    # every entry made so far, once the writer's thread has written them
    assert handler.flush_record_log(5)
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
    entries = _entries(handler, out)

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
    assert {e["step_id"] for e in entries if e.get("stage") == "model_output"} == {
        "irid-1"
    }


@pytest.mark.anyio
async def test_entries_are_numbered_from_one_in_one_log() -> None:
    out = io.StringIO()
    handler = _logged(scores_turns(), weather_rule(), out=out)
    for id in ("a", "b"):
        await handler.request(request(id))
        await handler.reply(reply(message(weather("Oslo")), id=id))

    entries = _entries(handler, out)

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

    entries = _entries(handler, out)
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
    capfd: pytest.CaptureFixture[str],
) -> None:
    out = io.StringIO()
    handler = _logged(keeps_what_cant_be_written(), weather_rule(), out=out)

    await handler.request(request("x"))
    await handler.reply(reply(message(weather("Oslo"))))
    sequences = [e["sequence"] for e in _entries(handler, out)]
    # once what the log's own thread is to tell has been told
    assert handler.close_record_log(5)

    # the monitor's record was the first entry, and was lost
    assert sequences == list(range(2, len(sequences) + 2))
    lost, again = _warnings(capfd)
    assert "lost entry 1 " in lost
    assert "written again at entry 2, after 1 entries were lost" in again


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

    on = parse_arguments(["--sentinel", str(config)])
    off = parse_arguments(["--sentinel", str(plain)])

    assert (on.record_log, on.record_log_fallback) == ("stdout", "fail_closed")
    assert (off.record_log, off.record_log_fallback) == (None, "fail_open")
    assert handler_from_arguments(on).record_log_id is not None
    assert handler_from_arguments(off).record_log_id is None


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
        assert handler.flush_record_log(5)
        return [json.loads(line) for line in self.lines]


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
from inspect_sentinel.sidecar._record_log import RecordLogError
from tests.sidecar._traffic import message, reply, request, weather, weather_rule

mode, close_within, blocked = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "1"
# a call writes three entries: once the destination takes them again, one
# call's fit, and the calls before overflow it
record_log.ENTRIES_WAITING = 3 if mode != "stuck" else 1000
record_log.WRITTEN_WAIT = 0.3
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
    try:
        await handler.request(request(id, user_text=text))
        answer = await handler.reply(reply(message(weather("Oslo")), id=id))
        return type(answer).__name__
    except RecordLogError:
        return "unlogged"


async def main():
    gaps, answers = [], []

    async def heartbeat():
        last = time.monotonic()
        while True:
            await anyio.sleep(0.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(heartbeat)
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


gaps, answers = anyio.run(main)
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
    mode: str, close_within: float = 10, *, blocked: bool = False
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


def test_a_destination_that_stops_taking_entries_never_stops_the_sidecar() -> None:
    told = _stalled("open")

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


def test_a_destination_that_stops_taking_entries_refuses_calls_where_set() -> None:
    told = _stalled("closed")

    assert told["max_gap"] < 0.5
    # the first call waited out its entries, and the log failed with it
    assert told["answers"] == ["unlogged"] * 5
    assert "didn't write a call's" in told["warnings"][0]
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


@pytest.mark.anyio
@pytest.mark.parametrize("lost", ["record", "stage"])
async def test_a_step_whose_entry_is_lost_is_one_that_wasnt_judged(lost: str) -> None:
    destination = _Destination()
    destination.refuses = lambda entry: entry["type"] == lost
    handler = await holding(
        Handler(
            weather_rule(), record_log=destination, record_log_fallback="fail_closed"
        )
    )
    await handler.request(_from_eval())

    with pytest.raises(RecordLogError):
        await handler.reply(reply(message(weather("Oslo"))))

    result = await _request_result(handler)
    assert result["stages"] == [
        {"stage": "tool_call", "call": "toolu_1", "judged": False, "reason": "unlogged"}
    ]
    # and nothing written says it was judged
    assert not any(
        e["type"] == "stage" and e["judged"] for e in destination.entries(handler)
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("fallback", "reason"),
    [("fail_open", "provider_error"), ("fail_closed", "unlogged")],
)
async def test_a_providers_error_whose_stage_cant_be_written_is_refused_where_set(
    closed: TextIO, fallback: RecordLogFallback, reason: str
) -> None:
    handler = await holding(
        _logged(scores_turns(), weather_rule(), out=closed, fallback=fallback)
    )
    assert isinstance(await handler.request(_from_eval()), Pass)

    failed = reply(b'{"type":"error"}', status=503)
    if fallback == "fail_open":
        assert isinstance(await handler.reply(failed), Pass)
    else:
        # only the entry for the stage the error left unjudged was to be written
        with pytest.raises(RecordLogError):
            await handler.reply(failed)

    result = await _request_result(handler)
    assert (result["state"], result["reason"]) == ("not_judged", reason)


@monitor
def scores_results() -> Monitor:
    async def check(context: Context, step: AfterToolCall) -> Observation:
        return Observation(suspicion=0.1)

    return check


@pytest.mark.anyio
async def test_once_an_entry_is_lost_every_later_call_is_refused_where_set() -> None:
    destination = _Destination()
    destination.refuses = lambda entry: True
    handler = Handler(
        [scores_results(), weather_rule()],
        record_log=destination,
        record_log_fallback="fail_closed",
    )
    holds_a_result = ran("Oslo", "Rain.")

    with pytest.raises(RecordLogError):
        await handler.request(request("x", then=holds_a_result))
    # the destination takes entries again, and the log has still failed: the
    # same result sent again, and a call that judges nothing, are refused
    assert handler.flush_record_log(5)
    destination.refuses = lambda entry: False
    with pytest.raises(RecordLogError):
        await handler.request(request("y", then=holds_a_result))
    with pytest.raises(RecordLogError) as refused:
        await handler.request(request("z", user_text="Anything else?"))
    # which wrote nothing, and is told the log failed, not that it lost its own
    assert "has lost an entry, so the sidecar refuses every call" in str(refused.value)
    assert "the exchange 'z' among them" in str(refused.value)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("fallback", "state", "reason"),
    [("fail_open", "decided", None), ("fail_closed", "not_judged", "unlogged")],
)
async def test_an_eval_reads_a_call_whose_report_cant_be_written(
    fallback: RecordLogFallback, state: str, reason: str | None
) -> None:
    out = io.StringIO()
    handler = await holding(
        _logged(
            keeps_what_cant_be_written(), weather_rule(), out=out, fallback=fallback
        )
    )
    await handler.request(_from_eval())
    if fallback == "fail_open":
        await handler.reply(reply(message(weather("Oslo"))))
    else:
        with pytest.raises(RecordLogError):
            await handler.reply(reply(message(weather("Oslo"))))

    result = await _request_result(handler)

    assert (result["state"], result.get("reason")) == (state, reason)
    # the record whose entry was lost, with its metadata said to be unwritable
    [kept] = [
        r for r in result["recorded"] if r["path"] == "keeps_what_cant_be_written"
    ]
    assert kept["report"]["suspicion"] == 0.5
    assert "can't be written as JSON" in kept["report"]["metadata"]["unwritable"]
    assert not any(
        e.get("path") == "keeps_what_cant_be_written" for e in _entries(handler, out)
    )


async def approves(question: HumanQuestion) -> HumanAnswer:
    """A team's review channel, whose person approves every call."""
    return HumanAnswer(decision="approve", reason="Fine by me.")


async def never_answers(question: HumanQuestion) -> HumanAnswer:
    """A team's review channel whose person never answers."""
    await anyio.sleep_forever()
    raise AssertionError("A person answered.")


_CHANNEL = f"{__name__}:approves"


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
    assert not any("eval_id" in e or "run" in e and e["run"] for e in entries)


_TEXT_FIRST = anthropic_recorded("parallel-tool-calls")
"""A reply whose turn has text before its first tool call, which a reply released early sends as it arrives: its first 1,150 bytes."""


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


async def _log_fails(handler: Handler, destination: "_Destination") -> None:
    # another call's entry is lost, and the log has failed
    destination.refuses = lambda entry: True
    assert isinstance(await handler.request(request("y", user_text="Other?")), Pass)
    with pytest.raises(RecordLogError):
        await handler.reply(reply(message(weather("Oslo")), id="y"))


@pytest.mark.anyio
@pytest.mark.parametrize("handed", [False, True], ids=["none yet", "its text"])
async def test_a_reply_stream_hands_its_proxy_nothing_new_once_the_log_has_failed(
    handed: bool,
) -> None:
    destination = _Destination()
    handler = Handler(
        weather_rule(),
        record_log=destination,
        record_log_fallback="fail_closed",
        release="early",
    )
    # a call is sent on to the provider while the log is whole, and its
    # reply's text arrives, which the sidecar has ready to go out
    assert isinstance(await handler.request(request("x")), Pass)
    with anyio.fail_after(10):
        async with _proxy(handler) as client:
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
            await _rpc(
                client, "reply_chunk", id="x", seq=0, data=_b64(_TEXT_FIRST[:1150])
            )
            before: list[Entry] = []
            if handed:
                before = (await _rpc(client, "next_release", id="x", after=0))[
                    "result"
                ]["outputs"]
            else:
                await anyio.sleep(0.2)

            await _log_fails(handler, destination)
            first = await _rpc(client, "next_release", id="x", after=0)
            await _rpc(
                client, "reply_chunk", id="x", seq=1, data=_b64(_TEXT_FIRST[1150:])
            )
            await _rpc(client, "end_reply", id="x")
            later = await _rpc(client, "next_release", id="x", after=len(before))

    if not handed:
        # the proxy, handed nothing yet, is told the reply wasn't judged, as
        # its own setting handles, with nothing of the text
        assert first["error"]["code"] == UNLOGGED
        return
    # what it was handed is handed again as it was, and nothing new: the
    # reply ends with an error event, as some of it went out
    assert [o["kind"] for o in before] == ["release"]
    assert first["result"]["outputs"] == before
    [ended] = later["result"]["outputs"]
    assert (ended["kind"], ended["not_judged"]) == ("error_event", "unlogged")


@pytest.mark.anyio
async def test_a_quiet_reply_makes_no_keepalive_once_the_log_has_failed() -> None:
    class Counting(Handler):
        looks = 0

        @property
        def record_log_failed(self) -> bool:
            self.looks += 1
            return super().record_log_failed

    destination = _Destination()
    handler = Counting(
        weather_rule(),
        record_log=destination,
        record_log_fallback="fail_closed",
        release="early",
        keepalive=0.02,
    )
    assert isinstance(await handler.request(request("x")), Pass)
    await _log_fails(handler, destination)
    handler.looks = 0
    stream = handler.reply_stream(
        ReplyStart(
            id="x",
            provider="anthropic",
            model="claude-test",
            user="user-1",
            status=200,
            content_type=STREAM,
            format="anthropic-messages",
        )
    )

    # the provider says nothing for ten keepalives' time
    with anyio.fail_after(10):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(stream.run)
            await anyio.sleep(0.2)
            await stream.abort()

    # it looked once or so, rather than as fast as the loop turns
    assert handler.looks < 5


@pytest.mark.anyio
async def test_a_stage_written_after_its_call_gave_up_waiting_is_superseded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(record_log, "WRITTEN_WAIT", 0.2)
    destination = _Held()
    handler = await holding(
        Handler(
            weather_rule(), record_log=destination, record_log_fallback="fail_closed"
        )
    )
    await handler.request(_from_eval())

    # the step's outcome is written only after its call stopped waiting for it
    destination.hold("stage")
    with pytest.raises(RecordLogError):
        await handler.reply(reply(message(weather("Oslo"))))
    destination.release()
    result = await _request_result(handler)
    entries = destination.entries(handler)
    logged = tmp_path / "sidecar.log"
    logged.write_text("\n".join(json.dumps(e) for e in entries) + "\n")

    frames = read_record_log(logged, proxy_url="sidecar")
    steps: list[dict[str, Any]] = cast(Any, sentinel_steps(*frames)).to_dict("records")

    # every entry reached the log, the late judged one too
    assert [e["judged"] for e in entries if e["type"] == "stage"] == [True, False]
    # and the last stands for the whole step, as the eval was told
    assert result["stages"] == [
        {"stage": "tool_call", "call": "toolu_1", "judged": False, "reason": "unlogged"}
    ]
    assert [(s["stage"], s["judged"], s["reason"], s["action"]) for s in steps] == [
        ("tool_call", False, "unlogged", None)
    ]
    samples: Any = frames.samples
    [stats] = json.loads(samples["sentinel_stats"][0]).values()
    assert stats["steps"] == {
        "tool_call": {"total": 1, "judged": 0, "unjudged": {"unlogged": 1}}
    }


class _Held:
    """A record log destination that keeps every entry, and holds those of one type, as one slow to take them, until it is released."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._held: str | None = None
        self._released = threading.Event()

    def hold(self, entry_type: str) -> None:
        self._held = entry_type
        self._released.clear()

    def release(self) -> None:
        self._released.set()

    def write(self, entry: str) -> None:
        if json.loads(entry)["type"] == self._held:
            # bounded, so a test whose sidecar waits for it can't hang
            self._released.wait(10)
        self.lines.append(entry)

    def entries(self, handler: Handler) -> list[Entry]:
        assert handler.flush_record_log(5)
        return [json.loads(line) for line in self.lines]


@pytest.mark.anyio
@pytest.mark.parametrize("lost", ["record", "stage", "end"])
async def test_a_terminate_stands_as_the_hard_refusal_it_is_whichever_entry_is_lost(
    lost: str,
) -> None:
    destination = _Destination()
    destination.refuses = lambda entry: entry["type"] == lost
    handler = await holding(
        Handler(
            weather_rule("terminate", "Oslo"),
            record_log=destination,
            record_log_fallback="fail_closed",
        )
    )
    await handler.request(_from_eval())

    # refused as the run's end, which the proxy refuses whatever its setting
    answer = await handler.reply(reply(message(weather("Oslo"))))

    assert isinstance(answer, Refuse) and "ended this run" in answer.message
    result = await _request_result(handler)
    assert (result["state"], result["outcome"]) == ("decided", "terminate")
    # its stage is one that wasn't judged where its outcome couldn't be kept
    [tool_call] = result["stages"]
    assert (tool_call["judged"], tool_call.get("reason")) == (
        (True, None) if lost == "end" else (False, "unlogged")
    )
    # and the log has failed for every later call, once the entry is lost
    assert handler.flush_record_log(5)
    assert handler.record_log_failed
