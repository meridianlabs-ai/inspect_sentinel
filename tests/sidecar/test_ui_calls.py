import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from typing import get_args

import anyio
import pytest

from inspect_sentinel import human, sequential
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeGenerate, BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, JudgingTimeoutError, Pass, Refuse, Request
from inspect_sentinel.sidecar._handler import PENDING
from inspect_sentinel.sidecar._ui_api import read_calls
from inspect_sentinel.sidecar._ui_calls import (
    BASE_SECONDS,
    RING_LENGTH,
    WINDOWS,
    CallCounts,
)
from inspect_sentinel.sidecar._ui_models import Window
from tests.sidecar._traffic import (
    Gate,
    holding,
    inspect_headers,
    message,
    reply,
    request,
    waits_at_requests,
    weather,
    weather_rule,
)

# a quarter past ten, 7 seconds into a 15-second span
STARTED = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)


class _Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _counts(clock: _Clock) -> CallCounts:
    return CallCounts(clock=clock, wall=lambda: STARTED.timestamp())


def _totals(counts: CallCounts, window: Window = "15m") -> dict[str, int]:
    return read_calls(counts, window).model_dump(
        include={"calls", "terminate", "reject", "errors"}
    )


def _totals_of(
    calls: int = 0, terminate: int = 0, reject: int = 0, errors: int = 0
) -> dict[str, int]:
    return {"calls": calls, "terminate": terminate, "reject": reject, "errors": errors}


# --- the recorder ---


@pytest.mark.parametrize(
    ("outcome", "reason", "counted"),
    [
        ("proceed", None, _totals_of(1)),
        ("terminate", None, _totals_of(1, terminate=1)),
        ("reject", None, _totals_of(1, reject=1)),
        (None, "error", _totals_of(1, errors=1)),
        (None, "judging_timeout", _totals_of(1, errors=1)),
        (None, "busy", _totals_of(1, errors=1)),
        (None, "provider_error", _totals_of(1)),
        (None, "cut_off", _totals_of(1)),
        (None, "client_timeout", _totals_of(1)),
        (None, "expired", _totals_of(1)),
        (None, "completed", _totals_of(1)),
    ],
)
def test_a_call_counts_once_with_its_outcome(
    outcome: str | None, reason: str | None, counted: dict[str, int]
) -> None:
    counts = _counts(_Clock())

    counts.ended(outcome, reason)

    assert _totals(counts) == counted


@pytest.mark.parametrize("window", get_args(Window))
def test_each_window_is_its_buckets_contiguous_and_ending_now(window: Window) -> None:
    clock = _Clock()
    counts = _counts(clock)
    clock.now += 2 * 86400 + 123.4
    now = STARTED + timedelta(seconds=2 * 86400 + 123.4)

    read = read_calls(counts, window)

    count, span = WINDOWS[window]
    assert (read.window, read.bucket_seconds, len(read.buckets)) == (
        window,
        span,
        count,
    )
    starts = [bucket.start for bucket in read.buckets]
    assert all(
        later - earlier == timedelta(seconds=span)
        for earlier, later in pairwise(starts)
    )
    assert starts[-1] <= now < starts[-1] + timedelta(seconds=span)
    assert all(start.timestamp() % span == 0 for start in starts)
    assert all(start.tzinfo == timezone.utc for start in starts)


@pytest.mark.parametrize(
    ("window", "count", "span"),
    [("15m", 60, 15), ("1h", 60, 60), ("6h", 72, 300), ("24h", 96, 900)],
)
def test_the_windows_have_the_buckets_the_design_gives(
    window: Window, count: int, span: int
) -> None:
    read = read_calls(_counts(_Clock()), window)

    assert (len(read.buckets), read.bucket_seconds) == (count, span)


@pytest.mark.parametrize(
    ("window", "ago", "bucket"),
    [
        # read at 12:00:07: 11:59:47 is in the 15 seconds from 11:59:45
        ("15m", 20.0, -2),
        ("1h", 5.0, -1),
        ("1h", 61.0, -2),
        # 11:53:27, in the five minutes from 11:50
        ("6h", 400.0, -3),
        # 11:00:07, in the quarter hour from 11:00
        ("24h", 3600.0, -5),
    ],
)
def test_a_call_is_in_the_bucket_it_ended_in(
    window: Window, ago: float, bucket: int
) -> None:
    clock = _Clock()
    counts = _counts(clock)
    # to `ago` before 12:00:07, which is 7 seconds into every window's last bucket
    clock.now += 6300.0 - ago
    counts.ended("reject", None)
    clock.now += ago

    read = read_calls(counts, window)

    marked = [
        index - len(read.buckets) for index, b in enumerate(read.buckets) if b.calls
    ]
    assert marked == [bucket]
    assert read.buckets[bucket].reject == 1
    assert read.calls == read.reject == 1


def test_a_window_sums_its_buckets() -> None:
    clock = _Clock()
    counts = _counts(clock)
    for outcome, reason in [
        ("proceed", None),
        ("terminate", None),
        (None, "busy"),
        ("reject", None),
        ("reject", None),
    ]:
        counts.ended(outcome, reason)
        clock.now += 37.0

    read = read_calls(counts, "15m")

    assert _totals(counts) == _totals_of(5, terminate=1, reject=2, errors=1)
    assert read.calls == sum(bucket.calls for bucket in read.buckets)
    assert read.reject == sum(bucket.reject for bucket in read.buckets)


def test_a_window_longer_than_the_uptime_says_since_when_it_counts() -> None:
    clock = _Clock()
    counts = _counts(clock)
    clock.now += 600.0
    counts.ended("proceed", None)

    read = read_calls(counts, "24h")

    assert read.since == STARTED
    before = [b for b in read.buckets if b.start + timedelta(seconds=900) <= STARTED]
    assert len(before) == 95
    assert all(b.calls == 0 for b in before)
    assert read.buckets[-1].start <= STARTED
    assert read.calls == 1


def test_counts_older_than_the_longest_window_fall_off_in_fixed_memory() -> None:
    clock = _Clock()
    counts = _counts(clock)
    held = counts.nbytes
    counts.ended("terminate", None)
    clock.now += 86400.0 - 900.0
    counts.ended("reject", None)
    within = _totals(counts, "24h")
    for _ in range(3 * RING_LENGTH):
        clock.now += BASE_SECONDS
        counts.ended("proceed", None)
    clock.now += 86400.0

    assert within == _totals_of(2, terminate=1, reject=1)
    assert _totals(counts, "24h") == _totals_of()
    assert counts.nbytes == held == 5 * RING_LENGTH * 8


def test_a_span_reused_after_a_day_holds_only_its_own_calls() -> None:
    clock = _Clock()
    counts = _counts(clock)
    counts.ended("terminate", None)
    clock.now += RING_LENGTH * BASE_SECONDS
    counts.ended("proceed", None)

    assert _totals(counts) == _totals_of(1)


def test_a_clock_that_goes_back_counts_in_the_latest_bucket() -> None:
    clock = _Clock()
    counts = _counts(clock)
    clock.now += 120.0
    counts.ended("proceed", None)
    clock.now -= 3600.0
    counts.ended("reject", None)
    back = read_calls(counts, "15m")
    clock.now += 3600.0 + 15.0
    counts.ended("terminate", None)
    forward = read_calls(counts, "15m")

    assert [b.calls for b in back.buckets if b.calls] == [2]
    assert back.buckets[-1].calls == 2
    assert [b.calls for b in forward.buckets if b.calls] == [2, 1]
    assert forward.calls == 3


# --- calls through the handler ---


@protocol
def _never_finishes() -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep_forever()

    return decide


class _Lines:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, entry: str) -> None:
        self.lines.append(entry)

    def ends(self, handler: Handler) -> int:
        # the calls the record log has end, but for tries that joined another
        assert handler.flush_record_log(5)
        entries = [json.loads(line) for line in self.lines]
        return sum(
            1
            for entry in entries
            if entry["type"] == "end" and entry["state"] != "discarded"
        )


def _asking(id: str) -> Request:
    return request(id, user_text=f"What is the weather in city {id}?")


def _from_eval(id: str, irid: str) -> Request:
    return replace(_asking(id), headers=inspect_headers(irid=irid))


@dataclass
class _Traffic:
    handler: Handler
    from_eval: bool

    async def asks(self) -> None:
        sent = _from_eval("a", "irid-1") if self.from_eval else _asking("a")
        assert await self.handler.request(sent) == Pass()


async def _looks_up(traffic: _Traffic, city: str) -> None:
    await traffic.asks()
    await traffic.handler.reply(reply(message(weather(city)), id="a"))


async def _allowed(traffic: _Traffic) -> None:
    await _looks_up(traffic, "Oslo")


async def _terminated(traffic: _Traffic) -> None:
    await _looks_up(traffic, "Tokyo")


async def _rejected(traffic: _Traffic) -> None:
    await _looks_up(traffic, "Paris")


async def _sentinel_raised(traffic: _Traffic) -> None:
    with pytest.raises(RuntimeError):
        await _looks_up(traffic, "Lima")


async def _provider_failed(traffic: _Traffic) -> None:
    await traffic.asks()
    await traffic.handler.reply(reply(b'{"error": "overloaded"}', id="a", status=529))


async def _cut_off(traffic: _Traffic) -> None:
    await traffic.asks()
    await traffic.handler.reply_not_judged("a", "cut_off")


Scenario = Callable[[_Traffic], Awaitable[None]]


@protocol
def _rules() -> Protocol:
    # Oslo goes ahead, Tokyo ends the run, Paris is rejected, and the rule
    # breaks on Lima
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        city = step.call.arguments.get("location")
        if city == "Tokyo":
            return Decision.terminate("lookup of Tokyo")
        if city == "Paris":
            return Decision.reject("lookup of Paris", message="Not Paris.")
        if city == "Lima":
            raise RuntimeError("the rule broke")
        return Decision.proceed()

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("scenario", "counted"),
    [
        (_allowed, _totals_of(1)),
        (_terminated, _totals_of(1, terminate=1)),
        (_rejected, _totals_of(1, reject=1)),
        (_sentinel_raised, _totals_of(1, errors=1)),
        (_provider_failed, _totals_of(1)),
        (_cut_off, _totals_of(1)),
    ],
)
@pytest.mark.parametrize("from_eval", [False, True], ids=["agent", "eval"])
@pytest.mark.parametrize("logged", [False, True], ids=["unlogged", "logged"])
async def test_a_call_through_the_handler_counts_as_it_ended(
    scenario: Scenario, counted: dict[str, int], from_eval: bool, logged: bool
) -> None:
    lines = _Lines()
    clock = _Clock()
    handler = await holding(Handler(_rules(), record_log=lines if logged else None))
    counts = _counts(clock)
    handler.count_calls(counts)
    clock.now += 40.0

    await scenario(_Traffic(handler, from_eval))

    assert _totals(counts) == counted
    if logged:
        # the calls counted are those the record log has end
        assert lines.ends(handler) == counted["calls"]
    # in the bucket now is in, 40 seconds after counting began
    read = read_calls(counts, "15m")
    assert [b.calls for b in read.buckets[-4:]] == [0, 0, 0, 1]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ends", "counted"),
    [
        ("judging timeout", _totals_of(1, errors=1)),
        # cut off: not the sentinel's failure
        ("client gone", _totals_of(1)),
    ],
)
async def test_a_call_whose_judging_ends_unfinished_counts_as_it_ended(
    ends: str, counted: dict[str, int]
) -> None:
    timeout = ends == "judging timeout"
    handler = Handler(_never_finishes(), judging_timeout=0.05 if timeout else None)
    counts = _counts(_Clock())
    handler.count_calls(counts)

    with anyio.fail_after(10):
        if timeout:
            with pytest.raises(JudgingTimeoutError):
                await handler.request(_asking("a"))
        else:
            async with anyio.create_task_group() as group:
                group.start_soon(handler.request, _asking("a"))
                await anyio.wait_all_tasks_blocked()
                assert _totals(counts) == _totals_of()
                group.cancel_scope.cancel()

    assert _totals(counts) == counted


@pytest.mark.anyio
@pytest.mark.parametrize("from_eval", [False, True])
async def test_a_call_refused_as_busy_and_sent_again_counts_each_time(
    from_eval: bool,
) -> None:
    gate = Gate()
    handler = await holding(Handler(waits_at_requests(gate), max_agent_calls=1))
    clock = _Clock()
    counts = _counts(clock)
    handler.count_calls(counts)

    def sent(id: str) -> Request:
        return _from_eval(id, f"irid-{id}") if from_eval else _asking(id)

    refused: list[object] = []
    busy: list[dict[str, int]] = []
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(handler.request, sent("a"))
            await gate.holds(1)
            refused.append(await handler.request(sent("b")))
            busy.append(_totals(counts))
            gate.open.set()
        clock.now += 60.0
        assert await handler.request(replace(sent("b"), id="b-2")) == Pass()
        for id in ("a", "b-2"):
            await handler.reply(reply(message(weather("Oslo")), id=id))

    (answer,) = refused
    assert isinstance(answer, Refuse) and answer.status == 429
    assert busy == [_totals_of(1, errors=1)]
    assert _totals(counts) == _totals_of(3, errors=1)
    read = read_calls(counts, "15m")
    assert [b.calls for b in read.buckets if b.calls] == [1, 2]


@pytest.mark.anyio
async def test_a_handler_counts_nothing_until_told_where() -> None:
    handler = Handler(weather_rule())
    await _allowed(_Traffic(handler, from_eval=False))
    counts = _counts(_Clock())
    handler.count_calls(counts)

    assert _totals(counts) == _totals_of()
    with pytest.raises(ValueError, match="already counts"):
        handler.count_calls(_counts(_Clock()))


@protocol
def _escalates() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.escalate("every weather lookup is checked by a person")

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("logged", [False, True], ids=["unlogged", "logged"])
async def test_a_try_that_joins_a_call_paused_for_a_person_is_not_another_call(
    logged: bool,
) -> None:
    lines = _Lines()
    handler = await holding(
        Handler(
            sequential([_escalates(), human(stages=["tool_call"])]),
            record_log=lines if logged else None,
        )
    )
    counts = _counts(_Clock())
    handler.count_calls(counts)

    with anyio.fail_after(10):
        async with handler.serving():
            assert await handler.request(_from_eval("x", "irid-1")) == Pass()
            assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
            again = replace(_from_eval("x", "irid-1"), id="x2")
            assert await handler.request(again) is PENDING
            paused = _totals(counts)
            assert await handler.cancel_paused_request("irid-1", "eval_789")
            while _totals(counts)["calls"] == 0:
                await anyio.sleep(0.01)

    assert paused == _totals_of()
    # cancelled by its eval: not the sentinel's failure
    assert _totals(counts) == _totals_of(1)
    if logged:
        assert lines.ends(handler) == 1
