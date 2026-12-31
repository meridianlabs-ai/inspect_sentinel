import gc
import json
import math
import random
import time
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import astuple, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import pairwise
from typing import Any, cast, get_args

import anyio
import pytest

from inspect_sentinel import human, sequential
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._host import HumanAnswer, HumanQuestion
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeGenerate, BeforeToolCall
from inspect_sentinel._types import Protocol, Sentinels
from inspect_sentinel.sidecar import (
    Handler,
    JudgingTimeoutError,
    Pass,
    Refuse,
    Reply,
    Request,
    _handler,
)
from inspect_sentinel.sidecar._handler import PENDING
from inspect_sentinel.sidecar._host import Stage
from inspect_sentinel.sidecar._record_log import Where
from inspect_sentinel.sidecar._state import MemoryState, StageOutcome, Tried
from inspect_sentinel.sidecar._ui_api import read_calls
from inspect_sentinel.sidecar._ui_calls import (
    BASE_SECONDS,
    RING_LENGTH,
    TIME_BINS,
    TIME_EDGES,
    WINDOWS,
    CallCounts,
)
from inspect_sentinel.sidecar._ui_models import Window
from inspect_sentinel.sidecar._wire import UnreadableError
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
from tests.sidecar.test_review import (
    _at_awaiting_resend,
    _clocks,
    _error,
    _result,
    _result_request,
    _serving,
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


@pytest.mark.parametrize(
    ("outcome", "reason", "counted"),
    [
        # a reply that went on with one of its tool calls rejected
        ("proceed", None, _totals_of(1, reject=1)),
        ("reject", None, _totals_of(1, reject=1)),
        ("terminate", None, _totals_of(1, terminate=1)),
        (None, "error", _totals_of(1, errors=1)),
        (None, "client_timeout", _totals_of(1, reject=1)),
    ],
)
def test_a_call_with_a_step_rejected_is_a_reject_unless_it_ended_worse(
    outcome: str | None, reason: str | None, counted: dict[str, int]
) -> None:
    counts = _counts(_Clock())

    counts.ended(outcome, reason, rejected=True)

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


def test_a_call_that_ends_just_before_a_span_ends_is_in_that_span() -> None:
    # seven seconds before a minute begins, counting begins; one call ends a
    # tenth of a microsecond before the minute, and one as it begins
    clock = _Clock()
    minute = datetime(2027, 1, 15, 8, 0, tzinfo=timezone.utc).timestamp()
    counts = CallCounts(clock=clock, wall=lambda: minute - 7.0)
    clock.now += 6.9999999
    counts.ended("reject", None)
    clock.now = 1007.0
    counts.ended("terminate", None)

    read = read_calls(counts, "15m")

    last, before = read.buckets[-1], read.buckets[-2]
    assert last.start.timestamp() == minute
    assert (before.calls, before.reject, before.terminate) == (1, 1, 0)
    assert (last.calls, last.reject, last.terminate) == (1, 0, 1)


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
    for index in range(3 * RING_LENGTH):
        clock.now += BASE_SECONDS
        counts.ended("proceed", None, 10.0 ** (index % 9 - 4))
    clock.now += 86400.0

    assert within == _totals_of(2, terminate=1, reject=1)
    assert _totals(counts, "24h") == _totals_of()
    assert read_calls(counts, "24h").judged == 0
    # five arrays of 8-byte counts, and 4-byte counts of each span's bins
    assert counts.nbytes == held == 5 * RING_LENGTH * 8 + RING_LENGTH * 62 * 4
    assert held == 1_658_880


def test_a_span_reused_after_a_day_holds_only_its_own_calls() -> None:
    clock = _Clock()
    counts = _counts(clock)
    counts.ended("terminate", None, 30.0)
    clock.now += RING_LENGTH * BASE_SECONDS
    counts.ended("proceed", None, 0.002)

    read = read_calls(counts, "15m")
    assert _totals(counts) == _totals_of(1)
    assert read.judged == 1
    assert read.judging_p95 is not None and _in_bin_of(read.judging_p95, 0.002)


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


# --- judging time ---


def _bin_of(seconds: float) -> tuple[float, float]:
    # the lower and upper edges of the bin `seconds` falls in, by the edges
    # themselves: a bin holds its lower edge and not its upper
    lower = 0.0
    for edge in TIME_EDGES:
        if seconds < edge:
            return lower, edge
        lower = edge
    return lower, math.inf


def _in_bin_of(reported: float, seconds: float) -> bool:
    # whether a percentile read as `reported` is in the bin of `seconds`: the
    # last bin is read as its lower edge, any other between its edges
    # (up to rounding: an edge is read as a power of 10 is computed)
    lower, upper = _bin_of(seconds)
    if upper == math.inf:
        return reported == lower
    return lower * (1 - 1e-12) <= reported <= upper * (1 + 1e-12)


def _judging(counts: CallCounts, window: Window = "15m") -> tuple[int, Any, Any]:
    read = read_calls(counts, window)
    return read.judged, read.judging_p50, read.judging_p95


_STEP = 10.0**0.1
"""How many times one edge is the one before: ten bins a decade."""


def test_the_bins_run_from_a_millisecond_to_1000_seconds_ten_a_decade() -> None:
    assert TIME_BINS == len(TIME_EDGES) + 1 == 62
    assert (TIME_EDGES[0], TIME_EDGES[-1]) == (0.001, 1000.0)
    assert TIME_EDGES[10::10] == (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    assert all(b / a == pytest.approx(_STEP) for a, b in pairwise(TIME_EDGES))


def _geometric(lower: float, into: float) -> float:
    # the time `into` of the way through the bin from `lower`, on a log scale
    return lower * _STEP**into


@pytest.mark.parametrize(
    ("seconds", "p50"),
    [
        # under a millisecond: from 0 to 1 ms linearly, half way for one call
        (0.0, 0.0005),
        (0.0009999, 0.0005),
        # an edge is in the bin it begins, read on a log scale within it
        (0.001, _geometric(0.001, 0.5)),
        (0.41, _geometric(10.0**-0.4, 0.5)),
        (1.0, _geometric(1.0, 0.5)),
        (999.9, _geometric(10.0**2.9, 0.5)),
        # 1000 seconds or more is read as 1000, a floor
        (1000.0, 1000.0),
        (1e12, 1000.0),
        # what can't be a time is held without raising: no time below 0, NaN
        # with the shortest, and infinity with the longest
        (-5.0, 0.0005),
        (-math.inf, 0.0005),
        (math.nan, 0.0005),
        (math.inf, 1000.0),
    ],
)
def test_one_judged_call_is_read_from_the_bin_it_falls_in(
    seconds: float, p50: float
) -> None:
    counts = _counts(_Clock())

    counts.ended("proceed", None, seconds)

    judged, median, p95 = _judging(counts)
    assert judged == 1
    assert median == pytest.approx(p50)
    # one call is its every percentile: the rank is placed further into its bin
    assert p95 is not None and p95 >= median
    assert _in_bin_of(p95, seconds if seconds > 0 else 0.0)


def test_a_steady_judge_reads_close_to_its_time() -> None:
    counts = _counts(_Clock())
    for _ in range(100):
        counts.ended("proceed", None, 0.41)

    _, p50, p95 = _judging(counts)

    # within the bin from 0.398 to 0.501 seconds, and the factor its edges give
    for read in (p50, p95):
        assert read is not None and 0.41 / _STEP <= read <= 0.41 * _STEP
    assert p50 == pytest.approx(0.447, abs=0.001)
    assert p95 == pytest.approx(0.495, abs=0.001)


def test_a_call_with_no_judging_time_is_counted_but_not_judged() -> None:
    clock = _Clock()
    counts = _counts(clock)
    counts.ended("proceed", None)
    counts.ended(None, "busy")

    read = read_calls(counts, "15m")

    assert (read.calls, read.judged, read.judging_p50, read.judging_p95) == (
        2,
        0,
        None,
        None,
    )
    assert all(
        (b.judged, b.judging_p50, b.judging_p95) == (0, None, None)
        for b in read.buckets
    )


def _nth(times: list[float], fraction: float) -> float:
    # the exact percentile: the kth smallest, k being fraction * n rounded up
    return sorted(times)[max(1, math.ceil(fraction * len(times))) - 1]


@pytest.mark.parametrize("seed", range(20))
def test_a_percentile_is_within_its_bin_of_the_exact_one(seed: int) -> None:
    rng = random.Random(seed)
    clock = _Clock()
    counts = _counts(clock)
    times = [
        10.0 ** rng.uniform(-4.5, 3.5) for _ in range(rng.choice([1, 2, 7, 100, 999]))
    ]
    for seconds in times:
        counts.ended("proceed", None, seconds)

    _, p50, p95 = _judging(counts)

    for fraction, read in [(0.5, p50), (0.95, p95)]:
        exact = _nth(times, fraction)
        assert read is not None and _in_bin_of(read, exact)
        if TIME_EDGES[0] <= exact < TIME_EDGES[-1]:
            assert 1 / _STEP <= read / exact <= _STEP * (1 + 1e-12)
        elif exact < TIME_EDGES[0]:
            assert abs(read - exact) <= 0.001
        else:
            assert read == 1000.0 <= exact


def test_a_windows_percentiles_are_of_its_calls_not_of_its_buckets() -> None:
    clock = _Clock()
    counts = _counts(clock)
    # nine quick calls in one minute, one slow one in the next
    for _ in range(9):
        counts.ended("proceed", None, 0.1)
    clock.now += 60.0
    counts.ended("proceed", None, 9.0)

    read = read_calls(counts, "1h")

    filled = [b for b in read.buckets if b.judged]
    assert [b.judged for b in filled] == [9, 1]
    assert read.judged == 10
    assert read.judging_p50 is not None and _in_bin_of(read.judging_p50, 0.1)
    # the slowest of ten is the 95th percentile
    assert read.judging_p95 is not None and _in_bin_of(read.judging_p95, 9.0)
    # which the buckets' own percentiles, averaged, are not
    averaged = sum(b.judging_p95 or 0.0 for b in filled) / len(filled)
    assert not _in_bin_of(averaged, 9.0)
    # and the bins of every window add up alike
    assert all(read_calls(counts, window).judged == 10 for window in get_args(Window))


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


async def _one_tool_call_rejected(traffic: _Traffic) -> None:
    # the reply goes on with its other call, so the call's outcome is proceed
    await traffic.asks()
    await traffic.handler.reply(
        reply(message(weather("Paris", "toolu_1"), weather("Oslo", "toolu_2")), id="a")
    )


async def _one_tool_call_rejected_and_one_terminated(traffic: _Traffic) -> None:
    await traffic.asks()
    await traffic.handler.reply(
        reply(message(weather("Paris", "toolu_1"), weather("Tokyo", "toolu_2")), id="a")
    )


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
        (_one_tool_call_rejected, _totals_of(1, reject=1)),
        # counted once, as the worse of the two
        (_one_tool_call_rejected_and_one_terminated, _totals_of(1, terminate=1)),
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
async def test_a_call_whose_judging_times_out_counts_as_an_error() -> None:
    handler = Handler(_never_finishes(), judging_timeout=0.05)
    counts = _counts(_Clock())
    handler.count_calls(counts)

    with anyio.fail_after(10), pytest.raises(JudgingTimeoutError):
        await handler.request(_asking("a"))

    assert _totals(counts) == _totals_of(1, errors=1)


@protocol
def _never_finishes_a_turn() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep_forever()

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["request", "reply"])
@pytest.mark.parametrize("from_eval", [False, True], ids=["agent", "eval"])
async def test_a_call_whose_client_goes_while_it_is_judged_counts_once(
    stage: str, from_eval: bool
) -> None:
    # A serving handler judges an eval's call in a task of its own, which
    # outlives the exchange; a call no eval names is judged in the exchange.
    # Either way the client going counts the call once, cut off, once its
    # judging has unwound.
    sentinel = _never_finishes() if stage == "request" else _never_finishes_a_turn()
    handler = await holding(Handler(sentinel))
    counts = _counts(_Clock())
    handler.count_calls(counts)
    traffic = _Traffic(handler, from_eval)

    async def judged() -> None:
        # the stage whose judging never finishes
        if stage == "request":
            await traffic.asks()
        else:
            await handler.reply(reply(message(weather("Oslo")), id="a"))

    with anyio.fail_after(10):
        async with handler.serving():
            if stage == "reply":
                await traffic.asks()
            async with anyio.create_task_group() as group:
                group.start_soon(judged)
                while (await handler.in_flight()).judging == 0:
                    await anyio.sleep(0.01)
                await anyio.wait_all_tasks_blocked()
                # not counted while it is judged
                assert _totals(counts) == _totals_of()
                group.cancel_scope.cancel()
            while _totals(counts)["calls"] == 0:
                await anyio.sleep(0.01)
            await _unwound(handler)
            await anyio.wait_all_tasks_blocked()

    # cut off: a call, and not the sentinel's failure
    assert _totals(counts) == _totals_of(1)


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


@pytest.mark.anyio
@pytest.mark.parametrize("from_eval", [False, True], ids=["agent", "eval"])
async def test_counting_without_a_record_log_keeps_nothing_of_a_call(
    monkeypatch: pytest.MonkeyPatch, from_eval: bool
) -> None:
    # Each call's place in the record log is made as it arrives. Counting,
    # with no record log to write, keeps none of them once the call has ended,
    # though an eval's attempt is kept for its sample's totals.
    made: list[weakref.ref[Where]] = []

    @dataclass
    class Tracked(Where):
        def __post_init__(self) -> None:
            made.append(weakref.ref(self))

    monkeypatch.setattr(_handler, "Where", Tracked)
    handler = await holding(Handler(_rules()))
    counts = _counts(_Clock())
    handler.count_calls(counts)

    # in a task of its own, whose context goes with it
    async with anyio.create_task_group() as group:
        group.start_soon(_allowed, _Traffic(handler, from_eval))
    gc.collect()

    assert made
    assert [where() for where in made if where() is not None] == []
    assert _totals(counts) == _totals_of(1)


@pytest.mark.anyio
@pytest.mark.parametrize("logged", [False, True], ids=["unlogged", "logged"])
async def test_counting_without_a_record_log_does_none_of_its_work(
    monkeypatch: pytest.MonkeyPatch, logged: bool
) -> None:
    # A try of a call paused for a person fails with the provider. The record
    # log has the steps it didn't judge written as it fails; with no record
    # log, counting works out none of them.
    looked: list[Tried] = []
    steps = Tried.steps

    def counted_steps(tried: Tried, watched: frozenset[Stage]) -> list[StageOutcome]:
        looked.append(tried)
        return steps(tried, watched)

    run = _Run(_Lines() if logged else None, counting=True)
    handler = await run.handler(human(stages=["tool_result"]))
    async with _serving(handler) as client:
        await _at_awaiting_resend(handler, client)
        assert isinstance(await handler.request(_result_request("y2")), Pass)
        monkeypatch.setattr(Tried, "steps", counted_steps)
        assert await handler.reply(_error()) == Pass()
        monkeypatch.undo()
        await _result(client, "irid-2", until="awaiting_resend")

    assert bool(looked) == logged
    # the call hasn't ended: it waits to be sent again
    assert _totals(run.counts) == _totals_of(1)


@protocol
def _escalates() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.escalate("every weather lookup is checked by a person")

    return decide


# --- tries of one call, and the record log with counting on and off ---


@dataclass
class _Run:
    """One run of a scenario: with a record log or none, counting or not."""

    lines: _Lines | None
    counting: bool
    clock: _Clock = field(default_factory=_Clock)
    """The clock the counts are kept on, which a scenario moves by hand."""
    counts: CallCounts = field(init=False)
    handlers: list[Handler] = field(default_factory=list[Handler])
    seen: list[dict[str, int]] = field(default_factory=list[dict[str, int]])
    """The counts as a scenario saw them along the way."""

    def __post_init__(self) -> None:
        self.counts = _counts(self.clock)

    def note(self) -> None:
        self.seen.append(_totals(self.counts))

    async def handler(self, sentinel: Sentinels, **settings: Any) -> Handler:
        handler = await holding(Handler(sentinel, record_log=self.lines, **settings))
        if self.counting:
            handler.count_calls(self.counts)
        self.handlers.append(handler)
        return handler

    def entries(self) -> list[dict[str, Any]]:
        assert self.lines is not None
        for handler in self.handlers:
            assert handler.flush_record_log(5)
        return [json.loads(line) for line in self.lines.lines]


async def _unwound(handler: Handler) -> None:
    # A call let go while it waits for a person unwinds after the step that
    # let it go returns; the handler has no hook for that moment, so this
    # looks again until nothing is in flight. The test's time limit fails it.
    while astuple(await handler.in_flight())[:3] != (0, 0, 0):
        await anyio.sleep(0.01)


@protocol
def _holds_the_first(asked: anyio.Event, release: anyio.Event) -> Protocol:
    # holds the first try's request until `release` is set, setting `asked`
    # once it holds it, then has a person asked; any later try goes ahead
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        if asked.is_set():
            return Decision.proceed()
        asked.set()
        await release.wait()
        return Decision.escalate("the first request is checked by a person")

    return decide


def _again(id: str) -> Request:
    # another try of the eval's call `irid-1`: the same request, another exchange
    return replace(_from_eval("x", "irid-1"), id=id)


async def _joins_then_rejected(run: _Run) -> None:
    # Two tries reach the provider, the first's reply has a person asked,
    # and the second's joins the paused call, which a person then rejects a
    # minute later. The second try ends as it joins, decided `proceed`, and
    # adds nothing: the call is the first, rejected, in the minute after.
    handler = await run.handler(sequential([_escalates(), human(stages=["tool_call"])]))
    async with handler.serving():
        assert await handler.request(_again("x")) == Pass()
        assert await handler.request(_again("x2")) == Pass()
        assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
        text = message({"type": "text", "text": "Sunny."}, stop_reason="end_turn")
        assert await handler.reply(reply(text, id="x2")) is PENDING
        run.clock.now += 60.0
        (question,) = await handler.reviews.list_pending("eval_789")
        await handler.answer_question("eval_789", question.id, "reject", None)
        judged = await handler.request_result("irid-1", "eval_789", wait=5)
        assert not isinstance(judged, str)
        assert judged.latest.state == "decided"
        await _unwound(handler)


async def _left_behind(run: _Run) -> None:
    # The first try is judged on while a second try of the call is judged
    # and sent on, and its lookup of Paris rejected. A minute later the
    # first asks nobody, as its call has ended, and adds nothing: the call is
    # the second, rejected.
    asked, release = anyio.Event(), anyio.Event()
    handler = await run.handler(
        sequential(
            [
                _holds_the_first(asked, release),
                _rules(),
                human(stages=["model_input"]),
            ]
        )
    )
    answered: list[object] = []

    async def first() -> None:
        answered.append(await handler.request(_again("x")))

    async with handler.serving(), anyio.create_task_group() as group:
        group.start_soon(first)
        await asked.wait()
        assert await handler.request(_again("x2")) == Pass()
        await handler.reply(reply(message(weather("Paris")), id="x2"))
        judged = await handler.request_result("irid-1", "eval_789", wait=5)
        assert not isinstance(judged, str)
        assert (judged.latest.state, judged.latest.outcome) == ("decided", "reject")
        run.clock.now += 60.0
        release.set()
    assert [type(answer) for answer in answered] == [Refuse]


async def _joins_then_cancelled(run: _Run) -> None:
    # a try sent while its call waits for a person joins it, and the eval
    # cancels the call
    handler = await run.handler(sequential([_escalates(), human(stages=["tool_call"])]))
    async with handler.serving():
        assert await handler.request(_again("x")) == Pass()
        assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
        assert await handler.request(_again("x2")) is PENDING
        assert await handler.cancel_paused_request("irid-1", "eval_789")
        await _unwound(handler)


async def _busy_then_sent_again(run: _Run, from_eval: bool) -> None:
    gate = Gate()
    handler = await run.handler(waits_at_requests(gate), max_agent_calls=1)

    def sent(id: str) -> Request:
        return _from_eval(id, f"irid-{id}") if from_eval else _asking(id)

    async with anyio.create_task_group() as group:
        group.start_soon(handler.request, sent("a"))
        await gate.holds(1)
        refused = await handler.request(sent("b"))
        assert isinstance(refused, Refuse) and refused.status == 429
        gate.open.set()
    assert await handler.request(replace(sent("b"), id="b-2")) == Pass()
    for id in ("a", "b-2"):
        await handler.reply(reply(message(weather("Oslo")), id=id))


async def _expired_then_answered(run: _Run, late: Reply) -> None:
    # A person approved a tool result, the eval sent its call again, and the
    # provider took longer than the sample expiry: the sweep closes the call
    # as expired, and then the provider's answer arrives, for a request the
    # handler no longer keeps.
    with pytest.MonkeyPatch.context() as patch:
        now = _clocks(patch)
        handler = await run.handler(
            human(stages=["tool_result"]), state=MemoryState(expiry=10)
        )
        async with _serving(handler) as client:
            await _at_awaiting_resend(handler, client)
            assert isinstance(await handler.request(_result_request("y2")), Pass)
            run.note()
            now[0] += 10
            assert await handler.sweep() == (1, 0)
            run.note()
            if late.status == 200:
                with pytest.raises(UnreadableError, match="no longer keeps"):
                    await handler.reply(late)
            else:
                # a provider's error is passed on unjudged
                assert await handler.reply(late) == Pass()


_LATE: dict[str, Reply] = {
    "reply": reply(
        message({"type": "text", "text": "It rains."}, stop_reason="end_turn"),
        id="y2",
    ),
    "provider error": _error(),
}
"""What arrives for a call after it was closed as expired."""


@pytest.mark.anyio
@pytest.mark.parametrize("late", list(_LATE))
@pytest.mark.parametrize("logged", [False, True], ids=["unlogged", "logged"])
async def test_a_call_closed_as_expired_counts_once_however_late_its_answer(
    late: str, logged: bool
) -> None:
    run = _Run(_Lines() if logged else None, counting=True)

    await _expired_then_answered(run, _LATE[late])

    # the call before it, then the expired call, and nothing for the answer
    # that came too late
    assert run.seen == [_totals_of(1), _totals_of(2)]
    assert _totals(run.counts) == _totals_of(2)


async def _dropped_then_answered(run: _Run, late: Reply, from_eval: bool) -> None:
    # A call no person was asked about is sent on, and the provider takes
    # longer than the sample expiry: the handler drops the request unanswered,
    # with nothing counted, and then the provider's answer arrives.
    with pytest.MonkeyPatch.context() as patch:
        now = _clocks(patch)
        handler = await run.handler(_rules(), state=MemoryState(expiry=10))
        async with handler.serving():
            await _Traffic(handler, from_eval).asks()
            now[0] += 11
            assert (await handler.in_flight()).awaiting_reply == 0
            run.note()
            answer = replace(late, id="a")
            if late.status == 200:
                with pytest.raises(UnreadableError, match="no longer keeps"):
                    await handler.reply(answer)
            else:
                assert await handler.reply(answer) == Pass()


@pytest.mark.anyio
@pytest.mark.parametrize("late", list(_LATE))
@pytest.mark.parametrize("from_eval", [False, True], ids=["agent", "eval"])
@pytest.mark.parametrize("logged", [False, True], ids=["unlogged", "logged"])
async def test_a_call_dropped_unanswered_counts_once_when_its_answer_comes(
    late: str, from_eval: bool, logged: bool
) -> None:
    run = _Run(_Lines() if logged else None, counting=True)

    await _dropped_then_answered(run, _LATE[late], from_eval)

    # nothing while the provider takes its time, then the call: a reply that
    # arrives for a request no longer kept is refused, which is an error
    assert run.seen == [_totals_of()]
    assert _totals(run.counts) == _totals_of(1, errors=1 if late == "reply" else 0)


def _simple(scenario: Scenario, from_eval: bool) -> Callable[[_Run], Awaitable[None]]:
    async def run(run: _Run) -> None:
        await scenario(_Traffic(await run.handler(_rules()), from_eval))

    return run


def _a_minute(
    before: dict[str, int], after: dict[str, int] | None = None
) -> list[dict[str, int]]:
    # the last five buckets of 15 seconds: one a minute ago, and the one now
    # is in
    return [before, _totals_of(), _totals_of(), _totals_of(), after or _totals_of()]


_TRIES: dict[
    str, tuple[Callable[[_Run], Awaitable[None]], list[str], list[dict[str, int]]]
] = {
    "joins then rejected": (
        _joins_then_rejected,
        ["discarded", "decided"],
        _a_minute(_totals_of(), _totals_of(1, reject=1)),
    ),
    "left behind": (
        _left_behind,
        ["decided", "discarded"],
        _a_minute(_totals_of(1, reject=1)),
    ),
    "joins then cancelled": (
        _joins_then_cancelled,
        ["not_judged"],
        _a_minute(_totals_of(), _totals_of(1)),
    ),
}
"""Scenarios with a try that joins another's call, each with the states of its `end` entries in order, and the last five buckets of 15 seconds as they are counted: the call is counted once, when and as the try that is the call ended, and never as the try that joined it."""


def _last_buckets(counts: CallCounts) -> list[dict[str, int]]:
    return [
        {
            "calls": bucket.calls,
            "terminate": bucket.terminate,
            "reject": bucket.reject,
            "errors": bucket.errors,
        }
        for bucket in read_calls(counts, "15m").buckets[-5:]
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("name", list(_TRIES))
@pytest.mark.parametrize("logged", [False, True], ids=["unlogged", "logged"])
async def test_a_try_that_joins_another_of_its_call_is_not_another_call(
    name: str, logged: bool
) -> None:
    scenario, ends, buckets = _TRIES[name]
    run = _Run(_Lines() if logged else None, counting=True)

    with anyio.fail_after(10):
        await scenario(run)

    assert _last_buckets(run.counts) == buckets
    assert _totals(run.counts) == next(b for b in buckets if b["calls"])
    if logged:
        assert [e["state"] for e in run.entries() if e["type"] == "end"] == ends


_SCENARIOS: dict[str, Callable[[_Run], Awaitable[None]]] = {
    **{
        f"{scenario.__name__.strip('_')} ({'eval' if from_eval else 'agent'})": (
            _simple(scenario, from_eval)
        )
        for scenario in (
            _allowed,
            _terminated,
            _rejected,
            _sentinel_raised,
            _provider_failed,
            _cut_off,
        )
        for from_eval in (False, True)
    },
    "busy then sent again (agent)": lambda run: _busy_then_sent_again(run, False),
    "busy then sent again (eval)": lambda run: _busy_then_sent_again(run, True),
    **{
        f"expired, then a late {late}": partial(_expired_then_answered, late=answer)
        for late, answer in _LATE.items()
    },
    **{
        f"dropped, then a late {late} ({'eval' if from_eval else 'agent'})": partial(
            _dropped_then_answered, late=answer, from_eval=from_eval
        )
        for late, answer in _LATE.items()
        for from_eval in (False, True)
    },
    **{name: scenario for name, (scenario, _, _) in _TRIES.items()},
}

# what differs from one run to the next whatever the handler does: times,
# the record log's id, a question's id, and the ids issued for tool calls
_VARYING = frozenset(
    {
        "time",
        "completed",
        "timestamp",
        "working_time",
        "judging_time",
        "asked",
        "answered",
        "resolved",
        "record_log",
        "id",
    }
)


def _steady(entry: Any) -> Any:
    if isinstance(entry, dict):
        return {
            key: None
            if key in _VARYING
            else {call: None for call in value}
            if key == "issued_call_ids"
            else _steady(value)
            for key, value in cast(dict[str, Any], entry).items()
        }
    if isinstance(entry, list):
        return [_steady(item) for item in cast(list[Any], entry)]
    return entry


@pytest.mark.anyio
@pytest.mark.parametrize("name", list(_SCENARIOS))
async def test_counting_calls_leaves_the_record_log_as_it_was(name: str) -> None:
    scenario = _SCENARIOS[name]
    runs = [_Run(_Lines(), counting=False), _Run(_Lines(), counting=True)]

    with anyio.fail_after(10):
        for run in runs:
            await scenario(run)

    without, counting = ([_steady(e) for e in run.entries()] for run in runs)
    assert counting == without
    # and the calls counted are those the record log has end, each once: an
    # answer that arrives after its call was closed has an end of its own
    ends = [e for e in runs[1].entries() if e["type"] == "end"]
    assert _totals(runs[1].counts)["calls"] == len(
        {e["exchange"] for e in ends if e["state"] != "discarded"}
    )


# --- judging time through the handler ---


def _judged_times(entries: list[dict[str, Any]]) -> list[float]:
    # The judging times the record log has for the calls whose time counts:
    # those that ended decided at an exchange where a step was judged, each
    # with its `end`'s time, whatever another call's `end` says
    judged = {e["exchange"] for e in entries if e["type"] == "stage" and e["judged"]}
    return [
        e["judging_time"]
        for e in entries
        if e["type"] == "end" and e["state"] == "decided" and e["exchange"] in judged
    ]


def _counts_the_logs_times(run: _Run) -> list[float]:
    # the calls counted, and their percentiles, are the record log's
    times = _judged_times(run.entries())
    counted, p50, p95 = _judging(run.counts)
    assert counted == len(times)
    if not times:
        assert (p50, p95) == (None, None)
    for fraction, read in [(0.5, p50), (0.95, p95)]:
        if times:
            assert read is not None and _in_bin_of(read, _nth(times, fraction))
    return times


_UNJUDGED = (
    "sentinel_raised",
    "provider_failed",
    "cut_off",
    "joins then cancelled",
    "expired, then",
    "dropped, then",
)
"""The scenarios whose one call is not decided, so has no judging time counted: a call closed as expired or dropped unanswered isn't, however late its answer."""


async def _terminated_then_called_again(run: _Run) -> None:
    # the eval's sample goes on calling after a sentinel ended it: the later
    # call is decided `terminate` without the sentinel judging any of it
    handler = await run.handler(_rules())
    await _terminated(_Traffic(handler, from_eval=True))
    refused = await handler.request(_from_eval("b", "irid-2"))
    assert isinstance(refused, Refuse)


_JUDGED: dict[str, tuple[Callable[[_Run], Awaitable[None]], int]] = {
    **{
        name: (scenario, 0 if name.startswith(_UNJUDGED) else judged)
        for name, scenario in _SCENARIOS.items()
        for judged in [2 if name.startswith("busy") else 1]
    },
    "terminated then called again": (_terminated_then_called_again, 1),
}
"""Scenarios, each with how many of its calls have their judging time counted."""


@pytest.mark.anyio
@pytest.mark.parametrize("name", list(_JUDGED))
async def test_the_judging_time_counted_is_the_record_logs(name: str) -> None:
    scenario, judged = _JUDGED[name]
    run = _Run(_Lines(), counting=True)

    with anyio.fail_after(10):
        await scenario(run)

    assert len(_counts_the_logs_times(run)) == judged


# Slow judging: each sentinel below sleeps, so the time counted is known to be
# at least what it slept, and passing any other time, as 0, would be read in
# another bin.


@protocol
def _slow_requests(seconds: float) -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        return None

    return decide


@protocol
def _slow_tool_calls(seconds: float, escalate: bool = False) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        return Decision.escalate("checked by a person") if escalate else None

    return decide


async def _one_call(handler: Handler, from_eval: bool) -> None:
    sent = _from_eval("a", "irid-1") if from_eval else _asking("a")
    assert await handler.request(sent) == Pass()
    await handler.reply(reply(message(weather("Oslo")), id="a"))


@pytest.mark.anyio
@pytest.mark.parametrize("from_eval", [False, True], ids=["agent", "eval"])
async def test_a_calls_judging_time_is_its_requests_and_its_replys(
    from_eval: bool,
) -> None:
    run = _Run(_Lines(), counting=True)
    handler = await run.handler(
        sequential([_slow_requests(0.05), _slow_tool_calls(0.2)])
    )

    with anyio.fail_after(10):
        await _one_call(handler, from_eval)

    (spent,) = _counts_the_logs_times(run)
    # both: the reply's judging alone would be under 0.25
    assert spent >= 0.25


@pytest.mark.anyio
async def test_a_handler_with_no_record_log_counts_the_judging_time() -> None:
    run = _Run(None, counting=True)
    handler = await run.handler(_slow_requests(0.1))

    with anyio.fail_after(10):
        await _one_call(handler, from_eval=False)

    counted, p50, p95 = _judging(run.counts)
    assert counted == 1
    # in the bin of a time of at least 0.1 seconds
    assert p50 is not None and p95 is not None and p50 >= 0.1 / _STEP


async def _sleepy_desk(question: HumanQuestion) -> HumanAnswer:
    # a channel of the deployment's own, whose person takes a while
    await anyio.sleep(0.2)
    return HumanAnswer("approve")


@pytest.mark.anyio
async def test_a_wait_at_a_channel_of_the_deployments_own_is_judging_time() -> None:
    # as the `end` entry has it: the client waits on the call meanwhile
    run = _Run(_Lines(), counting=True)
    handler = await run.handler(
        sequential([_escalates(), human(stages=["tool_call"], channel=_sleepy_desk)])
    )

    with anyio.fail_after(10):
        await _one_call(handler, from_eval=False)

    (spent,) = _counts_the_logs_times(run)
    assert spent >= 0.2


@pytest.mark.anyio
async def test_a_persons_time_is_not_judging_time() -> None:
    # a call an eval follows is judged slowly, then paused for a person, who
    # takes a while; neither the person's time nor any judging after the
    # call was answered "pending review" is judging time
    run = _Run(_Lines(), counting=True)
    handler = await run.handler(
        sequential([_slow_tool_calls(0.05, escalate=True), human(stages=["tool_call"])])
    )

    with anyio.fail_after(10):
        async with handler.serving():
            began = time.monotonic()
            assert await handler.request(_again("x")) == Pass()
            assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
            answered_pending = time.monotonic() - began
            (question,) = await handler.reviews.list_pending("eval_789")
            await anyio.sleep(0.3)
            await handler.answer_question("eval_789", question.id, "approve", None)
            judged = await handler.request_result("irid-1", "eval_789", wait=5)
            assert not isinstance(judged, str)
            await _unwound(handler)

    (spent,) = _counts_the_logs_times(run)
    # judged before the client was answered, and for at least what it slept
    assert 0.05 <= spent <= answered_pending


@pytest.mark.anyio
@pytest.mark.parametrize("ends", ["expires", "is cancelled"])
async def test_a_question_that_isnt_answered(ends: str) -> None:
    # an expired question is answered with caution, and the call is decided
    # `reject` with the time it was judged for; a cancelled call isn't judged
    run = _Run(_Lines(), counting=True)
    expires = ends == "expires"
    handler = await run.handler(
        sequential(
            [_slow_tool_calls(0.05, escalate=True), human(stages=["tool_call"])]
        ),
        review_timeout=0.2 if expires else None,
    )

    with anyio.fail_after(10):
        async with handler.serving():
            assert await handler.request(_again("x")) == Pass()
            assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
            if expires:
                while True:
                    judged = await handler.request_result("irid-1", "eval_789")
                    assert not isinstance(judged, str)
                    if judged.latest.state == "decided":
                        break
                    await anyio.sleep(0.02)
                assert judged.latest.outcome == "reject"
            else:
                assert await handler.cancel_paused_request("irid-1", "eval_789")
            await _unwound(handler)

    times = _counts_the_logs_times(run)
    if expires:
        assert len(times) == 1 and times[0] >= 0.05
    else:
        assert times == []


@protocol
def _holds_the_second(
    seen: anyio.Event, held: anyio.Event, release: anyio.Event
) -> Protocol:
    # judges the first try's request at once, and the second's slowly, until
    # `release` is set
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        if not seen.is_set():
            seen.set()
            return None
        await anyio.sleep(0.1)
        held.set()
        await release.wait()
        return None

    return decide


@pytest.mark.anyio
async def test_a_try_that_joins_a_call_after_its_end_isnt_counted() -> None:
    # the second try of a paused call is judged on until the call has ended:
    # its time is in its own `discarded` end, which isn't a call
    run = _Run(_Lines(), counting=True)
    seen, held, release = anyio.Event(), anyio.Event(), anyio.Event()
    handler = await run.handler(
        sequential(
            [
                _holds_the_second(seen, held, release),
                _escalates(),
                human(stages=["tool_call"]),
            ]
        )
    )
    answered: list[object] = []

    async def second() -> None:
        answered.append(await handler.request(_again("x2")))

    with anyio.fail_after(10):
        async with handler.serving(), anyio.create_task_group() as group:
            assert await handler.request(_again("x")) == Pass()
            group.start_soon(second)
            await held.wait()
            assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
            (question,) = await handler.reviews.list_pending("eval_789")
            await handler.answer_question("eval_789", question.id, "approve", None)
            judged = await handler.request_result("irid-1", "eval_789", wait=5)
            assert not isinstance(judged, str)
            assert judged.latest.state == "decided"
            release.set()

    assert [type(answer) for answer in answered] == [Refuse]
    ends = {e["exchange"]: e for e in run.entries() if e["type"] == "end"}
    assert (ends["x"]["state"], ends["x2"]["state"]) == ("decided", "discarded")
    assert ends["x2"]["judging_time"] >= 0.1
    (spent,) = _counts_the_logs_times(run)
    assert spent == ends["x"]["judging_time"]
    _, _, p95 = _judging(run.counts)
    assert p95 is not None and not _in_bin_of(p95, spent + ends["x2"]["judging_time"])


@protocol
def _holds_a(held: anyio.Event, release: anyio.Event, escalate: bool) -> Protocol:
    # judges the request of call `a` slowly, and holds it until `release` is
    # set, then has a person asked or not; any other request goes ahead
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        if "city a?" not in str(step.input[-1].content):
            return None
        await anyio.sleep(0.05)
        held.set()
        await release.wait()
        return Decision.escalate("checked by a person") if escalate else None

    return decide


async def _approves(question: HumanQuestion) -> HumanAnswer:
    return HumanAnswer("approve")


@pytest.mark.anyio
@pytest.mark.parametrize("asks", [False, True], ids=["judged", "asks a person"])
async def test_a_call_ended_by_its_run_counts_if_a_step_of_it_was_judged(
    asks: bool,
) -> None:
    # Call `b` of the same sample is decided `terminate`, which ends the run
    # and so call `a`. Where `a`'s request was judged first, `a` counts, with
    # that time. Where `b` ends the run while `a`'s request is judged, and
    # `a`'s judging then reaches a person's channel, which the ended run
    # never asks, no step of `a` is judged and it doesn't count, though its
    # `end` has the time it took.
    run = _Run(_Lines(), counting=True)
    held, release = anyio.Event(), anyio.Event()
    handler = await run.handler(
        sequential(
            [
                _holds_a(held, release, escalate=asks),
                human(stages=["model_input"], channel=_approves),
                _rules(),
            ]
        )
    )
    answered: list[object] = []

    async def first() -> None:
        answered.append(await handler.request(_from_eval("a", "irid-1")))

    async def terminated() -> None:
        assert await handler.request(_from_eval("b", "irid-2")) == Pass()
        await handler.reply(reply(message(weather("Tokyo")), id="b"))

    with anyio.fail_after(10):
        if asks:
            # `b` ends the run while `a`'s judging is held, before it asks
            async with anyio.create_task_group() as group:
                group.start_soon(first)
                await held.wait()
                await terminated()
                release.set()
            assert [type(answer) for answer in answered] == [Refuse]
        else:
            # `a`'s request is judged and sent on, and `b` then ends the run
            release.set()
            await first()
            assert answered == [Pass()]
            await terminated()
            refused = await handler.reply(reply(message(weather("Oslo")), id="a"))
            assert isinstance(refused, Refuse)

    ends = {e["exchange"]: e for e in run.entries() if e["type"] == "end"}
    assert [(e["state"], e["outcome"]) for e in ends.values()] == [
        ("decided", "terminate")
    ] * 2
    assert ends["a"]["judging_time"] >= 0.05
    times = _counts_the_logs_times(run)
    if asks:
        assert times == [ends["b"]["judging_time"]]
    else:
        assert sorted(times) == sorted(e["judging_time"] for e in ends.values())
