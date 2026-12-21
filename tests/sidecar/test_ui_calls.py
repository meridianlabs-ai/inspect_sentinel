import json
import math
import random
from collections.abc import Awaitable, Callable
from dataclasses import astuple, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from typing import Any, cast, get_args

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
    JUDGING_BINS,
    JUDGING_EDGES,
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
    notes_headers_slowly,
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
    for index in range(3 * RING_LENGTH):
        clock.now += BASE_SECONDS
        counts.ended("proceed", None, 10.0 ** (index % 9 - 4))
    clock.now += 86400.0

    assert within == _totals_of(2, terminate=1, reject=1)
    assert _totals(counts, "24h") == _totals_of()
    assert read_calls(counts, "24h").judged == 0
    # five arrays of 8-byte counts, and 4-byte counts of each span's bins
    assert counts.nbytes == held == 5 * RING_LENGTH * 8 + RING_LENGTH * 32 * 4
    assert held < 1_000_000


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
    for edge in JUDGING_EDGES:
        if seconds < edge:
            return lower, edge
        lower = edge
    return lower, math.inf


def _in_bin_of(reported: float, seconds: float) -> bool:
    # whether a percentile read as `reported` is in the bin of `seconds`: the
    # last bin is read as its lower edge, any other between its edges
    lower, upper = _bin_of(seconds)
    if upper == math.inf:
        return reported == lower
    return lower <= reported <= upper


def _judging(counts: CallCounts, window: Window = "15m") -> tuple[int, Any, Any]:
    read = read_calls(counts, window)
    return read.judged, read.judging_p50, read.judging_p95


def test_the_bins_run_from_a_millisecond_to_1000_seconds_in_steps_of_at_most_1_6() -> (
    None
):
    assert JUDGING_BINS == len(JUDGING_EDGES) + 1 == 32
    assert (JUDGING_EDGES[0], JUDGING_EDGES[-1]) == (0.001, 1000.0)
    assert JUDGING_EDGES[:6] == (0.001, 0.0016, 0.0025, 0.004, 0.0063, 0.01)
    assert all(1.5 < b / a <= 1.6 for a, b in pairwise(JUDGING_EDGES))


@pytest.mark.parametrize(
    ("seconds", "p50"),
    [
        # under a millisecond: between 0 and 1 ms, half way for one call
        (0.0, 0.0005),
        (0.0009999, 0.0005),
        # an edge is in the bin it begins
        (0.001, 0.0013),
        (0.0016, 0.00205),
        (6.3, 8.15),
        (999.9, 815.0),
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
        if JUDGING_EDGES[0] <= exact < JUDGING_EDGES[-1]:
            assert 1 / 1.6 <= read / exact <= 1.6
        elif exact < JUDGING_EDGES[0]:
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


# --- tries of one call, and the record log with counting on and off ---


@dataclass
class _Run:
    """One run of a scenario: with a record log or none, counting or not."""

    lines: _Lines | None
    counting: bool
    counts: CallCounts = field(default_factory=lambda: _counts(_Clock()))
    handlers: list[Handler] = field(default_factory=list[Handler])

    async def handler(self, sentinel: Protocol, **settings: Any) -> Handler:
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
    while astuple(handler.in_flight())[:3] != (0, 0, 0):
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


async def _joins_then_approved(run: _Run) -> None:
    # two tries reach the provider, the first's reply has a person asked,
    # and the second's joins the paused call, which a person then approves
    handler = await run.handler(sequential([_escalates(), human(stages=["tool_call"])]))
    async with handler.serving():
        assert await handler.request(_again("x")) == Pass()
        assert await handler.request(_again("x2")) == Pass()
        assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
        text = message({"type": "text", "text": "Sunny."}, stop_reason="end_turn")
        assert await handler.reply(reply(text, id="x2")) is PENDING
        (question,) = await handler.reviews.list_pending("eval_789")
        handler.answer_question("eval_789", question.id, "approve", None)
        judged = await handler.request_result("irid-1", "eval_789", wait=5)
        assert not isinstance(judged, str)
        assert judged.latest.state == "decided"
        await _unwound(handler)


async def _left_behind(run: _Run) -> None:
    # the first try is judged on while a second try of the call is judged,
    # sent on and decided; the first then asks nobody, as its call has ended
    asked, release = anyio.Event(), anyio.Event()
    handler = await run.handler(
        sequential([_holds_the_first(asked, release), human(stages=["model_input"])])
    )
    answered: list[object] = []

    async def first() -> None:
        answered.append(await handler.request(_again("x")))

    async with handler.serving(), anyio.create_task_group() as group:
        group.start_soon(first)
        await asked.wait()
        assert await handler.request(_again("x2")) == Pass()
        await handler.reply(reply(message(weather("Oslo")), id="x2"))
        judged = await handler.request_result("irid-1", "eval_789", wait=5)
        assert not isinstance(judged, str)
        assert judged.latest.state == "decided"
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


def _simple(scenario: Scenario, from_eval: bool) -> Callable[[_Run], Awaitable[None]]:
    async def run(run: _Run) -> None:
        await scenario(_Traffic(await run.handler(_rules()), from_eval))

    return run


_TRIES: dict[str, tuple[Callable[[_Run], Awaitable[None]], list[str]]] = {
    "joins then approved": (_joins_then_approved, ["discarded", "decided"]),
    "left behind": (_left_behind, ["decided", "discarded"]),
    "joins then cancelled": (_joins_then_cancelled, ["not_judged"]),
}
"""Scenarios with a try that joins another's call, each with the states of its `end` entries in order: the call is counted once."""


@pytest.mark.anyio
@pytest.mark.parametrize("name", list(_TRIES))
@pytest.mark.parametrize("logged", [False, True], ids=["unlogged", "logged"])
async def test_a_try_that_joins_another_of_its_call_is_not_another_call(
    name: str, logged: bool
) -> None:
    scenario, ends = _TRIES[name]
    run = _Run(_Lines() if logged else None, counting=True)

    with anyio.fail_after(10):
        await scenario(run)

    assert _totals(run.counts)["calls"] == 1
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
    **{name: scenario for name, (scenario, _) in _TRIES.items()},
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
    # and the calls counted are those the record log has end
    ends = [e for e in runs[1].entries() if e["type"] == "end"]
    assert _totals(runs[1].counts)["calls"] == sum(
        1 for e in ends if e["state"] != "discarded"
    )


# --- judging time through the handler ---

_UNJUDGED = ("sentinel_raised", "provider_failed", "cut_off", "joins then cancelled")
"""The scenarios whose one call is not decided, so has no judging time counted."""


async def _terminated_then_called_again(run: _Run) -> None:
    # the eval's sample goes on calling after a sentinel ended it: the later
    # call is decided `terminate` without the sentinel judging any of it
    handler = await run.handler(_rules())
    await _terminated(_Traffic(handler, from_eval=True))
    refused = await handler.request(_from_eval("b", "irid-2"))
    assert isinstance(refused, Refuse)


async def _judged_slowly(run: _Run, from_eval: bool) -> None:
    handler = await run.handler(notes_headers_slowly([], 0.02))
    for id in ("a", "b", "c"):
        sent = _from_eval(id, f"irid-{id}") if from_eval else _asking(id)
        assert await handler.request(sent) == Pass()
        await handler.reply(reply(message(weather("Oslo")), id=id))


_JUDGED: dict[str, tuple[Callable[[_Run], Awaitable[None]], int]] = {
    **{
        name: (scenario, 0 if name.startswith(_UNJUDGED) else judged)
        for name, scenario in _SCENARIOS.items()
        for judged in [2 if name.startswith("busy") else 1]
    },
    "terminated then called again": (_terminated_then_called_again, 1),
    "judged slowly (agent)": (lambda run: _judged_slowly(run, False), 3),
    "judged slowly (eval)": (lambda run: _judged_slowly(run, True), 3),
}
"""Scenarios, each with how many of its calls have their judging time counted."""


@pytest.mark.anyio
@pytest.mark.parametrize("name", list(_JUDGED))
async def test_the_judging_time_counted_is_the_record_logs(name: str) -> None:
    scenario, judged = _JUDGED[name]
    run = _Run(_Lines(), counting=True)

    with anyio.fail_after(10):
        await scenario(run)

    ends = [e for e in run.entries() if e["type"] == "end"]
    counted, p50, p95 = _judging(run.counts)
    assert counted == judged
    # the calls judged are those decided at a step the sentinel judged, each
    # with the time its `end` has; one decided at no step has none, and its
    # `end` has 0
    decided = sorted(e["judging_time"] for e in ends if e["state"] == "decided")
    unjudged = len(decided) - judged
    assert decided[:unjudged] == [0.0] * unjudged
    times = decided[unjudged:]
    if not judged:
        assert (p50, p95) == (None, None)
        return
    for fraction, read in [(0.5, p50), (0.95, p95)]:
        assert read is not None and _in_bin_of(read, _nth(times, fraction))
    if name.startswith("judged slowly"):
        assert p50 is not None and p50 >= 0.016


@pytest.mark.anyio
async def test_a_persons_time_is_not_judging_time() -> None:
    # a call an eval follows is paused for a person, who takes half a second
    run = _Run(_Lines(), counting=True)
    handler = await run.handler(sequential([_escalates(), human(stages=["tool_call"])]))

    with anyio.fail_after(10):
        async with handler.serving():
            assert await handler.request(_again("x")) == Pass()
            assert await handler.reply(reply(message(weather("Oslo")))) is PENDING
            (question,) = await handler.reviews.list_pending("eval_789")
            await anyio.sleep(0.5)
            handler.answer_question("eval_789", question.id, "approve", None)
            judged = await handler.request_result("irid-1", "eval_789", wait=5)
            assert not isinstance(judged, str)
            await _unwound(handler)

    (end,) = [e for e in run.entries() if e["type"] == "end"]
    counted, p50, p95 = _judging(run.counts)
    assert (end["state"], counted) == ("decided", 1)
    assert end["judging_time"] < 0.25
    assert p95 is not None and _in_bin_of(p95, end["judging_time"]) and p95 < 0.5
    assert p50 is not None and p50 <= p95
