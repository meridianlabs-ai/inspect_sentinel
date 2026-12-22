import gc
import json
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
                while handler.in_flight().judging == 0:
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
        handler.answer_question("eval_789", question.id, "reject", None)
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
            assert handler.sweep() == (1, 0)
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
            assert handler.in_flight().awaiting_reply == 0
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

    # nothing while the provider takes its time, then the call
    assert run.seen == [_totals_of()]
    assert _totals(run.counts) == _totals_of(1)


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
