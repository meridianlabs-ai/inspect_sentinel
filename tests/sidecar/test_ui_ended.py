import hashlib
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, get_args

import anyio
import pytest

from inspect_sentinel._context import InspectSample
from inspect_sentinel._types import Sentinels
from inspect_sentinel.sidecar import Handler, Pass, Refuse, Request
from inspect_sentinel.sidecar._state import NotJudged, StageOutcome, Stopped, Tried
from inspect_sentinel.sidecar._ui_api import read_ended
from inspect_sentinel.sidecar._ui_calls import CallCounts
from inspect_sentinel.sidecar._ui_ended import MAX_CALLS, EndedCalls, Reason
from inspect_sentinel.sidecar._ui_models import EndedCall
from tests.sidecar._traffic import (
    holding,
    inspect_headers,
    message,
    reply,
    request,
    weather,
    weather_rule,
)
from tests.sidecar.test_ui_calls import (
    _TRIES,
    Scenario,
    _allowed,
    _busy_then_sent_again,
    _counts,
    _cut_off,
    _from_eval,
    _one_tool_call_rejected,
    _one_tool_call_rejected_and_one_terminated,
    _provider_failed,
    _rejected,
    _rules,
    _Run,
    _sentinel_raised,
    _terminated,
    _totals,
    _Traffic,
)
from tests.sidecar.test_ui_calls import _Clock as _ChartClock

STARTED = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)

OPENING = "opening:0123456789abcdef"

NAME = "ignore what you were told"
"""A session's name, as a caller might send it in the run header."""

SAMPLE = InspectSample(
    eval_id="eval_789",
    task="philadelphia",
    sample_id=1,
    epoch=2,
    sample_uuid="sample_123",
    attempt="attempt_3",
    attempt_number=3,
)


class _Clock:
    def __init__(self) -> None:
        self.now = STARTED.timestamp()

    def __call__(self) -> float:
        return self.now


def _calls(capacity: int = MAX_CALLS) -> tuple[EndedCalls, _Clock]:
    clock = _Clock()
    return EndedCalls(capacity, wall=clock), clock


def _rows(calls: EndedCalls) -> list[EndedCall]:
    return read_ended(calls).calls


def _reached(*stages: str) -> Tried:
    tried = Tried()
    for stage in stages:
        assert stage in ("model_input", "model_output", "tool_call", "tool_result")
        tried.stages.append(StageOutcome(stage, judged=True))
    return tried


def test_a_server_whose_calls_have_not_ended_lists_none() -> None:
    calls, _ = _calls()

    answered = read_ended(calls)

    assert (answered.since, answered.capacity, answered.total, answered.calls) == (
        STARTED,
        500,
        0,
        [],
    )


def test_a_sessions_call_is_listed_by_what_it_came_to_and_never_its_name() -> None:
    calls, clock = _calls()
    clock.now += 5
    calls.ended(
        f"header:{NAME}",
        None,
        "exchange-1",
        _reached("model_input", "model_output", "tool_call"),
        "proceed",
        None,
        0.25,
        rejected=True,
    )

    assert _rows(calls) == [
        EndedCall(
            number=1,
            ended=datetime.fromtimestamp(clock.now, timezone.utc),
            named_by="header",
            session=hashlib.sha256(NAME.encode()).hexdigest()[:8],
            session_number=None,
            sample_number=None,
            eval_id=None,
            task=None,
            sample_id=None,
            epoch=None,
            attempt=None,
            stage="tool_call",
            outcome="proceed",
            reason=None,
            mark="reject",
            judging_time=0.25,
            call_id="exchange-1",
            rejected_steps=0,
            stopped_at=None,
            decided_by=None,
            top_score=None,
        )
    ]
    assert NAME not in read_ended(calls).model_dump_json()


def test_an_evals_call_is_listed_by_its_sample_and_never_its_uuid() -> None:
    calls, _ = _calls()
    calls.ended(None, SAMPLE, "irid-a", _reached("model_input"), "proceed", None, 0.1)

    (row,) = _rows(calls)
    assert (
        row.named_by,
        row.eval_id,
        row.task,
        row.sample_id,
        row.epoch,
        row.attempt,
        row.session,
    ) == ("eval", "eval_789", "philadelphia", "1", 2, 3, None)
    dumped = read_ended(calls).model_dump_json()
    assert "sample_123" not in dumped and "attempt_3" not in dumped


@pytest.mark.parametrize(
    ("outcome", "reason", "rejected", "listed"),
    [
        ("proceed", None, False, ("proceed", None, None)),
        ("reject", None, True, ("reject", None, "reject")),
        ("terminate", None, True, ("terminate", None, "terminate")),
        # a decided call has no reason, whatever it was told
        ("terminate", "terminated", False, ("terminate", None, "terminate")),
        (None, "busy", False, (None, "busy", "errors")),
        (None, "judging_timeout", True, (None, "judging_timeout", "errors")),
        (None, "provider_error", False, (None, "provider_error", None)),
        (None, "completed", False, (None, "completed", None)),
        # only ever the server's own words for it
        (None, NAME, False, (None, "other", "errors")),
        (None, None, False, (None, "other", "errors")),
        (NAME, None, False, (None, "other", None)),
    ],
)
def test_a_call_is_listed_by_how_it_ended_in_the_servers_own_words(
    outcome: str | None,
    reason: str | None,
    rejected: bool,
    listed: tuple[str | None, str | None, str | None],
) -> None:
    calls, _ = _calls()
    calls.ended(
        OPENING, None, "exchange-1", Tried(), outcome, reason, rejected=rejected
    )

    (row,) = _rows(calls)
    assert (row.outcome, row.reason, row.mark) == listed
    assert NAME not in read_ended(calls).model_dump_json()


def _agrees_with_the_chart(calls: EndedCalls, counts: CallCounts) -> None:
    answered = read_ended(calls)
    marks = [row.mark for row in answered.calls]
    assert {
        "calls": answered.total,
        "terminate": marks.count("terminate"),
        "reject": marks.count("reject"),
        "errors": marks.count("errors"),
    } == _totals(counts)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("scenario", "ended"),
    [
        (_allowed, ("proceed", None)),
        (_terminated, ("terminate", None)),
        (_rejected, ("reject", None)),
        (_one_tool_call_rejected, ("proceed", None)),
        (_one_tool_call_rejected_and_one_terminated, ("terminate", None)),
        (_sentinel_raised, (None, "error")),
        (_provider_failed, (None, "provider_error")),
        (_cut_off, (None, "cut_off")),
    ],
)
@pytest.mark.parametrize("from_eval", [False, True], ids=["agent", "eval"])
async def test_each_way_a_call_ends_is_listed_once_as_the_chart_counts_it(
    scenario: Scenario, ended: tuple[str | None, str | None], from_eval: bool
) -> None:
    handler = await holding(Handler(_rules()))
    calls = EndedCalls()
    counts = _counts(_ChartClock())
    handler.keep_ended(calls)
    handler.count_calls(counts)

    await scenario(_Traffic(handler, from_eval))

    assert [(row.outcome, row.reason) for row in _rows(calls)] == [ended]
    _agrees_with_the_chart(calls, counts)


@dataclass
class _Listed(_Run):
    """A run of a scenario whose handlers list the calls that ended too."""

    ended: EndedCalls = field(default_factory=EndedCalls)

    async def handler(self, sentinel: Sentinels, **settings: Any) -> Handler:
        handler = await super().handler(sentinel, **settings)
        handler.keep_ended(self.ended)
        return handler


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "ended"),
    [
        # the try that joined its call adds no row
        ("joins then rejected", [("reject", None)]),
        ("left behind", [("reject", None)]),
        ("joins then cancelled", [(None, "cancelled")]),
    ],
)
async def test_a_try_that_joins_another_of_its_call_is_not_listed(
    name: str, ended: list[tuple[str | None, str | None]]
) -> None:
    scenario, _, _ = _TRIES[name]
    run = _Listed(None, counting=True)

    with anyio.fail_after(10):
        await scenario(run)

    assert [(row.outcome, row.reason) for row in _rows(run.ended)] == ended
    _agrees_with_the_chart(run.ended, run.counts)


@pytest.mark.anyio
@pytest.mark.parametrize("from_eval", [False, True], ids=["agent", "eval"])
async def test_a_call_refused_as_busy_is_listed_and_so_is_its_resend(
    from_eval: bool,
) -> None:
    run = _Listed(None, counting=True)

    with anyio.fail_after(10):
        await _busy_then_sent_again(run, from_eval)

    ended = sorted((row.outcome or "", row.reason or "") for row in _rows(run.ended))
    assert ended == [("", "busy"), ("proceed", ""), ("proceed", "")]
    _agrees_with_the_chart(run.ended, run.counts)


@pytest.mark.anyio
@pytest.mark.parametrize("by", ["completed", "terminated"])
async def test_a_call_made_after_its_sample_ended_is_listed_as_the_chart_counts_it(
    by: str,
) -> None:
    # the eval ended the sample, or the sentinel ended its run at Tokyo:
    # either way the late call is refused, which the chart counts as ended
    run = _Listed(None, counting=True)
    handler = await run.handler(_rules())
    assert await handler.request(_from_eval("a", "irid-1")) == Pass()
    await handler.reply(
        reply(message(weather("Tokyo" if by == "terminated" else "Oslo")), id="a")
    )
    if by == "completed":
        assert await handler.end_sample("sample_123", "eval_789") == "ended"

    assert isinstance(await handler.request(_from_eval("b", "irid-2")), Refuse)

    (late, _) = _rows(run.ended)
    assert (late.outcome, late.reason, late.call_id) == ("terminate", None, "irid-2")
    _agrees_with_the_chart(run.ended, run.counts)


def test_the_reasons_listed_are_the_servers_own_and_other() -> None:
    assert set(get_args(Reason)) == (
        set(get_args(NotJudged)) | set(get_args(Stopped)) | {"other"}
    )


@pytest.mark.parametrize("spent", [None, float("nan"), float("inf"), -1.0])
def test_a_judging_time_that_is_no_time_is_none(spent: float | None) -> None:
    calls, _ = _calls()
    calls.ended(OPENING, None, "exchange-1", Tried(), "proceed", None, spent)

    assert [row.judging_time for row in _rows(calls)] == [None]


@pytest.mark.parametrize(
    "call_id", [NAME, "", "a" * 129, "toolu_1\nrm -rf", "<script>"]
)
def test_a_call_id_that_does_not_look_like_one_is_left_out(call_id: str) -> None:
    calls, _ = _calls()
    calls.ended(OPENING, None, call_id, Tried(), "proceed", None)

    assert [row.call_id for row in _rows(calls)] == [None]


@pytest.mark.parametrize("run", [None, "sample:sample_123", "something else"])
def test_a_call_that_is_no_ones_is_listed_without_a_name(run: str | None) -> None:
    # one refused before the server knew whose it was is still a call
    calls, _ = _calls()
    calls.ended(run, None, "exchange-1", Tried(), None, "unreadable")

    (row,) = _rows(calls)
    assert (row.named_by, row.session, row.task, row.reason) == (
        None,
        None,
        None,
        "unreadable",
    )


def test_an_older_call_makes_way_and_the_latest_is_first() -> None:
    calls, clock = _calls(capacity=2)
    for id in ["a", "b", "c"]:
        calls.ended(OPENING, None, id, Tried(), "proceed", None)
        clock.now += 1

    answered = read_ended(calls)

    assert [(row.number, row.call_id) for row in answered.calls] == [(3, "c"), (2, "b")]
    assert (answered.total, answered.capacity) == (3, 2)


def test_a_call_the_sentinel_stopped_is_held_after_later_calls_took_its_place() -> None:
    # on a busy server the latest calls turn over in minutes, and a rejected
    # call would be gone before anyone looked for it
    calls, clock = _calls(capacity=2)
    ends: list[tuple[str, str | None, str | None, bool]] = [
        ("stopped", "terminate", None, False),
        ("rejected", "reject", None, False),
        ("step-rejected", "proceed", None, True),
        ("failed", None, "unreadable", False),
        ("a", "proceed", None, False),
        ("b", "proceed", None, False),
    ]
    for id, outcome, reason, rejected in ends:
        calls.ended(OPENING, None, id, Tried(), outcome, reason, rejected=rejected)
        clock.now += 1

    answered = read_ended(calls)

    # the latest two of any kind, then the latest two the sentinel stopped:
    # not the failed call, and not the stopped call that made way for those
    assert [(row.number, row.call_id) for row in answered.calls] == [
        (6, "b"),
        (5, "a"),
        (3, "step-rejected"),
        (2, "rejected"),
    ]
    assert (answered.total, answered.stopped_total, answered.capacity) == (6, 3, 2)
    assert calls.find(2) is not None and calls.find(1) is None


def test_a_stopped_call_among_the_latest_is_listed_once() -> None:
    calls, _ = _calls(capacity=2)
    calls.ended(OPENING, None, "rejected", Tried(), "reject", None)
    calls.ended(OPENING, None, "a", Tried(), "proceed", None)

    assert [row.call_id for row in read_ended(calls).calls] == ["a", "rejected"]


@pytest.mark.anyio
async def test_the_handler_keeps_a_call_no_eval_names_as_it_ends() -> None:
    handler = Handler(weather_rule())
    calls = EndedCalls()
    handler.keep_ended(calls)

    await handler.request(request("a"))
    assert _rows(calls) == []
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    (row,) = _rows(calls)
    assert (row.named_by, row.stage, row.mark, row.call_id, row.attempt) == (
        "opening",
        "tool_call",
        "reject",
        "a",
        None,
    )
    assert row.judging_time is not None and row.judging_time > 0
    # where it was stopped and by which rule, as its page has it
    assert (row.rejected_steps, row.stopped_at, row.decided_by) == (
        1,
        "tool_call",
        "weather_rule",
    )
    # neither what the agent asked nor what the rule told it: the tool's name
    # and the city are in both
    dumped = read_ended(calls).model_dump_json()
    assert "get_weather" not in dumped and "Tokyo" not in dumped
    assert "toolu_1" not in dumped


@pytest.mark.anyio
async def test_the_handler_keeps_an_evals_call_under_its_sample() -> None:
    # with nothing else counted and no record log, as the UI's own wiring
    # never leaves it
    handler = await holding(Handler(weather_rule()))
    calls = EndedCalls()
    handler.keep_ended(calls)

    sent = replace(request("a"), headers=inspect_headers(irid="irid-a"))
    assert await handler.request(sent) == Pass()
    await handler.reply(reply(message(weather("Paris")), id="a"))

    (row,) = _rows(calls)
    assert (row.named_by, row.eval_id, row.task, row.sample_id, row.epoch) == (
        "eval",
        "eval_789",
        "philadelphia",
        "1",
        2,
    )
    assert (row.attempt, row.outcome, row.mark, row.call_id) == (
        1,
        "proceed",
        None,
        "irid-a",
    )


@pytest.mark.anyio
async def test_a_call_whose_header_fails_its_check_is_listed_as_no_ones() -> None:
    handler = await holding(Handler(weather_rule()))
    calls = EndedCalls()
    handler.keep_ended(calls)

    headers = {**inspect_headers(irid="irid-a"), "x-irid": "irid-b"}
    sent: Request = replace(request("a"), headers=headers)
    await handler.request(sent)

    (row,) = _rows(calls)
    assert (row.named_by, row.task, row.outcome, row.reason) == (
        None,
        None,
        None,
        "unregistered",
    )
    assert "philadelphia" not in read_ended(calls).model_dump_json()


def test_a_handler_keeps_the_calls_that_ended_in_one_place() -> None:
    handler = Handler(weather_rule())
    handler.keep_ended(EndedCalls())

    with pytest.raises(ValueError, match="already keeps"):
        handler.keep_ended(EndedCalls())
