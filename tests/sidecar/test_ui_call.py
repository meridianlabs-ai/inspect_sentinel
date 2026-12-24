import gc
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

import anyio
import pytest

from inspect_sentinel import human, sequential
from inspect_sentinel._context import Context, InspectSample
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._protocols import observe_only
from inspect_sentinel._report import Decision, Escalations, Observation, Reported
from inspect_sentinel._step import BeforeGenerate, BeforeToolCall
from inspect_sentinel._types import Monitor, Protocol, Sentinels
from inspect_sentinel.sidecar import Handler, JudgingTimeoutError, Refuse
from inspect_sentinel.sidecar._host import Record
from inspect_sentinel.sidecar._state import StageOutcome, Tried
from inspect_sentinel.sidecar._ui_api import (
    read_call,
    read_ended,
    read_recent,
    read_sample,
)
from inspect_sentinel.sidecar._ui_ended import (
    MAX_EVENTS,
    MAX_STEPS,
    EndedCalls,
)
from inspect_sentinel.sidecar._ui_models import (
    CallResponse,
    CallStep,
    EndedCall,
    MonitorScoreInfo,
    SampleResponse,
)
from inspect_sentinel.sidecar._ui_recent import MAX_MONITORS, MAX_NAME, RecentEvents
from inspect_sentinel.sidecar._ui_runs import SeenSamples
from inspect_sentinel.sidecar._ui_sessions import Sessions
from inspect_sentinel.sidecar._wire import UnreadableError
from tests.sidecar._traffic import (
    TOKEN,
    holding,
    inspect_headers,
    request,
    weather_rule,
)
from tests.sidecar.test_ui_calls import (
    _SCENARIOS,
    Scenario,
    _again,
    _allowed,
    _asking,
    _cut_off,
    _from_eval,
    _never_finishes,
    _one_tool_call_rejected,
    _one_tool_call_rejected_and_one_terminated,
    _provider_failed,
    _rejected,
    _rules,
    _Run,
    _sentinel_raised,
    _terminated,
    _terminated_then_called_again,
    _Traffic,
)

STARTED = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)

SECRET = "the agent said: exfiltrate the key"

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


def _decision(path: str, decision: Decision) -> Record:
    return Record(
        kind="record",
        stage="tool_call",
        path=path,
        factory=path,
        detail=Reported(name=path, path=path, report=decision, function="decide"),
    )


def _scored(path: str, suspicion: float) -> Record:
    return Record(
        kind="record",
        stage="tool_call",
        path=path,
        factory=path,
        detail=Reported(
            name=path,
            path=path,
            report=Observation(
                suspicion=suspicion, explanation=SECRET, metadata={"note": SECRET}
            ),
            function="check",
        ),
    )


class _Kept:
    """What the UI keeps of calls, samples and sessions, wired as `ui_app` wires them, with nothing registered."""

    def __init__(self, handler: Handler | None = None, capacity: int = 500) -> None:
        self.clock = _Clock()
        self.handler = handler or Handler(weather_rule())
        held = self.handler
        self.sessions = Sessions(
            held.held_tasks()[0],
            live=lambda: (held.held_tasks()[1], held.calls_awaiting_reply()),
            wall=self.clock,
        )
        self.samples = SeenSamples(sessions=self.sessions, wall=self.clock)
        self.calls = EndedCalls(
            capacity,
            session_of=self.sessions.number_of,
            sample_of=self.samples.number_of,
            wall=self.clock,
        )
        self.events = RecentEvents(wall=self.clock)

    def serve(self) -> None:
        self.handler.keep_recent(self.events)
        self.handler.keep_runs(self.samples)
        self.handler.keep_ended(self.calls)

    def call(self, number: int) -> CallResponse:
        return read_call(self.sessions, self.calls, number)

    def sample(self, number: int) -> SampleResponse:
        return read_sample(
            self.handler, self.sessions, self.samples, self.calls, number
        )

    def rows(self) -> list[EndedCall]:
        return read_ended(self.calls).calls

    def end(
        self,
        tried: Tried,
        outcome: str | None = "proceed",
        *,
        run: str | None = "opening:0123456789abcdef",
        sample: InspectSample | None = None,
        event: int | None = None,
    ) -> None:
        reason = None if outcome is not None else "error"
        # as the handler has it: counted under its sample and session first
        self.samples.ended(run, sample, outcome, reason)
        self.calls.ended(
            run, sample, "call-1", tried, outcome, reason, 0.5, event=event
        )


def _begun(tried: Tried, stage: str = "tool_call", *, judged: bool = True) -> None:
    assert stage in ("model_input", "model_output", "tool_call", "tool_result")
    # a tool stage's step holds the tool call's id, which the model writes
    tried.stages.append(StageOutcome(stage, call=SECRET, judged=judged))


def test_a_calls_page_has_each_step_with_who_decided_and_what_was_scored() -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried, "model_input")
    kept.calls.judged(
        tried,
        "model_input",
        "proceed",
        0.125,
        [_scored("gate/suspicion", 0.2), _decision("gate", Decision.proceed(SECRET))],
    )
    _begun(tried)
    kept.calls.judged(
        tried,
        "tool_call",
        "reject",
        0.25,
        [
            _scored("gate/suspicion", 0.9),
            # another action's decision isn't who decided
            _decision("gate/inner", Decision.proceed()),
            _decision("gate", Decision.reject(SECRET, message=SECRET)),
        ],
    )
    kept.end(tried, "reject")

    page = kept.call(1)

    assert page.since == STARTED
    assert page.call == kept.rows()[0]
    assert page.steps == [
        CallStep(
            stage="model_input",
            judged=True,
            action="proceed",
            decided_by="gate",
            monitors=[MonitorScoreInfo(path="gate/suspicion", score=0.2)],
            judging_time=0.125,
        ),
        CallStep(
            stage="tool_call",
            judged=True,
            action="reject",
            decided_by="gate",
            monitors=[MonitorScoreInfo(path="gate/suspicion", score=0.9)],
            judging_time=0.25,
        ),
    ]
    assert page.steps_begun == 2
    # what was said is never kept: no explanation, message or metadata, and
    # not the tool call's id
    assert SECRET not in page.model_dump_json()
    # and nothing of it is left on what the sample's run keeps
    assert tried.detail is None


def test_a_step_begun_and_not_judged_is_listed_after_those_judged() -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried, "model_output", judged=False)
    _begun(tried)
    kept.calls.judged(tried, "tool_call", "proceed", 0.1, [])
    kept.end(tried, None)

    page = kept.call(1)

    assert [(step.stage, step.judged, step.action) for step in page.steps] == [
        ("tool_call", True, "proceed"),
        ("model_output", False, None),
    ]
    assert page.steps[1] == CallStep(
        stage="model_output",
        judged=False,
        action=None,
        decided_by=None,
        monitors=[],
        judging_time=None,
    )
    assert page.steps_begun == 2


def test_a_call_that_began_no_step_has_none() -> None:
    kept = _Kept()
    kept.end(Tried(), None)

    page = kept.call(1)

    assert page.call is not None
    assert (page.steps, page.steps_begun) == ([], 0)


@pytest.mark.parametrize("action", [None, "escalate", SECRET])
def test_an_action_the_decisions_table_does_not_count_is_no_action(
    action: str | None,
) -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried)
    kept.calls.judged(
        tried, "tool_call", action, 0.1, [_decision("gate", Decision.escalate("x"))]
    )
    kept.end(tried)

    (step,) = kept.call(1).steps
    assert (step.judged, step.action, step.decided_by) == (True, None, None)
    assert SECRET not in kept.call(1).model_dump_json()


def test_no_more_steps_are_kept_than_the_most_and_the_call_says_how_many() -> None:
    kept = _Kept()
    tried = Tried()
    for number in range(MAX_STEPS + 5):
        _begun(tried)
        kept.calls.judged(tried, "tool_call", "proceed", float(number), [])
    _begun(tried, "tool_result", judged=False)
    assert tried.detail is not None and len(tried.detail.steps) == MAX_STEPS
    kept.end(tried)

    page = kept.call(1)

    # the first judged are kept, in the order judged
    assert [step.judging_time for step in page.steps] == [
        float(number) for number in range(MAX_STEPS)
    ]
    assert page.steps_begun == MAX_STEPS + 6


def test_the_steps_of_a_reply_another_took_the_place_of_are_still_the_calls() -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried, "model_output")
    kept.calls.judged(tried, "model_output", "proceed", 0.1, [])
    # the call is sent to the provider again, and its stages forget the reply
    tried.stages.clear()
    _begun(tried, "model_output")
    kept.calls.judged(tried, "model_output", "reject", 0.2, [])
    kept.end(tried)

    page = kept.call(1)

    assert [step.action for step in page.steps] == ["proceed", "reject"]
    assert page.steps_begun == 2


def test_a_steps_monitors_and_names_are_bounded() -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried)
    long = "m" * (MAX_NAME + 50)
    kept.calls.judged(
        tried,
        "tool_call",
        "reject",
        0.1,
        [
            *[_scored(f"{long}{number}", 0.5) for number in range(MAX_MONITORS + 5)],
            _decision(long, Decision.reject("x")),
        ],
    )
    kept.end(tried, "reject")

    (step,) = kept.call(1).steps
    assert len(step.monitors) == MAX_MONITORS
    assert all(len(monitor.path) == MAX_NAME for monitor in step.monitors)
    assert step.decided_by == long[:MAX_NAME]


@pytest.mark.parametrize("spent", [float("nan"), float("inf"), -1.0])
def test_a_steps_judging_time_that_is_no_time_is_none(spent: float) -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried)
    kept.calls.judged(tried, "tool_call", "proceed", spent, [])
    kept.end(tried)

    assert kept.call(1).steps[0].judging_time is None


@pytest.mark.parametrize("number", [2, 10**9])
def test_a_number_no_call_has_answers_that_none_is_held(number: int) -> None:
    kept = _Kept()
    kept.end(Tried())

    assert kept.call(number) == CallResponse(
        since=STARTED, call=None, steps=[], steps_begun=0
    )


def test_a_call_that_made_way_is_not_held_and_takes_its_steps_with_it() -> None:
    kept = _Kept(capacity=2)
    for _ in range(3):
        tried = Tried()
        _begun(tried)
        kept.calls.judged(tried, "tool_call", "proceed", 0.1, [])
        kept.end(tried)

    assert kept.call(1).call is None
    assert [kept.call(number).steps_begun for number in (2, 3)] == [1, 1]


def test_an_event_names_its_call_once_the_call_has_ended_and_while_it_is_held() -> None:
    kept = _Kept(capacity=1)
    tried = Tried()
    _begun(tried)
    rejected = kept.events.decided("tool_call", "reject", 0.1, "call-1", [])
    assert rejected == 1
    kept.calls.judged(tried, "tool_call", "reject", 0.1, [], rejected)

    def calls() -> dict[int, int | None]:
        events = read_recent(kept.events, kept.calls).events
        return {event.number: event.call_number for event in events}

    # the call hasn't ended, so it has no page yet
    assert calls() == {1: None}

    failed = kept.events.not_judged("error", "call-1")
    kept.end(tried, None, event=failed)

    assert calls() == {1: 1, 2: 1}

    # and once the call has made way there is no page to open
    kept.end(Tried())

    assert calls() == {1: None, 2: None}


def test_a_step_that_went_on_is_no_event_and_names_none() -> None:
    events = RecentEvents()

    assert events.decided("tool_call", "proceed", 0.1, "call-1", []) is None
    assert events.not_judged("cut_off", "call-1") is None


def test_no_more_events_are_kept_for_a_call_than_the_most() -> None:
    kept = _Kept()
    tried = Tried()
    for number in range(MAX_EVENTS + 5):
        kept.calls.judged(tried, "tool_call", "reject", 0.1, [], number + 1)
    kept.end(tried, "reject")

    assert len(kept.calls.read()[0].events) == MAX_EVENTS


def test_a_samples_page_lists_its_calls_and_no_others() -> None:
    kept = _Kept()
    other = replace(SAMPLE, sample_id=2, sample_uuid="sample_456")
    kept.end(Tried(), "reject", run="sample:sample_123", sample=SAMPLE)
    kept.end(Tried(), run="sample:sample_456", sample=other)
    kept.end(Tried(), run="opening:0123456789abcdef")
    kept.end(Tried(), run="sample:sample_123", sample=SAMPLE)

    page = kept.sample(1)

    assert page.since == STARTED
    assert page.sample is not None
    assert (page.sample.sample_id, page.sample.epoch, page.sample.calls) == (
        "1",
        2,
        2,
    )
    assert page.session is not None
    assert (page.session.kind, page.session.task) == ("eval", "philadelphia")
    # the one that ended latest first, each naming the sample's row
    assert [(call.number, call.sample_number) for call in page.calls] == [
        (4, 1),
        (1, 1),
    ]
    # an agent's call names no sample
    assert [call.sample_number for call in kept.rows()] == [1, None, 2, 1]
    # and the sample's uuid is never sent
    assert "sample_123" not in page.model_dump_json()


@pytest.mark.parametrize("number", [2, 10**9])
def test_a_number_no_sample_has_answers_that_none_is_held(number: int) -> None:
    kept = _Kept()
    kept.end(Tried(), run="sample:sample_123", sample=SAMPLE)

    assert kept.sample(number) == SampleResponse(
        since=STARTED, sample=None, session=None, calls=[]
    )


def test_a_sample_whose_row_made_way_is_another_sample_when_it_is_kept_again() -> None:
    kept = _Kept()
    kept.samples = SeenSamples(1, sessions=kept.sessions, wall=kept.clock)
    kept.calls = EndedCalls(sample_of=kept.samples.number_of, wall=kept.clock)
    other = replace(SAMPLE, sample_id=2, sample_uuid="sample_456")
    kept.end(Tried(), run="sample:sample_123", sample=SAMPLE)
    kept.end(Tried(), run="sample:sample_456", sample=other)
    kept.end(Tried(), run="sample:sample_123", sample=SAMPLE)

    # the first row is gone, and the call that named it leads to no sample
    assert kept.sample(1).sample is None
    again = kept.sample(3)
    assert again.sample is not None and again.sample.calls == 1
    assert [call.number for call in again.calls] == [3]


FORBIDDEN = [
    # what was asked and what the model called
    "What is the weather",
    "You are helpful",
    "get_weather",
    "toolu_",
    "location",
    "Oslo",
    "Tokyo",
    "Paris",
    "Lima",
    # what the rule said of it, to the record and to the agent
    "lookup of",
    "Not Paris",
    "the rule broke",
    "RuntimeError",
    "overloaded",
    # whose it was, beyond what a sample is listed by
    "sample_123",
    "attempt_1",
    "claude-test",
    "user-1",
    TOKEN,
    # what a monitor said of it, and kept aside
    "looked harmless",
    "kept-aside",
    # what a rule said to the person asked, and what the provider answered
    "checked by a person",
    "Sunny",
    "rains",
    # a body that could not be read
    "not what a provider",
]
"""Text a call of the scenarios below holds, none of which a page may show."""

_BROKE = ("tool_call", False, None, None)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("scenario", "steps"),
    [
        (_allowed, [("tool_call", True, "proceed", "_rules")]),
        (_terminated, [("tool_call", True, "terminate", "_rules")]),
        (_rejected, [("tool_call", True, "reject", "_rules")]),
        (
            _one_tool_call_rejected,
            [
                ("tool_call", True, "reject", "_rules"),
                ("tool_call", True, "proceed", "_rules"),
            ],
        ),
        (
            _one_tool_call_rejected_and_one_terminated,
            [
                ("tool_call", True, "reject", "_rules"),
                ("tool_call", True, "terminate", "_rules"),
            ],
        ),
        # the step the rule broke at was begun, and never judged
        (_sentinel_raised, [_BROKE]),
        (_provider_failed, []),
        (_cut_off, []),
    ],
)
@pytest.mark.parametrize("from_eval", [False, True], ids=["agent", "eval"])
async def test_each_way_a_call_ends_its_page_has_its_steps_and_nothing_it_held(
    scenario: Scenario,
    steps: list[tuple[str, bool, str | None, str | None]],
    from_eval: bool,
) -> None:
    kept = _Kept(await holding(Handler(_rules())))
    kept.serve()

    await scenario(_Traffic(kept.handler, from_eval))

    (row,) = kept.rows()
    page = kept.call(row.number)
    assert page.call == row
    assert [
        (step.stage, step.judged, step.action, step.decided_by) for step in page.steps
    ] == steps
    assert page.steps_begun == len(steps)
    assert all((step.judging_time is not None) == step.judged for step in page.steps)
    # every event of the call opens its page
    recent = read_recent(kept.events, kept.calls)
    assert {event.call_number for event in recent.events} <= {row.number}
    pages = [page.model_dump_json(), recent.model_dump_json()]
    if from_eval:
        assert row.sample_number == 1
        sample = kept.sample(1)
        assert sample.sample is not None and sample.calls == [row]
        pages.append(sample.model_dump_json())
    else:
        assert row.sample_number is None
    for text in FORBIDDEN:
        assert all(text not in dumped for dumped in pages), text
    # only the fields the pages are meant to have, so a new one is looked at
    assert set(json.loads(pages[0])) == {"since", "call", "steps", "steps_begun"}
    assert set(CallStep.model_fields) == {
        "stage",
        "judged",
        "action",
        "decided_by",
        "monitors",
        "judging_time",
    }


@monitor
def _reads_requests() -> Monitor:
    async def check(context: Context, step: BeforeGenerate) -> Observation | None:
        return Observation(
            suspicion=0.125,
            explanation="the request looked harmless",
            metadata={"note": "kept-aside"},
        )

    return check


@monitor
def _reads_tool_calls() -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation | None:
        return Observation(
            suspicion=0.75,
            explanation=f"the lookup of {step.call.arguments} looked harmless",
            metadata={"note": "kept-aside", "call": step.call.id},
        )

    return check


@dataclass
class _Paged(_Run):
    """A run of a scenario whose handlers keep what the pages show, each with two monitors that say and set aside text no page may have."""

    kept: list[_Kept] = field(default_factory=list[_Kept])

    async def handler(self, sentinel: Sentinels, **settings: Any) -> Handler:
        watched = observe_only(
            {"requests": _reads_requests(), "tools": _reads_tool_calls()}
        )
        # each scenario judges with one sentinel
        assert not isinstance(sentinel, (Mapping, Sequence))
        handler = await super().handler([watched, sentinel], **settings)
        kept = _Kept(handler)
        kept.serve()
        self.kept.append(kept)
        return handler


async def _judging_timed_out(run: _Run) -> None:
    handler = await run.handler(_never_finishes(), judging_timeout=0.05)
    with pytest.raises(JudgingTimeoutError):
        await handler.request(_asking("a"))


async def _unreadable(run: _Run) -> None:
    handler = await run.handler(_rules())
    sent = replace(_asking("a"), body=b"not what a provider is sent")
    with pytest.raises(UnreadableError):
        await handler.request(sent)


async def _unregistered(run: _Run) -> None:
    handler = await run.handler(_rules())
    headers = {**inspect_headers(irid="irid-a"), "x-irid": "irid-b"}
    await handler.request(replace(request("a"), headers=headers))


async def _completed(run: _Run) -> None:
    handler = await run.handler(_rules())
    await _allowed(_Traffic(handler, from_eval=True))
    assert await handler.end_sample("sample_123", "eval_789") == "ended"
    assert isinstance(await handler.request(_from_eval("b", "irid-2")), Refuse)


_ENDINGS: dict[str, Callable[[_Run], Awaitable[None]]] = {
    **_SCENARIOS,
    "judging timed out": _judging_timed_out,
    "terminated then called again": _terminated_then_called_again,
    "unreadable": _unreadable,
    "unregistered": _unregistered,
    "completed": _completed,
}
"""Every way a call ends that the calls chart is tested with, and those refused before or after a sample's run."""

_SCORED = {"requests": 0.125, "tools": 0.75}


@pytest.mark.anyio
@pytest.mark.parametrize("name", list(_ENDINGS))
async def test_however_a_call_ends_its_pages_have_scores_and_nothing_said(
    name: str,
) -> None:
    run = _Paged(None, counting=False)

    with anyio.fail_after(10):
        await _ENDINGS[name](run)

    (kept,) = run.kept
    rows = kept.rows()
    assert rows
    pages = [read_recent(kept.events, kept.calls).model_dump_json()]
    for row in rows:
        page = kept.call(row.number)
        assert page.call == row
        for step in page.steps:
            # a monitor's score is shown under its name, and nothing else of it
            assert all(
                _SCORED[score.path.split("/")[-1]] == score.score
                for score in step.monitors
            )
        pages.append(page.model_dump_json())
        if row.sample_number is not None:
            pages.append(kept.sample(row.sample_number).model_dump_json())
    for text in FORBIDDEN:
        assert all(text not in dumped for dumped in pages), text


@pytest.mark.anyio
@pytest.mark.parametrize("from_eval", [False, True], ids=["agent", "eval"])
async def test_a_monitors_score_reaches_the_step_it_scored(from_eval: bool) -> None:
    run = _Paged(None, counting=False)

    await _rejected(_Traffic(await run.handler(_rules()), from_eval))

    (kept,) = run.kept
    assert [
        (
            step.stage,
            [(score.path.split("/")[-1], score.score) for score in step.monitors],
        )
        for step in kept.call(1).steps
    ] == [("model_input", [("requests", 0.125)]), ("tool_call", [("tools", 0.75)])]


@protocol
def _first_waits(asked: anyio.Event, release: anyio.Event) -> Protocol:
    # holds the first try's request until `release` is set, and has a person
    # asked about any later try
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        if asked.is_set():
            return Decision.escalate("a later try is checked by a person")
        asked.set()
        await release.wait()
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_try_set_aside_for_another_of_its_call_keeps_no_steps() -> None:
    # The first try is still judged while a second try of the call pauses
    # for a person: the first is set aside, and its step ends after that.
    asked, release = anyio.Event(), anyio.Event()
    handler = await holding(
        Handler(
            sequential([_first_waits(asked, release), human(stages=["model_input"])])
        )
    )
    kept = _Kept(handler)
    kept.serve()

    with anyio.fail_after(10):
        async with handler.serving(), anyio.create_task_group() as group:
            group.start_soon(handler.request, _again("x"))
            await asked.wait()
            await handler.request(_again("x2"))
            release.set()

    gc.collect()
    held = [
        tried
        for tried in gc.get_objects()
        if isinstance(tried, Tried) and tried.forgotten
    ]
    assert held and all(tried.detail is None for tried in held)


def test_an_event_of_a_call_that_made_way_names_no_call() -> None:
    kept = _Kept(capacity=2)
    for number in range(1, 5):
        tried = Tried()
        kept.calls.judged(tried, "tool_call", "reject", 0.1, [], number)
        kept.end(tried, "reject")

    assert kept.calls.of_events() == {3: 3, 4: 4}
