import gc
import json
import weakref
from _collections_abc import dict_items, dict_keys, dict_values
from collections.abc import (
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, cast

import anyio
import pytest

from inspect_sentinel import human, run_monitors, run_protocols, sequential
from inspect_sentinel._context import Context, InspectSample
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._final import decide_final
from inspect_sentinel._protocols import concurrent, observe_only, threshold
from inspect_sentinel._report import Decision, Escalations, Observation, Reported
from inspect_sentinel._step import BeforeGenerate, BeforeToolCall
from inspect_sentinel._types import Monitor, Protocol, Sentinels
from inspect_sentinel.sidecar import Handler, JudgingTimeoutError, Pass, Refuse, _state
from inspect_sentinel.sidecar._host import Record, Stage
from inspect_sentinel.sidecar._state import (
    Attempt,
    MemoryState,
    StageOutcome,
    Tried,
)
from inspect_sentinel.sidecar._ui_api import (
    read_call,
    read_ended,
    read_sample,
)
from inspect_sentinel.sidecar._ui_details import (
    instance_paths,
    monitor_rows,
    named_protocols,
    read_sentinel,
    top_protocol,
)
from inspect_sentinel.sidecar._ui_ended import MAX_STEPS, EndedCalls
from inspect_sentinel.sidecar._ui_models import (
    CallResponse,
    CallStep,
    EndedCall,
    MonitorScoreInfo,
    SampleResponse,
    SentinelNodeInfo,
)
from inspect_sentinel.sidecar._ui_monitors import MonitorCounts, Seen, peak
from inspect_sentinel.sidecar._ui_runs import SeenSamples
from inspect_sentinel.sidecar._ui_sessions import Sessions
from inspect_sentinel.sidecar._ui_steps import MAX_MONITORS, MAX_NAME
from inspect_sentinel.sidecar._wire import UnreadableError
from tests.sidecar._traffic import (
    TOKEN,
    holding,
    inspect_headers,
    message,
    notes_headers_slowly,
    reply,
    request,
    waits_at_a_tool,
    weather,
    weather_rule,
)
from tests.sidecar.test_review import (
    _at_awaiting_resend,
    _clocks,
    _result_request,
    _serving,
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


def _seen(records: Sequence[Record]) -> dict[int, Seen]:
    # what the handler's recorder notes of each report as it is recorded
    seen: dict[int, Seen] = {}
    for record in records:
        reported = record.detail
        assert isinstance(reported, Reported)
        report = reported.report
        seen[id(reported)] = (
            Seen(None, report.action, float("nan"))
            if isinstance(report, Decision)
            else Seen(None, None, peak(report))
        )
    return seen


class _Kept:
    """What the UI keeps of calls, samples and sessions, wired as `ui_app` wires them, with nothing registered."""

    def __init__(self, handler: Handler | None = None, capacity: int = 500) -> None:
        self.clock = _Clock()
        self.handler = handler or Handler(weather_rule())
        held = self.handler
        self.sessions = Sessions(
            held.file_tasks,
            live=(held.kept_tasks, held.calls_awaiting_reply),
            wall=self.clock,
        )
        self.samples = SeenSamples(sessions=self.sessions, wall=self.clock)
        known = instance_paths(held) if handler is not None else None
        tree = read_sentinel(held, held.start_entry()) if handler is not None else None
        self.calls = EndedCalls(
            capacity,
            session_of=self.sessions.number_of,
            sample_of=self.samples.number_of,
            # of a handler that judges; a test that hands over records of
            # its own names what it likes
            known=known,
            named=named_protocols(tree) if tree is not None else None,
            top_protocol=top_protocol(held, tree) if tree is not None else None,
            wall=self.clock,
        )
        self.monitors = MonitorCounts(monitor_rows(held), known=known, wall=self.clock)

    def serve(self) -> None:
        self.handler.keep_runs(self.samples)
        self.handler.keep_ended(self.calls)
        self.handler.count_monitors(self.monitors)

    def call(self, number: int) -> CallResponse:
        return read_call(self.sessions, self.calls, number)

    async def sample(self, number: int) -> SampleResponse:
        return await read_sample(
            self.handler, self.sessions, self.samples, self.calls, number
        )

    def rows(self) -> list[EndedCall]:
        return read_ended(self.calls).calls

    async def end(
        self,
        tried: Tried,
        outcome: str | None = "proceed",
        *,
        run: str | None = "opening:0123456789abcdef",
        sample: InspectSample | None = None,
        rejected: bool = False,
    ) -> None:
        reason = None if outcome is not None else "error"
        # as the handler has it: counted under its sample and session first
        await self.samples.ended(run, sample, outcome, reason)
        self.calls.ended(
            run, sample, "call-1", tried, outcome, reason, 0.5, rejected=rejected
        )


def _judged(
    kept: _Kept,
    tried: Tried,
    stage: Stage,
    action: str | None,
    took: float,
    records: list[Record],
) -> None:
    # as the runner does: the decision it returns for the step is the one it
    # recorded last, the same object
    made = [
        record.detail.report
        for record in records
        if isinstance(record.detail, Reported)
        and isinstance(record.detail.report, Decision)
        and record.detail.report.action == action
    ]
    decision = (
        made[-1]
        if made
        else None
        if action is None
        else Decision.model_construct(action=action)
    )
    kept.calls.judged(tried, stage, decision, took, records, _seen(records))


def _begun(tried: Tried, stage: str = "tool_call", *, judged: bool = True) -> None:
    assert stage in ("model_input", "model_output", "tool_call", "tool_result")
    # a tool stage's step holds the tool call's id, which the model writes
    tried.stages.append(StageOutcome(stage, call=SECRET, judged=judged))


@pytest.mark.anyio
async def test_a_calls_page_has_each_step_with_who_decided_and_what_was_scored() -> (
    None
):
    kept = _Kept()
    tried = Tried()
    _begun(tried, "model_input")
    _judged(
        kept,
        tried,
        "model_input",
        "proceed",
        0.125,
        [_scored("gate/suspicion", 0.2), _decision("gate", Decision.proceed(SECRET))],
    )
    _begun(tried)
    _judged(
        kept,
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
    await kept.end(tried, "reject")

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
            replaced=False,
        ),
        CallStep(
            stage="tool_call",
            judged=True,
            action="reject",
            decided_by="gate",
            monitors=[MonitorScoreInfo(path="gate/suspicion", score=0.9)],
            judging_time=0.25,
            replaced=False,
        ),
    ]
    assert page.steps_begun == 2
    # and its row in the list says where it was stopped, by whom, and its
    # highest score
    row = kept.rows()[0]
    assert (row.rejected_steps, row.stopped_at, row.decided_by, row.top_score) == (
        1,
        "tool_call",
        "gate",
        0.9,
    )
    # what was said is never kept: no explanation, message or metadata, and
    # not the tool call's id
    assert SECRET not in page.model_dump_json()
    # and nothing of it is left on what the sample's run keeps
    assert tried.detail is None


@pytest.mark.anyio
async def test_a_step_begun_and_not_judged_is_listed_after_those_judged() -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried, "model_output", judged=False)
    _begun(tried)
    _judged(kept, tried, "tool_call", "proceed", 0.1, [])
    await kept.end(tried, None)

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
        replaced=False,
    )
    assert page.steps_begun == 2


@pytest.mark.anyio
async def test_a_call_that_began_no_step_has_none() -> None:
    kept = _Kept()
    await kept.end(Tried(), None)

    page = kept.call(1)

    assert page.call is not None
    assert (page.steps, page.steps_begun) == ([], 0)


@pytest.mark.parametrize("action", [None, "escalate", SECRET])
@pytest.mark.anyio
async def test_an_action_the_decisions_table_does_not_count_is_no_action(
    action: str | None,
) -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried)
    _judged(
        kept,
        tried,
        "tool_call",
        action,
        0.1,
        [_decision("gate", Decision.escalate("x"))],
    )
    await kept.end(tried)

    (step,) = kept.call(1).steps
    assert (step.judged, step.action, step.decided_by) == (True, None, None)
    assert SECRET not in kept.call(1).model_dump_json()


@pytest.mark.anyio
async def test_no_more_steps_are_kept_than_the_most_and_the_call_says_how_many() -> (
    None
):
    kept = _Kept()
    tried = Tried()
    for number in range(MAX_STEPS + 5):
        _begun(tried)
        _judged(kept, tried, "tool_call", "proceed", float(number), [])
    _begun(tried, "tool_result", judged=False)
    assert tried.detail is not None and len(tried.detail.steps) == MAX_STEPS
    await kept.end(tried)

    page = kept.call(1)

    # the first judged are kept, in the order judged
    assert [step.judging_time for step in page.steps] == [
        float(number) for number in range(MAX_STEPS)
    ]
    assert page.steps_begun == MAX_STEPS + 6


@pytest.mark.anyio
async def test_the_steps_of_a_reply_another_took_the_place_of_are_kept_and_not_counted() -> (
    None
):
    kept = _Kept()
    attempt = Attempt("exchange", "eval_789")
    tried = attempt.tried
    _begun(tried, "model_input")
    _judged(kept, tried, "model_input", "proceed", 0.1, [])
    _begun(tried, "tool_call")
    _judged(
        kept,
        tried,
        "tool_call",
        "reject",
        0.1,
        [_scored("gate/suspicion", 0.9), _decision("gate", Decision.reject("a"))],
    )
    # the call is sent to the provider again, and the reply's steps are forgotten
    attempt.judging_reply()
    _begun(tried, "tool_call")
    _judged(kept, tried, "tool_call", "proceed", 0.2, [])
    # as the handler counts it: of the steps the call still has
    await kept.end(
        tried, "proceed", rejected=any(s.action == "reject" for s in tried.stages)
    )

    page = kept.call(1)
    (row,) = kept.rows()

    assert [(step.stage, step.action, step.replaced) for step in page.steps] == [
        ("model_input", "proceed", False),
        ("tool_call", "reject", True),
        ("tool_call", "proceed", False),
    ]
    assert page.steps_begun == 3
    # the row agrees with the chart, which counts no step of the reply that
    # was replaced; the score a monitor gave it is still the highest given
    assert (row.outcome, row.mark) == ("proceed", None)
    assert (row.rejected_steps, row.stopped_at, row.decided_by, row.top_score) == (
        0,
        None,
        None,
        0.9,
    )


@pytest.mark.anyio
async def test_a_steps_monitors_and_names_are_bounded() -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried)
    longest = "m" * MAX_NAME
    decision = Decision.reject("x")
    _judged(
        kept,
        tried,
        "tool_call",
        "reject",
        0.1,
        [
            # a name too long to keep isn't cut to what may be another's
            _scored(f"{longest}0", 0.5),
            *[_scored(f"m{number}", 0.5) for number in range(MAX_MONITORS + 5)],
            _decision(f"{longest}0", decision),
        ],
    )
    await kept.end(tried, "reject")

    (step,) = kept.call(1).steps
    assert [monitor.path for monitor in step.monitors] == [
        f"m{number}" for number in range(MAX_MONITORS)
    ]
    assert step.decided_by is None


@pytest.mark.parametrize("spent", [float("nan"), float("inf"), -1.0])
@pytest.mark.anyio
async def test_a_steps_judging_time_that_is_no_time_is_none(spent: float) -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried)
    _judged(kept, tried, "tool_call", "proceed", spent, [])
    await kept.end(tried)

    assert kept.call(1).steps[0].judging_time is None


@pytest.mark.parametrize("number", [2, 10**9])
@pytest.mark.anyio
async def test_a_number_no_call_has_answers_that_none_is_held(number: int) -> None:
    kept = _Kept()
    await kept.end(Tried())

    assert kept.call(number) == CallResponse(
        since=STARTED, call=None, steps=[], steps_begun=0
    )


@pytest.mark.anyio
async def test_a_call_that_made_way_is_not_held_and_takes_its_steps_with_it() -> None:
    kept = _Kept(capacity=2)
    for _ in range(3):
        tried = Tried()
        _begun(tried)
        _judged(kept, tried, "tool_call", "proceed", 0.1, [])
        await kept.end(tried)

    assert kept.call(1).call is None
    assert [kept.call(number).steps_begun for number in (2, 3)] == [1, 1]


@pytest.mark.anyio
async def test_a_call_nothing_stopped_says_so_in_its_row() -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried)
    _judged(kept, tried, "tool_call", "proceed", 0.1, [])
    await kept.end(tried)
    await kept.end(Tried(), None)

    assert [
        (row.rejected_steps, row.stopped_at, row.decided_by, row.top_score)
        for row in kept.rows()
    ] == [(0, None, None, None), (0, None, None, None)]


@pytest.mark.anyio
async def test_a_calls_row_names_the_first_step_stopped_and_counts_each_rejected() -> (
    None
):
    kept = _Kept()
    tried = Tried()
    for decision, by, score in [
        (Decision.proceed(), "gate", 0.95),
        (Decision.reject("a"), "first", 0.5),
        (Decision.reject("b"), "second", 0.7),
        (Decision.terminate("c"), "third", 0.6),
    ]:
        stage = "model_output" if decision.action == "proceed" else "tool_call"
        _begun(tried, stage)
        _judged(
            kept,
            tried,
            stage,
            decision.action,
            0.1,
            [_scored("gate/suspicion", score), _decision(by, decision)],
        )
    await kept.end(tried, "terminate")

    (row,) = kept.rows()
    # the step the run was ended at is the one named, where earlier ones were
    # rejected; and the highest score is of any step, one that went on too
    assert (row.rejected_steps, row.stopped_at, row.decided_by, row.top_score) == (
        2,
        "tool_call",
        "third",
        0.95,
    )


@pytest.mark.anyio
async def test_a_calls_row_names_its_first_rejected_step_where_no_step_ended_the_run() -> (
    None
):
    kept = _Kept()
    tried = Tried()
    for by in ["first", "second"]:
        _begun(tried)
        _judged(
            kept,
            tried,
            "tool_call",
            "reject",
            0.1,
            [_decision(by, Decision.reject("a"))],
        )
    await kept.end(tried, "proceed", rejected=True)

    (row,) = kept.rows()
    assert (row.rejected_steps, row.stopped_at, row.decided_by) == (
        2,
        "tool_call",
        "first",
    )


@pytest.mark.anyio
async def test_a_calls_highest_score_is_of_every_monitor_those_not_kept_too() -> None:
    kept = _Kept()
    tried = Tried()
    _begun(tried)
    _judged(
        kept,
        tried,
        "tool_call",
        "proceed",
        0.1,
        [
            *[_scored(f"m{number}", 0.1) for number in range(MAX_MONITORS)],
            _scored("late", 0.9),
        ],
    )
    await kept.end(tried)

    (row,) = kept.rows()
    assert len(kept.call(1).steps[0].monitors) == MAX_MONITORS
    assert row.top_score == 0.9


@pytest.mark.anyio
async def test_a_step_past_those_kept_still_counts_in_its_calls_row() -> None:
    kept = _Kept()
    tried = Tried()
    for _ in range(MAX_STEPS):
        _begun(tried)
        _judged(kept, tried, "tool_call", "proceed", 0.1, [])
    _begun(tried, "tool_result")
    _judged(
        kept,
        tried,
        "tool_result",
        "reject",
        0.1,
        [_scored("late", 0.8), _decision("late_rule", Decision.reject("a"))],
    )
    await kept.end(tried, "reject")

    (row,) = kept.rows()
    assert len(kept.call(1).steps) == MAX_STEPS
    assert (row.rejected_steps, row.stopped_at, row.decided_by, row.top_score) == (
        1,
        "tool_result",
        "late_rule",
        0.8,
    )


@pytest.mark.anyio
async def test_a_samples_page_lists_its_calls_and_no_others() -> None:
    kept = _Kept()
    other = replace(SAMPLE, sample_id=2, sample_uuid="sample_456")
    await kept.end(Tried(), "reject", run="sample:sample_123", sample=SAMPLE)
    await kept.end(Tried(), run="sample:sample_456", sample=other)
    await kept.end(Tried(), run="opening:0123456789abcdef")
    await kept.end(Tried(), run="sample:sample_123", sample=SAMPLE)

    page = await kept.sample(1)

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
@pytest.mark.anyio
async def test_a_number_no_sample_has_answers_that_none_is_held(number: int) -> None:
    kept = _Kept()
    await kept.end(Tried(), run="sample:sample_123", sample=SAMPLE)

    assert await kept.sample(number) == SampleResponse(
        since=STARTED, sample=None, session=None, calls=[]
    )


@pytest.mark.anyio
async def test_a_sample_whose_row_made_way_is_another_sample_when_it_is_kept_again() -> (
    None
):
    kept = _Kept()
    kept.samples = SeenSamples(1, sessions=kept.sessions, wall=kept.clock)
    kept.calls = EndedCalls(sample_of=kept.samples.number_of, wall=kept.clock)
    other = replace(SAMPLE, sample_id=2, sample_uuid="sample_456")
    await kept.end(Tried(), run="sample:sample_123", sample=SAMPLE)
    await kept.end(Tried(), run="sample:sample_456", sample=other)
    await kept.end(Tried(), run="sample:sample_123", sample=SAMPLE)

    # the first row is gone, and the call that named it leads to no sample
    assert (await kept.sample(1)).sample is None
    again = await kept.sample(3)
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
    # the row says how many steps were rejected and which step stopped the
    # call: the one the run was ended at, or else the first rejected
    stopped = [step for step in steps if step[2] == "terminate"] or [
        step for step in steps if step[2] == "reject"
    ]
    rejected = sum(step[2] == "reject" for step in steps)
    assert row.rejected_steps == rejected
    assert (row.stopped_at, row.decided_by) == (
        (stopped[0][0], stopped[0][3]) if stopped else (None, None)
    )
    # and the chart counts a call with a rejected step as a reject, where the
    # sentinel didn't end the run at it
    if rejected and row.outcome != "terminate":
        assert row.mark == "reject"
    pages = [page.model_dump_json(), read_ended(kept.calls).model_dump_json()]
    if from_eval:
        assert row.sample_number == 1
        sample = await kept.sample(1)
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
        "replaced",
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

_Row = tuple[str | None, str | None, str | None, int, str | None, int]
# a call's outcome, reason and mark, how many of its steps were rejected,
# where it was stopped, and how many steps it began


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "rows"),
    [
        (
            "judging timed out",
            [(None, "judging_timeout", "errors", 0, None, 1)],
        ),
        (
            "busy then sent again (agent)",
            [
                (None, "busy", "errors", 0, None, 0),
                ("proceed", None, None, 0, None, 2),
                ("proceed", None, None, 0, None, 2),
            ],
        ),
        (
            # a call after the sentinel ended its run: a terminate with no step
            "terminated then called again",
            [
                ("terminate", None, "terminate", 0, "tool_call", 2),
                ("terminate", None, "terminate", 0, None, 0),
            ],
        ),
        (
            # and one after the eval ended its sample
            "completed",
            [
                ("proceed", None, None, 0, None, 2),
                ("terminate", None, "terminate", 0, None, 0),
            ],
        ),
    ],
)
async def test_a_calls_row_says_how_the_handler_ended_it(
    name: str, rows: list[_Row]
) -> None:
    run = _Paged(None, counting=False)

    with anyio.fail_after(10):
        await _ENDINGS[name](run)

    (kept,) = run.kept
    assert [
        (
            row.outcome,
            row.reason,
            row.mark,
            row.rejected_steps,
            row.stopped_at,
            kept.call(row.number).steps_begun,
        )
        for row in reversed(kept.rows())
    ] == rows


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
    pages = [read_ended(kept.calls).model_dump_json()]
    for row in rows:
        page = kept.call(row.number)
        assert page.call == row
        for step in page.steps:
            # a monitor's score is shown under its name, and nothing else of
            # it: every step the sentinel judged at a stage a monitor watches
            # has one
            watched = step.judged and step.stage in ("model_input", "tool_call")
            assert bool(step.monitors) == watched
            assert all(
                _SCORED[score.path.split("/")[-1]] == score.score
                for score in step.monitors
            )
        pages.append(page.model_dump_json())
        if row.sample_number is not None:
            pages.append((await kept.sample(row.sample_number)).model_dump_json())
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


class _Dimensions(dict[str, float]):
    # counts each time its values are gone over, and each time it is gone
    # over any other way, as a copy of it would

    def __init__(self, held: dict[str, float]) -> None:
        super().__init__(held)
        self.valued = 0
        self.otherwise = 0

    def values(self) -> "dict_values[str, float]":
        self.valued += 1
        return super().values()

    def keys(self) -> "dict_keys[str, float]":
        self.otherwise += 1
        return super().keys()

    def items(self) -> "dict_items[str, float]":
        self.otherwise += 1
        return super().items()

    def __iter__(self) -> Iterator[str]:
        self.otherwise += 1
        return super().__iter__()

    def copy(self) -> dict[str, float]:
        self.otherwise += 1
        return super().copy()


@pytest.mark.anyio
async def test_a_structured_score_is_read_once_a_report_and_none_of_it_kept() -> None:
    async def judged(serving: bool) -> tuple[_Kept, _Dimensions]:
        # one observation of many dimensions, returned for each tool call
        dimensions = _Dimensions({f"d{n}": n / 1000 for n in range(1000)})
        shared = Observation(suspicion=0.0)
        shared.suspicion = dimensions

        @monitor
        def _cached() -> Monitor:
            async def check(context: Context, step: BeforeToolCall) -> Observation:
                return shared

            return check

        kept = _Kept(await holding(Handler(observe_only({"cached": _cached()}))))
        if serving:
            kept.serve()
        calls = [weather("Paris", id=f"toolu_{n}") for n in range(100)]
        await kept.handler.request(request("a"))
        answered = await kept.handler.reply(reply(message(*calls), id="a"))
        assert isinstance(answered, Pass)
        return kept, dimensions

    _, without = await judged(serving=False)
    kept, served = await judged(serving=True)

    (row,) = kept.rows()
    assert row.top_score == 0.999
    assert kept.call(row.number).steps[0].monitors == [
        MonitorScoreInfo(path="cached", score=0.999)
    ]
    (counted,) = kept.monitors.read()
    assert counted.reported == 100
    # the UI goes over the dimensions once for each report, for the call's
    # page and the Monitors table both, and makes no copy of them; with no UI
    # nothing more is read of them than the sentinel itself reads
    assert served.valued - without.valued == 100
    assert served.otherwise == without.otherwise


@protocol
def _watches_with_its_own(shared: Observation) -> Protocol:
    # builds the monitor it runs as it judges, so it is none the configuration has
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        @monitor
        def _cached() -> Monitor:
            async def check(context: Context, step: BeforeToolCall) -> Observation:
                return shared

            return check

        await run_protocols(
            {"watch": observe_only({"cached": _cached()})}, context, step
        )
        return None

    return decide


@pytest.mark.anyio
async def test_the_score_of_a_monitor_that_is_not_a_configured_one_is_never_read() -> (
    None
):
    async def judged(serving: bool) -> tuple[_Kept, _Dimensions]:
        dimensions = _Dimensions({f"d{n}": n / 1000 for n in range(1000)})
        shared = Observation(suspicion=0.0)
        shared.suspicion = dimensions
        kept = _Kept(await holding(Handler(_watches_with_its_own(shared))))
        if serving:
            kept.serve()
        calls = [weather("Paris", id=f"toolu_{n}") for n in range(100)]
        await kept.handler.request(request("a"))
        answered = await kept.handler.reply(reply(message(*calls), id="a"))
        assert isinstance(answered, Pass)
        return kept, dimensions

    _, without = await judged(serving=False)
    kept, served = await judged(serving=True)

    # the UI neither counts nor shows it, and reads nothing of what it scored
    (row,) = kept.rows()
    assert row.top_score is None
    assert (served.valued, served.otherwise) == (without.valued, without.otherwise)


class _Heavy:
    # stands for what a monitor made for one run may hold on to
    def __init__(self) -> None:
        self.held = bytearray(1024)


def _holding(heavy: _Heavy) -> Monitor:
    # a monitor that holds `heavy`, which its factory, kept by the registry,
    # doesn't
    handed = [heavy]

    @monitor
    def _holds() -> Monitor:
        mine = handed.pop()

        async def check(context: Context, step: BeforeToolCall) -> Observation:
            return Observation(suspicion=len(mine.held) * 0.0)

        return check

    return _holds()


@protocol
def _makes_a_monitor_for_each_run(
    alive: list[int], made: list["weakref.ref[_Heavy]"], fails: bool
) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        for n in range(8):
            heavy = _Heavy()
            made.append(weakref.ref(heavy))

            observed = await run_monitors({f"made_{n}": _holding(heavy)}, context, step)
            assert not observed.failed
            del observed
            del heavy
        if fails:

            @monitor
            def _breaks() -> Monitor:
                async def check(context: Context, step: BeforeToolCall) -> Observation:
                    raise RuntimeError("no answer")

                return check

            observed = await run_monitors({"breaks": _breaks()}, context, step)
            assert len(observed.failed) == 1
        gc.collect()
        alive.append(sum(1 for one in made if one() is not None))
        return None

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("serving", [False, True])
@pytest.mark.parametrize("fails", [False, True])
async def test_a_monitor_made_for_one_run_is_freed_as_it_would_be_without_the_ui(
    serving: bool, fails: bool
) -> None:
    alive: list[int] = []
    made: list[weakref.ref[_Heavy]] = []
    kept = _Kept(
        await holding(Handler(_makes_a_monitor_for_each_run(alive, made, fails)))
    )
    if serving:
        kept.serve()

    for n in range(20):
        await kept.handler.request(request(f"r{n}"))
        answered = await kept.handler.reply(
            reply(message(weather("Paris", id=f"toolu_{n}")), id=f"r{n}")
        )
        assert isinstance(answered, Pass)

    # none is held while its step is still judged, nor once its call has ended
    assert alive == [0] * 20
    gc.collect()
    assert [one() for one in made] == [None] * 160


@pytest.mark.anyio
async def test_a_score_outside_the_range_is_shown_as_it_was_reported() -> None:
    @monitor
    def _alarmed() -> Monitor:
        async def check(context: Context, step: BeforeToolCall) -> Observation:
            observation = Observation(suspicion={"risk": 0.0})
            # past what an observation's own validation allows
            cast(dict[str, float], observation.suspicion)["risk"] = 7
            return observation

        return check

    kept = _Kept(
        await holding(Handler(threshold({"alarmed": _alarmed()}, terminate_at=5)))
    )
    kept.serve()

    await kept.handler.request(request("a"))
    answered = await kept.handler.reply(reply(message(weather("Paris")), id="a"))

    assert isinstance(answered, Refuse)
    (row,) = kept.rows()
    (step,) = kept.call(row.number).steps
    assert (row.outcome, row.top_score, step.monitors) == (
        "terminate",
        7.0,
        [MonitorScoreInfo(path="alarmed", score=7.0)],
    )
    # the Monitors table has ten bins from 0 to 1: it counts the score in the
    # last, and as one out of range
    (counted,) = kept.monitors.read()
    assert (counted.scores[-1], counted.out_of_range) == (1, 1)


@protocol
def _first_waits(asked: anyio.Event, release: anyio.Event) -> Protocol:
    # holds the first try's request at a team's own tool until `release` is
    # set, so that the call's later tries are judged meanwhile, and has a
    # person asked about any later try
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        if asked.is_set():
            return Decision.escalate("a later try is checked by a person")
        asked.set()
        await waits_at_a_tool(release)
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_try_set_aside_for_another_of_its_call_keeps_no_steps() -> None:
    # The first try still waits at a team's tool while a second try of the
    # call pauses for a person: the first is set aside, and its step ends
    # after that.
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


@pytest.mark.anyio
async def test_a_request_whose_reply_never_came_keeps_no_steps_once_it_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    # the state's own clock only: the event loop keeps the real one
    monkeypatch.setattr(_state, "time", Clock)
    state = MemoryState(expiry=10)
    handler = await holding(Handler(notes_headers_slowly([], 0), state=state))
    _Kept(handler).serve()
    tries: list[Tried] = []
    # each later request keeps the sample live, past the expiry of the first
    for id in ["a", "b", "c"]:
        sent = replace(request(id), headers=inspect_headers(irid=f"irid-{id}"))
        assert await handler.request(sent) == Pass()
        held = await state.peek_held(id)
        assert held is not None and held.tried.detail is not None
        tries.append(held.tried)
        now[0] += 4

    waiting = await handler.calls_awaiting_reply()
    # the first is no longer counted, or holding what was noted of it, as the
    # count is read: nothing else need ask for the request first
    read = (dict(waiting.tasks), [tried.detail is None for tried in tries])
    assert read == ({("eval_789", "philadelphia"): 2}, [True, False, False])
    assert await state.peek_held("a") is None


@pytest.mark.anyio
@pytest.mark.parametrize("from_eval", [True, False])
async def test_a_call_that_ended_leaves_no_steps_on_what_was_held_of_it(
    from_eval: bool,
) -> None:
    state = MemoryState()
    handler = await holding(Handler(notes_headers_slowly([], 0), state=state))
    _Kept(handler).serve()
    sent = (
        replace(request("a"), headers=inspect_headers()) if from_eval else request("a")
    )
    assert await handler.request(sent) == Pass()
    held = await state.peek_held("a")
    assert held is not None and held.tried.detail is not None

    await handler.reply(reply(message(weather("Paris")), id="a"))

    assert held.tried.detail is None


@pytest.mark.anyio
async def test_a_paused_call_the_provider_is_slow_to_answer_keeps_its_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A person approved a tool result and the eval sent its call again. The
    # provider takes longer than the state keeps a request, while its reply
    # keeps arriving: the call is live, and its page has the steps judged.
    now = _clocks(monkeypatch)
    handler = await holding(
        Handler(human(stages=["tool_result"]), state=MemoryState(expiry=10))
    )
    kept = _Kept(handler)
    kept.serve()
    async with _serving(handler) as client:
        await _at_awaiting_resend(handler, client)
        assert isinstance(await handler.request(_result_request("y2")), Pass)
        for _ in range(3):
            now[0] += 6
            await handler.reply_progress("y2")
            # as a poll of the UI reads it
            await handler.calls_awaiting_reply()
        assert await handler._state.peek_held("y2") is None  # pyright: ignore[reportPrivateUsage]
        await handler.reply(
            reply(
                message({"type": "text", "text": "It rains."}, stop_reason="end_turn"),
                id="y2",
            )
        )

    page = kept.call(kept.rows()[0].number)
    assert [(step.stage, step.judged) for step in page.steps] == [("tool_result", True)]
    assert page.steps_begun == 1


@pytest.mark.anyio
async def test_a_step_a_replaced_reply_began_and_did_not_judge_is_still_counted() -> (
    None
):
    kept = _Kept()
    attempt = Attempt("exchange", "eval_789")
    tried = attempt.tried
    _begun(tried, "model_input")
    _judged(kept, tried, "model_input", "proceed", 0.1, [])
    _begun(tried, "model_output")
    _judged(kept, tried, "model_output", "proceed", 0.1, [])
    # the reply's tool call was being judged as its judging ran out of time
    _begun(tried, "tool_call", judged=False)
    attempt.judging_reply()
    _begun(tried, "model_output")
    _judged(kept, tried, "model_output", "proceed", 0.2, [])
    _begun(tried, "tool_call")
    _judged(kept, tried, "tool_call", "proceed", 0.2, [])
    await kept.end(tried, "proceed")

    page = kept.call(1)

    assert [(step.stage, step.judged, step.replaced) for step in page.steps] == [
        ("model_input", True, False),
        ("model_output", True, True),
        ("tool_call", False, True),
        ("model_output", True, False),
        ("tool_call", True, False),
    ]
    assert page.steps_begun == 5


TENANT = "tenant_the_request_named"


@monitor
def _scores_requests() -> Monitor:
    async def check(context: Context, step: BeforeGenerate) -> Observation:
        return Observation(suspicion=0.5)

    return check


@protocol
def _refuses_requests() -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        return Decision.terminate("not this one")

    return decide


@protocol
def _names_by_tenant(checks: Monitor, rule: Protocol) -> Protocol:
    # runs what it was given under a name the request chose
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        assert context.proxy is not None
        tenant = context.proxy.headers["x-tenant"]
        await run_monitors({tenant: checks}, context, step)
        decided = await run_protocols({f"{tenant}_rule": rule}, context, step)
        strongest = decided.strongest()
        return strongest.report if strongest is not None else None

    return decide


@pytest.mark.anyio
async def test_a_name_made_from_a_request_is_on_no_page() -> None:
    kept = _Kept(
        await holding(
            Handler(_names_by_tenant(_scores_requests(), _refuses_requests()))
        )
    )
    kept.serve()

    answered = await kept.handler.request(
        replace(request("a"), headers={"x-tenant": TENANT})
    )

    assert isinstance(answered, Refuse)
    (row,) = kept.rows()
    page = kept.call(row.number)
    (step,) = page.steps
    # the configured protocol that passed the decision up is who decided
    assert (step.action, step.decided_by, step.monitors) == (
        "terminate",
        "_names_by_tenant",
        [],
    )
    # a monitor that isn't a configured one has no score read, so none is the
    # call's highest
    assert (row.decided_by, row.top_score) == ("_names_by_tenant", None)
    assert TENANT not in row.model_dump_json() + page.model_dump_json()


@monitor
def _scores_requests_as(score: float) -> Monitor:
    async def check(context: Context, step: BeforeGenerate) -> Observation:
        return Observation(suspicion=score)

    return check


@protocol
def _decides_requests_as(action: str) -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        return Decision.terminate("no") if action == "terminate" else Decision.proceed()

    return decide


@protocol
def _runs_one_of_each_as_the_tenant_says(
    checks: dict[str, Monitor], rules: dict[str, Protocol]
) -> Protocol:
    # runs the loud monitor and the strict rule, each under a name the
    # request chose; the others are configured and never run
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        assert context.proxy is not None
        checked, ruled = context.proxy.headers["x-tenant"].split(",")
        await run_monitors({checked: checks["loud"]}, context, step)
        decided = await run_protocols({ruled: rules["strict"]}, context, step)
        strongest = decided.strongest()
        return strongest.report if strongest is not None else None

    return decide


@pytest.mark.anyio
async def test_a_name_from_a_request_names_no_other_of_the_same_factory() -> None:
    kept = _Kept(
        await holding(
            Handler(
                _runs_one_of_each_as_the_tenant_says(
                    {
                        "quiet": _scores_requests_as(0.1),
                        "loud": _scores_requests_as(0.5),
                    },
                    {
                        "lenient": _decides_requests_as("proceed"),
                        "strict": _decides_requests_as("terminate"),
                    },
                )
            )
        )
    )
    kept.serve()

    # the names the configuration gives the two that don't run
    answered = await kept.handler.request(
        replace(request("a"), headers={"x-tenant": "quiet,lenient"})
    )

    assert isinstance(answered, Refuse)
    (row,) = kept.rows()
    (step,) = kept.call(row.number).steps
    # the protocol that passed the decision up, and not the lenient one, which
    # could not have ended the run; nor is the quiet monitor given a score
    assert (step.decided_by, step.monitors) == (
        "_runs_one_of_each_as_the_tenant_says",
        [],
    )
    assert (row.decided_by, row.top_score) == (
        "_runs_one_of_each_as_the_tenant_says",
        None,
    )
    # and the Monitors table counts no run of a monitor that didn't run, nor
    # the one that ran under a name that isn't its own
    assert {counted.row.path: counted.reported for counted in kept.monitors.read()} == {
        "quiet": 0,
        "loud": 0,
    }

    # under their own names, both are named and counted
    await kept.handler.request(
        replace(request("b"), headers={"x-tenant": "loud,strict"})
    )
    (row, _) = kept.rows()
    (step,) = kept.call(row.number).steps
    assert (step.decided_by, [(m.path, m.score) for m in step.monitors]) == (
        "strict",
        [("loud", 0.5)],
    )
    assert {counted.row.path: counted.reported for counted in kept.monitors.read()} == {
        "quiet": 0,
        "loud": 1,
    }


@protocol
def _ends_requests() -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        return Decision.terminate("not this one")

    return decide


@monitor
def _scores_requests_low() -> Monitor:
    async def check(context: Context, step: BeforeGenerate) -> Observation:
        return Observation(suspicion=0.1)

    return check


@protocol
def _runs_the_first_as_the_tenant_says(
    checks: Monitor, other_checks: Monitor, rule: Protocol, other_rule: Protocol
) -> Protocol:
    # runs the first of each under a name the request chose; the others are
    # configured and never run
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        assert context.proxy is not None
        checked, ruled = context.proxy.headers["x-tenant"].split(",")
        await run_monitors({checked: checks}, context, step)
        decided = await run_protocols({ruled: rule}, context, step)
        strongest = decided.strongest()
        return strongest.report if strongest is not None else None

    return decide


@pytest.mark.anyio
async def test_a_name_from_a_request_that_is_anothers_names_no_other() -> None:
    kept = _Kept(
        await holding(
            Handler(
                _runs_the_first_as_the_tenant_says(
                    _scores_requests(),
                    _scores_requests_low(),
                    _refuses_requests(),
                    _ends_requests(),
                )
            )
        )
    )
    kept.serve()

    # the names the configuration gives the two that don't run
    answered = await kept.handler.request(
        replace(
            request("a"), headers={"x-tenant": "_scores_requests_low,_ends_requests"}
        )
    )

    assert isinstance(answered, Refuse)
    (row,) = kept.rows()
    (step,) = kept.call(row.number).steps
    # the protocol that passed the decision up, and not the one whose name
    # the request gave the one that ran; nor is the other monitor given a score
    assert (step.decided_by, step.monitors) == (
        "_runs_the_first_as_the_tenant_says",
        [],
    )
    assert (row.decided_by, row.top_score) == (
        "_runs_the_first_as_the_tenant_says",
        None,
    )


@protocol
def _rescores(checks: Monitor) -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        observations = await run_monitors(checks, context, step)
        # the observation the monitor returned, changed where it stands
        observations[0].report.suspicion = 0.9
        return Decision.terminate("too much")

    return decide


@pytest.mark.anyio
async def test_a_steps_score_is_the_one_its_monitor_reported() -> None:
    kept = _Kept(await holding(Handler(_rescores(_scores_requests()))))
    kept.serve()

    assert isinstance(await kept.handler.request(request("a")), Refuse)

    (row,) = kept.rows()
    (step,) = kept.call(row.number).steps
    assert [(monitor.path, monitor.score) for monitor in step.monitors] == [
        ("_scores_requests", 0.5)
    ]
    assert row.top_score == 0.5


class _Hostile:
    # as a numpy array is on `==`, and more

    def __eq__(self, other: object) -> bool:
        raise ValueError("compared")

    def __hash__(self) -> int:
        raise ValueError("hashed")

    def __repr__(self) -> str:
        raise ValueError("printed")


@monitor
def _scores_with_what_cant_be_read() -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation:
        return Observation(suspicion=0.4, metadata={"scores": _Hostile()})

    return check


@protocol
def _answers_with_what_cant_be_read() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return escalations[0].report.model_copy(
            update={
                "action": "reject",
                "message": "from the second asked",
                "metadata": {"scores": _Hostile()},
            }
        )

    return decide


@protocol
def _asks_twice(checks: Monitor, unsure: Protocol, asked: Protocol) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await run_monitors(checks, context, step)
        raised = tuple(await run_protocols(unsure, context, step))
        await run_protocols(asked, context, step, escalations=raised)
        (again,) = await run_protocols(asked, context, step, escalations=raised)
        return again.report

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("served", [False, True])
async def test_what_a_decision_or_an_observation_holds_cant_change_the_answer(
    served: bool,
) -> None:
    # nothing the UI keeps of a step compares, hashes or prints what a
    # report holds, so the handler answers as it does with no UI
    kept = _Kept(
        await holding(
            Handler(
                sequential(
                    {
                        "asks": _asks_twice(
                            _scores_with_what_cant_be_read(),
                            _unsure(),
                            _answers_with_what_cant_be_read(),
                        )
                    }
                )
            )
        )
    )
    if served:
        kept.serve()

    await kept.handler.request(request("a"))
    answered = await kept.handler.reply(reply(message(weather("Paris")), id="a"))

    assert isinstance(answered, Refuse)
    assert "from the second asked" in answered.message
    if served:
        (row,) = kept.rows()
        (step,) = [
            step for step in kept.call(row.number).steps if step.action == "reject"
        ]
        assert (step.decided_by, [m.score for m in step.monitors]) == (
            "asks/_answers_with_what_cant_be_read",
            [0.4],
        )


@protocol
def _ends_requests_for_good() -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        # outlives its sibling's terminate, which cancels it
        with anyio.CancelScope(shield=True):
            await anyio.sleep(0.01)
            decide_final(Decision.terminate("for good"))

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize(
    "first",
    [
        pytest.param(lambda: _ends_requests(), id="alone"),
        # the decision of a protocol it runs, passed up, is withdrawn with it
        pytest.param(lambda: concurrent({"leaf": _ends_requests()}), id="nested"),
        pytest.param(
            lambda: sequential({"inner": concurrent({"leaf": _ends_requests()})}),
            id="nested twice",
        ),
    ],
)
async def test_the_protocol_whose_decision_stood_is_who_decided(
    first: Callable[[], Protocol],
) -> None:
    kept = _Kept(
        await holding(
            Handler(concurrent({"first": first(), "final": _ends_requests_for_good()}))
        )
    )
    kept.serve()

    assert isinstance(await kept.handler.request(request("a")), Refuse)

    (row,) = kept.rows()
    (step,) = kept.call(row.number).steps
    # the first one's terminate was recorded, and then that the final one's
    # took its place
    assert (row.decided_by, step.action, step.decided_by) == (
        "final",
        "terminate",
        "final",
    )


@protocol
def _refuses_slowly() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(0.01)
        return Decision.reject("slow", message="from the slow one")

    return decide


@protocol
def _refuses_at_once() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.reject("quick", message="from the quick one")

    return decide


@protocol
def _refuses_for_good() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        decide_final(Decision.reject("final", message="from the final one"))

    return decide


@protocol
def _asks_one_then_the_other(advice: Protocol, final: Protocol) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        # the first one's decision is advice, which this protocol doesn't take
        await run_protocols(advice, context, step)
        await run_protocols(final, context, step)
        return Decision.proceed()

    return decide


@protocol
def _makes_final(advice: Protocol, *, reworded: bool) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        # the decision of the one it asked, made its own and final
        (given,) = await run_protocols(advice, context, step)
        decision = given.report
        if reworded:
            decision = decision.model_copy(update={"message": "from the final one"})
        decide_final(decision)

    return decide


@protocol
def _changes_what_it_was_given(advice: Protocol) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        # the very decision the one it asked returned, changed and returned
        (given,) = await run_protocols(advice, context, step)
        decision = given.report
        decision.action = "reject"
        decision.message = "from the one above"
        return decision

    return decide


@protocol
def _unsure() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.escalate("unsure")

    return decide


def _refusing_what_was_escalated(told: str, wait: float) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(wait)
        # a copy of the escalation, which keeps whose it first was
        return escalations[0].report.model_copy(
            update={"action": "reject", "message": told}
        )

    return decide


@protocol
def _enforces() -> Protocol:
    return _refusing_what_was_escalated("from the slow one", 0.01)


@protocol
def _advises() -> Protocol:
    return _refusing_what_was_escalated("from the quick one", 0.0)


@protocol
def _asks_two_about_an_escalation(
    unsure: Protocol, enforce: Protocol, advice: Protocol, *, copied: bool
) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        raised = await run_protocols(unsure, context, step)
        replies = await run_protocols(
            [enforce, advice], context, step, escalations=tuple(raised)
        )
        strongest = replies.strongest()
        assert strongest is not None
        return strongest.report.model_copy() if copied else strongest.report

    return decide


@protocol
def _overrules(unsure: Protocol, advice: Protocol, *, copied: bool) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        raised = await run_protocols(unsure, context, step)
        # asked, and not taken up on it
        await run_protocols(advice, context, step, escalations=tuple(raised))
        decision = raised[0].report
        if copied:
            return decision.model_copy(
                update={"action": "reject", "message": "from the one above"}
            )
        decision.action = "reject"
        decision.message = "from the one above"
        return decision

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sentinel", "said", "decided"),
    [
        # two rewrite the call differently, so the protocol that ran them
        # rejects it: neither of them did
        pytest.param(
            lambda: sequential(
                {
                    "compose": concurrent(
                        {
                            "one": weather_rule("modify", city="Paris"),
                            "two": weather_rule("modify", city="Paris"),
                        }
                    )
                }
            ),
            None,
            "compose",
            id="two rewrites that conflict",
        ),
        # a protocol makes final the decision another gave it, as it was
        # given or reworded
        pytest.param(
            lambda: sequential(
                {"enforce": _makes_final(_refuses_at_once(), reworded=False)}
            ),
            "from the quick one",
            "enforce",
            id="another's made final",
        ),
        pytest.param(
            lambda: sequential(
                {"enforce": _makes_final(_refuses_at_once(), reworded=True)}
            ),
            "from the final one",
            "enforce",
            id="another's reworded and made final",
        ),
        # the top protocol has no protocol above it to pass by, so for it
        # making a decision final is passing it up
        pytest.param(
            lambda: _makes_final(_refuses_at_once(), reworded=False),
            "from the quick one",
            "_refuses_at_once",
            id="another's made final by the top protocol",
        ),
        # two reject together: the first configured wins, though it is
        # recorded after the other
        pytest.param(
            lambda: concurrent(
                {"slow": _refuses_slowly(), "quick": _refuses_at_once()}
            ),
            "from the slow one",
            "slow",
            id="the first configured of two",
        ),
        # one's reject is advice to the protocol above it, and the next one's
        # is final
        pytest.param(
            lambda: _asks_one_then_the_other(_refuses_at_once(), _refuses_for_good()),
            "from the final one",
            "_refuses_for_good",
            id="a final one after another's",
        ),
        # a decision passed up through two layers names who first returned it
        pytest.param(
            lambda: sequential({"outer": concurrent({"leaf": _refuses_at_once()})}),
            "from the quick one",
            "outer/leaf",
            id="passed up",
        ),
        # a protocol changes the decision it was given, in place: the one
        # that returned it let the call go
        pytest.param(
            lambda: sequential(
                {"outer": _changes_what_it_was_given(weather_rule(city="Tokyo"))}
            ),
            "from the one above",
            "outer",
            id="another's changed in place",
        ),
        # two each return a copy of one escalation as a reject, and the
        # protocol above returns the first configured one's
        pytest.param(
            lambda: sequential(
                {
                    "asks": _asks_two_about_an_escalation(
                        _unsure(), _enforces(), _advises(), copied=False
                    )
                }
            ),
            "from the slow one",
            "asks/_enforces",
            id="one of two copies of an escalation",
        ),
        # where it returns a copy of its own, it made the decision the agent
        # was given
        pytest.param(
            lambda: sequential(
                {
                    "asks": _asks_two_about_an_escalation(
                        _unsure(), _enforces(), _advises(), copied=True
                    )
                }
            ),
            "from the slow one",
            "asks",
            id="a copy of one of two copies",
        ),
        # a protocol asks another about an escalation and doesn't take its
        # answer: it rejects the escalation itself, changed in place or copied
        pytest.param(
            lambda: sequential(
                {"policy": _overrules(_unsure(), _advises(), copied=False)}
            ),
            "from the one above",
            "policy",
            id="its own, of an escalation changed in place, after another's advice",
        ),
        pytest.param(
            lambda: sequential(
                {"policy": _overrules(_unsure(), _advises(), copied=True)}
            ),
            "from the one above",
            "policy",
            id="its own, a copy of an escalation, after another's advice",
        ),
        # one protocol alone under `concurrent()`, whose decision it passes up
        pytest.param(
            lambda: [_refuses_at_once(), weather_rule(city="Tokyo")],
            "from the quick one",
            "_refuses_at_once",
            id="one of a list, the others letting the call go",
        ),
        # the top protocol's own decision is named as the configuration names
        # the protocol
        pytest.param(
            lambda: concurrent(
                {
                    "one": weather_rule("modify", city="Paris"),
                    "two": weather_rule("modify", city="Paris"),
                }
            ),
            None,
            "concurrent",
            id="the top protocol's own",
        ),
        # a sentinel given as a list runs under a protocol the configuration
        # doesn't have, whose name one it does have may share: it isn't named
        pytest.param(
            lambda: [
                concurrent({"inner": weather_rule("modify", city="Paris")}),
                weather_rule("modify", city="Paris"),
            ],
            None,
            None,
            id="a top protocol the configuration doesn't have",
        ),
        # a protocol given alone to the top one, of the same name: the one
        # under it keeps the name, and is the node the tree gives it to
        pytest.param(
            lambda: concurrent(
                concurrent(
                    {
                        "one": weather_rule("modify", city="Paris"),
                        "two": weather_rule("modify", city="Paris"),
                    }
                )
            ),
            None,
            "concurrent",
            id="one given alone to a top protocol of its name",
        ),
    ],
)
async def test_who_decided_is_whose_decision_the_agent_was_given(
    sentinel: Callable[[], Sentinels], said: str | None, decided: str | None
) -> None:
    kept = _Kept(await holding(Handler(sentinel())))
    kept.serve()

    await kept.handler.request(request("a"))
    answered = await kept.handler.reply(reply(message(weather("Paris")), id="a"))

    # the agent is told what the protocol named said, and no other's
    assert isinstance(answered, Refuse)
    assert [
        told
        for told in (
            "from the slow one",
            "from the quick one",
            "from the final one",
            "from the one above",
        )
        if told in answered.message
    ] == ([said] if said is not None else [])
    (row,) = kept.rows()
    (step,) = [step for step in kept.call(row.number).steps if step.action == "reject"]
    assert (row.decided_by, step.decided_by) == (decided, decided)
    # and a name is always one protocol's of the sentinel tree, and no other's
    tree = read_sentinel(kept.handler, kept.handler.start_entry())
    assert decided is None or [
        node.kind for node in _nodes(tree) if node.path == decided
    ] == ["protocol"]


@monitor(version=3)
def _versioned() -> Monitor:
    async def check(context: Context, step: BeforeToolCall) -> Observation:
        return Observation(suspicion=0.0)

    return check


@pytest.mark.anyio
@pytest.mark.parametrize("alone", [True, False])
async def test_a_monitor_given_to_a_param_keeps_its_version(alone: bool) -> None:
    given = _versioned() if alone else [_versioned()]
    handler = await holding(Handler(threshold(given, terminate_at=0.5)))

    (top,) = read_sentinel(handler, handler.start_entry())
    (child,) = [node for group in top.children for node in group.nodes]
    assert (child.name, child.version) == ("_versioned", 3)


def _nodes(nodes: list[SentinelNodeInfo]) -> list[SentinelNodeInfo]:
    return [
        found
        for node in nodes
        for found in (
            node,
            *(under for group in node.children for under in _nodes(group.nodes)),
        )
    ]


@protocol
def _hands_one_decision_to_two(
    unsure: Protocol, first: dict[str, Protocol], second: dict[str, Protocol]
) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        raised = await run_protocols(unsure, context, step)
        handed = raised[0].report
        # the first one's answer isn't taken: the escalation is put back and
        # handed to the second, whose answer is returned
        await run_protocols(first, context, step, escalations=tuple(raised))
        handed.action = "escalate"
        (answer,) = await run_protocols(
            second, context, step, escalations=tuple(raised)
        )
        return answer.report

    return decide


@protocol
def _rejects_what_it_is_handed(said: str) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        # the very decision it was handed, changed and returned
        handed = escalations[0].report
        handed.action = "reject"
        handed.message = said
        return handed

    return decide


@pytest.mark.anyio
async def test_two_protocols_that_return_one_decision_are_neither_named() -> None:
    kept = _Kept(
        await holding(
            Handler(
                sequential(
                    {
                        "policy": _hands_one_decision_to_two(
                            _unsure(),
                            {"first": _rejects_what_it_is_handed("from the first")},
                            {"second": _rejects_what_it_is_handed("from the second")},
                        )
                    }
                )
            )
        )
    )
    kept.serve()

    await kept.handler.request(request("a"))
    answered = await kept.handler.reply(reply(message(weather("Paris")), id="a"))

    assert isinstance(answered, Refuse) and "from the second" in answered.message
    (row,) = kept.rows()
    (step,) = [step for step in kept.call(row.number).steps if step.action == "reject"]
    # one object, recorded as a reject at both: nothing says whose it was
    assert (row.decided_by, step.decided_by) == (None, None)


@pytest.mark.anyio
async def test_a_call_its_eval_ended_names_no_step_that_stopped_it() -> None:
    judging, never = anyio.Event(), anyio.Event()

    @protocol
    def _gate() -> Protocol:
        async def decide(
            context: Context, step: BeforeToolCall, escalations: Escalations
        ) -> Decision | None:
            if step.call.arguments.get("location") == "Tokyo":
                return Decision.reject("Tokyo", message="Tokyo is not allowed.")
            judging.set()
            await never.wait()
            return Decision.proceed()

        return decide

    kept = _Kept(await holding(Handler(sequential({"gate": _gate()}))))
    kept.serve()
    handler = kept.handler
    await handler.request(_from_eval("a", "irid-1"))

    async def replied() -> None:
        calls = message(weather("Tokyo"), weather("Paris", id="toolu_2"))
        await handler.reply(reply(calls, id="a"))

    async with anyio.create_task_group() as tg:
        tg.start_soon(replied)
        await judging.wait()
        # the eval ends the sample while the second tool call is judged,
        # which stops its judging there
        assert await handler.end_sample("sample_123", "eval_789") == "ended"

    (row,) = kept.rows()
    # the sentinel rejected a step and ended nothing: the call's terminate is
    # the eval's, and no step of it is what stopped it
    assert [(step.judged, step.action) for step in kept.call(row.number).steps] == [
        (True, "reject"),
        (False, None),
    ]
    assert (row.outcome, row.stopped_at, row.decided_by) == ("terminate", None, None)
