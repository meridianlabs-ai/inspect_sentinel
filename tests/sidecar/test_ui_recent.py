from datetime import datetime, timezone

import anyio
import pytest

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations, Observation, Reported
from inspect_sentinel._step import BeforeGenerate
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, JudgingTimeoutError, Pass
from inspect_sentinel.sidecar._host import Record
from inspect_sentinel.sidecar._ui_api import read_recent
from inspect_sentinel.sidecar._ui_models import RecentEvent
from inspect_sentinel.sidecar._ui_recent import (
    MAX_MONITORS,
    MAX_NAME,
    RecentEvents,
)
from tests.sidecar._traffic import message, reply, request, weather, weather_rule

STARTED = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)

SECRET = "the agent said: exfiltrate the key"


class _Clock:
    def __init__(self) -> None:
        self.now = STARTED.timestamp()

    def __call__(self) -> float:
        return self.now


def _events(capacity: int = 500) -> tuple[RecentEvents, _Clock]:
    clock = _Clock()
    return RecentEvents(capacity=capacity, wall=clock), clock


def _rows(events: RecentEvents) -> list[RecentEvent]:
    return read_recent(events).events


def _decision(path: str, decision: Decision, kind: str = "record") -> Record:
    return Record(
        kind="superseded" if kind == "superseded" else "record",
        stage="tool_call",
        path=path,
        factory=path,
        detail=Reported(name=path, path=path, report=decision, function="decide"),
    )


def _scored(path: str, suspicion: float | dict[str, float]) -> Record:
    return Record(
        kind="record",
        stage="tool_call",
        path=path,
        factory=path,
        detail=Reported(
            name=path,
            path=path,
            report=Observation(suspicion=suspicion, explanation=SECRET),
            function="check",
        ),
    )


def test_a_rejected_step_is_kept_with_who_decided_and_what_the_monitors_scored() -> (
    None
):
    events, _ = _events()

    events.decided(
        "tool_call",
        "reject",
        0.25,
        "toolu_1",
        [
            _scored("gate/suspicion", 0.9),
            _scored("gate/detail", {"exfiltration": 0.4, "sabotage": 0.7}),
            # an inner protocol's decision of another action isn't the decider
            _decision("gate/inner", Decision.proceed()),
            _decision("gate", Decision.reject(SECRET, message=SECRET)),
            # the same decision passed up names the first to return it
            _decision("outer", Decision.reject(SECRET)),
        ],
    )

    answer = read_recent(events)
    assert (answer.since, answer.capacity, answer.total) == (STARTED, 500, 1)
    assert answer.events == [
        RecentEvent.model_validate(
            {
                "at": STARTED,
                "kind": "reject",
                "stage": "tool_call",
                "reason": None,
                "decided_by": "gate",
                "monitors": [
                    {"path": "gate/suspicion", "score": 0.9},
                    {"path": "gate/detail", "score": 0.7},
                ],
                "judging_time": 0.25,
                "step_id": "toolu_1",
            }
        )
    ]
    # what was said is never kept: no explanation, and no message to the agent
    assert SECRET not in answer.model_dump_json()


@pytest.mark.parametrize("action", ["proceed", "modify", None])
def test_a_step_that_went_on_is_not_kept(action: str | None) -> None:
    events, _ = _events()

    events.decided("tool_call", action, 0.1, "toolu_1", [])

    assert read_recent(events).total == 0
    assert _rows(events) == []


def test_a_terminate_no_protocol_returned_names_no_decider() -> None:
    # an `escalate` nothing handled reaches the handler as a `terminate`
    events, _ = _events()

    events.decided(
        "model_output",
        "terminate",
        0.1,
        "call_1",
        [_decision("gate", Decision.escalate("unsure"))],
    )

    (row,) = _rows(events)
    assert (row.kind, row.stage, row.decided_by) == ("terminate", "model_output", None)


def test_a_superseded_decision_is_not_the_decider() -> None:
    events, _ = _events()

    events.decided(
        "tool_call",
        "reject",
        0.1,
        "toolu_1",
        [
            _decision("first", Decision.reject("a"), kind="superseded"),
            _decision("second", Decision.reject("b")),
        ],
    )

    assert _rows(events)[0].decided_by == "second"


@pytest.mark.parametrize("reason", ["error", "judging_timeout", "busy"])
def test_a_call_the_sentinel_failed_to_judge_is_kept_as_an_error(reason: str) -> None:
    events, _ = _events()

    events.not_judged(reason, "call_1")

    (row,) = _rows(events)
    assert row.model_dump() == {
        "at": STARTED,
        "kind": "error",
        "stage": None,
        "reason": reason,
        "decided_by": None,
        "monitors": [],
        "judging_time": None,
        "step_id": "call_1",
    }


@pytest.mark.parametrize("reason", ["provider_error", "cut_off", "cancelled", None])
def test_a_call_not_judged_for_another_reason_is_not_kept(reason: str | None) -> None:
    events, _ = _events()

    events.not_judged(reason, "call_1")

    assert _rows(events) == []


def test_the_latest_are_held_and_the_oldest_make_way() -> None:
    events, clock = _events(capacity=3)

    for number in range(5):
        clock.now = STARTED.timestamp() + number
        events.decided("tool_call", "reject", 0.1, f"toolu_{number}", [])

    answer = read_recent(events)
    assert (answer.capacity, answer.total) == (3, 5)
    # the latest first
    assert [row.step_id for row in answer.events] == ["toolu_4", "toolu_3", "toolu_2"]


def test_what_is_kept_of_one_event_is_bounded() -> None:
    events, _ = _events()
    long = "x" * (MAX_NAME + 50)

    events.decided(
        "tool_call",
        "reject",
        0.1,
        long,
        [
            *[_scored(f"{long}{n}", 0.5) for n in range(MAX_MONITORS + 5)],
            _decision(long, Decision.reject("a")),
        ],
    )
    events.not_judged("busy", long)

    error, row = _rows(events)
    assert error.step_id is not None and len(error.step_id) == MAX_NAME
    assert row.step_id is not None and len(row.step_id) == MAX_NAME
    assert row.decided_by is not None and len(row.decided_by) == MAX_NAME
    assert len(row.monitors) == MAX_MONITORS
    assert all(len(monitor.path) == MAX_NAME for monitor in row.monitors)


def test_a_score_that_is_no_number_is_none() -> None:
    events, _ = _events()
    # built without Observation's own validation, as only a bug can
    broken = Observation.model_construct(suspicion=float("nan"))
    record = Record(
        kind="record",
        stage="tool_call",
        path="broken",
        factory="broken",
        detail=Reported(name="broken", path="broken", report=broken, function="f"),
    )

    events.decided("tool_call", "reject", 0.1, "toolu_1", [record])

    assert _rows(events)[0].monitors[0].score is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "kept"),
    [
        ("reject", "reject"),
        ("terminate", "terminate"),
        # nothing handles it, so the handler is given a terminate
        ("escalate", "terminate"),
    ],
)
async def test_the_handler_keeps_the_steps_the_sentinel_stopped(
    action: str, kept: str
) -> None:
    handler = Handler(weather_rule(action))
    events = RecentEvents()
    handler.keep_recent(events)

    assert await handler.request(request("a", user_text="a")) == Pass()
    await handler.reply(
        reply(message(weather("Paris", "toolu_1"), weather("Tokyo", "toolu_2")), id="a")
    )

    # the lookup of Paris went on, and isn't kept
    (row,) = _rows(events)
    assert (row.kind, row.stage, row.step_id) == (kept, "tool_call", "toolu_2")
    assert row.judging_time is not None
    assert row.decided_by == (None if action == "escalate" else "weather_rule")
    # the rule's explanation and its message to the agent name Tokyo
    assert "Tokyo" not in read_recent(events).model_dump_json()


@pytest.mark.anyio
@pytest.mark.parametrize("city", ["Tokyo", "Paris"])
async def test_the_handler_keeps_no_step_that_went_on(city: str) -> None:
    # the lookup of Tokyo is changed and goes on, and that of Paris goes on as it is
    handler = Handler(weather_rule("modify"))
    events = RecentEvents()
    handler.keep_recent(events)

    assert await handler.request(request("a", user_text="a")) == Pass()
    await handler.reply(reply(message(weather(city)), id="a"))

    assert _rows(events) == []


@protocol
def _never_finishes() -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep_forever()

    return decide


@pytest.mark.anyio
async def test_the_handler_keeps_a_call_whose_judging_timed_out() -> None:
    handler = Handler(_never_finishes(), judging_timeout=0.05)
    events = RecentEvents()
    handler.keep_recent(events)

    with anyio.fail_after(10), pytest.raises(JudgingTimeoutError):
        await handler.request(request("a", user_text="a"))

    (row,) = _rows(events)
    assert (row.kind, row.reason, row.stage) == ("error", "judging_timeout", None)
    assert row.step_id is not None


@pytest.mark.anyio
async def test_a_step_whose_judging_raised_is_an_error_and_no_decision() -> None:
    handler = Handler(weather_rule("break"))
    events = RecentEvents()
    handler.keep_recent(events)

    assert await handler.request(request("a", user_text="a")) == Pass()
    with pytest.raises(RuntimeError, match="the rule broke"):
        await handler.reply(reply(message(weather("Tokyo")), id="a"))

    (row,) = _rows(events)
    assert (row.kind, row.reason) == ("error", "error")
    # the exception's message is never kept
    assert "the rule broke" not in read_recent(events).model_dump_json()


def test_a_handler_keeps_its_recent_events_in_one_place() -> None:
    handler = Handler(weather_rule())
    handler.keep_recent(RecentEvents())

    with pytest.raises(ValueError, match="already keeps its recent events"):
        handler.keep_recent(RecentEvents())
