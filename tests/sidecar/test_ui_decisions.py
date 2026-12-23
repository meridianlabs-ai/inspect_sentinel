from datetime import datetime, timezone

import pytest

from inspect_sentinel.sidecar import Handler, Pass
from inspect_sentinel.sidecar._host import Stage
from inspect_sentinel.sidecar._ui_api import read_decisions
from inspect_sentinel.sidecar._ui_calls import TIME_BINS
from inspect_sentinel.sidecar._ui_decisions import DecisionCounts
from inspect_sentinel.sidecar._ui_models import StageDecisions
from tests.sidecar._traffic import (
    every_call_rule,
    message,
    reply,
    request,
    weather,
    weather_rule,
)

STARTED = datetime(2026, 12, 20, 10, 15, 7, tzinfo=timezone.utc)


def _counts(*stages: Stage) -> DecisionCounts:
    watched: tuple[Stage, ...] = stages or ("tool_call",)
    return DecisionCounts(watched, wall=lambda: STARTED.timestamp())


def _rows(counts: DecisionCounts) -> list[StageDecisions]:
    return read_decisions(counts).stages


def test_each_step_is_counted_once_under_its_action() -> None:
    counts = _counts()
    for action in ("proceed", "proceed", "modify", "reject", "terminate", None):
        counts.judged("tool_call", action, 0.02)

    (row,) = _rows(counts)

    assert row.model_dump(exclude={"judging_p50", "judging_p95"}) == {
        "stage": "tool_call",
        "steps": 6,
        "proceed": 2,
        "modify": 1,
        "reject": 1,
        "terminate": 1,
        "undecided": 1,
    }
    assert read_decisions(counts).since == STARTED


def test_the_percentiles_are_of_the_steps_judging_times() -> None:
    counts = _counts()
    for _ in range(19):
        counts.judged("tool_call", "proceed", 0.011)
    counts.judged("tool_call", "reject", 5.0)

    (row,) = _rows(counts)

    assert row.judging_p50 == pytest.approx(0.011, rel=0.26)
    assert row.judging_p95 == pytest.approx(0.011, rel=0.26)
    counts.judged("tool_call", "reject", 5.0)
    assert _rows(counts)[0].judging_p95 == pytest.approx(5.0, rel=0.26)


def test_a_stage_with_nothing_judged_has_a_row_of_zeros_and_no_times() -> None:
    (row,) = _rows(_counts())

    assert (row.steps, row.judging_p50, row.judging_p95) == (0, None, None)


def test_the_rows_are_the_watched_stages_in_the_order_a_call_reaches_them() -> None:
    counts = _counts("tool_result", "model_input", "tool_call")
    # a stage the sentinel doesn't watch has no row, and counts nothing
    counts.judged("model_output", "proceed", 0.1)

    rows = _rows(counts)

    assert [row.stage for row in rows] == ["model_input", "tool_call", "tool_result"]
    assert sum(row.steps for row in rows) == 0


def test_counting_takes_no_more_memory() -> None:
    counts = _counts("model_input", "tool_call")
    before = counts.nbytes
    for _ in range(1000):
        counts.judged("tool_call", "proceed", 0.3)

    assert counts.nbytes == before == 2 * TIME_BINS * 8


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "counted"),
    [
        ("reject", "reject"),
        ("modify", "modify"),
        ("terminate", "terminate"),
        # nothing handles it, so the handler is given a terminate
        ("escalate", "terminate"),
    ],
)
async def test_the_handler_counts_what_the_sentinel_decided_of_each_step(
    action: str, counted: str
) -> None:
    handler = Handler(weather_rule(action))
    counts = DecisionCounts(handler.watched_stages)
    handler.count_decisions(counts)

    assert await handler.request(request("a", user_text="a")) == Pass()
    await handler.reply(
        reply(message(weather("Paris", "toolu_1"), weather("Tokyo", "toolu_2")), id="a")
    )

    # the rule watches tool calls only, and judged the two of the reply
    (row,) = _rows(counts)
    expected = {"proceed": 1, "modify": 0, "reject": 0, "terminate": 0}
    expected[counted] += 1
    assert row.stage == "tool_call"
    assert row.steps == 2
    assert row.model_dump(include=set(expected)) == expected
    assert row.judging_p50 is not None


@pytest.mark.anyio
async def test_a_step_whose_judging_raised_is_not_counted() -> None:
    handler = Handler(weather_rule("break"))
    counts = DecisionCounts(handler.watched_stages)
    handler.count_decisions(counts)

    assert await handler.request(request("a", user_text="a")) == Pass()
    with pytest.raises(RuntimeError, match="the rule broke"):
        await handler.reply(reply(message(weather("Tokyo")), id="a"))

    assert _rows(counts)[0].steps == 0


def test_a_handler_counts_its_decisions_in_one_place() -> None:
    handler = Handler(every_call_rule())
    handler.count_decisions(DecisionCounts(handler.watched_stages))

    with pytest.raises(ValueError, match="already counts its decisions"):
        handler.count_decisions(DecisionCounts(handler.watched_stages))
