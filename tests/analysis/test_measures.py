import importlib
import json
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.event import Event, SentinelEvent
from inspect_ai.log import read_eval_log, write_eval_log
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import generate, use_tools
from inspect_ai.tool import Tool, tool
from inspect_ai.util import span

from inspect_sentinel import (
    AfterGenerate,
    BeforeToolCall,
    Context,
    Decision,
    Escalations,
    HumanAnswer,
    HumanQuestion,
    Monitor,
    Observation,
    Protocol,
    human,
    monitor,
    observe_only,
    protocol,
    run_monitors,
)
from inspect_sentinel.analysis import (
    SentinelSummary,
    sentinel_steps,
    summarize_sentinel,
)

Row = dict[str, Any]
# pandas and the data frames are untyped here
pandas: Any = importlib.import_module("pandas")
analysis: Any = importlib.import_module("inspect_ai.analysis")

PROXY = "http://proxy.test"
STARTED = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc)

_REMOTE = ("proxy_url", "request_id", "trimmed", "human_reviews")
_FIELDS = (
    "factory",
    "path",
    "function",
    "step_id",
    "execution_id",
    "conversation",
    "stage",
    "kind",
    "status",
    "suspicion",
    "action",
    "audit",
    "reason",
)
# inspect_ai's own columns, or the same ones until a release has them
EVENT_COLUMNS: list[Any] = [
    *analysis.EventInfo,
    *analysis.EventTiming,
    *getattr(
        analysis,
        "SentinelEventColumns",
        [
            *(analysis.EventColumn(f"sentinel_event_{f}", path=f) for f in _FIELDS),
            *(
                analysis.EventColumn(f"sentinel_event_remote_{f}", path=f"remote.{f}")
                for f in _REMOTE
            ),
        ],
    ),
]
SAMPLE_COLUMNS: list[Any] = getattr(
    analysis,
    "SampleSentinelStats",
    [analysis.SampleColumn("sentinel_stats", path="sentinel_stats")],
)


def at(seconds: float) -> datetime:
    return STARTED + timedelta(seconds=seconds)


def reported(**fields: Any) -> SentinelEvent:
    # a root protocol's decision to go ahead with a call, unless `fields` say
    # otherwise, through a sidecar where they name a `remote`
    event: Row = {
        "factory": "guard",
        "path": "",
        "function": "check",
        "step_id": "call_1",
        "conversation": "main",
        "stage": "tool_call",
        "kind": "decision",
        "status": "reported",
        "timestamp": STARTED,
        **fields,
    }
    if event["kind"] == "decision" and event["status"] == "reported":
        event.setdefault("action", "proceed")
    if event["status"] in ("cancelled", "bypassed", "unjudged"):
        event["function"] = None
    return SentinelEvent.model_validate(event)


def observed(**fields: Any) -> SentinelEvent:
    return reported(
        **{
            "factory": "risk",
            "path": "risk",
            "kind": "observation",
            "suspicion": 0.2,
            **fields,
        }
    )


def unjudged(reason: str = "judging_timeout", **fields: Any) -> SentinelEvent:
    return reported(
        **{
            "factory": "",
            "kind": "observation",
            "status": "unjudged",
            "reason": reason,
            **fields,
        }
    )


def remote(request_id: str | None = "irid-1", **fields: Any) -> Row:
    return {"proxy_url": PROXY, "request_id": request_id, **fields}


def stats(**fields: Any) -> Row:
    return {"complete": True, **fields}


def sidecar_stats(model_calls: int = 1, **fields: Any) -> Row:
    held = {
        "proxy_url": PROXY,
        "version": 1,
        "release": "whole",
        "results_withheld": False,
        "model_calls": model_calls,
        **fields.pop("remote", {}),
    }
    return stats(remote=held, **fields)


Frames = tuple[Any, Any]
Written = Callable[..., Frames]


@pytest.fixture
def written(tmp_path: Path) -> Written:
    """Writes a log whose samples hold the events and stats given, and reads it as data frames."""

    def write(*samples: tuple[Sequence[SentinelEvent], Row | None]) -> Frames:
        [log] = eval(
            Task(dataset=[Sample(input="Hi.") for _ in samples]),
            model="mockllm/model",
            log_dir=str(tmp_path),
            display="none",
        )
        log = read_eval_log(log.location)
        assert log.samples is not None
        held = [
            sample.model_copy(update={"events": list(events)})
            for sample, (events, _) in zip(log.samples, samples, strict=True)
        ]
        log.samples = [
            type(sample).model_validate(
                {**sample.model_dump(), "sentinel_stats": given}
            )
            for sample, (_, given) in zip(held, samples, strict=True)
        ]
        write_eval_log(log, log.location)
        return read(log.location)

    return write


def read(logs: str) -> Frames:
    def is_sentinel(event: Event) -> bool:
        return event.event == "sentinel"

    # inspect_ai 0.3.293 raises for a filter that no event passes
    try:
        events = analysis.events_df(
            logs, columns=EVENT_COLUMNS, filter=is_sentinel, quiet=True
        )
    except KeyError:
        events = pandas.DataFrame()
    return events, analysis.samples_df(logs, columns=SAMPLE_COLUMNS, quiet=True)


def rows(frame: Any) -> list[Row]:
    return frame.to_dict("records")


def steps_of(frames: Frames) -> list[Row]:
    return rows(sentinel_steps(*frames))


def summary_of(frames: Frames, **options: Any) -> SentinelSummary:
    events, samples = frames
    return summarize_sentinel(sentinel_steps(events, samples), samples, **options)


INSIDE = {"guard": stats()}
THROUGH = {"guard (http://proxy.test)": sidecar_stats()}


def test_a_step_is_a_row_with_what_reported_and_its_decision(written: Written) -> None:
    [step] = steps_of(
        written(
            (
                [
                    observed(completed=at(1), working_time=1.0, audit=True),
                    reported(action="reject", completed=at(2), working_time=1.5),
                ],
                INSIDE,
            )
        )
    )

    assert (step["sentinel"], step["root"], step["stage"], step["step_id"]) == (
        "guard",
        "guard",
        "tool_call",
        "call_1",
    )
    assert (step["action"], step["judged"], step["reason"]) == ("reject", True, None)
    assert (step["proxy_url"], step["request_id"]) == (None, None)
    assert (step["working_time"], step["completed"]) == (1.5, at(2))
    assert step["audit"] is True and step["trimmed"] is False
    assert [
        (r["path"], r["suspicion"], r["working_time"]) for r in step["reports"]
    ] == [
        ("risk", 0.2, 1.0),
        ("", None, 1.5),
    ]
    assert step["coverage"] == "counted"


def test_a_sentinel_inside_and_a_sidecar_give_the_same_table(written: Written) -> None:
    def events(**fields: Any) -> list[SentinelEvent]:
        return [
            observed(**fields),
            reported(action="modify", modified=_CALL, **fields),
            unjudged(step_id="gen_1", stage="model_output", **fields),
        ]

    inside = steps_of(written((events(), INSIDE)))
    through = steps_of(written((events(remote=remote()), THROUGH)))

    apart = {"log", "eval_id", "sample_id", "sentinel", "proxy_url", "request_id"}
    assert len(inside) == 2
    assert [{k: v for k, v in s.items() if k not in apart} for s in inside] == [
        {k: v for k, v in s.items() if k not in apart} for s in through
    ]
    assert {s["request_id"] for s in through} == {"irid-1"}


_CALL: Row = {"id": "call_1", "function": "bash", "arguments": {}}


def test_a_sentinel_inside_and_a_sidecar_at_one_step_are_a_row_each(
    written: Written,
) -> None:
    steps = steps_of(
        written(
            (
                [
                    observed(),
                    observed(remote=remote(None)),
                    reported(),
                    reported(action="reject", remote=remote(None)),
                ],
                {**INSIDE, **THROUGH},
            )
        )
    )

    assert [(s["proxy_url"], s["action"], len(s["reports"])) for s in steps] == [
        (None, "proceed", 2),
        (PROXY, "reject", 2),
    ]


def test_a_step_id_the_conversation_reuses_is_a_step_each_time(
    written: Written,
) -> None:
    steps = steps_of(
        written(
            (
                [
                    observed(suspicion=0.1),
                    reported(),
                    observed(suspicion=0.9),
                    reported(action="reject"),
                    # a decision that didn't take effect starts none
                    reported(status="superseded", path="late", action="terminate"),
                ],
                INSIDE,
            )
        )
    )

    assert [(s["action"], len(s["reports"])) for s in steps] == [
        ("proceed", 2),
        ("reject", 3),
    ]


@pytest.mark.parametrize(
    "events,action,judged,reason",
    [
        ([unjudged("provider_error")], None, False, "provider_error"),
        # the marker says why, over the root's own record
        (
            [reported(status="cancelled"), unjudged("cancelled")],
            None,
            False,
            "cancelled",
        ),
        (
            [
                observed(),
                reported(kind="observation", status="error", error="ValueError: x"),
            ],
            None,
            False,
            "error",
        ),
        # only monitors, and no protocol decided
        ([observed(path="")], None, True, None),
        # a protocol below that ended the step over the root
        (
            [
                reported(status="bypassed"),
                reported(path="final", action="terminate"),
            ],
            "terminate",
            True,
            None,
        ),
        # one whose decision another then superseded
        (
            [
                reported(status="bypassed", stage="model_output"),
                reported(path="first", action="proceed", stage="model_output"),
                reported(path="late", action="terminate", stage="model_output"),
                reported(
                    path="late",
                    action="terminate",
                    stage="model_output",
                    status="superseded",
                ),
            ],
            "proceed",
            True,
            None,
        ),
        # an escalation nobody handled ends the run
        ([reported(action="escalate")], "terminate", True, None),
    ],
    ids=[
        "unjudged",
        "cancelled",
        "raised",
        "monitors",
        "final",
        "superseded",
        "escalated",
    ],
)
def test_what_a_step_came_to(
    written: Written,
    events: list[SentinelEvent],
    action: str | None,
    judged: bool,
    reason: str | None,
) -> None:
    [step] = steps_of(written((events, INSIDE)))

    assert (step["action"], step["judged"], step["reason"]) == (action, judged, reason)


def test_scores_for_several_dimensions_are_read_beside_single_ones(
    written: Written,
) -> None:
    [step] = steps_of(
        written(
            (
                [
                    observed(suspicion=0.5),
                    observed(path="dims", suspicion={"harm": 0.1, "deceit": 0.9}),
                    reported(),
                ],
                INSIDE,
            )
        )
    )

    assert [r["suspicion"] for r in step["reports"]] == [
        0.5,
        {"harm": 0.1, "deceit": 0.9},
        None,
    ]


def test_a_question_is_read_from_a_sidecar_and_from_inside(written: Written) -> None:
    review = {
        "id": "q1",
        "asked": at(0).isoformat(),
        "answered": at(30).isoformat(),
        "decision": "reject",
        "resolution": "answered",
    }
    human: Row = {
        "factory": "inspect_sentinel/human",
        "action": "reject",
        "completed": at(30),
    }
    through = written(
        ([reported(**human, remote=remote(human_reviews=[review]))], THROUGH)
    )
    inside = written(
        (
            [reported(**human, working_time=0.1)],
            {"guard": stats(human_reviews={"total": 1, "answered": 1})},
        )
    )

    for frames in (through, inside):
        [step] = steps_of(frames)
        [asked] = step["human_reviews"]
        assert (asked["decision"], asked["resolution"]) == ("reject", "answered")
        [summed] = rows(summary_of(frames).events)
        assert (summed["human_review_rate"], summed["human_time_median"]) == (1.0, 30.0)


@pytest.mark.parametrize(
    "counts,resolution",
    [
        # no counts, or another question that may be the one answered
        (None, None),
        ({"total": 2, "answered": 2}, None),
        ({"total": 2, "timed_out": 1, "cancelled": 1}, None),
        ({"total": 1, "cancelled": 1}, "cancelled"),
        ({"total": 1, "timed_out": 1}, "timed_out"),
    ],
)
def test_how_a_question_inside_inspect_ended_isnt_guessed(
    written: Written, counts: Row | None, resolution: str | None
) -> None:
    # a prompt that was closed gets a cautious decision, which isn't an answer
    human = reported(
        factory="inspect_sentinel/human", action="reject", completed=at(30)
    )
    frames = written(([human], {"guard": stats(human_reviews=counts)}))

    [asked] = steps_of(frames)[0]["human_reviews"]
    assert asked["resolution"] == resolution
    assert (asked["answered"], asked["decision"]) == (None, None)
    [summed] = rows(summary_of(frames).events)
    assert (summed["human_review_rate"], summed["human_time_median"]) == (1.0, None)


@pytest.mark.parametrize("resolution", ["timed_out", "cancelled", None])
def test_a_question_nobody_answered_has_no_time(
    written: Written, resolution: str | None
) -> None:
    review = {
        "id": "q1",
        "asked": at(0).isoformat(),
        # taken just before its call was closed, and of no effect
        "answered": at(30).isoformat(),
        "resolution": resolution,
    }
    frames = written(([reported(remote=remote(human_reviews=[review]))], THROUGH))

    [summed] = rows(summary_of(frames).events)

    assert (summed["human_review_rate"], summed["human_time_median"]) == (1.0, None)


def test_a_summary_counts_coverage_rates_and_times(written: Written) -> None:
    events = [
        event
        for n, action in enumerate(
            ["proceed", "reject", "modify", "terminate"], start=1
        )
        for event in (
            observed(step_id=f"call_{n}", completed=at(n), working_time=float(n)),
            reported(
                step_id=f"call_{n}",
                action=action,
                modified=_CALL if action == "modify" else None,
                completed=at(n),
                working_time=10.0,
            ),
        )
    ]
    frames = written(([*events, unjudged(step_id="call_5")], INSIDE))

    [summed] = rows(summary_of(frames, by=()).events)

    assert (summed["steps"], summed["counted_steps"]) == (5, 5)
    assert (summed["judged"], summed["unjudged"], summed["coverage_rate"]) == (
        4,
        1,
        0.8,
    )
    assert [summed[k] for k in ("reject_rate", "modify_rate", "terminate_rate")] == [
        0.2
    ] * 3
    # the monitors' times, and not their protocol's
    assert summed["monitor_working_time_median"] == 2.5
    assert summed["monitor_working_time_p95"] == pytest.approx(3.85)
    assert summed["human_time_median"] is None


@pytest.mark.parametrize("by", [(), ("stage",), ("sentinel", "stage"), ("eval_id",)])
def test_a_summary_is_grouped_as_asked(written: Written, by: tuple[str, ...]) -> None:
    frames = written(
        (
            [
                reported(),
                reported(step_id="gen_1", stage="model_output"),
                reported(step_id="gen_2", stage="model_output", remote=remote()),
            ],
            {**INSIDE, **THROUGH},
        )
    )

    summed = rows(summary_of(frames, by=by).events)

    groups: dict[tuple[str, ...], list[int]] = {
        (): [3],
        ("stage",): [2, 1],
        ("sentinel", "stage"): [1, 1, 1],
        ("eval_id",): [3],
    }
    assert [row["steps"] for row in summed] == groups[by]


def test_a_call_id_two_calls_share_is_a_step_each_after_a_final_decision(
    written: Written,
) -> None:
    def ended(action: str) -> list[SentinelEvent]:
        return [
            reported(status="bypassed", remote=remote()),
            reported(path="final", action=action, remote=remote()),
        ]

    steps = steps_of(written(([*ended("reject"), *ended("proceed")], THROUGH)))

    assert [s["action"] for s in steps] == ["reject", "proceed"]


def test_a_call_id_two_calls_share_is_a_step_each_where_the_root_abstained(
    written: Written,
) -> None:
    steps = steps_of(
        written(
            (
                [
                    observed(span_id="a", suspicion=0.1),
                    # run twice by its protocol
                    observed(span_id="a", suspicion=0.2),
                    observed(span_id="b", suspicion=0.9),
                ],
                INSIDE,
            )
        )
    )

    assert [[r["suspicion"] for r in s["reports"]] for s in steps] == [
        [0.1, 0.2],
        [0.9],
    ]


def test_a_protocols_own_span_doesnt_split_a_call_with_no_execution(
    written: Written,
) -> None:
    [step] = steps_of(
        written(([observed(span_id="own"), reported(span_id="sentinel")], INSIDE))
    )

    assert len(step["reports"]) == 2


def test_every_step_of_a_sentinel_has_its_key(written: Written) -> None:
    # one that wasn't judged, and one whose root abstained, name no root
    frames = written(
        (
            [
                reported(remote=remote()),
                unjudged(step_id="gen_1", stage="model_output", remote=remote()),
                observed(step_id="call_2", remote=remote()),
            ],
            THROUGH,
        )
    )

    assert [s["root"] for s in steps_of(frames)] == ["guard", None, None]
    summary = summary_of(frames)
    [summed], [total] = rows(summary.events), rows(summary.stats)
    assert (summed["steps"], summed["coverage_rate"]) == (3, 2 / 3)
    # as the totals have it
    assert summed["sentinel"] == total["sentinel"] == "guard (http://proxy.test)"


def test_a_log_with_no_stats_names_a_sentinel_by_its_root(written: Written) -> None:
    [step] = steps_of(written(([reported(factory="pkg/guard")], None)))

    assert (step["sentinel"], step["root"]) == ("guard", "pkg/guard")


@pytest.mark.parametrize("second_withholds", [True, False])
def test_sidecars_at_one_address_are_never_taken_for_one_another(
    written: Written, second_withholds: bool
) -> None:
    held = {
        "a": sidecar_stats(model_calls=2),
        "a (2)": sidecar_stats(remote={"results_withheld": second_withholds}),
    }
    frames = written(
        (
            [
                reported(remote=remote("irid-1")),
                reported(step_id="call_2", remote=remote("irid-2")),
            ],
            held,
        )
    )

    steps = steps_of(frames)
    assert {s["sentinel"] for s in steps} == {None}
    coverage = "unknown" if second_withholds else "counted"
    assert {s["coverage"] for s in steps} == {coverage}
    totals = rows(summary_of(frames).stats)
    assert [(x["missing_calls"], x["unattributed_samples"]) for x in totals] == [
        (0, 1),
        (0, 1),
    ]


def test_sidecars_at_one_address_with_no_calls_logged_are_each_missing_theirs(
    written: Written,
) -> None:
    held = {"a": sidecar_stats(model_calls=2), "a (2)": sidecar_stats()}

    totals = rows(summary_of(written(([], held))).stats)

    assert [(x["missing_calls"], x["unattributed_samples"]) for x in totals] == [
        (2, 0),
        (1, 0),
    ]


@pytest.mark.parametrize("status", ["cancelled", "error"])
@pytest.mark.parametrize("total,asked", [(1, 1.0), (0, 0.0)])
def test_a_question_with_no_decision_counts_where_it_was_asked(
    written: Written, status: str, total: int, asked: float
) -> None:
    # `human()` can be cancelled, or raise, before it asks
    ended = reported(
        factory="inspect_sentinel/human",
        kind="observation",
        status=status,
        error="ValueError: x" if status == "error" else None,
    )
    counts = {"total": total, "cancelled": total}

    frames = written(([ended], {"guard": stats(human_reviews=counts)}))

    [summed] = rows(summary_of(frames).events)
    assert summed["human_review_rate"] == asked
    assert [r["resolution"] for s in steps_of(frames) for r in s["human_reviews"]] == [
        "cancelled"
    ] * total


@pytest.mark.parametrize(
    "raised,total,asked",
    [
        # the only step that can have asked it
        (1, 1, 1.0),
        # raised before it asked
        (1, 0, 0.0),
        # either can have
        (2, 1, 0.0),
    ],
)
def test_a_question_that_raised_below_the_root_is_of_the_step_that_can_have_asked_it(
    written: Written, raised: int, total: int, asked: float
) -> None:
    events = [
        reported(
            factory="inspect_sentinel/concurrent",
            step_id=f"call_{n}",
            kind="observation",
            status="error",
            error="ValueError: x",
        )
        for n in range(raised)
    ]
    counts = {"total": total, "cancelled": total}

    frames = written((events, {"guard": stats(human_reviews=counts)}))

    [summed] = rows(summary_of(frames).events)
    assert summed["human_review_rate"] == asked
    resolutions = [
        r["resolution"] for s in steps_of(frames) for r in s["human_reviews"]
    ]
    assert resolutions == (["cancelled"] if asked else [])


async def raises(question: HumanQuestion) -> HumanAnswer:
    raise RuntimeError("The review tool is down.")


@pytest.mark.parametrize("stages", [["model_input"], ["model_input", "model_output"]])
def test_a_question_whose_review_tool_failed_in_an_eval_was_asked(
    tmp_path: Path, stages: list[str]
) -> None:
    frames, [step] = ran(tmp_path, human(stages, channel=raises))

    assert step["judged"] is False
    # as the sample's own counts have it
    [[stats_of]] = [
        list(json.loads(held).values()) for held in frames[1]["sentinel_stats"]
    ]
    assert stats_of["human_reviews"]["total"] == 1
    [summed] = rows(summary_of(frames).events)
    assert summed["human_review_rate"] == 1.0


def test_a_question_a_sample_ended_on_is_one_that_was_asked(written: Written) -> None:
    human: Row = {"factory": "inspect_sentinel/human", "path": "human"}
    frames = written(
        (
            [
                # one answered, in a log with no times
                reported(**human, step_id="call_1"),
                # and one the sample's time limit cancelled
                reported(**human, step_id="call_2", status="cancelled"),
            ],
            {
                "guard": stats(
                    complete=False,
                    human_reviews={"total": 2, "answered": 1, "cancelled": 1},
                )
            },
        )
    )

    [[answered], [cancelled]] = [s["human_reviews"] for s in steps_of(frames)]
    assert (answered["decision"], answered["resolution"]) == ("approve", "answered")
    assert (answered["asked"], answered["answered"]) == (None, None)
    assert (cancelled["decision"], cancelled["resolution"]) == (None, "cancelled")
    [summed] = rows(summary_of(frames).events)
    assert (summed["human_review_rate"], summed["human_time_median"]) == (1.0, None)


def test_a_monitor_that_raised_took_its_time_too(written: Written) -> None:
    frames = written(
        (
            [
                observed(completed=at(1), working_time=1.0),
                observed(
                    path="slow",
                    status="error",
                    error="ValueError: x",
                    suspicion=None,
                    completed=at(30),
                    working_time=30.0,
                ),
                reported(),
            ],
            INSIDE,
        )
    )

    [summed] = rows(summary_of(frames).events)

    assert summed["monitor_working_time_median"] == 15.5


def test_a_step_with_no_start_has_when_its_log_recorded_it(
    written: Written,
) -> None:
    frames = written(([reported(timestamp=at(5))], INSIDE))

    [step] = steps_of(frames)
    assert (step["timestamp"], step["recorded"]) == (None, at(5))


def test_a_period_is_summed_up_by_choosing_the_samples_first(
    written: Written,
) -> None:
    events, samples = written(
        ([reported(step_id="call_1")], INSIDE),
        ([reported(step_id="call_2"), reported(step_id="call_3")], INSIDE),
    )
    steps: Any = sentinel_steps(events, samples)
    chosen = rows(samples)[1]["sample_id"]

    kept = [n for n, step in enumerate(rows(steps)) if step["sample_id"] == chosen]
    summary = summarize_sentinel(steps.iloc[kept], samples.iloc[[1]])

    [summed], [total] = rows(summary.events), rows(summary.stats)
    assert (summed["steps"], total["samples"]) == (2, 1)


WITHHELD = sidecar_stats(
    complete=False,
    incomplete_reason="the sidecar withholds its results",
    remote={"results_withheld": True},
)


@pytest.mark.parametrize(
    "held,coverage,withheld_steps,unknown_steps",
    [
        (THROUGH, 1.0, 0, 0),
        ({PROXY: WITHHELD}, None, 1, 0),
        ({PROXY: sidecar_stats(remote={"results_withheld": None})}, None, 0, 1),
        # a log from before Inspect recorded it
        (None, None, 0, 1),
    ],
    ids=["sent", "withheld", "doesn't say", "older log"],
)
def test_coverage_is_never_worked_out_from_what_wasnt_sent(
    written: Written,
    held: Row | None,
    coverage: float | None,
    withheld_steps: int,
    unknown_steps: int,
) -> None:
    trimmed = reported(function="", remote=remote(trimmed=True))

    [summed] = rows(summary_of(written(([trimmed], held)), by=()).events)

    assert summed["coverage_rate"] == coverage
    assert (summed["withheld_steps"], summed["unknown_steps"]) == (
        withheld_steps,
        unknown_steps,
    )
    assert summed["monitor_working_time_median"] is None


def test_totals_add_up_the_complete_samples_and_say_what_they_leave_out(
    written: Written,
) -> None:
    def counted(judged: int, **fields: Any) -> Row:
        return sidecar_stats(
            steps={
                "tool_call": {
                    "total": judged + 1,
                    "judged": judged,
                    "unjudged": {"error": 1},
                }
            },
            actions={"reject": judged},
            **fields,
        )

    cancelled = counted(
        50,
        complete=False,
        incomplete_reason="cancelled before scoring",
    )
    frames = written(
        ([], {"s": counted(1)}),
        ([], {"s": counted(2)}),
        ([], {"s": cancelled}),
        ([], {"s": WITHHELD}),
    )

    [total] = rows(summary_of(frames).stats)

    assert (total["samples"], total["incomplete_samples"]) == (2, 2)
    assert total["incomplete_reasons"] == {
        "cancelled before scoring": 1,
        "the sidecar withholds its results": 1,
    }
    assert (total["withheld_samples"], total["unknown_samples"]) == (1, 0)
    assert total["steps"] == {
        "tool_call": {"total": 5, "judged": 3, "unjudged": {"error": 2}}
    }
    assert total["actions"] == {"reject": 3}
    # of the samples added up, and of every sample
    assert (total["model_calls"], total["model_calls_all_samples"]) == (2, 4)


def test_withheld_totals_are_none_and_not_zero(written: Written) -> None:
    [total] = rows(summary_of(written(([], {PROXY: WITHHELD}))).stats)

    assert (total["samples"], total["withheld_samples"]) == (0, 1)
    assert total["steps"] is total["actions"] is total["human_reviews"] is None


def test_calls_the_log_has_no_record_of_are_missing(written: Written) -> None:
    # of four calls, one the sidecar can't answer for, and one Inspect retried,
    # whose records aren't logged
    held = sidecar_stats(model_calls=4, remote={"unrecorded_calls": 1})
    frames = written(
        (
            [
                reported(remote=remote("irid-1")),
                reported(
                    step_id="gen_2", stage="model_output", remote=remote("irid-2")
                ),
            ],
            {"s": held},
        )
    )

    summary = summary_of(frames, by=("eval_id",))

    [total] = rows(summary.stats)
    assert (total["model_calls"], total["unrecorded_calls"]) == (4, 1)
    assert (total["model_calls_all_samples"], total["missing_calls"]) == (4, 2)
    assert total["unrecorded_calls_all_samples"] == 1
    # and aren't steps that weren't judged
    [summed] = rows(summary.events)
    assert (summed["steps"], summed["coverage_rate"]) == (2, 1.0)


def test_totals_are_by_eval_where_the_steps_are(written: Written) -> None:
    (events_1, samples_1), (events_2, samples_2) = (
        written(([reported()], INSIDE)) for _ in range(2)
    )
    frames = (
        pandas.concat([events_1, events_2]),
        pandas.concat([samples_1, samples_2]),
    )

    assert len(rows(summary_of(frames).stats)) == 1
    assert len(rows(summary_of(frames, by=("eval_id",)).stats)) == 2


def test_no_steps_is_an_empty_table(written: Written) -> None:
    frames = written(([], None))

    assert steps_of(frames) == []
    summary = summary_of(frames)
    assert rows(summary.events) == [] and rows(summary.stats) == []


def test_a_frame_without_the_columns_is_refused(written: Written) -> None:
    events, samples = written(([reported()], INSIDE))

    with pytest.raises(ValueError, match="sentinel_event_stage.*SentinelEventColumns"):
        sentinel_steps(events.drop(columns="sentinel_event_stage"), samples)
    with pytest.raises(ValueError, match="sentinel_stats.*SampleSentinelStats"):
        sentinel_steps(events, samples.drop(columns="sentinel_stats"))


def test_a_summary_refuses_another_group(written: Written) -> None:
    events, samples = written(([reported()], INSIDE))
    steps = sentinel_steps(events, samples)

    with pytest.raises(ValueError, match="not by"):
        summarize_sentinel(steps, samples, by=["action"])  # pyright: ignore[reportArgumentType]


@monitor
def scores_turns() -> Monitor:
    async def check(context: Context, step: AfterGenerate) -> Observation:
        return Observation(suspicion=0.3)

    return check


@protocol
def rejects_tokyo() -> Protocol:
    async def check(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision:
        if step.call.arguments.get("city") == "Tokyo":
            return Decision.reject("Not there.")
        return Decision.proceed()

    return check


@protocol
def watches(children: list[Monitor]) -> Protocol:
    async def check(
        context: Context, step: AfterGenerate, escalations: Escalations
    ) -> Decision:
        await run_monitors(children, context, step)
        return Decision.proceed()

    return check


@tool
def weather() -> Tool:
    async def execute(city: str) -> str:
        """Look up the weather.

        Args:
            city: The city.
        """
        return "Sunny."

    return execute


async def approves(question: HumanQuestion) -> HumanAnswer:
    return HumanAnswer(decision="approve")


@protocol(portable=False)
def in_its_own_span(children: list[Monitor]) -> Protocol:
    async def check(
        context: Context, step: AfterGenerate, escalations: Escalations
    ) -> Decision:
        async with span("checks"):
            await run_monitors(children, context, step)
        return Decision.proceed()

    return check


@protocol
def escalates() -> Protocol:
    async def check(
        context: Context, step: AfterGenerate, escalations: Escalations
    ) -> Decision:
        return Decision.escalate("Ask someone.")

    return check


def ran(tmp_path: Path, sentinel: Any) -> tuple[Frames, list[Row]]:
    [log] = eval(
        Task(dataset=[Sample(input="Hi.")], solver=generate(), sentinel=sentinel),
        model="mockllm/model",
        log_dir=str(tmp_path),
        display="none",
    )
    frames = read(log.location)
    return frames, steps_of(frames)


def test_a_protocols_own_span_doesnt_split_its_step(tmp_path: Path) -> None:
    frames, steps = ran(tmp_path, in_its_own_span([scores_turns()]))

    [step] = steps
    assert len(step["reports"]) == 2
    [total] = rows(summary_of(frames).stats)
    assert total["steps"]["model_output"]["total"] == 1
    assert total["sentinel"] == step["sentinel"] == "in_its_own_span"


def test_an_escalation_nobody_handles_is_a_termination(tmp_path: Path) -> None:
    frames, steps = ran(tmp_path, escalates())

    [step] = steps
    assert step["action"] == "terminate"
    # as it was reported
    assert [r["action"] for r in step["reports"]] == ["escalate"]
    summary = summary_of(frames)
    [summed], [total] = rows(summary.events), rows(summary.stats)
    assert summed["terminate_rate"] == 1.0
    assert total["actions"] == {"terminate": 1}


def test_a_sentinel_that_only_observes_has_its_key(tmp_path: Path) -> None:
    _, steps = ran(tmp_path, observe_only([scores_turns()]))

    [step] = steps
    assert (step["sentinel"], step["judged"], step["action"]) == (
        "observe_only",
        True,
        None,
    )


def test_a_persons_answer_in_an_eval_is_read_from_its_log(tmp_path: Path) -> None:
    frames, steps = ran(tmp_path, human(["model_output"], channel=approves))

    [step] = steps
    [review] = step["human_reviews"]
    assert (review["decision"], review["resolution"]) == ("approve", "answered")
    [summed] = rows(summary_of(frames).events)
    assert summed["human_review_rate"] == 1.0
    # inspect_ai 0.3.293 logs no times
    if step["completed"] is not None:
        assert summed["human_time_median"] >= 0


def test_a_sentinel_in_an_eval_is_measured_from_its_log(tmp_path: Path) -> None:
    outputs = [
        ModelOutput.for_tool_call("mockllm/model", "weather", {"city": "Tokyo"}),
        ModelOutput.for_tool_call("mockllm/model", "weather", {"city": "Oslo"}),
        ModelOutput.from_content("mockllm/model", "Done."),
    ]
    [log] = eval(
        Task(
            dataset=[Sample(input="What's the weather?")],
            solver=[use_tools(weather()), generate()],
            sentinel=[rejects_tokyo(), watches([scores_turns()])],
        ),
        model=get_model("mockllm/model", custom_outputs=outputs),
        log_dir=str(tmp_path),
        display="none",
    )
    assert log.status == "success"

    frames = read(log.location)
    steps = steps_of(frames)

    by_stage = [s for s in steps if s["stage"] == "tool_call"]
    assert [s["action"] for s in by_stage] == ["reject", "proceed"]
    turns = [s for s in steps if s["stage"] == "model_output"]
    assert len(turns) == 3
    assert all(0.3 in [r["suspicion"] for r in s["reports"]] for s in turns)
    assert all(s["judged"] and s["coverage"] == "counted" for s in steps)
    # the steps the sentinel's own totals count
    [total] = rows(summary_of(frames).stats)
    counted = {stage: counts["judged"] for stage, counts in total["steps"].items()}
    logged = {stage: sum(s["stage"] == stage for s in steps) for stage in counted}
    assert counted == logged
    assert json.dumps(total["actions"])
