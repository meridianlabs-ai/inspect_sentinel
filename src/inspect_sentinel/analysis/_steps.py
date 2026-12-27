from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from ._frames import (
    pandas,
    parsed,
    proxy_of,
    records,
    sample_key,
    sample_stats,
    withheld,
)

if TYPE_CHECKING:
    from pandas import DataFrame  # pyright: ignore[reportMissingTypeStubs]

_PREFIX = "sentinel_event_"
_EVENTS = "`events_df(logs, columns=EventInfo + EventTiming + SentinelEventColumns)`"
_SAMPLES = "`samples_df(logs, columns=SampleSentinelStats)`"
# the registered name of `human()`, which no other factory may take
_HUMAN = "inspect_sentinel/human"

_REVIEW = ("id", "asked", "answered", "decision", "resolution", "reason")

_COLUMNS = [
    "log",
    "eval_id",
    "sample_id",
    "sentinel",
    "root",
    "proxy_url",
    "request_id",
    "conversation",
    "step_id",
    "execution_id",
    "stage",
    "reports",
    "action",
    "judged",
    "reason",
    "audit",
    "trimmed",
    "timestamp",
    "completed",
    "working_time",
    "recorded",
    "human_reviews",
    "coverage",
]


def sentinel_steps(events: DataFrame, samples: DataFrame) -> DataFrame:
    """The steps sentinels saw, a row for each step at each stage.

    At the model stages a row is one generate, and at the tool stages one tool call, for a sentinel inside Inspect and for a sidecar alike. A step's events are grouped as Inspect's log viewer groups them, and a sentinel inside Inspect and a sidecar that saw the same step are a row each.

    A row's `step_id` is the id its events name, not the key replay gives the step (`inspect_sentinel.scout`'s `replay_step_id`), so rows don't join Scout's results on `step_id`. They join by sample, `sample_id` with a result's `transcript_id` and `eval_id` with its `transcript_source_id`, and within a sample on `stage` and, with `as_reader()`'s results, on `conversation`. A replay can put a tool call in another conversation, the one whose model call proposed it, where a row has the one where the sentinel checked it. These keys name a group of steps, not one step, so add up each side by them before merging.

    Args:
        events: The logs' sentinel events, as `events_df(logs, columns=EventInfo + EventTiming + SentinelEventColumns, filter=lambda e: e.event == "sentinel")` reads them, in the order it gives. Events of other types are left out.
        samples: The logs' samples, as `samples_df(logs, columns=SampleSentinelStats)` reads them. They say whether what isn't in the log was withheld.

    Returns:
        A pandas `DataFrame` with the columns `log`, `eval_id`, `sample_id`, `sentinel` (its key in the sample's `sentinel_stats`, or, where the sample has none, its root's name; `None` where several sidecars at one address leave it unknown), `root` (the root's factory, `None` where it wasn't recorded), `proxy_url` and `request_id` (the proxy's address and the call's `x-irid`, `None` inside Inspect), `conversation`, `step_id`, `execution_id`, `stage`, `reports` (a list of what each monitor and protocol reported: its `path`, `factory`, `function`, `kind`, `status`, `action`, `suspicion` and `working_time`; a function that returned None after calling endpoints with `Host.fetch` is listed with status `abstained`, which is neither a report nor an error), `action` (what the step came to: the decision that took effect, an escalation nobody handled as the `terminate` it becomes, or `None` where no protocol decided), `judged`, `reason` (why it wasn't judged), `audit`, `trimmed`, `timestamp`, `completed` and `working_time` (the root's, `None` where its log has none), `recorded` (when the log's first record of the step began or, in an older log, was written), `human_reviews` (a list of the questions asked of a person: each one's `id`, `asked`, `answered`, `decision`, `resolution` and `reason`; inside Inspect what it came to is `None` where the sample's counts don't tell), and `coverage`: `"counted"` where the log says of each step whether it was judged, `"withheld"` where a sidecar withholds its results, and `"unknown"` where it can't be told, as for a log from before Inspect recorded it, or several sidecars at one address that differ.

    Raises:
        ValueError: If a frame with rows lacks a column, naming it.
    """
    stats = {
        sample_key(row): sample_stats(row)
        for row in records(samples, ("sample_id", "sentinel_stats"), _SAMPLES)
    }
    grouped = _grouped(records(events, _NEEDED, _EVENTS))
    questions: dict[tuple[Any, ...], _Questions] = {}
    for step in grouped:
        at = sample_key(step.events[0])
        questions.setdefault(at, _Questions(stats.get(at, {}))).note(step.events)
    rows = [
        _row(step, stats.get(at, {}), questions[at])
        for step in grouped
        for at in (sample_key(step.events[0]),)
    ]
    # object columns, which keep a missing value None rather than NaN
    frame = pandas().DataFrame(rows, columns=_COLUMNS, dtype=object)
    frame["judged"] = frame["judged"].astype(bool)
    return cast("DataFrame", frame)


_NEEDED = (
    "eval_id",
    "sample_id",
    "event",
    "span_id",
    "timestamp",
    "completed",
    "working_time",
    *(
        _PREFIX + name
        for name in (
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
            "remote_proxy_url",
            "remote_request_id",
            "remote_trimmed",
            "remote_human_reviews",
        )
    ),
)


@dataclass
class _Step:
    events: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    root_status: str | None = None
    # a `decide_final()` bypassed the root, and its decision comes next
    final: bool = False


def _field(event: dict[str, Any], name: str) -> Any:
    return event[_PREFIX + name]


_GENERATE_STAGES = ("model_input", "model_output")


def _grouped(rows: list[dict[str, Any]]) -> list[_Step]:
    # A generate's id names one step at each stage, and an execution's one at
    # each of a tool's. A call id alone can be used again, so once the root has
    # reported for a call, the id's next record starts another step. So does a
    # check that reports again, for a root that reports nothing, but in a span
    # it has reported in: a protocol can run one child twice, and can open
    # spans of its own, so spans alone don't tell. A superseded record names a
    # decision already recorded, so it never starts one, and nor does the
    # marker that a step whose root was cancelled or raised wasn't judged.
    steps: list[_Step] = []
    latest: dict[tuple[Any, ...], _Step] = {}
    for event in rows:
        if event["event"] != "sentinel":
            continue
        execution_id = _field(event, "execution_id")
        key = (
            *sample_key(event),
            _field(event, "remote_proxy_url"),
            _field(event, "remote_request_id"),
            _field(event, "conversation"),
            _field(event, "stage"),
            execution_id if execution_id is not None else _field(event, "step_id"),
        )
        step = latest.get(key)
        if step is None or not _continues(step, event):
            step = latest[key] = _Step()
            steps.append(step)
        step.events.append(event)
        status = _field(event, "status")
        if _field(event, "path") == "":
            if status == "bypassed":
                step.final = True
            # a root that abstained after calling endpoints, which has a record
            # only for its calls, groups as one that abstained without
            elif status not in ("superseded", "abstained"):
                step.root_status = status
        elif step.final and _decided(event):
            step.root_status = status
    return steps


def _continues(step: _Step, event: dict[str, Any]) -> bool:
    if _field(event, "stage") in _GENERATE_STAGES:
        return True
    status = _field(event, "status")
    if status == "superseded":
        return True
    if step.root_status is not None:
        return (
            _field(event, "path") == ""
            and status == "unjudged"
            and step.root_status in ("cancelled", "error")
        )
    if _field(event, "execution_id") is not None:
        return True
    spans = {
        e["span_id"]
        for e in step.events
        if all(_field(e, name) == _field(event, name) for name in ("path", "function"))
    }
    return not spans or event["span_id"] in spans


def _row(
    step: _Step, stats: dict[str, dict[str, Any]], questions: _Questions
) -> dict[str, Any]:
    first = step.events[0]
    standing = _standing(step.events)
    outcome = _outcome(standing)
    roots = [e for e in standing if _field(e, "path") == ""]
    marker = None if outcome is not None else _not_judged(roots)
    proxy_url = _field(first, "remote_proxy_url")
    # the root's record, which spans its children, or the one that stands in
    # for it where a `decide_final()` bypassed it
    timed = next(
        (
            e
            for e in (
                outcome if outcome in roots else None,
                *(e for e in roots if _field(e, "status") == "bypassed"),
                marker,
                *roots,
            )
            if e is not None and e["completed"] is not None
        ),
        None,
    )
    root = next((_field(e, "factory") for e in roots if _field(e, "factory")), None)
    own = [name for name, s in stats.items() if proxy_of(s) == proxy_url]
    return {
        "log": first.get("log"),
        "eval_id": first["eval_id"],
        "sample_id": first["sample_id"],
        "sentinel": own[0] if len(own) == 1 else _name(root) if not own else None,
        "root": root,
        "proxy_url": proxy_url,
        "request_id": _field(first, "remote_request_id"),
        "conversation": _field(first, "conversation"),
        "step_id": _field(first, "step_id"),
        "execution_id": _field(first, "execution_id"),
        "stage": _field(first, "stage"),
        "reports": [_report(e) for e in step.events if _field(e, "factory")],
        "action": _effective(outcome),
        "judged": marker is None,
        "reason": (
            _field(marker, "reason") or _field(marker, "status")
            if marker is not None
            else None
        ),
        "audit": any(bool(_field(e, "audit")) for e in step.events),
        "trimmed": any(bool(_field(e, "remote_trimmed")) for e in step.events),
        "timestamp": timed["timestamp"] if timed is not None else None,
        "completed": timed["completed"] if timed is not None else None,
        "working_time": timed["working_time"] if timed is not None else None,
        "recorded": first["timestamp"],
        "human_reviews": _human_reviews(step.events, proxy_url, questions),
        "coverage": _coverage(stats, proxy_url),
    }


def _name(factory: str | None) -> str | None:
    # as Inspect keys a sample's stats, without the package
    return factory.rpartition("/")[2] if factory is not None else None


def _effective(outcome: dict[str, Any] | None) -> str | None:
    # the runner ends the run on an escalation nobody is left to handle
    action = _field(outcome, "action") if outcome is not None else None
    return "terminate" if action == "escalate" else action


def _standing(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # without each decision a later record says didn't take effect
    replaced: set[int] = set()
    made: dict[tuple[Any, Any], list[int]] = {}
    for at, event in enumerate(events):
        by = (_field(event, "path"), _field(event, "function"))
        if _field(event, "status") == "superseded":
            replaced.update(made.pop(by, []))
        elif _decided(event):
            made.setdefault(by, []).append(at)
    return [event for at, event in enumerate(events) if at not in replaced]


def _decided(event: dict[str, Any]) -> bool:
    return _field(event, "kind") == "decision" and _field(event, "status") == "reported"


def _outcome(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    # the decision the runner returned: the root's, or, where a
    # `decide_final()` bypassed the root, the one recorded after
    for event in events:
        if _field(event, "path") == "" and _decided(event):
            return event
    for at, event in enumerate(events):
        if _field(event, "path") == "" and _field(event, "status") == "bypassed":
            return next((e for e in reversed(events[at + 1 :]) if _decided(e)), None)
    return None


def _not_judged(roots: list[dict[str, Any]]) -> dict[str, Any] | None:
    # the record that says why, over the root's own that it raised or was
    # cancelled, which is all an older log has
    for status in ("unjudged", "error", "cancelled"):
        for event in roots:
            if _field(event, "status") == status:
                return event
    return None


def _report(event: dict[str, Any]) -> dict[str, Any]:
    return {
        **{
            name: _field(event, name)
            for name in ("path", "factory", "function", "kind", "status", "action")
        },
        "suspicion": _suspicion(_field(event, "suspicion")),
        "working_time": event["working_time"],
    }


def _suspicion(value: Any) -> Any:
    # text where any report the frame holds has scores for several dimensions
    return json.loads(value) if isinstance(value, str) else value


# a person's choice, by the decision `human()` makes of it
_CHOICES = {"proceed": "approve"}


def _human_reviews(
    events: list[dict[str, Any]], proxy_url: str | None, questions: _Questions
) -> list[dict[str, Any]]:
    if proxy_url is None:
        return [review for event in events for review in questions.reviews(event)]
    asked: list[dict[str, Any]] = []
    for event in events:
        held = parsed(_field(event, "remote_human_reviews"))
        asked.extend(cast("list[dict[str, Any]]", held or []))
    return [{name: review.get(name) for name in _REVIEW} for review in asked]


class _Questions:
    # The questions `human()` asked inside Inspect over a sample. Its events
    # don't say how one ended, and a prompt that was closed gets a decision too,
    # which isn't the person's. So what a question came to is the sample's
    # counts' to say, and is left out where they don't.
    def __init__(self, stats: dict[str, dict[str, Any]]) -> None:
        counts = [s.get("human_reviews") for s in stats.values() if not proxy_of(s)]
        # two sentinels inside Inspect aren't logged
        self._counts = counts[0] if len(counts) == 1 else None
        self._decided = 0
        self._ended = 0
        # roots that raised, which may have asked: a root that isn't `human()`
        # itself is what a question that raised below it is recorded as
        self._raised = 0

    def note(self, events: list[dict[str, Any]]) -> None:
        for event in events:
            self._decided += _asked_and_decided(event)
            self._ended += _asked_and_ended(event)
            self._raised += _may_have_asked(event)

    def reviews(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        review = {
            **dict.fromkeys(_REVIEW),
            # without its end, an event's time is when it was written
            "asked": event["timestamp"] if event["completed"] is not None else None,
        }
        if _asked_and_decided(event):
            if self._said("answered") != self._decided:
                return [{**review, "resolution": self._unanswered()}]
            action = _field(event, "action")
            return [
                {
                    **review,
                    "answered": event["completed"],
                    "decision": _CHOICES.get(action, action),
                    "resolution": "answered",
                }
            ]
        if _asked_and_ended(event):
            # every question that has no decision is one of these, or none is:
            # `human()` can end before it asks
            if self._left() >= 0:
                return [{**review, "resolution": self._unanswered()}]
        elif _may_have_asked(event) and self._raised == 1 and self._left() > 0:
            # the one step the rest can be of
            left = {**review, "resolution": self._unanswered()}
            return [dict(left) for _ in range(self._left())]
        return []

    def _left(self) -> int:
        # the questions asked that no `human()` event is of, below none where
        # there are fewer than those events, or no counts
        total = self._said("total")
        return -1 if total is None else total - self._decided - self._ended

    def _said(self, name: str) -> int | None:
        return None if self._counts is None else self._counts.get(name, 0)

    def _unanswered(self) -> str | None:
        # how every question that wasn't answered ended, where one way
        ways = [way for way in ("timed_out", "cancelled") if self._said(way)]
        answered = self._said("answered")
        if len(ways) != 1 or (answered and answered != self._decided):
            return None
        return ways[0]


def _asked_and_decided(event: dict[str, Any]) -> bool:
    return _is_human(event) and _decided(event)


def _asked_and_ended(event: dict[str, Any]) -> bool:
    return _is_human(event) and _field(event, "status") in ("cancelled", "error")


def _may_have_asked(event: dict[str, Any]) -> bool:
    return (
        _field(event, "path") == ""
        and _field(event, "status") == "error"
        and _field(event, "factory") != _HUMAN
        and _field(event, "remote_proxy_url") is None
    )


def _is_human(event: dict[str, Any]) -> bool:
    return (
        _field(event, "factory") == _HUMAN and _field(event, "remote_proxy_url") is None
    )


def _coverage(stats: dict[str, dict[str, Any]], proxy_url: str | None) -> str:
    # several sidecars at one address can't be told apart on its events
    said = {withheld(s) for s in stats.values() if proxy_of(s) == proxy_url}
    if said == {True}:
        return "withheld"
    return "counted" if said == {False} else "unknown"
