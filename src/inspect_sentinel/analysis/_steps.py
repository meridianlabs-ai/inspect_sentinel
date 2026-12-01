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
    "human_reviews",
    "coverage",
]


def sentinel_steps(events: DataFrame, samples: DataFrame) -> DataFrame:
    """The steps sentinels saw, a row for each step at each stage.

    At the model stages a row is one generate, and at the tool stages one tool call, for a sentinel inside Inspect and for a sidecar alike. A step's events are grouped as Inspect's log viewer groups them, and a sentinel inside Inspect and a sidecar that saw the same step are a row each.

    Args:
        events: The logs' sentinel events, as `events_df(logs, columns=EventInfo + EventTiming + SentinelEventColumns, filter=lambda e: e.event == "sentinel")` reads them, in the order it gives. Events of other types are left out.
        samples: The logs' samples, as `samples_df(logs, columns=SampleSentinelStats)` reads them. They say whether what isn't in the log was withheld.

    Returns:
        A pandas `DataFrame` with the columns `log`, `eval_id`, `sample_id`, `sentinel` (the root's factory, `None` where a sidecar didn't send it), `proxy_url` and `request_id` (the proxy's address and the call's `x-irid`, `None` inside Inspect), `conversation`, `step_id`, `execution_id`, `stage`, `reports` (a list of what each monitor and protocol reported: its `path`, `factory`, `function`, `kind`, `status`, `action`, `suspicion` and `working_time`), `action` (the decision the step came to, `None` where no protocol decided), `judged`, `reason` (why it wasn't judged), `audit`, `trimmed`, `timestamp`, `completed` and `working_time` (the root's, `None` where its log has none), `human_reviews` (a list of the questions asked of a person: each one's `id`, `asked`, `answered`, `decision`, `resolution` and `reason`; inside Inspect `resolution` is `None` unless the sample's counts say every question was answered), and `coverage`: `"counted"` where the log says of each step whether it was judged, `"withheld"` where a sidecar withholds its results, and `"unknown"` where it can't be told, as for a log from before Inspect recorded it.

    Raises:
        ValueError: If a frame lacks a column, naming it.
    """
    stats = {
        sample_key(row): sample_stats(row)
        for row in records(samples, ("sample_id", "sentinel_stats"), _SAMPLES)
    }
    rows = [
        _row(step, stats.get(sample_key(step.events[0]), {}))
        for step in _grouped(records(events, _NEEDED, _EVENTS))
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


def _field(event: dict[str, Any], name: str) -> Any:
    return event[_PREFIX + name]


def _grouped(rows: list[dict[str, Any]]) -> list[_Step]:
    # A step id the conversation reuses starts a new step once the root has
    # reported for the earlier one. A superseded record names a decision
    # already recorded, so it never starts one, and nor does the marker that a
    # step whose root was cancelled or raised wasn't judged.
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
            event["span_id"],
            _field(event, "conversation"),
            _field(event, "stage"),
            execution_id if execution_id is not None else _field(event, "step_id"),
        )
        status = _field(event, "status")
        is_root = _field(event, "path") == ""
        step = latest.get(key)
        if step is None or not _continues(step, status, is_root):
            step = latest[key] = _Step()
            steps.append(step)
        step.events.append(event)
        if is_root and status not in ("bypassed", "superseded"):
            step.root_status = status
    return steps


def _continues(step: _Step, status: str, is_root: bool) -> bool:
    if step.root_status is None or status == "superseded":
        return True
    return (
        is_root and status == "unjudged" and step.root_status in ("cancelled", "error")
    )


def _row(step: _Step, stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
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
    return {
        "log": first.get("log"),
        "eval_id": first["eval_id"],
        "sample_id": first["sample_id"],
        "sentinel": root,
        "proxy_url": proxy_url,
        "request_id": _field(first, "remote_request_id"),
        "conversation": _field(first, "conversation"),
        "step_id": _field(first, "step_id"),
        "execution_id": _field(first, "execution_id"),
        "stage": _field(first, "stage"),
        "reports": [_report(e) for e in step.events if _field(e, "factory")],
        "action": _field(outcome, "action") if outcome is not None else None,
        "judged": marker is None,
        "reason": (
            _field(marker, "reason") or _field(marker, "status")
            if marker is not None
            else None
        ),
        "audit": any(bool(_field(e, "audit")) for e in step.events),
        "trimmed": any(bool(_field(e, "remote_trimmed")) for e in step.events),
        "timestamp": timed["timestamp"] if timed is not None else first["timestamp"],
        "completed": timed["completed"] if timed is not None else None,
        "working_time": timed["working_time"] if timed is not None else None,
        "human_reviews": _human_reviews(step.events, proxy_url, stats),
        "coverage": _coverage(stats, proxy_url),
    }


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


def _human_reviews(
    events: list[dict[str, Any]],
    proxy_url: str | None,
    stats: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if proxy_url is not None:
        asked: list[dict[str, Any]] = []
        for event in events:
            held = parsed(_field(event, "remote_human_reviews"))
            asked.extend(cast("list[dict[str, Any]]", held or []))
        return [{name: review.get(name) for name in _REVIEW} for review in asked]
    # Inside Inspect, a `human()` event's own times are the question's. It
    # doesn't say how the question ended, and one whose prompt was closed gets
    # a cautious decision, so that is known only where the sample's counts say
    # every question was answered.
    resolution = "answered" if _all_answered(stats) else None
    return [
        {
            "id": None,
            "asked": event["timestamp"],
            "answered": event["completed"],
            "decision": _field(event, "action"),
            "resolution": resolution,
            "reason": None,
        }
        for event in events
        if _field(event, "factory") == _HUMAN
        and _field(event, "status") == "reported"
        and event["completed"] is not None
        and _field(event, "action") is not None
    ]


def _all_answered(stats: dict[str, dict[str, Any]]) -> bool:
    counts = [s.get("human_reviews") for s in stats.values() if proxy_of(s) is None]
    return bool(counts) and all(
        c is not None and c.get("answered", 0) == c.get("total", 0) for c in counts
    )


def _coverage(stats: dict[str, dict[str, Any]], proxy_url: str | None) -> str:
    said = {withheld(s) for s in stats.values() if proxy_of(s) == proxy_url}
    if True in said:
        return "withheld"
    return "counted" if said == {False} else "unknown"
