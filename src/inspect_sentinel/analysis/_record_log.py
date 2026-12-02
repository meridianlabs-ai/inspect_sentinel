from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from ._frames import pandas

if TYPE_CHECKING:
    from pandas import DataFrame  # pyright: ignore[reportMissingTypeStubs]

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

_PREFIX = "sentinel_event_"

_EVENT_COLUMNS = [
    "log",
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
            "error",
            "reason",
            "remote_proxy_url",
            "remote_request_id",
            "remote_trimmed",
            "remote_human_reviews",
        )
    ),
]

_SAMPLE_COLUMNS = ["log", "eval_id", "sample_id", "sentinel_stats"]


class RecordLogFrames(NamedTuple):
    """A sidecar's record log, as the two data frames that `sentinel_steps()` and `summarize_sentinel()` take."""

    events: DataFrame
    """An event for each record a monitor or protocol made, and for each step that wasn't judged, with the columns `events_df()` reads with `EventInfo + EventTiming + SentinelEventColumns`. Of an eval's call, the events of the try `request_result` reports for it."""

    samples: DataFrame
    """A row for each sample, and for each run no eval names, with the columns `samples_df()` reads with `SampleSentinelStats`: `log`, `eval_id`, `sample_id` and `sentinel_stats`, which holds the counts of its steps, its decisions and its questions."""


def read_record_log(
    logs: str | PathLike[str] | Sequence[str | PathLike[str]],
    proxy_url: str = "record_log",
) -> RecordLogFrames:
    """Read a sentinel sidecar's record log, for `sentinel_steps()` and `summarize_sentinel()`.

    The frames give the same rows an eval's log would for the eval's calls, and rows for the calls of an agent with no eval, and of an eval the sidecar withheld its results from, which no eval's log holds. A call is the try that `request_result` reports, as in an eval's log: of the tries the provider's SDK made under one `x-irid`, the latest to reach each step. A generate is named by its call's `x-irid`, as the sidecar never learns Inspect's own id for it. So two calls of one generate that Inspect retried, each under its own `x-irid`, are two rows where an eval's log has one, and an agent with no eval, whose calls carry no `x-irid`, has a generate named by the proxy's id for its exchange. A run no eval names has `eval_id` `None`, and the sidecar's name for the run as `sample_id`. Every row's `log` is the id of the record log, one for each time the sidecar started.

    Args:
        logs: The record log's files, or folders of them. A line that isn't an entry, as one of another program's on the same stream, is passed over, and so is an entry read twice.
        proxy_url: What the rows give as the proxy's address, which a record log doesn't hold. Pass the address an eval's log has, to put the two side by side.

    Returns:
        The events and the samples, as `sentinel_steps(events, samples)` takes them.
    """
    entries = _entries(logs)
    steps: dict[tuple[Any, ...], _Step] = {}
    for entry in entries:
        steps.setdefault(_step_key(entry), _Step()).add(entry)
    events: list[dict[str, Any]] = []
    samples: dict[tuple[Any, ...], dict[str, Any]] = {}
    for step in sorted(steps.values(), key=lambda step: step.first):
        held = step.reported()
        events.extend(_events(held, proxy_url))
        _count(held, samples, proxy_url)
    frame = pandas().DataFrame
    return RecordLogFrames(
        events=cast("DataFrame", frame(events, columns=_EVENT_COLUMNS, dtype=object)),
        samples=cast(
            "DataFrame",
            frame(
                [
                    {**key, "sentinel_stats": json.dumps(stats)}
                    for key, stats in (
                        (dict(zip(("log", "eval_id", "sample_id"), at, strict=True)), s)
                        for at, s in samples.items()
                    )
                ],
                columns=_SAMPLE_COLUMNS,
                dtype=object,
            ),
        ),
    )


def _files(logs: str | PathLike[str] | Sequence[str | PathLike[str]]) -> Iterator[Path]:
    given = [logs] if isinstance(logs, (str, PathLike)) else list(logs)
    for each in given:
        path = Path(each)
        if path.is_dir():
            yield from sorted(found for found in path.rglob("*") if found.is_file())
        else:
            yield path


def _entries(
    logs: str | PathLike[str] | Sequence[str | PathLike[str]],
) -> list[dict[str, Any]]:
    read: dict[tuple[str, int], dict[str, Any]] = {}
    for path in _files(logs):
        with path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                entry = _entry(line)
                if entry is not None:
                    read.setdefault((entry["record_log"], entry["sequence"]), entry)
    return [read[key] for key in sorted(read)]


def _entry(line: str) -> dict[str, Any] | None:
    # an entry of the record log, or None for any other line
    if not line.lstrip().startswith("{"):
        return None
    try:
        parsed: Any = json.loads(line)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    entry = cast("dict[str, Any]", parsed)
    if not isinstance(entry.get("record_log"), str) or not isinstance(
        entry.get("sequence"), int
    ):
        return None
    if entry.get("type") not in ("record", "stage", "review"):
        return None
    return entry


def _step_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    # A step of a call. An eval's call is named by its `x-irid`, which each
    # try of it keeps, so its tries' entries for a step come together here;
    # any other call by the proxy's id for its exchange.
    return (
        *_sample(entry),
        entry.get("request_id") or entry.get("exchange"),
        entry.get("stage"),
        entry.get("step_id"),
    )


def _sample(entry: dict[str, Any]) -> tuple[Any, Any, Any]:
    # the log, the eval, and the sample, or for a run no eval names its key
    return (
        entry["record_log"],
        entry.get("eval_id"),
        entry.get("sample_uuid")
        if entry.get("eval_id") is not None
        else entry.get("run"),
    )


@dataclass
class _Step:
    # a step's entries, by the exchange each try reached it in
    tries: dict[str, list[dict[str, Any]]] = field(
        default_factory=dict[str, list[dict[str, Any]]]
    )
    first: tuple[str, int] = ("", 0)

    def add(self, entry: dict[str, Any]) -> None:
        if not self.tries:
            self.first = (entry["record_log"], entry["sequence"])
        self.tries.setdefault(str(entry.get("exchange")), []).append(entry)

    def reported(self) -> list[dict[str, Any]]:
        # the entries of the latest try to reach the step, as `request_result`
        # reports the latest try of a call
        return max(self.tries.values(), key=lambda entries: entries[-1]["sequence"])


def _time(seconds: Any) -> datetime | None:
    return (
        _EPOCH + timedelta(seconds=seconds)
        if isinstance(seconds, (int, float))
        else None
    )


def _events(entries: list[dict[str, Any]], proxy_url: str) -> list[dict[str, Any]]:
    records = [e for e in entries if e["type"] == "record"]
    stages = [e for e in entries if e["type"] == "stage"]
    outcome = stages[-1] if stages else None
    events = [_event(e, proxy_url) for e in records]
    if outcome is not None and not outcome.get("judged"):
        # as Inspect writes a stage the sidecar didn't judge
        events.append(
            _event(
                {
                    **outcome,
                    "factory": "",
                    "path": "",
                    "kind": "observation",
                    "status": "unjudged",
                    "reason": outcome.get("reason") or "unknown",
                },
                proxy_url,
            )
        )
    reviews = _reviews(entries)
    if reviews and events:
        # on the step's root event, or its last where it has none
        carrier = next(
            (e for e in events if e[_PREFIX + "path"] == ""),
            events[-1],
        )
        carrier[_PREFIX + "remote_human_reviews"] = [
            _human_review(review) for review in reviews
        ]
    return events


def _event(entry: dict[str, Any], proxy_url: str) -> dict[str, Any]:
    started = _time(entry.get("timestamp"))
    event: dict[str, Any] = {
        "log": entry["record_log"],
        "eval_id": entry.get("eval_id"),
        "sample_id": _sample(entry)[2],
        "event": "sentinel",
        # a step's events share a span, as a step's checks run in one
        "span_id": f"{entry.get('exchange')}/{entry.get('stage')}/{entry.get('step_id')}",
        "timestamp": started if started is not None else _time(entry.get("time")),
        "completed": _time(entry.get("completed")),
        "working_time": entry.get("working_time"),
        _PREFIX + "execution_id": None,
        _PREFIX + "audit": bool(entry.get("audit", False)),
        _PREFIX + "remote_proxy_url": proxy_url,
        _PREFIX + "remote_request_id": entry.get("request_id"),
        _PREFIX + "remote_trimmed": False,
        _PREFIX + "remote_human_reviews": None,
    }
    for name in (
        "factory",
        "path",
        "function",
        "step_id",
        "conversation",
        "stage",
        "kind",
        "status",
        "suspicion",
        "action",
        "error",
        "reason",
    ):
        event[_PREFIX + name] = entry.get(name)
    return event


def _reviews(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # each question once, as it stood at its latest entry
    latest: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if entry["type"] == "review":
            latest[entry["id"]] = entry
    return list(latest.values())


def _human_review(review: dict[str, Any]) -> dict[str, Any]:
    # as Inspect's sidecar client writes a question into the log
    return {
        "id": review["id"],
        "asked": _time(review.get("asked")),
        "answered": _time(review.get("answered")),
        "decision": review.get("decision"),
        "resolution": review.get("resolution"),
        "reason": review.get("cause"),
    }


def _count(
    entries: list[dict[str, Any]],
    samples: dict[tuple[Any, ...], dict[str, Any]],
    proxy_url: str,
) -> None:
    # a step's part in its sample's counts, as the sidecar counts a sample's
    first = entries[0]
    stats = samples.setdefault(_sample(first), {}).setdefault(
        str(first.get("sentinel")),
        {
            "remote": {"proxy_url": proxy_url, "results_withheld": False},
            "complete": True,
            "steps": {},
            "actions": {},
            "human_reviews": {
                "total": 0,
                "answered": 0,
                "timed_out": 0,
                "cancelled": 0,
            },
        },
    )
    stages = [e for e in entries if e["type"] == "stage"]
    if stages:
        outcome = stages[-1]
        counts = stats["steps"].setdefault(
            outcome["stage"], {"total": 0, "judged": 0, "unjudged": {}}
        )
        counts["total"] += 1
        if outcome.get("judged"):
            counts["judged"] += 1
            action = outcome.get("action")
            if action is not None:
                stats["actions"][action] = stats["actions"].get(action, 0) + 1
        else:
            reason = outcome.get("reason") or "unknown"
            counts["unjudged"][reason] = counts["unjudged"].get(reason, 0) + 1
    asked = stats["human_reviews"]
    for review in _reviews(entries):
        asked["total"] += 1
        resolution = review.get("resolution")
        if resolution in ("answered", "timed_out", "cancelled"):
            asked[resolution] += 1
