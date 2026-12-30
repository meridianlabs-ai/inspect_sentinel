from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from ._frames import pandas

if TYPE_CHECKING:
    from pandas import DataFrame  # pyright: ignore[reportMissingTypeStubs]

logger = logging.getLogger(__name__)

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

_PREFIX = "sentinel_event_"

_VERSIONS = (1,)
"""The versions of the record log's entries this reader reads."""

_TIMES = ("time", "timestamp", "completed", "asked", "answered", "resolved")
"""An entry's fields that hold a time."""

_STAGES = ("model_input", "model_output", "tool_call", "tool_result")

_REPLY_STAGES = ("model_output", "tool_call")
"""The stages of a reply. The others are a request's."""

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

_SAMPLE_COLUMNS = [
    "log",
    "eval_id",
    "sample_id",
    "sentinel_stats",
    "missing_entries",
    "unfinished_calls",
    "first_entry_at",
    "last_entry_at",
    "log_read_from",
    "began_before_read",
    "log_unplaced_entries",
]


class RecordLogFrames(NamedTuple):
    """A sidecar's record log, as the two data frames that `sentinel_steps()` and `summarize_sentinel()` take."""

    events: DataFrame
    """An event for each record a monitor or protocol made, and for each step that wasn't judged, with the columns `events_df()` reads with `EventInfo + EventTiming + SentinelEventColumns`. Of an eval's call, the events of the steps `request_result` reports for it."""

    samples: DataFrame
    """A row for each sample, and for each session of an agent outside an eval, with the columns `samples_df()` reads with `SampleSentinelStats`: `log`, `eval_id`, `sample_id` and `sentinel_stats`, which holds the counts of its steps, its decisions and its questions. Two more say what the log can't vouch for: `missing_entries`, how many of its entries were lost, as the numbers its entries have among its own show, and `unfinished_calls`, how many of its calls have no entry saying how they ended. Where either isn't 0, the sample's stats are not `complete`, and its steps' coverage is unknown. `first_entry_at` and `last_entry_at` say when the first and the last entry about its calls were written, a discarded try's included, in UTC, to choose the samples of a period by: an agent's session has no eval whose creation could say when it was. `log_read_from` is the number of its log's first entry read, which is 1 where the log was read from its start, and more where it was read from partway through, as after a log system kept only its recent part. `began_before_read` says the sample's entries began before that: it is counted from its entries read, and is still `complete`, as the entries before weren't lost, only not read, so a reader that needs a sample's counts whole leaves out those where it is true. `log_unplaced_entries` is how many entries its log's own numbers show were lost that no sample's numbers place, as a sample's last calls lost whole, which mark no sample: where it isn't 0, a sample may be missing its last calls though it reads as `complete`, and the reader warns of it."""


def read_record_log(
    logs: str | PathLike[str] | Sequence[str | PathLike[str]],
    proxy_url: str = "record_log",
) -> RecordLogFrames:
    """Read a sentinel sidecar's record log, for `sentinel_steps()` and `summarize_sentinel()`.

    The frames give an eval's call the rows an eval's log would, and rows for the calls of an agent with no eval, and of an eval the sidecar withheld its results from, which no eval's log holds. Of a call's tries, the rows are those of the try `request_result` reports, which the log's entry for how each try ended says, with the results of tools an earlier try judged, as `request_result` keeps them. A generate is named by its call's `x-irid`, as the sidecar never learns Inspect's own id for it, so two calls of one generate that Inspect retried, each under its own `x-irid`, are two rows where an eval's log has one. An agent with no eval has a generate named by the proxy's id for its exchange. An agent's session outside an eval has `eval_id` `None`, and its `sample_key` as `sample_id`. Every row's `log` is the id of the record log, one for each time the sidecar started.

    A sample the log can't vouch for, because its entries' numbers among its own show some were lost, or a call of it has no entry saying how it ended, has stats that aren't `complete`, and steps whose coverage is unknown: they are counted apart from the steps that were or weren't judged.

    Args:
        logs: The record log's files, or folders of them. A line that isn't an entry, as one of another program's on the same stream, is passed over, as is an entry read twice. A line that names a record log and isn't an entry this reader can read, as one of another version, is passed over with a warning.
        proxy_url: What the rows give as the proxy's address, which a record log doesn't hold. Pass the address an eval's log has, to put the two side by side.

    Returns:
        The events and the samples, as `sentinel_steps(events, samples)` takes them.
    """
    entries = _entries(logs)
    read = _read(entries)
    read_from = {log: numbers[0] for log, numbers in read.items()}
    missing, before_read = _missing(entries, read_from)
    calls: dict[tuple[Any, ...], _Call] = {}
    for entry in entries:
        if entry["type"] != "start":
            calls.setdefault(_call_key(entry), _Call()).add(entry)
    events: list[dict[str, Any]] = []
    samples: dict[tuple[Any, ...], _Sample] = {}
    for call in sorted(calls.values(), key=lambda call: call.first):
        steps = call.steps()
        if steps is None:
            continue
        first = call.entries[0]
        at = _sample(first)
        sample = samples.setdefault(at, _Sample(missing.get(at, 0)))
        sample.add(call, steps, str(first.get("sentinel")))
        for step in steps:
            events.extend(_events(step, proxy_url))
    unplaced = _unplaced(read, samples)
    frame = pandas().DataFrame
    return RecordLogFrames(
        events=cast("DataFrame", frame(events, columns=_EVENT_COLUMNS, dtype=object)),
        samples=cast(
            "DataFrame",
            frame(
                [
                    {
                        **dict(zip(("log", "eval_id", "sample_id"), at, strict=True)),
                        "sentinel_stats": json.dumps(sample.stats(proxy_url)),
                        "missing_entries": sample.missing,
                        "unfinished_calls": sample.unfinished,
                        "first_entry_at": _time(sample.first),
                        "last_entry_at": _time(sample.last),
                        "log_read_from": read_from[at[0]],
                        "began_before_read": at in before_read,
                        "log_unplaced_entries": unplaced[at[0]],
                    }
                    for at, sample in samples.items()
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
        unreadable: list[str] = []
        with path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                entry = _entry_shaped(line)
                if entry is None:
                    continue
                if isinstance(entry, str):
                    unreadable.append(entry)
                    continue
                if "run" in entry:
                    # the name the sample's key was written under before
                    entry.setdefault("sample_key", entry.pop("run"))
                problem = _problem(entry)
                if problem is not None:
                    unreadable.append(problem)
                    continue
                # every time read as seconds, whichever version wrote it
                for name in _TIMES:
                    if isinstance(entry.get(name), str):
                        entry[name] = _seconds(entry[name])
                key = (entry["record_log"], entry["sequence"])
                kept = read.setdefault(key, entry)
                if kept != entry:
                    unreadable.append(
                        f"entry {key[1]} of the record log {key[0]} differs from an earlier copy of the same entry"
                    )
        if unreadable:
            logger.warning(
                "%d lines of %s look like record log entries but were skipped: %s.",
                len(unreadable),
                path,
                unreadable[0],
            )
    return [read[key] for key in sorted(read)]


def _entry_shaped(line: str) -> dict[str, Any] | str | None:
    # A line that says it is an entry of a record log; or what is wrong with
    # one that begins as the sidecar begins an entry and isn't JSON, as a line
    # cut short; or None for any other line.
    begun = line.lstrip()
    if not begun.startswith("{"):
        return None
    try:
        parsed: Any = json.loads(line)
    except (ValueError, RecursionError):
        # RecursionError: a line nested deeper than the decoder goes
        return "a line isn't complete JSON" if begun.startswith(_BEGINS) else None
    if not isinstance(parsed, dict) or "record_log" not in parsed:
        return None
    return cast("dict[str, Any]", parsed)


_BEGINS = '{"record_log"'
"""How the sidecar begins each entry: its first field is the log's id."""


def _is_text(value: object) -> bool:
    return isinstance(value, str)


def _is_whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    # an integer of any size is finite, and is compared, never converted
    if _is_whole(value):
        return True
    return isinstance(value, float) and math.isfinite(value)


_LAST_TIME = 253402300799.0
"""The last second a time can be read as, in seconds since the epoch: the end of the year 9999."""


def _seconds(value: object) -> float | None:
    # a time in seconds since the epoch, as the log once wrote it, or from
    # ISO 8601 in UTC, marked with `Z`, as it writes it now; None for anything
    # else
    if _is_number(value):
        # compared before it is converted, as a whole number of any size can be
        if not 0 <= cast("float", value) <= _LAST_TIME:
            return None
        seconds = float(cast("float", value))
    elif isinstance(value, str) and value.endswith("Z"):
        try:
            moment = datetime.fromisoformat(value)
        except ValueError:
            return None
        seconds = moment.timestamp()
    else:
        return None
    return seconds if 0 <= seconds <= _LAST_TIME else None


def _is_time(value: object) -> bool:
    return _seconds(value) is not None


def _is_suspicion(value: object) -> bool:
    if isinstance(value, dict):
        scores = cast("dict[object, object]", value)
        return bool(scores) and all(
            _is_text(k) and _is_number(v) for k, v in scores.items()
        )
    return _is_number(value)


def _is_bool(value: object) -> bool:
    return isinstance(value, bool)


def _is_ids(value: object) -> bool:
    return isinstance(value, dict) and all(
        _is_text(key) and _is_text(id)
        for key, id in cast("dict[object, object]", value).items()
    )


def _is_duration(value: object) -> bool:
    return _is_number(value) and cast("float", value) >= 0


def _optional(
    check: Callable[[object], bool], entry: dict[str, Any], *names: str
) -> str | None:
    # the first of the fields that is there and fails the check
    return next(
        (
            name
            for name in names
            if entry.get(name) is not None and not check(entry[name])
        ),
        None,
    )


def _problem(entry: dict[str, Any]) -> str | None:
    # why an entry can't be read, or None if it can
    if not _is_text(entry.get("record_log")) or not entry["record_log"]:
        return "an entry has no log id"
    version = entry.get("version")
    if not _is_whole(version) or version not in _VERSIONS:
        return f"an entry is version {version!r}, which this reader doesn't support"
    sequence = entry.get("sequence")
    if not _is_whole(sequence) or cast("int", sequence) < 1:
        return "an entry has no number"
    kind = entry.get("type")
    if kind == "start":
        # what the sidecar ran and how, which no frame holds: kept only for its
        # number, so that a log's first entry isn't taken as missing
        if not _is_text(entry.get("sentinel")) or not _is_time(entry.get("time")):
            return "a start entry has no sentinel or time"
        return None
    if kind not in ("record", "stage", "review", "end"):
        return f"an entry has the unknown type {kind!r}"
    for name in ("exchange", "sentinel"):
        if not _is_text(entry.get(name)):
            return f"a {kind} entry has no {name}"
    if not _is_time(entry.get("time")):
        return f"a {kind} entry has no time"
    wrong = _optional(
        _is_text, entry, "sample_key", "conversation", "proxy_call_id", "request_id"
    )
    if wrong is not None:
        return f"a {kind} entry's {wrong} isn't text"
    number, began = entry.get("sample_sequence"), entry.get("sample_began")
    about_sample = (
        entry.get("eval_id") is not None or entry.get("sample_key") is not None
    )
    if about_sample != (number is not None or began is not None):
        return f"a {kind} entry has a sample number without naming a sample, or names a sample without a number"
    if about_sample and not (
        _is_whole(number)
        and _is_whole(began)
        # a count's nth entry comes no sooner than n - 1 after its first
        and 1 <= cast("int", began) <= cast("int", sequence) - cast("int", number) + 1
        and cast("int", number) >= 1
    ):
        return f"a {kind} entry about a sample has no number in it"
    if _optional(_is_whole, entry, "try_id") is not None:
        return f"a {kind} entry's try isn't a number"
    if entry.get("eval_id") is not None:
        if not all(_is_text(entry.get(n)) for n in ("eval_id", "sample_uuid")):
            return f"a {kind} entry names an eval and no sample"
        if not _is_text(entry.get("request_id")) or not _is_whole(entry.get("try_id")):
            return f"a {kind} entry names an eval and no call or try"
    if kind == "end":
        if entry.get("state") not in ("decided", "not_judged", "discarded"):
            return "an end entry has no state"
        if _optional(_is_text, entry, "outcome", "reason") is not None:
            return "an end entry's outcome or reason isn't text"
        if _optional(_is_bool, entry, "operation") is not None:
            return "an end entry's operation isn't true or false"
        if _optional(_is_ids, entry, "issued_call_ids") is not None:
            return "an end entry's issued call ids aren't a mapping of ids to ids"
        return None
    if entry.get("stage") not in _STAGES or not _is_text(entry.get("step_id")):
        return f"a {kind} entry has no step"
    if kind == "record":
        if not all(
            _is_text(entry.get(n)) for n in ("path", "factory", "kind", "status")
        ):
            return "a record entry has no report"
        wrong = (
            _optional(_is_text, entry, "function", "action", "error", "reason")
            or _optional(_is_time, entry, "timestamp", "completed")
            or _optional(_is_duration, entry, "working_time")
            or _optional(_is_suspicion, entry, "suspicion")
            or _optional(_is_bool, entry, "audit")
        )
        if wrong is not None:
            return f"a record entry's {wrong} can't be read"
    if kind == "stage":
        if not isinstance(entry.get("judged"), bool):
            return "a stage entry doesn't say whether it was judged"
        if _optional(_is_text, entry, "action", "reason") is not None:
            return "a stage entry's action or reason isn't text"
    if kind == "review":
        if not _is_text(entry.get("id")):
            return "a review entry has no question id"
        wrong = _optional(
            _is_text, entry, "decision", "reason", "resolution", "cause", "channel"
        ) or _optional(_is_time, entry, "asked", "answered", "resolved")
        if wrong is not None:
            return f"a review entry's {wrong} can't be read"
        number = entry.get("try_number")
        if number is not None and (
            isinstance(number, bool) or not isinstance(number, int) or number < 1
        ):
            # which says a person was asked about the try, so it is read
            return "a review entry's try_number isn't a whole number from 1"
    return None


def _read(entries: list[dict[str, Any]]) -> dict[str, tuple[int, int, int]]:
    # each log's first and last number read, as its entries are in order,
    # and how many entries were read
    read: dict[str, tuple[int, int, int]] = {}
    for entry in entries:
        log, number = entry["record_log"], entry["sequence"]
        first, _, count = read.get(log, (number, number, 0))
        read[log] = (first, number, count + 1)
    return read


def _unplaced(
    read: dict[str, tuple[int, int, int]], samples: dict[tuple[Any, ...], _Sample]
) -> dict[str, int]:
    # How many entries each log's own numbers show were lost, between its
    # first and last entry read, that no sample's numbers place: a sample's
    # last entries, all of a sample's, or one about no sample. No sample is
    # marked for them, as nothing says whose they were.
    placed = {log: 0 for log in read}
    for (log, _, _), sample in samples.items():
        placed[log] += sample.missing
    unplaced: dict[str, int] = {}
    for log, (first, last, count) in read.items():
        unplaced[log] = last - first + 1 - count - placed[log]
        if unplaced[log]:
            logger.warning(
                "%d entries of the record log %s are missing and can't be tied to a sample, so a sample's last calls, or a whole sample, may be missing even though it looks complete.",
                unplaced[log],
                log,
            )
    return unplaced


def _missing(
    entries: list[dict[str, Any]], read_from: dict[str, int]
) -> tuple[dict[tuple[Any, Any, Any], int], set[tuple[Any, Any, Any]]]:
    # How many of each sample's entries were lost, by the numbers its
    # entries have among its own, in each count the sidecar kept of them: the
    # numbers a count skips, and those before its first entry read. A count
    # that began before its log's first entry read, as a log read from
    # partway through has, holds entries that weren't read rather than
    # lost: those before the first read aren't counted, and the sample is
    # said to have begun before the log was read.
    missing: dict[tuple[Any, Any, Any], int] = {}
    before_read: set[tuple[Any, Any, Any]] = set()
    last: dict[tuple[Any, Any, Any, int], int] = {}
    for entry in entries:
        number = entry.get("sample_sequence")
        if number is None:
            continue
        at = _sample(entry)
        began = entry["sample_began"]
        count = (*at, began)
        if count in last:
            # never less than none, as a count's numbers only grow
            skipped = max(0, number - last[count] - 1)
        elif began < read_from[entry["record_log"]]:
            before_read.add(at)
            skipped = 0
        else:
            skipped = number - 1
        missing[at] = missing.get(at, 0) + skipped
        last[count] = number
    return missing, before_read


def _sample(entry: dict[str, Any]) -> tuple[Any, Any, Any]:
    # the log, the eval, and the sample, or for an agent's session its key
    eval_id = entry.get("eval_id")
    return (
        entry["record_log"],
        eval_id,
        entry.get("sample_uuid") if eval_id is not None else entry.get("sample_key"),
    )


def _call_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    # An eval's call is named by its `x-irid`, which each try of it keeps;
    # any other call by the proxy's id for its exchange.
    eval_id = entry.get("eval_id")
    call = entry["request_id"] if eval_id is not None else entry["exchange"]
    return (entry["record_log"], eval_id, call)


@dataclass
class _Step:
    stage: str
    step_id: str
    entries: list[dict[str, Any]]
    """Its records and its reviews, then the entry for its outcome, if it has one."""
    outcome: dict[str, Any] | None


@dataclass
class _Try:
    entries: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    @property
    def end(self) -> dict[str, Any] | None:
        ends = [e for e in self.entries if e["type"] == "end"]
        return ends[-1] if ends else None

    @property
    def paused(self) -> bool:
        # Whether the try is one a person was asked about through its eval,
        # which `request_result` reports for its call whatever tries came
        # after. Its end says so, and until it has one, its question does: a
        # question asked through the eval names the try that asked, and one
        # asked through a team's channel names its channel.
        end = self.end
        if end is not None and end.get("operation"):
            return True
        return any(
            entry["type"] == "review"
            and entry.get("channel") is None
            and entry.get("try_number") is not None
            for entry in self.entries
        )

    def steps(self) -> list[_Step]:
        # Each step the try reached, its outcome the latest the try wrote, and
        # its records those of the exchange that outcome is of. A call paused
        # for a person is one try over several exchanges, and the provider is
        # called again after a failure, as `request_result` reports the latest
        # reply in place of the earlier: so the reply's steps are those of one
        # exchange, taken whole, the one the try ended at, or else its last.
        # The request's steps are judged once, whichever exchange they are of.
        replies = [e for e in self.entries if e.get("stage") in _REPLY_STAGES]
        end = self.end
        reply_exchange = (
            end["exchange"]
            if end is not None
            else replies[-1]["exchange"]
            if replies
            else None
        )
        # A tool call the eval holds under an id the sidecar issued, as it
        # holds each call of a turn it was refused, is named by that id, as
        # the eval's log names it. The entries name it by the model's own.
        issued: dict[str, str] = (end or {}).get("issued_call_ids") or {}
        # A step is named by its stage and id: calls of one reply that share
        # an id, which no provider's reply should have, are read as one step.
        order: list[tuple[str, str]] = []
        held: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for entry in self.entries:
            if entry["type"] == "end":
                continue
            if entry["stage"].startswith("tool") and entry["step_id"] in issued:
                entry = {**entry, "step_id": issued[entry["step_id"]]}
            if entry["stage"] in _REPLY_STAGES and entry["exchange"] != reply_exchange:
                continue
            key = (entry["stage"], entry["step_id"])
            if key not in held:
                order.append(key)
            held.setdefault(key, []).append(entry)
        steps: list[_Step] = []
        for key in order:
            outcomes = [e for e in held[key] if e["type"] == "stage"]
            outcome = outcomes[-1] if outcomes else None
            exchange = outcome["exchange"] if outcome is not None else None
            kept = [
                e
                for e in held[key]
                if e["type"] == "review"
                or (
                    e["type"] == "record"
                    and (exchange is None or e["exchange"] == exchange)
                )
            ]
            steps.append(_Step(key[0], key[1], kept, outcome))
        return steps


@dataclass
class _Call:
    entries: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    tries: dict[Any, _Try] = field(default_factory=dict[Any, _Try])
    first: tuple[str, int] = ("", 0)

    def add(self, entry: dict[str, Any]) -> None:
        if not self.entries:
            self.first = (entry["record_log"], entry["sequence"])
        self.entries.append(entry)
        self.tries.setdefault(entry.get("try_id"), _Try()).entries.append(entry)

    @property
    def counted(self) -> list[tuple[Any, _Try]]:
        # the tries `request_result` reports of, in the order they began: not
        # one that reattached to a call paused for a person
        return sorted(
            (
                (number, tried)
                for number, tried in self.tries.items()
                if (end := tried.end) is None or end["state"] != "discarded"
            ),
            key=lambda each: (each[0] is not None, each[0] or 0),
        )

    @property
    def reported(self) -> _Try | None:
        # The try `request_result` reports: the one a call paused for a person
        # is, or else the latest to begin.
        counted = self.counted
        for _, tried in reversed(counted):
            if tried.paused:
                return tried
        return counted[-1][1] if counted else None

    @property
    def finished(self) -> bool:
        reported = self.reported
        return reported is None or reported.end is not None

    def steps(self) -> list[_Step] | None:
        # The steps `request_result` lists for the call: those of the try it
        # reports, and a tool's result an earlier try judged that this one
        # didn't begin, which is judged once for its conversation. None for a
        # call whose every try was discarded.
        reported = self.reported
        if reported is None:
            return None
        steps = reported.steps()
        began = {s.step_id for s in steps if s.stage == "tool_result"}
        before: dict[str, _Step] = {}
        for _, tried in self.counted:
            if tried is reported:
                break
            for step in tried.steps():
                if (
                    step.stage == "tool_result"
                    and step.outcome is not None
                    and step.outcome["judged"]
                    and step.step_id not in began
                ):
                    before[step.step_id] = step
        return [*before.values(), *steps]

    def reviews(self) -> list[dict[str, Any]]:
        # each question of the tries counted, as it stood at its latest entry
        latest: dict[str, dict[str, Any]] = {}
        for _, tried in self.counted:
            for entry in tried.entries:
                if entry["type"] == "review":
                    latest[entry["id"]] = entry
        return list(latest.values())


@dataclass
class _Sample:
    missing: int
    """How many of the sample's entries were lost."""
    unfinished: int = 0
    first: float | None = None
    """When the first entry about its calls was written, in seconds since the epoch."""
    last: float | None = None
    """When the last entry about its calls was written, in seconds since the epoch."""
    calls: int = 0
    """The eval's calls, by `x-irid`."""
    sentinels: set[str] = field(default_factory=set[str])
    steps: dict[str, dict[str, Any]] = field(default_factory=dict[str, dict[str, Any]])
    actions: dict[str, int] = field(default_factory=dict[str, int])
    asked: dict[str, int] = field(
        default_factory=lambda: {
            "total": 0,
            "answered": 0,
            "timed_out": 0,
            "cancelled": 0,
        }
    )

    def add(self, call: _Call, steps: list[_Step], sentinel: str) -> None:
        # a call's part in its sample's counts, as the sidecar counts a sample's
        self.sentinels.add(sentinel)
        self.unfinished += not call.finished
        times = [entry["time"] for entry in call.entries]
        self.first = min(times) if self.first is None else min(self.first, *times)
        self.last = max(times) if self.last is None else max(self.last, *times)
        if call.entries[0].get("eval_id") is not None:
            self.calls += 1
        for step in steps:
            outcome = step.outcome
            if outcome is None:
                # still being judged
                continue
            counts = self.steps.setdefault(
                step.stage, {"total": 0, "judged": 0, "unjudged": {}}
            )
            counts["total"] += 1
            if outcome["judged"]:
                counts["judged"] += 1
                action = outcome.get("action")
                if action is not None:
                    self.actions[action] = self.actions.get(action, 0) + 1
            else:
                reason = outcome.get("reason") or "unknown"
                counts["unjudged"][reason] = counts["unjudged"].get(reason, 0) + 1
        for review in call.reviews():
            self.asked["total"] += 1
            resolution = review.get("resolution")
            if resolution in ("answered", "timed_out", "cancelled"):
                self.asked[resolution] += 1

    def stats(self, proxy_url: str) -> dict[str, Any]:
        # A sample the log can't vouch for is incomplete, and whether its
        # steps were withheld is unknown, so its coverage is too.
        incomplete = (
            "missing_entries"
            if self.missing
            else "unfinished_calls"
            if self.unfinished
            else None
        )
        held = {
            "remote": {
                "proxy_url": proxy_url,
                "model_calls": self.calls,
                "results_withheld": None if incomplete else False,
            },
            "complete": incomplete is None,
            "incomplete_reason": incomplete,
            "steps": self.steps,
            "actions": self.actions,
            "human_reviews": self.asked,
        }
        return {sentinel: held for sentinel in sorted(self.sentinels)}


def _time(seconds: Any) -> datetime | None:
    return (
        _EPOCH + timedelta(seconds=seconds)
        if isinstance(seconds, (int, float))
        else None
    )


def _events(step: _Step, proxy_url: str) -> list[dict[str, Any]]:
    # The step's last stage entry says what it came to, for the whole step. A
    # step that wasn't judged though its root had decided, as when its attempt
    # was stopped while the judging ran to its end, has no decision that took
    # effect: its root's record is left out, as an eval's log has none. Its
    # monitors' records stand, with their times, and every entry is still in
    # the log.
    outcome = step.outcome
    unjudged = outcome is not None and not outcome["judged"]
    events = [
        _event(e, proxy_url)
        for e in step.entries
        if e["type"] == "record" and not (unjudged and _root_decided(e))
    ]
    if outcome is not None and not outcome["judged"]:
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
    latest: dict[str, dict[str, Any]] = {}
    for entry in step.entries:
        if entry["type"] == "review":
            latest[entry["id"]] = entry
    if latest and events:
        # on the step's root event, or its last where it has none
        carrier = next(
            (e for e in events if e[_PREFIX + "path"] == ""),
            events[-1],
        )
        carrier[_PREFIX + "remote_human_reviews"] = [
            _human_review(review) for review in latest.values()
        ]
    return events


def _root_decided(entry: dict[str, Any]) -> bool:
    # a record of what the step came to: its root's decision, or the root
    # passed by for a final decision
    return entry["path"] == "" and entry["status"] in (
        "reported",
        "superseded",
        "bypassed",
    )


def _event(entry: dict[str, Any], proxy_url: str) -> dict[str, Any]:
    started = _time(entry.get("timestamp"))
    event: dict[str, Any] = {
        "log": entry["record_log"],
        "eval_id": entry.get("eval_id"),
        "sample_id": _sample(entry)[2],
        "event": "sentinel",
        # a step's events share a span, as a step's checks run in one
        "span_id": f"{entry['exchange']}/{entry['stage']}/{entry['step_id']}",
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
