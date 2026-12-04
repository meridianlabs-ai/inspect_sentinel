from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from ._frames import pandas, proxy_of, records, sample_key, sample_stats, withheld

if TYPE_CHECKING:
    from pandas import DataFrame  # pyright: ignore[reportMissingTypeStubs]

_STEPS = "`sentinel_steps()`"
_SAMPLES = "`samples_df(logs, columns=SampleSentinelStats)`"
_NEEDED = (
    "eval_id",
    "sample_id",
    "sentinel",
    "proxy_url",
    "request_id",
    "stage",
    "reports",
    "action",
    "judged",
    "human_reviews",
    "coverage",
)
_BY = ("sentinel", "stage", "eval_id")


@dataclass(frozen=True)
class SentinelSummary:
    """What sentinels did, counted two ways that are never added together.

    `events` is read from the log's sentinel events, and counts a generate as one step. `stats` is read from the samples' `sentinel_stats`, and a sidecar's count there is of each request Inspect sent through it, a retry included.
    """

    events: DataFrame
    """The table of steps, summed up by group. Its columns are the groups', then `steps`; `counted_steps`, those of logs that say of each step whether it was judged, with `judged` and `unjudged` (counts here, where `SentinelStepCounts` gives `unjudged` by reason) and `coverage_rate` (`judged` of `counted_steps`, `None` where there are none); `withheld_steps` and `unknown_steps`, the rest; `reject_rate`, `modify_rate`, `terminate_rate` and `human_review_rate` (steps a person was asked about), as shares of `steps`; and `monitor_working_time_median` and `monitor_working_time_p95` (a monitor's working time, a person's wait taken out) and `human_time_median` and `human_time_p95` (the time a person took to answer), in seconds, `None` where no time was recorded."""

    stats: DataFrame
    """The samples' own `sentinel_stats`, added up by sentinel over the samples whose stats are complete, and by eval where the steps are. Its columns are `sentinel` (the stats' key), `samples`, those added up; `incomplete_samples`, those left out, with `incomplete_reasons`, how many for each reason; `withheld_samples` and `unknown_samples`, those through a sidecar that withholds its results, or didn't say; `steps`, `actions` and `human_reviews`, `None` where no sample has them, and `model_calls` and `unrecorded_calls` (those that can't be verified), over the samples added up; and, over every sample, complete or not, `model_calls_all_samples`, the model calls Inspect sent through it, `unrecorded_calls_all_samples`, those of them that can't be verified, and `missing_calls`, how many more those calls are in each sample than the calls the steps passed in name by `x-irid`, which counts a call whose records were lost but also one with nothing to judge (it reached no stage the sentinel watches or, from a sidecar that sends its full results, it was judged and every monitor and protocol abstained), and which, in a sample resumed from a checkpoint, the earlier attempts' steps can offset, with `unattributed_samples`, those left out of it since several sidecars at one address can't be told apart on their events."""


def summarize_sentinel(
    steps: DataFrame,
    samples: DataFrame,
    by: Sequence[Literal["sentinel", "stage", "eval_id"]] = ("sentinel",),
) -> SentinelSummary:
    """Sum up what sentinels did.

    A step that isn't in the log is never counted as one that wasn't judged: what a sidecar withheld is counted apart, as is what a log can't say, and calls no step names, which include calls with nothing to judge, are `missing_calls`.

    Everything passed in is summed up. To sum up a period, choose the samples in it first, by a sample or eval column you trust for it, and keep every step of those samples, so that `events` and `stats` cover the same samples. Filtering the steps by their own times as well drops steps of samples `stats` still counts, and a sidecar's call none of whose steps is kept is counted in `missing_calls`.

    Args:
        steps: The table of steps, from `sentinel_steps()`.
        samples: The samples it was made with, from `samples_df(logs, columns=SampleSentinelStats)`.
        by: What to group the steps by: any of `"sentinel"` (a sentinel's key in the samples' stats, as `stats` has it), `"stage"` and `"eval_id"`. None of them sums up every step in one row.

    Raises:
        ValueError: If `by` names another column, or a frame with rows lacks a column.
    """
    unknown = [name for name in by if name not in _BY]
    if unknown:
        raise ValueError(f"Steps are grouped by any of {_BY}, not by {unknown}.")
    every = records(steps, _NEEDED, _STEPS)
    read = records(samples, ("eval_id", "sample_id", "sentinel_stats"), _SAMPLES)
    return SentinelSummary(
        events=_summed(every, tuple(by)),
        stats=_totals(every, read, "eval_id" in by),
    )


_STEP_COLUMNS = [
    "steps",
    "counted_steps",
    "judged",
    "unjudged",
    "coverage_rate",
    "withheld_steps",
    "unknown_steps",
    "reject_rate",
    "modify_rate",
    "terminate_rate",
    "human_review_rate",
    "monitor_working_time_median",
    "monitor_working_time_p95",
    "human_time_median",
    "human_time_p95",
]


def _summed(steps: list[dict[str, Any]], by: tuple[str, ...]) -> DataFrame:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for step in steps:
        groups.setdefault(tuple(step[name] for name in by), []).append(step)
    rows = [
        {**dict(zip(by, key, strict=True)), **_measures(group)}
        for key, group in sorted(groups.items(), key=lambda g: tuple(map(str, g[0])))
    ]
    frame = pandas().DataFrame(rows, columns=[*by, *_STEP_COLUMNS], dtype=object)
    return cast("DataFrame", frame)


def _measures(steps: list[dict[str, Any]]) -> dict[str, Any]:
    counted = [s for s in steps if s["coverage"] == "counted"]
    judged = sum(bool(s["judged"]) for s in counted)
    # a sidecar that withholds its results sends no times. A monitor that
    # raised took its time too
    monitor_times = [
        report["working_time"]
        for step in steps
        for report in step["reports"]
        if report["kind"] == "observation"
        and report["status"] in ("reported", "error")
        and report["working_time"] is not None
    ]
    human_times = [
        seconds
        for step in steps
        for review in step["human_reviews"]
        if (seconds := _answered_in(review)) is not None
    ]

    def share(held: int) -> float:
        return held / len(steps)

    return {
        "steps": len(steps),
        "counted_steps": len(counted),
        "judged": judged,
        "unjudged": len(counted) - judged,
        "coverage_rate": judged / len(counted) if counted else None,
        "withheld_steps": sum(s["coverage"] == "withheld" for s in steps),
        "unknown_steps": sum(s["coverage"] == "unknown" for s in steps),
        "reject_rate": share(sum(s["action"] == "reject" for s in steps)),
        "modify_rate": share(sum(s["action"] == "modify" for s in steps)),
        "terminate_rate": share(sum(s["action"] == "terminate" for s in steps)),
        "human_review_rate": share(sum(bool(s["human_reviews"]) for s in steps)),
        "monitor_working_time_median": _quantile(monitor_times, 0.5),
        "monitor_working_time_p95": _quantile(monitor_times, 0.95),
        "human_time_median": _quantile(human_times, 0.5),
        "human_time_p95": _quantile(human_times, 0.95),
    }


def _answered_in(review: dict[str, Any]) -> float | None:
    # a question closed just after its answer was taken keeps an answer that
    # took no effect, so what counts is how it ended
    asked, answered = review["asked"], review["answered"]
    if review["resolution"] != "answered" or asked is None or answered is None:
        return None
    to_datetime = pandas().to_datetime
    waited = to_datetime(answered, utc=True) - to_datetime(asked, utc=True)
    return cast("float", waited.total_seconds())


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(pandas().Series(values, dtype="float64").quantile(q))


_TOTAL_COLUMNS = [
    "sentinel",
    "samples",
    "incomplete_samples",
    "incomplete_reasons",
    "withheld_samples",
    "unknown_samples",
    "steps",
    "actions",
    "human_reviews",
    "model_calls",
    "unrecorded_calls",
    "model_calls_all_samples",
    "unrecorded_calls_all_samples",
    "missing_calls",
    "unattributed_samples",
]


def _totals(
    steps: list[dict[str, Any]], samples: list[dict[str, Any]], by_eval: bool
) -> DataFrame:
    # the calls through each sidecar that the log has a record of
    logged: dict[tuple[Any, ...], set[Any]] = {}
    for step in steps:
        if step["proxy_url"] is not None and step["request_id"] is not None:
            at = (*sample_key(step), step["proxy_url"])
            logged.setdefault(at, set()).add(step["request_id"])
    totals: dict[tuple[Any, ...], dict[str, Any]] = {}
    for sample in samples:
        held = sample_stats(sample)
        at_address = Counter(proxy_of(stats) for stats in held.values())
        for name, stats in held.items():
            key = (sample["eval_id"], name) if by_eval else (name,)
            total = totals.setdefault(
                key,
                {
                    **({"eval_id": sample["eval_id"]} if by_eval else {}),
                    "sentinel": name,
                    **_no_totals(),
                },
            )
            proxy = proxy_of(stats)
            calls = logged.get((*sample_key(sample), proxy), ())
            # none is none of any of theirs
            known = at_address[proxy] == 1 or not calls
            _add(total, stats, len(calls) if known else None)
    rows = [totals[key] for key in sorted(totals, key=lambda k: tuple(map(str, k)))]
    columns = [*(["eval_id"] if by_eval else []), *_TOTAL_COLUMNS]
    return cast("DataFrame", pandas().DataFrame(rows, columns=columns, dtype=object))


def _no_totals() -> dict[str, Any]:
    return {
        "samples": 0,
        "incomplete_samples": 0,
        "incomplete_reasons": {},
        "withheld_samples": 0,
        "unknown_samples": 0,
        "steps": None,
        "actions": None,
        "human_reviews": None,
        "model_calls": 0,
        "unrecorded_calls": 0,
        "model_calls_all_samples": 0,
        "unrecorded_calls_all_samples": 0,
        "missing_calls": 0,
        "unattributed_samples": 0,
    }


def _add(total: dict[str, Any], stats: dict[str, Any], logged: int | None) -> None:
    remote = stats.get("remote")
    if remote:
        calls = remote.get("model_calls") or 0
        total["model_calls_all_samples"] += calls
        total["unrecorded_calls_all_samples"] += remote.get("unrecorded_calls") or 0
        if logged is None:
            total["unattributed_samples"] += 1
        else:
            total["missing_calls"] += max(calls - logged, 0)
        said = withheld(stats)
        total["withheld_samples"] += said is True
        total["unknown_samples"] += said is None
    if not stats.get("complete", True):
        total["incomplete_samples"] += 1
        reason = stats.get("incomplete_reason") or "unknown"
        reasons = total["incomplete_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1
        return
    total["samples"] += 1
    if remote:
        for name in ("model_calls", "unrecorded_calls"):
            total[name] += remote.get(name) or 0
    for name in ("steps", "actions", "human_reviews"):
        counts = stats.get(name)
        if counts is not None:
            total[name] = _added(total[name] or {}, counts)


def _added(total: dict[str, Any], counts: dict[str, Any]) -> dict[str, Any]:
    added = dict(total)
    for key, value in counts.items():
        if isinstance(value, dict):
            held = cast("dict[str, Any]", value)
            added[key] = _added(added.get(key, {}), held)
        else:
            added[key] = added.get(key, 0) + value
    return added
