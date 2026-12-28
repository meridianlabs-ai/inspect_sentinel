import math
import time
from array import array
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, NamedTuple, cast

from .._context import Context
from .._host import AbstainedRecorder, NoReportRecorder, ran_at
from .._report import Decision, Failed, Observation, Report, Reported
from .._step import Step
from .._times import FunctionTimes
from ._host import Stage, stage
from ._ui_calls import TIME_BINS, time_bin

SCORE_EDGES: Final = tuple(tenth / 10 for tenth in range(1, 10))
"""Where the ten bins of scores meet: 0.1, 0.2 and so on to 0.9. A bin holds its lower edge and not its upper, but for the last, which holds 1.0."""

SCORE_BINS: Final = len(SCORE_EDGES) + 1
"""How many bins of scores a monitor has, 10."""

MAX_EXCEPTION_NAME: Final = 100
"""The most characters of a failure's exception class name kept, so that the memory stays fixed: the name is whatever the monitor's code named the class."""


def score_bin(score: float) -> int:
    """The bin a score falls in, of `SCORE_BINS`: [0, 0.1) is the first and [0.9, 1.0] the last. A score below 0 falls in the first, and one above 1 in the last."""
    return bisect_right(SCORE_EDGES, score)


def peak(observation: Observation) -> float:
    # the score a protocol reads of an observation, as `max_suspicion` reads
    # it: the highest dimension of a structured one. Observation's own
    # validation makes it a finite number; one built without it is NaN here,
    # and counted as out of range, rather than raised on
    return peak_of(getattr(observation, "suspicion", None))


def peak_of(suspicion: object) -> float:
    # one pass over a structured score's dimensions, of which nothing is kept
    highest = -math.inf
    for value in (
        cast(dict[object, object], suspicion).values()
        if isinstance(suspicion, dict)
        else (suspicion,)
    ):
        if isinstance(value, float):
            number = value
        elif isinstance(value, int):
            # an int too large for a float is no finite score, whichever way
            number = (
                float(value)
                if abs(value) < _HUGE
                else (math.inf if value > 0 else -math.inf)
            )
        else:
            return math.nan
        if math.isnan(number):
            return math.nan
        highest = max(highest, number)
    return highest if highest != -math.inf else math.nan


_HUGE: Final = 1 << 1000


class Seen(NamedTuple):
    """What the health UI notes of one report as the runner records it, since a protocol above may change the decision or observation itself afterwards."""

    ran: int | None
    """The `id()` of the monitor, protocol or group the runner ran at the report's path; None where more than one ran there in the step. No reference to it is kept, so one made for a single run is freed as it would be without the UI."""

    action: str | None
    """A decision's action as it was recorded; None for an observation."""

    score: float
    """An observation's score as it was recorded, the highest dimension of a structured one, and NaN where it is no number; NaN for a decision, and for an observation of a monitor that isn't the configured one at its path, whose score is never read."""


def is_configured(known: Mapping[str, object], path: str, ran: int | None) -> bool:
    """Whether the runner ran at `path` the very instance `known` has there. `ran` is an `id()`: the configured instance is alive as long as `known` is, so no other object can have its id."""
    if ran is None:
        return False
    configured = known.get(path)
    return configured is not None and id(configured) == ran


@dataclass(frozen=True)
class MonitorRow:
    """One monitor instance of the running sentinel at one stage it watches: a row of the Overview page's Monitors table."""

    path: str
    """The instance's path, as the record log names it: its instance name under the names of the protocols above it."""

    name: str
    """The instance's name."""

    registry_name: str
    """The registry name of its factory."""

    stage: Stage
    """The stage."""


@dataclass(frozen=True)
class MonitorCounted:
    """What one row counted, since counting began."""

    row: MonitorRow

    reported: int
    """Runs that returned an observation."""

    abstained: int
    """Runs that returned None."""

    failed: int
    """Runs that raised, which the runner recorded as failed."""

    cancelled: int
    """Runs that were cancelled before they finished."""

    working: tuple[int, ...]
    """How many runs that finished, reported, abstained or failed, took each bin of working time, `TIME_BINS` of them."""

    scores: tuple[int, ...]
    """How many scores fell in each bin, `SCORE_BINS` of them."""

    score_sum: float
    """The sum of the scores counted in `scores`, each first brought into 0 to 1."""

    out_of_range: int
    """Scores reported outside 0 to 1, or that were not a number."""

    last_failure: tuple[str, datetime] | None
    """The class name of the exception of the last run that raised, cut to `MAX_EXCEPTION_NAME` characters, and when it raised, in UTC."""


class _Tally:
    # one row's counts; a fixed number of integers and two fixed arrays
    __slots__ = (
        "reported",
        "abstained",
        "failed",
        "cancelled",
        "working",
        "scores",
        "score_sum",
        "out_of_range",
        "last_failure",
    )

    def __init__(self) -> None:
        self.reported = 0
        self.abstained = 0
        self.failed = 0
        self.cancelled = 0
        self.working = array("q", [0]) * TIME_BINS
        self.scores = array("q", [0]) * SCORE_BINS
        self.score_sum = 0.0
        self.out_of_range = 0
        self.last_failure: tuple[str, datetime] | None = None


class MonitorCounts:
    """How each monitor instance of the running sentinel fared at each stage it watches, since counting began, for the health UI's Monitors table.

    It counts each run of a monitor function as the runner classified it: reported, abstained (returned None), failed (raised, and recorded as failed) or cancelled. It keeps counts only, and never a step, call, report's explanation or exception's message.

    Its memory is fixed when it is made: for each row, five integers, a float, the class name and time of the last failure, an array of `TIME_BINS` 8-byte integers of working times and one of `SCORE_BINS` of scores. The rows are those it is made with, and a run of any other instance or stage is not counted. Counting is a few integer operations, with nothing awaited and no lock, and can't raise.
    """

    def __init__(
        self,
        rows: Sequence[MonitorRow],
        *,
        known: Mapping[str, object] | None = None,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Start counting now, with nothing counted.

        Args:
            rows: The rows, in the order they are shown. A row whose path and stage are another's before it is left out: the two are one instance, and their runs can't be told apart.
            known: Each monitor and protocol of the configured sentinel, by its path, so that a run is counted only where the runner ran that very instance there: a protocol may run another monitor under a name it makes from the request it is judging, which may be a row's. None to count every run at a row's path.
            wall: The wall clock, in seconds since the epoch: read once for when counting began, and for the time of a failure that comes without its times, which the runner always gives.
        """
        self.known = known
        self._wall = wall
        self._since = wall()
        self._tallies: dict[tuple[str, Stage], _Tally] = {}
        self._rows: list[MonitorRow] = []
        for row in rows:
            key = (row.path, row.stage)
            if key not in self._tallies:
                self._tallies[key] = _Tally()
                self._rows.append(row)

    @property
    def since(self) -> float:
        """When counting began, in seconds since the epoch."""
        return self._since

    @property
    def nbytes(self) -> int:
        """The bytes the arrays of counts take, which never change."""
        return sum(
            len(tally.working) * tally.working.itemsize
            + len(tally.scores) * tally.scores.itemsize
            for tally in self._tallies.values()
        )

    def reported(
        self,
        path: str,
        stage: Stage,
        observation: Observation,
        times: FunctionTimes | None,
    ) -> None:
        """Count a run that returned an observation, with its score and working time."""
        self.scored(path, stage, peak(observation), times)

    def scored(
        self, path: str, stage: Stage, score: float, times: FunctionTimes | None
    ) -> None:
        """Count a run that returned an observation of the score, NaN where it is no number, with its working time."""
        tally = self._tallies.get((path, stage))
        if tally is None:
            return
        tally.reported += 1
        self._worked(tally, times)
        if math.isnan(score):
            tally.out_of_range += 1
            return
        if not 0.0 <= score <= 1.0:
            tally.out_of_range += 1
            score = min(1.0, max(0.0, score))
        tally.scores[score_bin(score)] += 1
        tally.score_sum += score

    def abstained(self, path: str, stage: Stage, times: FunctionTimes | None) -> None:
        """Count a run that returned None, with its working time."""
        tally = self._tallies.get((path, stage))
        if tally is None:
            return
        tally.abstained += 1
        self._worked(tally, times)

    def failed(
        self, path: str, stage: Stage, error: BaseException, times: FunctionTimes | None
    ) -> None:
        """Count a run that raised, with its working time, and keep its exception's class name, cut to `MAX_EXCEPTION_NAME` characters, and never its message, as the last failure."""
        tally = self._tallies.get((path, stage))
        if tally is None:
            return
        tally.failed += 1
        self._worked(tally, times)
        at = (
            times.completed
            if times is not None
            else datetime.fromtimestamp(self._wall(), timezone.utc)
        )
        tally.last_failure = (type(error).__name__[:MAX_EXCEPTION_NAME], at)

    def cancelled(self, path: str, stage: Stage) -> None:
        """Count a run that was cancelled. Its working time isn't counted: it was cut short, and for an instance of several functions it spans those that ran before it too."""
        tally = self._tallies.get((path, stage))
        if tally is None:
            return
        tally.cancelled += 1

    def read(self) -> list[MonitorCounted]:
        """What each row counted, in the order of the rows."""
        return [self._read(row) for row in self._rows]

    def _read(self, row: MonitorRow) -> MonitorCounted:
        tally = self._tallies[(row.path, row.stage)]
        return MonitorCounted(
            row=row,
            reported=tally.reported,
            abstained=tally.abstained,
            failed=tally.failed,
            cancelled=tally.cancelled,
            working=tuple(tally.working),
            scores=tuple(tally.scores),
            score_sum=tally.score_sum,
            out_of_range=tally.out_of_range,
            last_failure=tally.last_failure,
        )

    @staticmethod
    def _worked(tally: _Tally, times: FunctionTimes | None) -> None:
        if times is not None:
            tally.working[time_bin(times.working_time)] += 1


class CountingRecorder:
    """Hands everything the runner records to `recorder`, as it would have been handed, and then counts each run of a monitor in `counts`: a report, a failure, a cancellation, and, as a `NoReportRecorder`, a function that returned None. It is every recorder protocol `recorder` is, and a `NoReportRecorder` whether or not `recorder` is one: `no_report` is handed on only to a `recorder` that has it. A `recorder` that raises fails the layer as it would unwrapped, and the record is not counted.

    A run is counted only where the runner ran the instance `counts` knows at its path, where `counts` knows the configured instances. With `seen`, it also notes of each report, by the identity of the `Reported` recorded, which instance ran, a decision's action and an observation's score, as they were when recorded. An observation's score is read once, for both.
    """

    takes_times = True

    def __init__(
        self,
        recorder: AbstainedRecorder,
        counts: MonitorCounts | None,
        seen: dict[int, Seen] | None = None,
    ) -> None:
        self._recorder = recorder
        self._counts = counts
        self._seen = seen

    def _configured(self, path: str, ran: int | None) -> bool:
        counts = self._counts
        return (
            counts is None
            or counts.known is None
            or is_configured(counts.known, path, ran)
        )

    def _counted(self, path: str, ran: int | None) -> MonitorCounts | None:
        return self._counts if self._configured(path, ran) else None

    def record(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Report],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.record(context, factory, step, reported, times=times)
        report = reported.report
        ran = ran_at(context.path)
        if isinstance(report, Decision):
            if self._seen is not None:
                self._seen[id(reported)] = Seen(ran, report.action, math.nan)
            return
        # a monitor that isn't a configured one is neither counted nor shown,
        # so its score is not read: it costs what it does without the UI
        configured = self._configured(context.path, ran)
        score = peak(report) if configured else math.nan
        if self._seen is not None:
            self._seen[id(reported)] = Seen(ran, None, score)
        if configured and self._counts is not None:
            self._counts.scored(context.path, stage(step), score, times)

    def failed(
        self,
        context: Context,
        factory: str,
        step: Step,
        failed: Failed,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.failed(context, factory, step, failed, times=times)
        counts = self._counted(context.path, ran_at(context.path))
        if counts is not None:
            counts.failed(context.path, stage(step), failed.error, times)

    def cancelled(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.cancelled(context, factory, step, name, times=times)
        counts = self._counted(context.path, ran_at(context.path))
        if counts is not None:
            counts.cancelled(context.path, stage(step))

    def bypassed(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.bypassed(context, factory, step, name, times=times)

    def superseded(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Decision],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.superseded(context, factory, step, reported, times=times)

    def abstained(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        function: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        # counted when the runner says it returned None, which it says of
        # every such function, after this record of one that made calls
        self._recorder.abstained(context, factory, step, name, function, times=times)

    def no_report(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        function: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        inner = self._recorder
        if isinstance(inner, NoReportRecorder) and inner.takes_times:
            inner.no_report(context, factory, step, name, function, times=times)
        counts = self._counted(context.path, ran_at(context.path))
        if counts is not None:
            counts.abstained(context.path, stage(step), times)
