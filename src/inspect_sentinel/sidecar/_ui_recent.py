import math
import re
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from .._report import Decision, Reported
from ._host import Record, Stage
from ._ui_monitors import peak

RECENT_DECISIONS: Final = 400
"""How many rejected or ended steps are kept: the latest, an older one making way for each new one."""

RECENT_ERRORS: Final = 100
"""How many calls the sentinel failed to judge are kept, apart from the steps, so that a spell of refusing calls as busy can't push the steps out."""

MAX_NAME: Final = 200
"""The most characters kept of a monitor's or protocol's path, so that the memory stays bounded."""

_CALL_ID: Final = re.compile(r"[A-Za-z0-9_.:-]{1,128}", re.ASCII)
# what a call's id looks like when the proxy or an eval made it: a call whose id
# is anything else is kept without it, as the page shows no text an agent chose

MAX_MONITORS: Final = 20
"""The most monitors' scores kept for one event."""

EventKind = Literal["reject", "terminate", "error"]

ErrorReason = Literal["error", "judging_timeout", "busy"]
"""Why a call was not judged, of the reasons that are the sentinel's own failures: `ERRORS`."""


@dataclass(frozen=True)
class MonitorScore:
    """What one monitor scored a step."""

    path: str
    """The monitor instance's path."""

    score: float | None
    """Its score, the highest dimension of a structured one; None where it isn't a finite number."""


@dataclass(frozen=True)
class RecentEvent:
    """One step the sentinel rejected or ended its run at, or one call it failed to judge."""

    number: int
    """Its number among the events since keeping began, from 1."""

    at: float
    """When it was kept, in seconds since the epoch."""

    kind: EventKind

    stage: Stage | None
    """The step's stage; None for a call the sentinel failed to judge."""

    reason: ErrorReason | None
    """Why a call wasn't judged; None for a decision."""

    decided_by: str | None
    """The path of the first protocol that returned a decision of the step's action, or its name for the sentinel's top protocol, which has no path; None where none did, as where an `escalate` nothing handled became the `terminate`."""

    monitors: tuple[MonitorScore, ...]
    """The monitors that reported on the step, in the order they reported, `MAX_MONITORS` at most."""

    judging_time: float | None
    """How long the sentinel took to judge the step, in seconds; None for a call it failed to judge."""

    call_id: str | None
    """The id the record log's entries name the call by, its `request_id` for an eval's call and otherwise its `exchange`; None where it isn't known, or doesn't look like an id."""


def _cut(name: str) -> str:
    return name[:MAX_NAME]


def plain_id(id: str | None) -> str | None:
    """An id as the health UI shows it: itself if it is 1 to 128 letters, digits, `_`, `.`, `:` and `-`, and otherwise None, so that no other text is shown as an id."""
    if id is None or _CALL_ID.fullmatch(id) is None:
        return None
    return id


def step_reports(
    action: str | None, records: Sequence[Record]
) -> tuple[str | None, tuple[MonitorScore, ...]]:
    """What the health UI keeps of what was recorded while a step was judged: who decided it, and what each monitor scored it. Nothing a report said is kept: no explanation, reference or metadata.

    Args:
        action: The action of the step's decision, or None where no protocol decided.
        records: What the runner recorded while the step was judged.

    Returns:
        The path of the first protocol that returned a decision of `action`, or its name for the sentinel's top protocol, which has no path, and None where none did; and the monitors that reported, in the order they reported, `MAX_MONITORS` at most.
    """
    decided_by: str | None = None
    monitors: list[MonitorScore] = []
    for record in records:
        if record.kind != "record" or not isinstance(record.detail, Reported):
            continue
        report = record.detail.report
        if isinstance(report, Decision):
            if decided_by is None and action is not None and report.action == action:
                # the sentinel's top protocol has no path, so its name
                decided_by = _cut(record.path or record.detail.name)
        elif len(monitors) < MAX_MONITORS:
            score = peak(report)
            monitors.append(
                MonitorScore(_cut(record.path), score if math.isfinite(score) else None)
            )
    return decided_by, tuple(monitors)


class RecentEvents:
    """The latest steps the running sentinel rejected or ended its run at, and the latest calls it failed to judge, for the health UI's Decisions page.

    It keeps what happened, never what was said: no message, tool call or its id, explanation, metadata or exception. At most `capacity` events are held, each of a bounded size, so its memory doesn't grow. Keeping one awaits nothing, takes no lock, and can't raise.
    """

    def __init__(
        self,
        *,
        decisions: int = RECENT_DECISIONS,
        errors: int = RECENT_ERRORS,
        wall: Callable[[], float] = time.time,
        since: float | None = None,
    ) -> None:
        """Start keeping now, with nothing kept.

        Args:
            decisions: The most rejected or ended steps held.
            errors: The most calls the sentinel failed to judge held.
            wall: The wall clock, in seconds since the epoch.
            since: When keeping began, where the caller read the clock itself so that all it keeps began at one instant; None to read it now.
        """
        self._wall = wall
        self._since = wall() if since is None else since
        self._decisions: deque[RecentEvent] = deque(maxlen=decisions)
        self._errors: deque[RecentEvent] = deque(maxlen=errors)
        self._capacity = decisions + errors
        self._total = 0

    @property
    def since(self) -> float:
        """When keeping began, in seconds since the epoch."""
        return self._since

    @property
    def capacity(self) -> int:
        """The most events held."""
        return self._capacity

    @property
    def total(self) -> int:
        """How many events there have been since keeping began, those no longer held among them."""
        return self._total

    def decided(
        self,
        stage: Stage,
        action: str | None,
        judging_time: float,
        call_id: str | None,
        records: Sequence[Record],
    ) -> int | None:
        """Keep a step the sentinel judged, if it rejected it or ended its run at it.

        Args:
            stage: The step's stage.
            action: The action of its decision, or None where no protocol decided.
            judging_time: How long the sentinel took to judge the step, in seconds.
            call_id: The id the record log names the step's call by, where it is known.
            records: What the runner recorded while the step was judged.

        Returns:
            The number of the event kept, or None where none was.
        """
        if action == "reject":
            kind: EventKind = "reject"
        elif action == "terminate":
            kind = "terminate"
        else:
            return None
        decided_by, monitors = step_reports(action, records)
        self._total += 1
        self._decisions.append(
            RecentEvent(
                number=self._total,
                at=self._wall(),
                kind=kind,
                stage=stage,
                reason=None,
                decided_by=decided_by,
                monitors=monitors,
                judging_time=judging_time,
                call_id=plain_id(call_id),
            )
        )
        return self._total

    def not_judged(self, reason: str | None, call_id: str | None) -> int | None:
        """Keep a call that ended without being judged, if the failure was the sentinel's own, as the Calls chart counts an error: not judged for `error`, `judging_timeout` or `busy`.

        Args:
            reason: Why the call wasn't judged.
            call_id: The id the record log names the call by, where it is known.

        Returns:
            The number of the event kept, or None where none was.
        """
        kept: ErrorReason
        if reason == "error":
            kept = "error"
        elif reason == "judging_timeout":
            kept = "judging_timeout"
        elif reason == "busy":
            kept = "busy"
        else:
            return None
        self._total += 1
        self._errors.append(
            RecentEvent(
                number=self._total,
                at=self._wall(),
                kind="error",
                stage=None,
                reason=kept,
                decided_by=None,
                monitors=(),
                judging_time=None,
                call_id=plain_id(call_id),
            )
        )
        return self._total

    def read(self) -> list[RecentEvent]:
        """The events held, the latest first."""
        return sorted(
            [*self._decisions, *self._errors],
            key=lambda event: event.number,
            reverse=True,
        )
