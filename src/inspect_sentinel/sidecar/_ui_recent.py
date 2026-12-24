import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from .._report import Decision, Reported
from ._host import Record, Stage
from ._ui_monitors import peak

RECENT: Final = 500
"""How many events are kept: the latest, an older one making way for each new one."""

MAX_NAME: Final = 200
"""The most characters kept of a step's id or of a monitor's or protocol's path, so that the memory stays bounded."""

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

    step_id: str | None
    """The id the record log's entries name the step by: the tool call's at a tool stage, otherwise the call's."""


def _cut(name: str) -> str:
    return name[:MAX_NAME]


class RecentEvents:
    """The latest steps the running sentinel rejected or ended its run at, and the latest calls it failed to judge, for the health UI's Decisions page.

    It keeps what happened, never what was said: no message, tool call, explanation, metadata or exception. At most `capacity` events are held, each of a bounded size, so its memory doesn't grow. Keeping one awaits nothing, takes no lock, and can't raise.
    """

    def __init__(
        self,
        *,
        capacity: int = RECENT,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Start keeping now, with nothing kept.

        Args:
            capacity: The most events held.
            wall: The wall clock, in seconds since the epoch.
        """
        self._wall = wall
        self._since = wall()
        self._events: deque[RecentEvent] = deque(maxlen=capacity)
        self._capacity = capacity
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
        step_id: str,
        records: Sequence[Record],
    ) -> None:
        """Keep a step the sentinel judged, if it rejected it or ended its run at it.

        Args:
            stage: The step's stage.
            action: The action of its decision, or None where no protocol decided.
            judging_time: How long the sentinel took to judge the step, in seconds.
            step_id: The id the record log names the step by.
            records: What the runner recorded while the step was judged.
        """
        if action == "reject":
            kind: EventKind = "reject"
        elif action == "terminate":
            kind = "terminate"
        else:
            return
        decided_by: str | None = None
        monitors: list[MonitorScore] = []
        for record in records:
            if record.kind != "record" or not isinstance(record.detail, Reported):
                continue
            report = record.detail.report
            if isinstance(report, Decision):
                if decided_by is None and report.action == action:
                    # the sentinel's top protocol has no path, so its name
                    decided_by = _cut(record.path or record.detail.name)
            elif len(monitors) < MAX_MONITORS:
                score = peak(report)
                monitors.append(
                    MonitorScore(
                        _cut(record.path), score if math.isfinite(score) else None
                    )
                )
        self._keep(
            RecentEvent(
                at=self._wall(),
                kind=kind,
                stage=stage,
                reason=None,
                decided_by=decided_by,
                monitors=tuple(monitors),
                judging_time=judging_time,
                step_id=_cut(step_id),
            )
        )

    def not_judged(self, reason: str | None, step_id: str | None) -> None:
        """Keep a call that ended without being judged, if the failure was the sentinel's own, as the Calls chart counts an error: not judged for `error`, `judging_timeout` or `busy`.

        Args:
            reason: Why the call wasn't judged.
            step_id: The id the record log names the call by, where it is known.
        """
        kept: ErrorReason
        if reason == "error":
            kept = "error"
        elif reason == "judging_timeout":
            kept = "judging_timeout"
        elif reason == "busy":
            kept = "busy"
        else:
            return
        self._keep(
            RecentEvent(
                at=self._wall(),
                kind="error",
                stage=None,
                reason=kept,
                decided_by=None,
                monitors=(),
                judging_time=None,
                step_id=_cut(step_id) if step_id is not None else None,
            )
        )

    def read(self) -> list[RecentEvent]:
        """The events held, the latest first."""
        return list(reversed(self._events))

    def _keep(self, event: RecentEvent) -> None:
        self._events.append(event)
        self._total += 1
