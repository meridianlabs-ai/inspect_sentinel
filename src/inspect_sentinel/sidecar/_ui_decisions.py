import time
from array import array
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Final, get_args

from ._host import Stage
from ._ui_calls import TIME_BINS, time_bin

STAGE_ORDER: Final[tuple[Stage, ...]] = get_args(Stage)
"""The stages in the order a call reaches them, which is the order of the rows."""

ACTIONS: Final = ("proceed", "modify", "reject", "terminate")
"""The actions a step's decision can have once the sentinel has run: an `escalate` nothing handled reaches the handler as a `terminate`."""


@dataclass(frozen=True)
class StageCounted:
    """What the sentinel decided at one stage, since counting began."""

    stage: Stage

    proceed: int
    modify: int
    reject: int
    terminate: int

    undecided: int
    """Steps the sentinel judged without any protocol deciding, which go on as they are."""

    judging: tuple[int, ...]
    """How many of the steps counted took each bin of judging time, `TIME_BINS` of them."""


class _Tally:
    __slots__ = ("actions", "undecided", "judging")

    def __init__(self) -> None:
        self.actions = dict.fromkeys(ACTIONS, 0)
        self.undecided = 0
        self.judging = array("q", [0]) * TIME_BINS


class DecisionCounts:
    """What the running sentinel decided at each stage it watches, since counting began, for the health UI's Decisions table.

    It counts each step the sentinel judged once, under the action of its decision, with how long the judging took. It keeps counts only, and never a step, a call or a decision's explanation.

    Its memory is fixed when it is made: for each stage, five integers and an array of `TIME_BINS` 8-byte integers. The rows are the stages it is made with, and a step of any other stage is not counted. Counting is a few integer operations, with nothing awaited and no lock, and can't raise.
    """

    def __init__(
        self,
        stages: Iterable[Stage],
        *,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Start counting now, with nothing counted.

        Args:
            stages: The stages the sentinel watches, in any order.
            wall: The wall clock, in seconds since the epoch, read once for when counting began.
        """
        self._since = wall()
        watched = frozenset(stages)
        self._tallies: dict[Stage, _Tally] = {
            stage: _Tally() for stage in STAGE_ORDER if stage in watched
        }

    @property
    def since(self) -> float:
        """When counting began, in seconds since the epoch."""
        return self._since

    @property
    def nbytes(self) -> int:
        """The bytes the arrays of counts take, which never change."""
        return sum(
            len(tally.judging) * tally.judging.itemsize
            for tally in self._tallies.values()
        )

    def judged(self, stage: Stage, action: str | None, judging_time: float) -> None:
        """Count a step the sentinel judged.

        Args:
            stage: The step's stage.
            action: The action of its decision, or None where no protocol decided. An action that is none of `ACTIONS` is counted in the judging time only.
            judging_time: How long the sentinel took to judge the step, in seconds.
        """
        tally = self._tallies.get(stage)
        if tally is None:
            return
        if action is None:
            tally.undecided += 1
        elif action in tally.actions:
            tally.actions[action] += 1
        tally.judging[time_bin(judging_time)] += 1

    def read(self) -> list[StageCounted]:
        """What each stage counted, in the order a call reaches them."""
        return [
            StageCounted(
                stage=stage,
                proceed=tally.actions["proceed"],
                modify=tally.actions["modify"],
                reject=tally.actions["reject"],
                terminate=tally.actions["terminate"],
                undecided=tally.undecided,
                judging=tuple(tally.judging),
            )
            for stage, tally in self._tallies.items()
        ]
