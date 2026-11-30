from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import NamedTuple


@dataclass(frozen=True)
class FunctionTimes:
    """When the function a record is about ran on the step, under the names a `SentinelEvent` uses. For a `cancelled` or `bypassed` record, which names an instance, it spans the functions of the instance that ran in that invocation."""

    timestamp: datetime
    """When it started, in UTC."""

    completed: datetime
    """When it returned, raised or was cancelled, in UTC. A `decide_final()` or superseded decision is recorded later than this."""

    working_time: float
    """Seconds it took, less the time it, or a function it ran, waited for a person."""


class Instant(NamedTuple):
    wall: datetime
    clock: float


def now() -> Instant:
    return Instant(datetime.now(timezone.utc), time.monotonic())


def clock() -> float:
    return now().clock


class Wait(NamedTuple):
    start: float
    end: float


class FunctionRun:
    # one run of one monitor or protocol function
    def __init__(self) -> None:
        self.started = now()
        self.ended: Instant | None = None
        # when it, or a function it ran, waited for a person
        self.waits: list[Wait] = []

    def end(self) -> None:
        self.ended = now()


def compute_times(runs: Sequence[FunctionRun]) -> FunctionTimes:
    # an instance's functions run one after another
    started = runs[0].started
    ended = runs[-1].ended or now()
    waits = [wait for run in runs for wait in run.waits]
    return FunctionTimes(
        timestamp=started.wall,
        completed=ended.wall,
        working_time=max(
            0.0,
            ended.clock - started.clock - _waited(waits, started.clock, ended.clock),
        ),
    )


def _waited(waits: Sequence[Wait], start: float, end: float) -> float:
    # how much of [start, end] the waits cover, a time two of them share
    # counted once
    total = 0.0
    covered = start
    for wait in sorted(waits):
        total += max(0.0, min(wait.end, end) - max(wait.start, covered))
        covered = max(covered, wait.end)
    return total
