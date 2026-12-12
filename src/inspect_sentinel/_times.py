from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import NamedTuple


@dataclass(frozen=True)
class Fetched:
    """One call a monitor or protocol function made through `Host.fetch`."""

    endpoint: str
    """The name the function asked for."""

    method: str
    """The HTTP method."""

    status: int | None
    """The HTTP status returned. None where `fetch` raised."""

    error: str | None
    """The `FetchError`'s `kind` where `fetch` raised, or `cancelled` where the call was cancelled before it ended, as when a sibling decided `terminate`. None where a status was returned."""

    attempts: int
    """How many times the request was sent. 0 for an unknown endpoint or a method not allowed, and 0 for a call that was cancelled, because `Host.fetch` cannot know how many times the host sent it."""

    time: float
    """How long the call took, in seconds, with its retries and waits."""


@dataclass(frozen=True)
class FunctionTimes:
    """When the function a record is about ran on the step, under the names a `SentinelEvent` uses. For a `cancelled` or `bypassed` record, which names an instance, it spans the functions of the instance that ran in that invocation."""

    timestamp: datetime
    """When it started, in UTC."""

    completed: datetime
    """When it returned, raised or was cancelled, in UTC. A `decide_final()` or superseded decision is recorded later than this."""

    working_time: float
    """Seconds it took, less the time it, or a function it ran, waited for a person."""

    fetches: tuple[Fetched, ...] = ()
    """The calls it made through `Host.fetch`, and the calls of each function it ran that returned None, which makes no record of its own. Each function's calls are in the order made; those of a function that returned None follow the calls this one had made when it returned. A function's calls go with the first record made of its run; a later record of the same run, such as a `superseded` one, carries none. Where every function up to the root returned None, no record is made that could carry them, and they are not recorded."""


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
        # the calls it made through Host.fetch, and whether a FunctionTimes
        # has carried them yet
        self.fetches: list[Fetched] = []
        self.handed_over = False

    def end(self) -> None:
        self.ended = now()


def compute_times(runs: Sequence[FunctionRun]) -> FunctionTimes:
    # an instance's functions run one after another
    started = runs[0].started
    ended = runs[-1].ended or now()
    waits = [wait for run in runs for wait in run.waits]
    # a run's calls go with the first times computed for it, so that a later
    # record of the same run does not count them again
    fetches = tuple(
        fetched for run in runs if not run.handed_over for fetched in run.fetches
    )
    for run in runs:
        run.handed_over = True
    return FunctionTimes(
        timestamp=started.wall,
        completed=ended.wall,
        working_time=max(
            0.0,
            ended.clock - started.clock - _waited(waits, started.clock, ended.clock),
        ),
        fetches=fetches,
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
