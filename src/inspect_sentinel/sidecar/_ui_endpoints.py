import time
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

from ._ui_calls import TIME_BINS, time_bin

Ended: TypeAlias = Literal["returned", "failed", "refused", "cancelled"]
"""How a call through `Host.fetch` ended: it returned a response, whatever its status; it raised a `FetchError` after sending a request; it raised a `FetchError` before sending any, as for a method the endpoint doesn't allow; or it was cancelled before it ended."""


@dataclass(frozen=True)
class EndpointCounted:
    """What the calls to one endpoint came to since counting began."""

    name: str
    """The endpoint's name, as `/api/configuration` names it."""

    calls: int
    """Calls that ended, however they ended."""

    errors: int
    """Calls that raised a `FetchError`."""

    times: tuple[int, ...]
    """How many of the calls that were sent and returned or raised took each bin of time, `TIME_BINS` of them."""


class _Tally:
    # one endpoint's counts: two integers and its bins of time
    __slots__ = ("calls", "errors", "times")

    def __init__(self) -> None:
        self.calls = 0
        self.errors = 0
        self.times = array("q", [0]) * TIME_BINS


class EndpointCounts:
    """What each endpoint of the server's host has been called since counting began, for the health UI's Endpoints table.

    A call is one `Host.fetch` a monitor or protocol made to an endpoint, counted once it ends, as the record log writes one entry of a run's `fetches` for it: one the host sent again counts once, whatever its attempts. It is counted however it ended: it returned a response, whatever its status, which the monitor is handed to judge; it raised a `FetchError`, which is also an error, even one raised before any request was sent, as for a method the endpoint doesn't allow; or it was cancelled, which is not an error. A call the monitor got wrong however the endpoint is configured, which raises `ValueError` before any request, is not a call, as the record log doesn't write it. A call naming an endpoint that isn't configured is not counted: it has no row, and was never sent.

    The time of a call that was sent and returned or raised is how long it took, as the monitor waited for it, with its retries and the waits between them, counted in one of `TIME_BINS` bins of time, so that its percentiles can be read as the judging time's are. A cancelled call's time is not counted, as it didn't finish, and nor is that of a call refused before any request was sent, so that many refusals can't make an endpoint look fast.

    Its memory is fixed when it is made: for each endpoint, two integers and `TIME_BINS` 8-byte integers. Counting is a dictionary lookup, a clock's reading and a few integer operations, with nothing awaited and no lock, and can't raise.
    """

    def __init__(
        self,
        names: Sequence[str],
        *,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Start counting now, with nothing counted.

        Args:
            names: The endpoints' names, in the order they are shown.
            clock: A monotonic clock, in seconds, read as each call begins and ends.
            wall: The wall clock, in seconds since the epoch, read once for when counting began.
        """
        self._since = wall()
        self._clock = clock
        self._tallies = {name: _Tally() for name in names}

    @property
    def since(self) -> float:
        """When counting began, in seconds since the epoch."""
        return self._since

    def began(self) -> float:
        """A reading of the clock as a call begins, to hand to `ended`."""
        return self._clock()

    def ended(self, name: str, began: float, ended: Ended) -> None:
        """Count a call to the endpoint `name` that ended now, having begun at `began`; a name not counted is not."""
        tally = self._tallies.get(name)
        if tally is None:
            return
        tally.calls += 1
        if ended == "failed" or ended == "refused":
            tally.errors += 1
        if ended == "cancelled" or ended == "refused":
            return
        tally.times[time_bin(self._clock() - began)] += 1

    def read(self) -> list[EndpointCounted]:
        """What each endpoint counted, in the order of the names."""
        return [
            EndpointCounted(name, tally.calls, tally.errors, tuple(tally.times))
            for name, tally in self._tallies.items()
        ]
