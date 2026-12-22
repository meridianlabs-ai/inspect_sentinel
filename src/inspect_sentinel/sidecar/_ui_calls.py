import math
import time
from array import array
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from ._ui_models import Window

BASE_SECONDS: Final = 15
"""The span of the recorder's own buckets, in seconds. Each window's buckets are made of whole numbers of them."""

WINDOWS: Final[dict[Window, tuple[int, int]]] = {
    "15m": (60, 15),
    "1h": (60, 60),
    "6h": (72, 300),
    "24h": (96, 900),
}
"""For each window: how many buckets it has, and each bucket's span in seconds. The last bucket is the one now falls in, so a window spans its buckets but for what of the last is yet to come."""

RING_LENGTH: Final = max(count * span for count, span in WINDOWS.values()) // (
    BASE_SECONDS
)
"""How many of its own buckets the recorder keeps: enough for the longest window, 5760 for 24 hours of 15 seconds."""

ERRORS: Final = frozenset({"error", "judging_timeout", "busy"})
"""The reasons a call was not judged that are the sentinel's own failures, which the chart counts as errors. A call not judged for another reason, as the provider failed or the client went, is only a call."""


JUDGING_EDGES: Final = tuple(10.0 ** (tenth / 10) for tenth in range(-30, 31))
"""Where the bins of judging time meet, in seconds: ten a decade, evenly spaced on a log scale, from a millisecond to 1000 seconds. Each is 10 ** 0.1, about 1.259, times the one before."""

JUDGING_BINS: Final = len(JUDGING_EDGES) + 1
"""How many bins of judging time each span has, 62: under a millisecond, one between each two edges, and 1000 seconds or more."""


def judging_bin(seconds: float) -> int:
    """The bin a judging time falls in: the one whose lower edge it reaches and whose upper edge it doesn't. A time that isn't more than 0, as a negative one or NaN, falls in the first, and infinity in the last."""
    return bisect_right(JUDGING_EDGES, seconds) if seconds > 0 else 0


def percentile(histogram: Sequence[int], fraction: float) -> float | None:
    """A percentile of the judging times counted in `histogram`, read from its bins, or None where it counts none.

    Of `n` times, the percentile is the `k`th smallest, `k` being `fraction * n` rounded up. Its bin is known, but not where in it, so the rank `fraction * n` is placed in the bin by geometric interpolation from the bin's lower edge to its upper, as though its times were spread evenly on the log scale the bins are; in the first bin, which starts at 0, by linear interpolation. The result is in the same bin as the true percentile, so within a factor of 10 ** 0.1, about 1.259, of it; under a millisecond, within a millisecond of it. The last bin has no upper edge, and gives its lower, 1000 seconds, as a floor.

    Args:
        histogram: How many times fell in each bin, `JUDGING_BINS` of them.
        fraction: The percentile as a fraction, more than 0 and at most 1: 0.95 for p95.
    """
    count = sum(histogram)
    if count == 0:
        return None
    rank = fraction * count
    nth = max(1, math.ceil(rank))
    below = 0
    for index, held in enumerate(histogram):
        if below + held >= nth:
            if index == JUDGING_BINS - 1:
                return JUDGING_EDGES[-1]
            upper = JUDGING_EDGES[index]
            into = (rank - below) / held
            if index == 0:
                return upper * into
            lower = JUDGING_EDGES[index - 1]
            return lower * (upper / lower) ** into
        below += held
    return None


_NO_TIMES: Final = array("I", [0]) * JUDGING_BINS


@dataclass(frozen=True)
class Bucket:
    """The calls that ended in one span of time."""

    start: float
    """When the span starts, in seconds since the epoch."""

    calls: int
    terminate: int
    reject: int
    errors: int

    judging: tuple[int, ...]
    """How many of the bucket's calls the sentinel judged in each bin of judging time, `JUDGING_BINS` of them."""


class CallCounts:
    """How many agent model calls ended, and how, in each span of 15 seconds of the last 24 hours, for the health UI's Calls chart.

    A call is counted once, when it ends: in the span it ended in, with its outcome. It holds counts only, and never which call, session, sample or eval they were.

    For each call the sentinel judged, it also counts how long the judging took in one of `JUDGING_BINS` bins of time, so that a window's percentiles can be read from its spans' bins added up.

    Its memory is fixed when it is made: five arrays of `RING_LENGTH` 8-byte integers, one of which says which span a slot holds now, and one of `RING_LENGTH * JUDGING_BINS` 4-byte unsigned integers for the bins. A span older than the longest window is overwritten by a new one, so nothing grows with the traffic. Counting a call is a few integer operations on those arrays, with nothing awaited and no lock, and can't raise: a bin of one span would need over four billion calls in 15 seconds to overflow.

    Spans are placed on the clock of the wall, as the chart labels them, but measured on a monotonic clock from the moment the recorder was made, so that a change to the wall clock while the server runs neither moves nor mixes them. A clock that goes back counts what ends meanwhile in the latest span.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Start counting now, with nothing counted.

        Args:
            clock: A monotonic clock, in seconds.
            wall: The wall clock, in seconds since the epoch, read once to place the spans.
        """
        self._clock = clock
        self._since = wall()
        # The span the wall clock was in as counting began, and how far into it,
        # kept apart from the seconds since then until a span is worked out: the
        # sum, in seconds since the epoch, would round away a tenth of a
        # microsecond, and with it a call that ended just before a span's end.
        # So a call is placed exactly to within the float precision of the
        # monotonic clock's reading.
        whole = math.floor(self._since)
        self._first, into = divmod(whole, BASE_SECONDS)
        self._into = into + (self._since - whole)
        self._anchor = clock()
        self._latest = self._index(self._anchor)
        self._spans = array("q", [-1]) * RING_LENGTH
        self._calls = array("q", [0]) * RING_LENGTH
        self._terminate = array("q", [0]) * RING_LENGTH
        self._reject = array("q", [0]) * RING_LENGTH
        self._errors = array("q", [0]) * RING_LENGTH
        self._judging = array("I", [0]) * (RING_LENGTH * JUDGING_BINS)

    @property
    def since(self) -> float:
        """When counting began, in seconds since the epoch. Nothing before it is known."""
        return self._since

    @property
    def nbytes(self) -> int:
        """The bytes the counts take, which never change."""
        return sum(
            len(counts) * counts.itemsize
            for counts in (
                self._spans,
                self._calls,
                self._terminate,
                self._reject,
                self._errors,
                self._judging,
            )
        )

    def ended(
        self,
        outcome: str | None,
        reason: str | None,
        judging_time: float | None = None,
    ) -> None:
        """Count a call that ended now.

        Args:
            outcome: What a decided call came to: `proceed`, `reject` or `terminate`.
            reason: Why a call that wasn't decided was not judged.
            judging_time: How long the sentinel spent judging the call, in seconds, for a call it judged; None for one whose judging time isn't counted.
        """
        span = self._now()
        slot = span % RING_LENGTH
        if self._spans[slot] != span:
            # the slot held a span older than the longest window
            self._spans[slot] = span
            self._calls[slot] = 0
            self._terminate[slot] = 0
            self._reject[slot] = 0
            self._errors[slot] = 0
            self._judging[slot * JUDGING_BINS : (slot + 1) * JUDGING_BINS] = _NO_TIMES
        self._calls[slot] += 1
        if outcome == "terminate":
            self._terminate[slot] += 1
        elif outcome == "reject":
            self._reject[slot] += 1
        elif outcome is None and reason in ERRORS:
            self._errors[slot] += 1
        if judging_time is not None:
            self._judging[slot * JUDGING_BINS + judging_bin(judging_time)] += 1

    def window(self, window: Window) -> list[Bucket]:
        """The window's buckets, oldest first and with none missing: the last is the one now falls in, so far. A bucket before counting began holds zeros."""
        count, span = WINDOWS[window]
        per = span // BASE_SECONDS
        now = self._now()
        last = now // per
        buckets: list[Bucket] = []
        for coarse in range(last - count + 1, last + 1):
            calls = terminate = reject = errors = 0
            judging = [0] * JUDGING_BINS
            for index in range(coarse * per, min(coarse * per + per, now + 1)):
                slot = index % RING_LENGTH
                if self._spans[slot] == index:
                    calls += self._calls[slot]
                    terminate += self._terminate[slot]
                    reject += self._reject[slot]
                    errors += self._errors[slot]
                    if self._calls[slot]:
                        start = slot * JUDGING_BINS
                        held = self._judging[start : start + JUDGING_BINS]
                        judging = [a + b for a, b in zip(judging, held, strict=True)]
            buckets.append(
                Bucket(
                    float(coarse * span),
                    calls,
                    terminate,
                    reject,
                    errors,
                    tuple(judging),
                )
            )
        return buckets

    def _index(self, reading: float) -> int:
        # the span the wall clock was in at this reading of the monotonic one
        return self._first + int(
            (self._into + (reading - self._anchor)) // BASE_SECONDS
        )

    def _now(self) -> int:
        # never before the latest span counted, should the clock go back
        self._latest = max(self._latest, self._index(self._clock()))
        return self._latest
