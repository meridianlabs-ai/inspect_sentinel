import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from inspect_ai.model import ModelUsage


@dataclass(frozen=True)
class RoleRow:
    """One judge model role of the server's host: a row of the Overview page's Model roles table."""

    role: str
    """The role's name, such as `monitor`."""

    model: str
    """The model the role resolves to, as `/api/configuration` names it."""

    pool: int
    """The role's connection pool, numbered from 1 in the order of the roles: roles of one number share one pool."""

    max_connections: int | None
    """The pool's limit on connections at once, the same for every role of the pool: the operator's, or the provider's default for the pool's first role's model where the pool neither adapts nor sets one. None where the pool adapts its limit, or the provider's default couldn't be read. The operator's value is sent as written, even 0 or less."""

    adaptive_max_connections: int | None
    """The most connections at once the pool may adapt up to, or None where it doesn't adapt."""


@dataclass(frozen=True)
class Used:
    """What the calls of a role, or of no role, came to since counting began."""

    calls: int
    """Calls that ended, however they ended."""

    failed: int
    """Calls that raised an error."""

    input_tokens: int
    """Input tokens billed."""

    output_tokens: int
    """Output tokens billed."""


@dataclass(frozen=True)
class RoleCounted:
    """What one row counted, since counting began, and its pool's calls in flight now."""

    row: RoleRow
    used: Used

    connections: int
    """Calls in flight now in the row's pool, whichever role made them."""


class _Tally:
    # one role's counts, or those of calls made through no role: four integers
    __slots__ = ("calls", "failed", "input_tokens", "output_tokens")

    def __init__(self) -> None:
        self.calls = 0
        self.failed = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def used(self) -> Used:
        return Used(self.calls, self.failed, self.input_tokens, self.output_tokens)


class RoleCounts:
    """What each judge model role of the server's host has called since counting began, for the health UI's Model roles table.

    A call is one `generate` the host was asked to make for a role, counted once it ends, however it ended: one that inspect_ai retried counts once, and one that raised counts too, in `failed` as well, even one that raised before reaching a model, as for a provider that doesn't exist or is missing its API key. Its tokens are what the host already reads as billed for it, which the record log writes as the judging's usage: a reply from inspect_ai's cache, and a call that failed before the provider billed it, add none. A call that names a model with `model=` rather than through a configured role is counted in one tally of its own, `other`, never under the model's name, so that the names a monitor's code chooses can't add rows.

    It also counts the calls in flight in each role's connection pool: those the host began and hasn't ended, waiting for a connection or holding one, made through a role in the pool or naming, with `model=`, a model in it. They are what the host itself began, not read from inspect_ai's pool, so a call waiting for a free connection counts, and the count can pass the pool's limit while calls queue.

    Its memory is fixed when it is made: four integers for each row and for `other`, and one for each pool. Counting is a few integer operations, with nothing awaited and no lock, and can't raise.
    """

    def __init__(
        self,
        rows: Sequence[RoleRow],
        *,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Start counting now, with nothing counted.

        Args:
            rows: The rows, one for each configured role, in the order they are shown.
            wall: The wall clock, in seconds since the epoch, read once for when counting began.
        """
        self._since = wall()
        self._rows = list(rows)
        self._tallies = {row.role: _Tally() for row in self._rows}
        self._other = _Tally()
        self._in_flight = [0] * max((row.pool for row in self._rows), default=0)

    @property
    def since(self) -> float:
        """When counting began, in seconds since the epoch."""
        return self._since

    def began(self, pool: int | None) -> None:
        """Count a call begun in `pool`, or in a pool of no role's where None, as in flight."""
        if pool is not None and 0 < pool <= len(self._in_flight):
            self._in_flight[pool - 1] += 1

    def ended(
        self,
        role: str | None,
        pool: int | None,
        usage: ModelUsage | None,
        *,
        failed: bool,
    ) -> None:
        """Count a call that ended, of `role`, or of no role where None or a role not counted, with what it was billed, and take it out of those in flight in `pool`: the pool `began` was given, or None for a call that ended before it began, as one whose model couldn't be resolved."""
        if pool is not None and 0 < pool <= len(self._in_flight):
            self._in_flight[pool - 1] -= 1
        tally = (
            self._tallies.get(role, self._other) if role is not None else self._other
        )
        tally.calls += 1
        if failed:
            tally.failed += 1
        if usage is not None:
            tally.input_tokens += usage.input_tokens
            tally.output_tokens += usage.output_tokens

    def read(self) -> list[RoleCounted]:
        """What each row counted, in the order of the rows."""
        return [
            RoleCounted(
                row=row,
                used=self._tallies[row.role].used(),
                connections=self._in_flight[row.pool - 1],
            )
            for row in self._rows
        ]

    def other(self) -> Used:
        """What the calls made through no configured role counted."""
        return self._other.used()
