from __future__ import annotations

import math
import random
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TypeAlias

import anyio

from ._exchange import Refuse

JUDGING_TIMEOUT = 600.0
"""How much clock time the sidecar may spend judging one HTTP try of an agent's model call, in seconds, unless set otherwise."""

MAX_AGENT_CALLS = 60
"""How many agent model calls the sidecar judges at once, unless set otherwise."""

RETRY_AFTER = (2, 8)
"""The fewest and the most seconds a client refused as busy is asked to wait before it tries again. Each refusal picks its own, so that the clients refused together don't come back together."""

CLIENT_TIMEOUT_HEADERS = ("x-stainless-timeout", "x-stainless-read-timeout")
"""The headers a provider's SDK sends its timeout in, in seconds: the Anthropic SDKs send `x-stainless-timeout`, and OpenAI's Python SDK `x-stainless-read-timeout`. Both are read timeouts, which is how long the client waits for its next byte."""

SDK_HEADERS = (*CLIENT_TIMEOUT_HEADERS, "x-stainless-retry-count")
"""The headers of a provider's SDK that every proxy integration passes to the sidecar, whatever its operator lists: the client's timeout, and how many times the SDK has sent the call before."""


def client_timeout(headers: Mapping[str, str]) -> float | None:
    """How long the client waits for its next byte, in seconds, as its SDK's headers say. The shorter where it sent both, and None where it sent neither, or nothing that reads as a positive number of seconds.

    Args:
        headers: The headers the proxy passed on, by lowercase name.
    """
    timeouts: list[float] = []
    for name in CLIENT_TIMEOUT_HEADERS:
        try:
            seconds = float(headers.get(name, ""))
        except ValueError:
            continue
        if math.isfinite(seconds) and seconds > 0:
            timeouts.append(seconds)
    return min(timeouts) if timeouts else None


@dataclass(frozen=True)
class TimeLeft:
    """What the clocks of one HTTP try of an agent's model call had left at one moment, as it is saved while the try's request awaits its reply, so that whichever sidecar is given the reply judges it in what the try has left."""

    judging: float | None
    """How long the operator lets the sidecar judge one try, in seconds, or None where the operator set no limit."""

    judged: float
    """How much judging the operator's clock had counted, in seconds. That clock runs only while the try is judged, so what it has left doesn't change while nothing judges the try."""

    client: float | None
    """How long the client said it waits, in seconds, or None where it didn't say."""

    runs_out: float | None
    """When the client's clock runs out, by the wall clock (`time.time()`), which every sidecar reads alike. None where that clock doesn't apply: the client declared no timeout, or it has been sent part of the reply or had its exchange answered."""

    released: bool
    """Whether the client has been sent part of the reply, as it arrives, or has had its exchange answered."""

    cut_by_clients: bool
    """Whether a judging of the try was cancelled at a deadline that was the client's clock's."""


@dataclass(eq=False)
class Budget:
    """The time one HTTP try of an agent's model call has left, on two clocks.

    The operator's clock counts the sidecar's own judging of the try: of its request, and then of its reply. It doesn't count the wait for the provider.

    The client's clock counts the whole try from when it reaches the sidecar, the provider's time included, against the timeout the client's SDK declared. A client that declared none has no such limit. This clock no longer applies once the client has been sent part of a reply released early, since each part it is sent resets its read timeout, nor once the try's exchange has been answered "pending review".

    Neither clock counts while a sentinel waits for a person. The judging in progress is cancelled when either runs out.
    """

    judging: float
    """How long the operator lets the sidecar judge one try, in seconds."""

    client: float | None
    """How long the client said it waits, in seconds, or None where it didn't say."""

    judged: float = 0.0
    """How much judging the operator's clock had counted when the clocks were last read."""

    tried: float = 0.0
    """How much of the try the client's clock had counted when the clocks were last read."""

    read: float = 0.0
    """When the clocks were last read, by `anyio.current_time()`."""

    judgings: int = 0
    """How many judgings of the try are in progress. The operator's clock runs while there is one."""

    stops: int = 0
    """How many things both clocks are stopped for now. They run when there are none."""

    persons: int = 0
    """How many waits for a person the try's judging is in now."""

    in_line: bool = False
    """Whether the try is waiting for its run's turn now, which another call of the run has."""

    released: bool = False
    """Whether the client has been sent part of the reply, as it arrives, or has had its exchange answered."""

    scope: anyio.CancelScope | None = None
    """The scope that cancels the judging in progress when a clock runs out."""

    clients_is_nearer: bool = False
    """Whether the deadline `scope` was last given is the client's clock's, and not the operator's."""

    cut_by_clients: bool = False
    """Whether a judging was cancelled at a deadline that was the client's clock's."""

    @classmethod
    def begin(cls, judging: float, headers: Mapping[str, str]) -> Budget:
        """Start the clocks of a try that has just reached the sidecar.

        Args:
            judging: How long the operator lets the sidecar judge one try, in seconds.
            headers: The SDK's headers the proxy passed on, by lowercase name. A timeout the client declares there is the deadline of the whole try. It never lengthens the judging the operator allows.
        """
        return cls(judging, client_timeout(headers), read=anyio.current_time())

    @classmethod
    def resume(cls, left: TimeLeft) -> Budget:
        """The clocks of a try that `left` was saved of, as this process goes on with them. The operator's clock has what it had left. The client's runs out when it was going to, however long ago the clocks were saved and whichever process saved them. No judging of the try is in progress, and neither clock is stopped.

        Args:
            left: What the try's clocks had left, as `Budget.left` gave it.
        """
        tried = (
            0.0
            if left.client is None or left.runs_out is None
            else left.client - (left.runs_out - time.time())
        )
        return cls(
            math.inf if left.judging is None else left.judging,
            left.client,
            judged=left.judged,
            tried=tried,
            read=anyio.current_time(),
            released=left.released,
            cut_by_clients=left.cut_by_clients,
        )

    def left(self) -> TimeLeft:
        """What the clocks have left now, as it is saved. The client's clock is saved as the moment it runs out, since it runs on while the provider answers. One that is stopped for a person is saved as running, with what it had left when it stopped."""
        self._read()
        return TimeLeft(
            judging=None if math.isinf(self.judging) else self.judging,
            judged=self.judged,
            client=self.client,
            runs_out=None
            if self.client is None or self.released
            else time.time() + self.client - self.tried,
            released=self.released,
            cut_by_clients=self.cut_by_clients,
        )

    @property
    def judging_left(self) -> float:
        """How much judging the operator's clock has left, in seconds. Less than nothing once it has run out."""
        running = self._unread() if self._judging_now else 0.0
        return self.judging - self.judged - running

    @property
    def clients_left(self) -> float:
        """How much of the try the client's clock has left, in seconds. Less than nothing once it has run out, and without end where the clock doesn't apply."""
        if self.client is None or self.released:
            return math.inf
        return self.client - self.tried - self._unread()

    @property
    def run_out(self) -> bool:
        """Whether either clock has nothing left. A clock stopped for a person keeps what it had left when it stopped."""
        return min(self.judging_left, self.clients_left) <= 0

    @property
    def clients_ran_out(self) -> bool:
        """Whether the client's own timeout has run out, so that the client has stopped waiting for this try."""
        return self.cut_by_clients or self.clients_left <= 0

    @property
    def waiting_for_person(self) -> bool:
        """Whether the try's judging is waiting for a person now."""
        return self.persons > 0

    @contextmanager
    def waiting_its_turn(self) -> Generator[None]:
        """Stop the operator's clock while the block waits for the run's turn, which isn't judging. The client's clock runs on, since its client waits meanwhile, and the try takes no place among the calls being judged."""
        self._read()
        self.in_line = True
        self._move_deadline()
        try:
            yield
        finally:
            self._read()
            self.in_line = False
            self._move_deadline()

    @contextmanager
    def person_waited_for(self) -> Generator[None]:
        """Stop both clocks while the block waits for a person, whose review is never cut short."""
        self._read()
        self.persons += 1
        self.stops += 1
        self._move_deadline()
        try:
            yield
        finally:
            self._read()
            self.persons -= 1
            self.stops -= 1
            self._move_deadline()

    def reply_released(self) -> None:
        """The client has been sent part of the reply, as it arrives. From now on the client keeps waiting, since each part it is sent resets its read timeout. So the client's clock no longer applies, and only the operator's limits the judging of the reply."""
        if self.released or self.clients_ran_out:
            # a try whose client's time ran out before anything was sent has lost
            # its client, and a late first byte doesn't bring it back
            return
        self._read()
        self.released = True
        self._move_deadline()

    def answered(self) -> None:
        """The try's exchange has been answered while its judging goes on, as "pending review" is when a person is asked. Nobody waits on the try any longer, whatever its client's clock had left, so that clock no longer applies, and only the operator's limits the judging that is left."""
        self._read()
        self.released = True
        self._move_deadline()

    @contextmanager
    def limiting(self) -> Generator[anyio.CancelScope]:
        """Count the block as judging, and cancel it when either clock runs out. The scope's `cancelled_caught` then says so, and `clients_ran_out` which clock it was."""
        self._read()
        self.judgings += 1
        with anyio.CancelScope() as scope:
            previous, self.scope = self.scope, scope
            self._move_deadline()
            try:
                yield scope
            finally:
                self._read()
                self.judgings -= 1
                self.scope = previous
        if scope.cancelled_caught and self.clients_is_nearer:
            self.cut_by_clients = True

    @property
    def _judging_now(self) -> bool:
        # whether the operator's clock runs, but for a stop of both clocks
        return self.judgings > 0 and not self.in_line

    def _unread(self) -> float:
        # the time the running clocks have counted since they were last read
        return 0.0 if self.stops > 0 else anyio.current_time() - self.read

    def _read(self) -> None:
        # Bring `judged` and `tried` up to now. Called before anything changes which
        # clocks run.
        now = anyio.current_time()
        if self.stops == 0:
            self.tried += now - self.read
            if self._judging_now:
                self.judged += now - self.read
        self.read = now

    def _move_deadline(self) -> None:
        # Give the judging in progress the deadline of whichever clock runs out
        # first, or none while both are stopped. Called just after `_read`, so what
        # each clock has left is what it had then. A tie is the client's: its try is
        # over, whatever the operator allows.
        if self.scope is None:
            return
        if self.stops > 0:
            self.scope.deadline = math.inf
            return
        judging = math.inf if self.in_line else self.judging - self.judged
        clients = (
            math.inf
            if self.client is None or self.released
            else self.client - self.tried
        )
        self.clients_is_nearer = clients <= judging and clients != math.inf
        self.scope.deadline = self.read + min(clients, judging)


TRIES_SHARING_A_PLACE = 3
"""How many tries of one call, judged at once, share the call's place. The Anthropic and OpenAI SDKs send a call up to three times by default: once, and two retries. A client that sends the same call more often than that at once takes further places, so that sending one request many times is no way past the limit."""

CallKey: TypeAlias = tuple[str, ...]
"""What tells an agent's model call from every other: every try of the call has the same."""


@dataclass(frozen=True)
class InFlight:
    """The agent model calls in flight, as one moment finds them."""

    judging: int
    """The calls being judged, counted as `max_agent_calls` counts them: a call whose request or reply is being judged, whether or not its client still waits, takes one place, or more if it was sent more than `TRIES_SHARING_A_PLACE` times at once. A call whose judging waits for a person isn't counted. Replies are judged past the limit, so this can be more than `max_agent_calls` for a while."""

    awaiting_reply: int
    """The tries passed on to the provider whose reply hasn't finished coming back, a streamed reply until its stream ends. Each try counts, so a call its client sent three times counts three times here, though it takes one place in `judging`."""

    awaiting_review: int
    """The calls whose judging is waiting for a person: at a question put to an eval, or at a `human()` channel."""

    awaiting_turn: int
    """The tries whose request or reply waits to be judged until another call of its run has been: a run's calls are judged one at a time. Each try counts, and none takes a place in `judging` while it waits."""

    max_agent_calls: int
    """How many calls are judged at once, which `judging` is measured against. At least 1: there is no unlimited."""


class JudgedNow:
    """The agent model calls being judged now, which the sidecar takes only so many of at once.

    A call counts while its request or its reply is being judged, for as long as the judging goes on, whether or not its client still waits. A try of a call that is already being judged shares that call's place, up to `TRIES_SHARING_A_PLACE` tries at once. A judging that is waiting for a person doesn't count.
    """

    def __init__(self, limit: int) -> None:
        """Count the calls being judged.

        Args:
            limit: How many calls are judged at once. A request of a call past it is refused.
        """
        self._limit = limit
        # each judging in progress, with the call it is of
        self._judgings: dict[Budget, CallKey] = {}

    def full_for(self, call: CallKey) -> bool:
        """Whether judging another request of `call` would take a place there isn't. Never for a try that shares the place of a call being judged already, even while replies, which are always judged, hold more places than the limit."""
        tries = self._tries()
        mine = tries.get(call, 0)
        if _places(mine + 1) == _places(mine):
            return False
        return _taken(tries) >= self._limit

    @property
    def limit(self) -> int:
        """How many calls are judged at once: `max_agent_calls`."""
        return self._limit

    def taken(self) -> int:
        """How many places the calls being judged take now, which `limit` is measured against: one for each call, or more for a call sent more than `TRIES_SHARING_A_PLACE` times at once. A judging waiting for a person takes none. More than `limit` while replies, which are always judged, take places past it."""
        return _taken(self._tries())

    def waiting_for_turn(self) -> int:
        """How many tries wait for their run's turn now, which another call of the run has. Each try counts, and none takes a place meanwhile."""
        return sum(budget.in_line for budget in self._judgings)

    def waiting_for_person(self) -> int:
        """How many calls have a judging that is waiting for a person now."""
        return len(
            {
                call
                for budget, call in self._judgings.items()
                if budget.waiting_for_person
            }
        )

    def begin(self, call: CallKey, budget: Budget) -> None:
        """Count a judging of `call` from now, until `end` is given the same budget."""
        self._judgings[budget] = call

    def end(self, budget: Budget) -> None:
        """Stop counting a judging. A budget given again, or never begun, changes nothing."""
        self._judgings.pop(budget, None)

    def _tries(self) -> dict[CallKey, int]:
        # how many judgings of each call are under way, without those
        # waiting for a person or for their run's turn
        tries: dict[CallKey, int] = {}
        for budget, call in self._judgings.items():
            if not budget.waiting_for_person and not budget.in_line:
                tries[call] = tries.get(call, 0) + 1
        return tries


def _taken(tries: Mapping[CallKey, int]) -> int:
    # the places that many tries of each call take
    return sum(_places(each) for each in tries.values())


def _places(tries: int) -> int:
    # the places that many tries of one call take
    return -(-tries // TRIES_SHARING_A_PLACE)


def busy() -> Refuse:
    """The refusal for a request that arrives while the sidecar is judging as many calls as it takes at once. A client's SDK tries again after the delay, and Inspect takes it for a rate limit, so an eval slows itself down."""
    return Refuse(
        429,
        "The sentinel server is judging as many model calls as it takes at once, so it did not judge this request. Send it again after the delay in Retry-After.",
        retry_after=random.randint(*RETRY_AFTER),
    )
