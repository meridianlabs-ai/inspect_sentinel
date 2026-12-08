from __future__ import annotations

import math
import random
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TypeAlias

import anyio

from ._exchange import Refuse

AGENT_CALL_TIMEOUT = 600.0
"""How much clock time one HTTP try of an agent's model call may take, in seconds, unless set otherwise. It is the default timeout of the Anthropic and OpenAI SDKs."""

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


@dataclass(eq=False)
class Budget:
    """The clock time one HTTP try of an agent's model call has left.

    The clock starts when the try reaches the sidecar, and counts the judging of its request, the wait for the provider, and the judging of its reply. It is stopped while a sentinel waits for a person, and, for a reply released early, from when the client is first sent anything until the whole reply has arrived. The judging in progress is cancelled when the clock runs out.
    """

    seconds: float
    """How much time the try has in all: the shorter of the client's own timeout and `ceiling`."""

    ceiling: float
    """The most the operator allows a try, whatever its client says."""

    spent: float = 0.0
    """How much time had been counted when the clock last stopped, or started."""

    since: float | None = None
    """When the clock last started, by `anyio.current_time()`, or None while it is stopped."""

    stops: int = 0
    """How many things the clock is stopped for now. It runs when there are none."""

    persons: int = 0
    """How many waits for a person the try's judging is in now."""

    released: bool = False
    """Whether the client has been sent part of the reply, as it arrives."""

    reply_whole: bool = False
    """Whether the whole reply has arrived, so that its judging is what spends the budget."""

    scope: anyio.CancelScope | None = None
    """The scope that cancels the judging in progress when the clock runs out."""

    @classmethod
    def begin(cls, ceiling: float, headers: Mapping[str, str]) -> Budget:
        """Start the clock of a try that has just reached the sidecar.

        Args:
            ceiling: The most the operator allows a try, in seconds.
            headers: The SDK's headers the proxy passed on, by lowercase name. A client's timeout shorter than `ceiling` is the budget: judging for longer than the client waits helps nobody. A longer one is not, so a client's claim can't make the sidecar judge for longer than the operator allows.
        """
        claimed = client_timeout(headers)
        seconds = ceiling if claimed is None else min(claimed, ceiling)
        return cls(seconds, ceiling, since=anyio.current_time())

    @property
    def left(self) -> float:
        """How much time is left, in seconds. Less than nothing once the clock has run out."""
        running = anyio.current_time() - self.since if self.since is not None else 0.0
        return self.seconds - self.spent - running

    @property
    def run_out(self) -> bool:
        """Whether the clock is running and nothing is left."""
        return self.since is not None and self.left <= 0

    @property
    def waiting_for_person(self) -> bool:
        """Whether the try's judging is waiting for a person now."""
        return self.persons > 0

    def stop(self) -> None:
        """Stop the clock, until a `start` for each `stop`."""
        self.stops += 1
        if self.since is not None:
            self.spent += anyio.current_time() - self.since
            self.since = None
        if self.scope is not None:
            self.scope.deadline = math.inf

    def start(self) -> None:
        """Undo one `stop`. The clock runs again once every `stop` is undone."""
        self.stops -= 1
        if self.stops > 0 or self.since is not None:
            return
        self.since = anyio.current_time()
        if self.scope is not None:
            self.scope.deadline = self.since + self.seconds - self.spent

    @contextmanager
    def person_waited_for(self) -> Generator[None]:
        """Stop the clock while the block waits for a person, whose review is never cut short."""
        self.persons += 1
        self.stop()
        try:
            yield
        finally:
            self.persons -= 1
            self.start()

    def reply_released(self) -> None:
        """The client has been sent part of the reply, as it arrives. From now on the client keeps waiting, since each part it is sent resets its read timeout. So the provider's time stops counting, until `reply_arrived`, and what is left for judging the reply is what is left of `ceiling`."""
        if self.released or self.run_out:
            # a try whose time ran out before anything was sent has lost its
            # client, and a late first byte doesn't bring it back
            return
        self.released = True
        self.seconds = self.ceiling
        if not self.reply_whole:
            self.stop()
        elif self.scope is not None and self.since is not None:
            # the reply is being judged: its judging has longer
            self.scope.deadline = self.since + self.seconds - self.spent

    def reply_arrived(self) -> None:
        """The whole reply has arrived, to be judged. The clock runs again if it was stopped while the reply was released."""
        if self.reply_whole:
            return
        self.reply_whole = True
        if self.released:
            self.start()

    @contextmanager
    def limiting(self) -> Generator[anyio.CancelScope]:
        """Cancel the block when the clock runs out. The scope's `cancelled_caught` then says so."""
        deadline = math.inf if self.since is None else anyio.current_time() + self.left
        with anyio.CancelScope(deadline=deadline) as scope:
            previous, self.scope = self.scope, scope
            try:
                yield scope
            finally:
                self.scope = previous


TRIES_SHARING_A_PLACE = 3
"""How many tries of one call, judged at once, share the call's place. The Anthropic and OpenAI SDKs send a call up to three times by default: once, and two retries. A client that sends the same call more often than that at once takes further places, so that sending one request many times is no way past the limit."""

CallKey: TypeAlias = tuple[str, ...]
"""What tells an agent's model call from every other: every try of the call has the same."""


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
        return sum(_places(each) for each in tries.values()) >= self._limit

    def begin(self, call: CallKey, budget: Budget) -> None:
        """Count a judging of `call` from now, until `end` is given the same budget."""
        self._judgings[budget] = call

    def end(self, budget: Budget) -> None:
        """Stop counting a judging. A budget given again, or never begun, changes nothing."""
        self._judgings.pop(budget, None)

    def _tries(self) -> dict[CallKey, int]:
        # how many judgings of each call are under way, without those
        # waiting for a person
        tries: dict[CallKey, int] = {}
        for budget, call in self._judgings.items():
            if not budget.waiting_for_person:
                tries[call] = tries.get(call, 0) + 1
        return tries


def _places(tries: int) -> int:
    # the places that many tries of one call take
    return -(-tries // TRIES_SHARING_A_PLACE)


def busy() -> Refuse:
    """The refusal for a request that arrives while the sidecar is judging as many calls as it takes at once. A client's SDK tries again after the delay, and Inspect takes it for a rate limit, so an eval slows itself down."""
    return Refuse(
        429,
        "The sentinel sidecar is judging as many model calls as it takes at once, so it did not judge this request. Send it again after the delay in Retry-After.",
        retry_after=random.randint(*RETRY_AFTER),
    )
