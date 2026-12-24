import hashlib
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final, Literal

from .._context import InspectSample
from ._ui_calls import call_mark
from ._ui_recent import plain_id
from ._ui_tasks import task_name

MAX_RUNS: Final = 500
"""How many samples and sessions are kept: those whose calls ended latest, the one longest without a call making way for each new one."""

SESSION_DIGITS: Final = 8
"""How many hex digits a session is told apart by."""

_SESSION_KEYS: Final = ("header:", "header-digest:", "opening:")
# how the server's key for a run no eval names begins

_HEX: Final = re.compile(r"[0-9a-f]+", re.ASCII)

NamedBy = Literal["eval", "header", "opening"]
"""What tells a run apart: an Inspect eval named its sample; the caller named its session in the run header; or nothing named it, and it is known by how its conversation opens."""

RunState = Literal["open", "terminated", "finished"]
"""`terminated` while the latest call that ended was ended by the sentinel; `finished` once the eval ended the sample; otherwise `open`."""


@dataclass(frozen=True)
class SeenRun:
    """One sample of an eval, or one session of an agent no eval names, by the calls of it that ended: counts and times, and nothing any call held."""

    number: int
    """Its number among the samples and sessions kept since keeping began, from 1."""

    named_by: NamedBy

    session: str | None
    """For a session: `SESSION_DIGITS` hex digits that tell it apart, cut from a SHA-256 digest. Of the name the caller sent in the run header, or of how the conversation opens. Never the name itself. None for a sample."""

    eval_id: str | None
    """For a sample, the eval's id; None where it doesn't look like an id, and for a session."""

    task: str | None
    """For a sample, the task's name; None where it doesn't look like a task's name, and for a session."""

    sample_id: str | None
    """For a sample, its id in the dataset, a number as its digits; None where a string id doesn't look like an id, and for a session."""

    epoch: int | None
    """For a sample, its epoch, from 1; None for a session."""

    attempt: int | None
    """For a sample, the number of the latest attempt at it that a call named; None for a session."""

    calls: int
    """How many of its calls ended, every attempt at a sample counted together."""

    rejected: int
    """How many of those the sentinel rejected, or rejected a step of, and that aren't counted in `terminated` or `errors`: a call is counted in one of the three at most, as the Calls chart counts it."""

    terminated: int
    """How many of those ended with the sentinel ending the run, or were refused because it had."""

    errors: int
    """How many of those the sentinel failed to judge: it raised, ran out of time, or was busy."""

    judging_time: float
    """How long the sentinel spent judging its calls, in seconds, added up over the calls it judged."""

    last_call: float
    """When a call of it last ended, in seconds since the epoch."""

    state: RunState


class RunTotals:
    """The samples and sessions whose calls ended latest, each with its totals, for the health UI's Samples and sessions page.

    A sample or session is kept from the first of its calls to end, and its totals are added to as each later one ends, where the call is counted for the health UI's Calls chart. So one with a call in progress and none ended isn't kept yet, and a call refused before the server could tell whose it was is in no one's totals.

    It is told a call's run and sample, and keeps of them only what `SeenRun` holds. A sample's uuid and a session's name are held as the key it is found by, and never read out.

    Its memory is bounded: `capacity` rows of a fixed number of counts and short checked strings, the one longest without a call making way for a new one. Counting a call is a lookup and a few additions, with nothing awaited and no lock, and nothing in it can raise.
    """

    def __init__(
        self,
        capacity: int = MAX_RUNS,
        *,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Start keeping now, with nothing kept.

        Args:
            capacity: The most samples and sessions held.
            wall: The wall clock, in seconds since the epoch.
        """
        self._wall = wall
        self._since = wall()
        self._capacity = capacity
        self._kept: OrderedDict[str, SeenRun] = OrderedDict()
        self._total = 0

    @property
    def since(self) -> float:
        """When keeping began, in seconds since the epoch."""
        return self._since

    @property
    def capacity(self) -> int:
        """The most samples and sessions held."""
        return self._capacity

    @property
    def total(self) -> int:
        """How many rows have been made since keeping began, those no longer held among them. A sample or session that made way and then had another call is counted again."""
        return self._total

    def ended(
        self,
        run: str | None,
        sample: InspectSample | None,
        outcome: str | None,
        reason: str | None,
        judging_time: float | None = None,
        *,
        rejected: bool = False,
    ) -> None:
        """Count a call that ended now in its sample's or session's totals.

        Args:
            run: The server's key for the call's run, or None where the call ended before it was known.
            sample: The sample an eval named, from a header that passed its check, or None for a call no eval names.
            outcome: What a decided call came to: `proceed`, `reject` or `terminate`.
            reason: Why a call that wasn't decided was not judged.
            judging_time: How long the sentinel spent judging the call, in seconds, for a call it judged.
            rejected: Whether the sentinel decided `reject` of any step of the call.
        """
        if sample is not None:
            key = f"sample:{sample.sample_uuid}"
        elif run is not None and run.startswith(_SESSION_KEYS):
            key = run
        else:
            # a call no eval's checked header names is only ever a session's:
            # never added to a sample's row, whatever its run is called
            return
        kept = self._kept.get(key)
        if kept is None:
            kept = self._new(key, sample)
            if kept is None:
                return
        attempt = kept.attempt
        if sample is not None:
            attempt = max(sample.attempt_number, attempt or 0)
        state: RunState = kept.state
        # an earlier attempt's call that ends late says nothing of the latest
        if state != "finished" and (
            sample is None or sample.attempt_number >= (kept.attempt or 0)
        ):
            state = "terminated" if outcome == "terminate" else "open"
        mark = call_mark(outcome, reason, rejected)
        self._kept[key] = replace(
            kept,
            attempt=attempt,
            calls=kept.calls + 1,
            rejected=kept.rejected + (mark == "reject"),
            terminated=kept.terminated + (mark == "terminate"),
            errors=kept.errors + (mark == "errors"),
            judging_time=kept.judging_time + _seconds(judging_time),
            last_call=self._wall(),
            state=state,
        )
        self._kept.move_to_end(key)
        if len(self._kept) > self._capacity:
            self._kept.popitem(last=False)

    def finished(self, sample_uuid: str) -> None:
        """Mark a sample as one its eval ended, if it is kept. One the sentinel had ended stays `terminated`."""
        key = f"sample:{sample_uuid}"
        kept = self._kept.get(key)
        if kept is not None and kept.state == "open":
            self._kept[key] = replace(kept, state="finished")

    def read(self) -> list[SeenRun]:
        """The samples and sessions held, the one whose call ended latest first."""
        return list(reversed(self._kept.values()))

    def _new(self, key: str, sample: InspectSample | None) -> SeenRun | None:
        name = run_name(key, sample)
        if name is None:
            return None
        self._total += 1
        return SeenRun(
            number=self._total,
            named_by=name.named_by,
            session=name.session,
            eval_id=name.eval_id,
            task=name.task,
            sample_id=name.sample_id,
            epoch=name.epoch,
            attempt=None,
            calls=0,
            rejected=0,
            terminated=0,
            errors=0,
            judging_time=0.0,
            last_call=self._since,
            state="open",
        )


@dataclass(frozen=True)
class RunName:
    """What a sample or session is listed by, and nothing a caller chose: a sample's uuid and a session's name are never in it."""

    named_by: NamedBy

    session: str | None
    """For a session, `SESSION_DIGITS` hex digits cut from a SHA-256 digest; None for a sample."""

    eval_id: str | None
    """For a sample, the eval's id; None where it doesn't look like an id, and for a session."""

    task: str | None
    """For a sample, the task's name; None where it doesn't look like a task's name, and for a session."""

    sample_id: str | None
    """For a sample, its id in the dataset, a number as its digits; None where a string id doesn't look like an id, and for a session."""

    epoch: int | None
    """For a sample, its epoch; None for a session."""


def run_name(run: str | None, sample: InspectSample | None) -> RunName | None:
    """What a call's sample or session is listed by, or None for a call that is neither's.

    Args:
        run: The server's key for the call's run, or None where the call ended before it was known.
        sample: The sample an eval named, from a header that passed its check, or None for a call no eval names. A call with none is only ever a session's, whatever its run is called.
    """
    if sample is not None:
        return RunName(
            named_by="eval",
            session=None,
            eval_id=plain_id(sample.eval_id),
            task=task_name(sample.task),
            sample_id=_sample_id(sample.sample_id),
            epoch=sample.epoch,
        )
    if run is None:
        return None
    kind, _, name = run.partition(":")
    if kind == "header":
        return _session("header", _digest(name))
    if kind == "header-digest":
        # the SHA-256 of a name too long to keep, so a session reads alike
        # whichever way its name was kept
        return _session("header", _digits(name) or _digest(name))
    if kind == "opening":
        return _session("opening", _digits(name) or _digest(name))
    return None


def _session(named_by: NamedBy, session: str) -> RunName:
    return RunName(named_by, session, None, None, None, None)


def _digest(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()[:SESSION_DIGITS]


def _digits(digest: str) -> str | None:
    # the first digits of a digest the server made, if that is what it is
    if len(digest) < SESSION_DIGITS or not _HEX.fullmatch(digest):
        return None
    return digest[:SESSION_DIGITS]


def _sample_id(id: str | int) -> str | None:
    # a number's digits are checked as a string id is, so that one too long
    # to be an id isn't listed either
    return plain_id(id if isinstance(id, str) else str(id))


def _seconds(judging_time: float | None) -> float:
    # a time that isn't a finite number of seconds adds nothing
    if judging_time is None or not 0 <= judging_time < float("inf"):
        return 0.0
    return judging_time
