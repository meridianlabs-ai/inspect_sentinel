import hashlib
import json
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final, Literal, Protocol

from .._context import InspectSample
from ._ui_calls import CallMark, call_mark
from ._ui_steps import plain_id
from ._ui_tasks import task_name

MAX_ID_DIGITS: Final = 128
"""The most characters an id may have to be listed, and the most digits of a whole number read as they are."""

MAX_RUNS: Final = 500
"""How many samples are kept: those whose calls ended latest, the one longest without a call making way for each new one."""

SESSION_DIGITS: Final = 8
"""How many hex digits a session is told apart by."""

_HEX: Final = re.compile(r"[0-9a-f]+", re.ASCII)

_MAX_INT_BITS: Final = 2**16
# more bits than a whole number in a header's JSON can have, as Python reads
# no more than 4,300 digits of one

NamedBy = Literal["eval", "header", "opening"]
"""What tells a run apart: an Inspect eval named its sample; the caller named its session in the run header; or nothing named it, and it is known by how its conversation opens."""

RunState = Literal["open", "terminated", "finished"]
"""`terminated` while the latest call that ended was ended by the sentinel; `finished` once the eval ended the sample; otherwise `open`."""


@dataclass(frozen=True)
class SeenSample:
    """One sample of an eval, by the calls of it that ended: counts and times, and nothing any call held."""

    number: int
    """Its number among the samples kept since keeping began, from 1."""

    session: int | None
    """The number of the eval's session the sample is of, as `Sessions` gives it; None where there are no sessions."""

    eval_id: str | None
    """The eval's id; None where it doesn't look like an id."""

    task: str | None
    """The task's name; None where it doesn't look like a task's name."""

    sample_id: str | None
    """Its id in the dataset, a number as its digits; None where a string id doesn't look like an id."""

    epoch: int
    """Its epoch, from 1."""

    attempt: int
    """The number of the latest attempt at it that a call named."""

    calls: int
    """How many of its calls ended, every attempt at it counted together."""

    rejected: int
    """How many of those the sentinel rejected, or rejected a step of, and that aren't counted in `terminated` or `errors`: a call is counted in one of the three at most, as the Calls chart counts it."""

    terminated: int
    """How many of those ended with the sentinel ending the run, or were refused because it had."""

    errors: int
    """How many of those the sentinel failed to judge: it raised, ran out of time, or was busy."""

    judging_time: float
    """How long the sentinel spent judging its calls, in seconds, added up over the calls it judged."""

    first_call: float
    """When the first of its calls to be counted ended, in seconds since the epoch."""

    last_call: float
    """When a call of it last ended, in seconds since the epoch."""

    state: RunState
    """What `_state` makes of the two facts below: never set apart from them."""

    ended: bool = False
    """Whether its eval has ended the sample. Once it has, nothing says otherwise: a call of it that ends later doesn't open it again."""

    sentinel_ended: bool = False
    """Whether the sentinel ended the latest attempt at it: the latest call of that attempt to end was ended by the sentinel. A later attempt begins without it."""


class SessionTotals(Protocol):
    """Where each call is counted under its session, as `SeenSamples` is told of it."""

    def registered(self, eval_id: str, task: str) -> None:
        """Keep the session of an eval that registered a task."""
        ...

    def ended(
        self,
        run: str | None,
        sample: InspectSample | None,
        mark: CallMark | None,
        *,
        new_sample: bool = False,
    ) -> int | None:
        """Count a call that ended in its session's totals, and give the session's number."""
        ...

    def sample_made_way(self, number: int) -> None:
        """Note that a row of one of a session's samples made way for others."""
        ...

    def taken(self) -> list[int]:
        """The number of each session that made way since this was last asked."""
        ...


class SeenSamples:
    """The samples whose calls ended latest, each with its totals, and each call counted under its session, for the health UI's Sessions page and its session pages.

    A sample is kept from the first of its calls to end, and its totals are added to as each later one ends, where the call is counted for the health UI's Calls chart. So one with a call in progress and none ended isn't kept yet. Every call that ends is passed on to `sessions`, whether it is a sample's or an agent's that no eval names, and a call refused before the server could tell whose it was is in no one's totals.

    It is told a call's run and sample, and keeps of them only what `SeenSample` holds. A sample is found by a digest of its uuid and its eval's id, with one of its task, id and epoch, so that a uuid another eval or another sample uses again is another row; neither is read out.

    Its memory is bounded: `capacity` rows of a fixed number of counts and short checked strings, the one longest without a call making way for a new one. The rows of a session that made way go with it, so that no row is of a session no longer kept, and the session counts its samples from none if it is kept again. Counting a call is a lookup and a few additions, with nothing awaited and no lock, and nothing in it can raise.
    """

    def __init__(
        self,
        capacity: int = MAX_RUNS,
        *,
        sessions: SessionTotals | None = None,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Start keeping now, with nothing kept.

        Args:
            capacity: The most samples held.
            sessions: Where each call is counted under its session too, or None to count none there.
            wall: The wall clock, in seconds since the epoch.
        """
        self._wall = wall
        self._since = wall()
        self._capacity = capacity
        self._sessions = sessions
        self._kept: OrderedDict[str, SeenSample] = OrderedDict()
        self._total = 0
        # the samples an eval ended before any call of theirs was counted, by
        # the digest of their uuid and eval, the oldest making way
        self._ended_early: OrderedDict[str, None] = OrderedDict()
        # each run's latest sample, with the highest attempt of it that began
        self._begun: OrderedDict[str, tuple[str, int]] = OrderedDict()

    @property
    def since(self) -> float:
        """When keeping began, in seconds since the epoch."""
        return self._since

    @property
    def capacity(self) -> int:
        """The most samples held."""
        return self._capacity

    @property
    def total(self) -> int:
        """How many rows have been made since keeping began, those no longer held among them. A sample that made way and then had another call is counted again."""
        return self._total

    def registered(self, eval_id: str, task: str) -> None:
        """Keep the session of an eval that registered a task, where sessions are kept.

        Args:
            eval_id: The eval's id.
            task: The task's name.
        """
        if self._sessions is not None:
            self._sessions.registered(eval_id, task)
            self._drop_taken(self._sessions)

    def ended(
        self,
        run: str | None,
        sample: InspectSample | None,
        outcome: str | None,
        reason: str | None,
        judging_time: float | None = None,
        *,
        rejected: bool = False,
        ended_by_eval: bool = False,
    ) -> None:
        """Count a call that ended now in its sample's totals and its session's.

        Args:
            run: The server's key for the call's run, or None where the call ended before it was known.
            sample: The sample an eval named, from a header that passed its check, or None for a call no eval names.
            outcome: What a decided call came to: `proceed`, `reject` or `terminate`.
            reason: Why a call that wasn't decided was not judged.
            judging_time: How long the sentinel spent judging the call, in seconds, for a call it judged.
            rejected: Whether the sentinel decided `reject` of any step of the call.
            ended_by_eval: For a call with the outcome `terminate`, whether it has it because the eval had ended the sample, or closed the attempt at it, and not because the sentinel ended the run. Such a call says nothing of the sample's state: it is the eval's to say that the sample finished.
        """
        mark = call_mark(outcome, reason, rejected)
        key = _sample_key(sample) if sample is not None else None
        kept = self._kept.get(key) if key is not None else None
        session: int | None = None
        if self._sessions is not None:
            session = self._sessions.ended(
                run, sample, mark, new_sample=key is not None and kept is None
            )
            # the call's own session is the newest, and never the one taken
            self._drop_taken(self._sessions)
        if sample is None or key is None:
            # a call no eval's checked header names is only ever a session's:
            # never added to a sample's row, whatever its run is called
            return
        now = self._wall()
        if kept is None:
            self._total += 1
            # ended early as this sample, or as its run where the server
            # couldn't tell which sample the run was of
            ended_early = False
            for early in (key, _run_digest(sample)):
                if early in self._ended_early:
                    del self._ended_early[early]
                    ended_early = True
            kept = SeenSample(
                number=self._total,
                session=session,
                eval_id=plain_id(sample.eval_id),
                task=task_name(sample.task),
                sample_id=_sample_id(sample.sample_id),
                epoch=sample.epoch,
                # a later attempt may have begun before any call ended
                attempt=max(sample.attempt_number, self._attempt_begun(key)),
                calls=0,
                rejected=0,
                terminated=0,
                errors=0,
                judging_time=0.0,
                first_call=now,
                last_call=now,
                state=_state(ended_early, False),
                ended=ended_early,
            )
        # whether the sentinel ended the sample at this call: not where its
        # eval ended the call, or where it ends after the eval ended the
        # sample, as that one was refused because the sample had ended
        by_sentinel = outcome == "terminate" and not ended_by_eval and not kept.ended
        if sample.attempt_number > kept.attempt:
            # what the sentinel did to an earlier attempt is not a later one's
            sentinel_ended = by_sentinel
        elif sample.attempt_number == kept.attempt:
            # only a later attempt takes the sentinel's ending away: a call of
            # the same attempt sent before it can end in any way after it
            sentinel_ended = kept.sentinel_ended or by_sentinel
        else:
            # an earlier attempt's call that ends late says nothing of the latest
            sentinel_ended = kept.sentinel_ended
        self._kept[key] = replace(
            kept,
            # a session that made way and was kept again has a new number
            session=session,
            attempt=max(sample.attempt_number, kept.attempt),
            calls=kept.calls + 1,
            rejected=kept.rejected + (mark == "reject"),
            terminated=kept.terminated + (mark == "terminate"),
            errors=kept.errors + (mark == "errors"),
            judging_time=kept.judging_time + _seconds(judging_time),
            last_call=now,
            state=_state(kept.ended, sentinel_ended),
            sentinel_ended=sentinel_ended,
        )
        self._kept.move_to_end(key)
        if len(self._kept) > self._capacity:
            _, gone = self._kept.popitem(last=False)
            if self._sessions is not None and gone.session is not None:
                self._sessions.sample_made_way(gone.session)

    def _drop_taken(self, sessions: SessionTotals) -> None:
        taken = set(sessions.taken())
        if not taken:
            return
        for key in [key for key, seen in self._kept.items() if seen.session in taken]:
            del self._kept[key]

    def began(self, sample: InspectSample) -> None:
        """Note the sample a run's latest call is of, so that the eval's end of the run is that sample's, and the highest attempt of it that began, so that its row shows that attempt whichever attempt's call ends first.

        A run id an eval used before for another sample has that sample's row still. No more are noted than rows are held, and nothing in it can raise.

        Args:
            sample: The sample an eval named, from a header that passed its check.
        """
        run = _run_digest(sample)
        key = _sample_key(sample)
        # kept whether or not the sample has a row yet, so that the row a call
        # of an earlier attempt makes shows the latest attempt
        self._begun[run] = (key, max(sample.attempt_number, self._attempt_begun(key)))
        self._begun.move_to_end(run)
        if len(self._begun) > self._capacity:
            self._begun.popitem(last=False)
        kept = self._kept.get(key)
        if kept is not None and sample.attempt_number > kept.attempt:
            # a later attempt begins without what the sentinel did to an
            # earlier one, whether or not a call of it ever ends
            self._kept[key] = replace(
                kept,
                attempt=sample.attempt_number,
                state=_state(kept.ended, False),
                sentinel_ended=False,
            )

    def finished(
        self, sample_uuid: str, eval_id: str, *, by_sentinel: bool = False
    ) -> None:
        """Mark a sample as one its eval ended. One the sentinel had ended stays `terminated`.

        A sample with no call counted yet has no row. It is remembered as ended, so that the row its first call makes, as a call that was in progress ends, reads `finished`. No more are remembered than rows are held: the row of one forgotten reads `open`, as nothing says it finished, and never as ended by the sentinel, which only a call the sentinel ended says.

        Only the one sample is marked: the one `began` was last told of for the run, so a row of another sample the eval once used the run id for is left as it is. Where none was told of, the row of that run id whose call ended latest is the one marked.

        Args:
            sample_uuid: The sample's uuid.
            eval_id: The eval that ended it.
            by_sentinel: Whether the sentinel had ended the sample before its eval did.
        """
        run = _digest_of(sample_uuid, eval_id)
        begun = self._begun.get(run)
        key = begun[0] if begun is not None else None
        early = key if key is not None else run
        if key is None:
            key = next((at for at in reversed(self._kept) if at.startswith(run)), None)
        kept = self._kept.get(key) if key is not None else None
        if kept is not None and key is not None:
            self._kept[key] = replace(
                kept, state=_state(True, kept.sentinel_ended), ended=True
            )
            return
        if by_sentinel:
            return
        self._ended_early[early] = None
        self._ended_early.move_to_end(early)
        if len(self._ended_early) > self._capacity:
            self._ended_early.popitem(last=False)

    def _attempt_begun(self, key: str) -> int:
        # the highest attempt of a sample that began, where its run's latest
        # sample is still that one, and 0 otherwise
        begun = self._begun.get(key.partition(":")[0])
        return begun[1] if begun is not None and begun[0] == key else 0

    def read(self) -> list[SeenSample]:
        """The samples held, the one whose call ended latest first."""
        return list(reversed(self._kept.values()))

    def number_of(self, sample: InspectSample) -> int | None:
        """The number of a sample's row, or None where it isn't kept."""
        kept = self._kept.get(_sample_key(sample))
        return kept.number if kept is not None else None

    def find(self, number: int) -> SeenSample | None:
        """The sample of a number, or None where none of that number is held."""
        for seen in self._kept.values():
            if seen.number == number:
                return seen
        return None

    def of_session(self, session: int) -> list[SeenSample]:
        """The samples held of one session, the one whose first call ended latest first."""
        return sorted(
            (seen for seen in self._kept.values() if seen.session == session),
            key=lambda seen: seen.number,
            reverse=True,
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
    return hashlib.sha256(_bytes(name)).hexdigest()[:SESSION_DIGITS]


def _bytes(text: str) -> bytes:
    # of any text JSON can carry, half of a surrogate pair included
    return text.encode("utf-8", "surrogatepass")


def _digest_of(*parts: str | int) -> str:
    return hashlib.sha256(
        _bytes(json.dumps([_part(part) for part in parts]))
    ).hexdigest()


def _part(part: str | int) -> str | int | dict[str, str | int]:
    # a whole number too long to print is told by a digest of its bytes, so
    # that no id or epoch makes a digest raise, and two numbers are never one
    # sample. It is kept apart from any text an id can be, as no text is an
    # object. One longer than any header's JSON can carry is told by its size
    # and its last bits, so that none takes long
    if isinstance(part, int) and part.bit_length() > 4 * MAX_ID_DIGITS:
        bits = part.bit_length()
        if bits > _MAX_INT_BITS:
            return {"bits": bits, "last": part % 2**256}
        whole = part.to_bytes(bits // 8 + 1, "big", signed=True)
        return {"int": hashlib.sha256(whole).hexdigest()}
    return part


def _run_digest(sample: InspectSample) -> str:
    return _digest_of(sample.sample_uuid, sample.eval_id)


def _sample_key(sample: InspectSample) -> str:
    return _key_of(_run_digest(sample), sample.task, sample.sample_id, sample.epoch)


def _key_of(run: str, task: str, sample_id: str | int, epoch: int) -> str:
    # the run's digest first, so that an eval's ending of a run the server
    # knows no sample of finds it
    return f"{run}:{_digest_of(task, sample_id, epoch)}"


def _digits(digest: str) -> str | None:
    # the first digits of a digest the server made, if that is what it is
    if len(digest) < SESSION_DIGITS or not _HEX.fullmatch(digest):
        return None
    return digest[:SESSION_DIGITS]


def _state(ended: bool, sentinel_ended: bool) -> RunState:
    # the one place a row's state is made, from the two facts kept of it: the
    # sentinel's ending of the latest attempt is said first, as it is what an
    # operator looks for, and the eval's ending of the sample otherwise
    if sentinel_ended:
        return "terminated"
    return "finished" if ended else "open"


def _sample_id(id: str | int) -> str | None:
    # the whole id is checked, never a part cut from it, so that one too long
    # to be an id isn't listed as another's. A number's digits are checked as
    # a string id is, and one of more bits than `MAX_ID_DIGITS` digits can
    # have is too long without being printed
    if isinstance(id, int):
        if id.bit_length() > 4 * MAX_ID_DIGITS:
            return None
        id = str(id)
    return plain_id(id) if len(id) <= MAX_ID_DIGITS else None


def _seconds(judging_time: float | None) -> float:
    # a time that isn't a finite number of seconds adds nothing
    if judging_time is None or not 0 <= judging_time < float("inf"):
        return 0.0
    return judging_time
