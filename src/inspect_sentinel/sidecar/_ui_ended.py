import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal, get_args

from .._context import InspectSample
from ._host import Stage
from ._state import Outcome, Tried
from ._ui_calls import CallMark, call_mark
from ._ui_recent import plain_id
from ._ui_runs import RunName, run_name

MAX_CALLS: Final = 500
"""How many calls are kept: the latest to end, an older one making way for each new one."""

Reason = Literal[
    "unreadable",
    "unregistered",
    "judging_timeout",
    "client_timeout",
    "error",
    "provider_error",
    "cut_off",
    "replaced_attempt",
    "cancelled",
    "result_under_review",
    "expired",
    "busy",
    "completed",
    "terminated",
    "other",
]
"""Why a call was not judged: one of the reasons the server itself gives, or `other` for anything else, so that no text from elsewhere is ever kept."""


@dataclass(frozen=True)
class EndedCall:
    """One agent model call that ended: whose it was, how far it got and what it came to, and nothing it held."""

    number: int
    """Its number among the calls that ended since keeping began, from 1."""

    ended: float
    """When it ended, in seconds since the epoch."""

    name: RunName | None
    """The sample or session it was of; None for a call refused before the server could tell whose it was."""

    session: int | None
    """The number of the session it was of, as `Sessions` gives it; None for a call that is no session's, and where the session isn't kept."""

    attempt: int | None
    """For a sample's call, the number of the attempt at the sample it was made in; None otherwise."""

    stage: Stage | None
    """The stage of the last step of the call the sentinel began; None for a call it began no step of."""

    outcome: Outcome | None
    """What a decided call came to; None for one that was not judged."""

    reason: Reason | None
    """Why a call that wasn't decided was not judged; None for a decided one."""

    mark: CallMark | None
    """What the Calls chart counted it under, where it counted it under more than the calls."""

    judging_time: float | None
    """How long the sentinel spent judging it, in seconds, where the Calls chart counts its judging time."""

    call_id: str | None
    """The id the record log's entries name the call by, its `request_id` for an eval's call and otherwise its `exchange`; None where it doesn't look like an id."""


class EndedCalls:
    """The agent model calls that ended latest, for the health UI's Calls page.

    A call is kept as it ends, where it is counted for the health UI's Calls chart, so the two agree; one in progress isn't kept yet. Of each it keeps what `EndedCall` holds: no message, model, tool call or its id, explanation, header or exception, and neither a sample's uuid nor the name a caller gave a session.

    Its memory is bounded: `capacity` rows of a few short checked strings and numbers, an older one making way for each new one. Keeping a call is one append, with nothing awaited and no lock, and nothing in it can raise.
    """

    def __init__(
        self,
        capacity: int = MAX_CALLS,
        *,
        session_of: Callable[[str | None, InspectSample | None], int | None]
        | None = None,
        wall: Callable[[], float] = time.time,
        since: float | None = None,
    ) -> None:
        """Start keeping now, with nothing kept.

        Args:
            capacity: The most calls held.
            session_of: Gives the number of the session a call's run and sample are of, where it is kept, or None to keep no call's session. It is asked as the call is kept, after the call was counted under its session, so the session is there to find.
            wall: The wall clock, in seconds since the epoch.
            since: When keeping began, where the caller read the clock itself so that all it keeps began at one instant; None to read it now.
        """
        self._session_of = session_of
        self._wall = wall
        self._since = wall() if since is None else since
        self._kept: deque[EndedCall] = deque(maxlen=capacity)
        self._capacity = capacity
        self._total = 0

    @property
    def since(self) -> float:
        """When keeping began, in seconds since the epoch."""
        return self._since

    @property
    def capacity(self) -> int:
        """The most calls held."""
        return self._capacity

    @property
    def total(self) -> int:
        """How many calls have ended since keeping began, those no longer held among them."""
        return self._total

    def ended(
        self,
        run: str | None,
        sample: InspectSample | None,
        call_id: str,
        tried: Tried,
        outcome: str | None,
        reason: str | None,
        judging_time: float | None = None,
        *,
        rejected: bool = False,
    ) -> None:
        """Keep a call that ended now.

        Args:
            run: The server's key for the call's run, or None where the call ended before it was known.
            sample: The sample an eval named, from a header that passed its check, or None for a call no eval names.
            call_id: The id the record log's entries name the call by.
            tried: What the call reached, of which only the stage of its last step is read.
            outcome: What a decided call came to: `proceed`, `reject` or `terminate`.
            reason: Why a call that wasn't decided was not judged.
            judging_time: How long the sentinel spent judging the call, in seconds, for a call whose judging time is counted.
            rejected: Whether the sentinel decided `reject` of any step of the call.
        """
        self._total += 1
        last = tried.stages[-1].stage if tried.stages else None
        decided = _outcome(outcome)
        self._kept.append(
            EndedCall(
                number=self._total,
                ended=self._wall(),
                name=run_name(run, sample),
                session=self._session_of(run, sample)
                if self._session_of is not None
                else None,
                attempt=sample.attempt_number if sample is not None else None,
                stage=last,
                outcome=decided,
                reason=_reason(reason) if decided is None else None,
                mark=call_mark(outcome, reason, rejected),
                judging_time=_seconds(judging_time),
                call_id=plain_id(call_id),
            )
        )

    def read(self) -> list[EndedCall]:
        """The calls held, the one that ended latest first."""
        return list(reversed(self._kept))

    def of_session(self, session: int) -> list[EndedCall]:
        """The calls held of one session, the one that ended latest first."""
        return [call for call in reversed(self._kept) if call.session == session]


def _outcome(outcome: str | None) -> Outcome | None:
    if outcome == "proceed":
        return "proceed"
    if outcome == "reject":
        return "reject"
    if outcome == "terminate":
        return "terminate"
    return None


def _reason(reason: str | None) -> Reason:
    # only ever one of the server's own words for it
    for known in get_args(Reason):
        if reason == known:
            return known
    return "other"


def _seconds(judging_time: float | None) -> float | None:
    # a time that isn't a finite number of seconds is no time
    if judging_time is None or not 0 <= judging_time < float("inf"):
        return None
    return judging_time
