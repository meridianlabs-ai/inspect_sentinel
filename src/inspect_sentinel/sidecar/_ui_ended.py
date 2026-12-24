import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, get_args

from .._context import InspectSample
from ._host import Record, Stage
from ._state import Outcome, Tried
from ._ui_calls import CallMark, call_mark
from ._ui_recent import MonitorScore, plain_id, step_reports
from ._ui_runs import RunName, run_name

MAX_CALLS: Final = 500
"""How many calls are kept: the latest to end, an older one making way for each new one."""

MAX_STEPS: Final = 32
"""The most steps kept of one call: the first it judged, and then those it began and didn't judge. A later one isn't kept, and the call says how many there were."""

MAX_EVENTS: Final = 32
"""The most Decisions-page events one call is found by: the first of them. The Decisions page holds 500 events in all, so more for one call would mostly be of events it no longer lists."""

StepAction = Literal["proceed", "modify", "reject", "terminate"]
"""The action of a step's decision, as the Decisions table counts them."""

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
class CallStep:
    """One step of a call: what the sentinel decided of it and who scored it, and nothing that was said. It holds no message, tool call or its id, explanation, reference or metadata."""

    stage: Stage

    judged: bool
    """Whether the sentinel judged the step. One it began and didn't judge has nothing below."""

    action: StepAction | None
    """The action of its decision; None where no protocol decided, and for a step not judged."""

    decided_by: str | None
    """The path of the first protocol that returned a decision of the step's action, or its name for the sentinel's top protocol; None where none did."""

    monitors: tuple[MonitorScore, ...]
    """The monitors that reported on the step, in the order they reported, `MAX_MONITORS` at most."""

    judging_time: float | None
    """How long the sentinel took to judge the step, in seconds; None for a step not judged."""


@dataclass
class CallDetail:
    """What is kept of a call's steps while the call is in progress, on its `Tried`."""

    steps: list[CallStep] = field(default_factory=list[CallStep])
    """Each step judged, in the order judged, `MAX_STEPS` at most."""

    events: list[int] = field(default_factory=list[int])
    """The number of each Decisions-page event that is one of the call's steps, `MAX_EVENTS` at most."""

    judged: int = 0
    """How many steps were judged, those past `MAX_STEPS` among them."""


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

    sample: int | None
    """For a sample's call, the number of the sample's row as it ended, as `SeenSamples` gives it; None otherwise."""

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

    steps: tuple[CallStep, ...] = ()
    """The steps it judged, in the order judged, and then those it began and didn't judge, `MAX_STEPS` in all at most."""

    steps_begun: int = 0
    """How many steps the sentinel began of it, those not kept among them."""

    events: tuple[int, ...] = ()
    """The number of each Decisions-page event that is of the call: a step it rejected or ended the run at, or its not being judged. `MAX_EVENTS` at most."""


class EndedCalls:
    """The agent model calls that ended latest, for the health UI's Calls page.

    A call is kept as it ends, where it is counted for the health UI's Calls chart, so the two agree; one in progress isn't kept yet. Of each it keeps what `EndedCall` holds: no message, model, tool call or its id, explanation, header or exception, and neither a sample's uuid nor the name a caller gave a session.

    Its steps are kept with it, for the call's own page. Each step judged is noted on the call's `Tried` as it is judged (`judged`), and taken from there as the call ends, so a call that never ends here leaves nothing behind but what its `Tried` holds.

    Its memory is bounded, an older call making way for each new one: `capacity` rows, each a few short checked strings and numbers, `MAX_EVENTS` numbers, and `MAX_STEPS` steps of `MAX_MONITORS` monitors' scores each. The steps are most of it. With the defaults that is 500 × 32 × 20, 320,000 scores or some tens of megabytes, at the very most: only if every call held judged 32 steps with 20 monitors reporting on each. A sentinel of three monitors whose calls have half a dozen steps holds some 9,000. A monitor's path is one string shared by all its scores, not a copy in each. Which call an event is of is kept as the calls are, not worked out as it is asked. Keeping a call is one append and a few dictionary entries, with nothing awaited and no lock, and nothing in it can raise.
    """

    def __init__(
        self,
        capacity: int = MAX_CALLS,
        *,
        session_of: Callable[[str | None, InspectSample | None], int | None]
        | None = None,
        sample_of: Callable[[InspectSample], int | None] | None = None,
        wall: Callable[[], float] = time.time,
        since: float | None = None,
    ) -> None:
        """Start keeping now, with nothing kept.

        Args:
            capacity: The most calls held.
            session_of: Gives the number of the session a call's run and sample are of, where it is kept, or None to keep no call's session. It is asked as the call is kept, after the call was counted under its session, so the session is there to find.
            sample_of: Gives the number of a sample's row, where it is kept, or None to keep no call's sample. It is asked as the call is kept, after the call was counted under its sample.
            wall: The wall clock, in seconds since the epoch.
            since: When keeping began, where the caller read the clock itself so that all it keeps began at one instant; None to read it now.
        """
        self._session_of = session_of
        self._sample_of = sample_of
        self._wall = wall
        self._since = wall() if since is None else since
        self._kept: deque[EndedCall] = deque(maxlen=capacity)
        self._capacity = capacity
        self._total = 0
        # the call each event is of, for the events of the calls held
        self._of_events: dict[int, int] = {}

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

    def judged(
        self,
        tried: Tried,
        stage: Stage,
        action: str | None,
        judging_time: float,
        records: Sequence[Record],
        event: int | None = None,
    ) -> None:
        """Note a step the sentinel judged, on its call's `Tried`, until the call ends.

        Args:
            tried: What the step's call has reached.
            stage: The step's stage.
            action: The action of its decision, or None where no protocol decided.
            judging_time: How long the sentinel took to judge the step, in seconds.
            records: What the runner recorded while the step was judged, of which only who decided and each monitor's score are kept.
            event: The number of the Decisions-page event the step is, where it is one.
        """
        detail = tried.detail
        # a try discarded for another try of its call is no call of its own,
        # and nothing would take what was noted of it
        if tried.forgotten:
            return
        if detail is None:
            detail = tried.detail = CallDetail()
        if event is not None and len(detail.events) < MAX_EVENTS:
            detail.events.append(event)
        detail.judged += 1
        if len(detail.steps) >= MAX_STEPS:
            return
        decided = _action(action)
        decided_by, monitors = step_reports(decided, records)
        detail.steps.append(
            CallStep(
                stage=stage,
                judged=True,
                action=decided,
                decided_by=decided_by,
                monitors=monitors,
                judging_time=_seconds(judging_time),
            )
        )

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
        event: int | None = None,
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
            event: The number of the Decisions-page event the call's not being judged is, where it is one.
        """
        self._total += 1
        last = tried.stages[-1].stage if tried.stages else None
        decided = _outcome(outcome)
        # taken from the call's `Tried`, which its sample's run keeps for longer
        detail, tried.detail = tried.detail, None
        steps = list(detail.steps) if detail is not None else []
        events = list(detail.events) if detail is not None else []
        # counted here and not from the call's stages, which forget the steps
        # of a reply that another took the place of
        steps_begun = detail.judged if detail is not None else 0
        for begun in tried.stages:
            if begun.judged:
                continue
            steps_begun += 1
            if len(steps) < MAX_STEPS:
                steps.append(CallStep(begun.stage, False, None, None, (), None))
        if event is not None and len(events) < MAX_EVENTS:
            events.append(event)
        if len(self._kept) == self._kept.maxlen and self._kept:
            # the call about to make way takes its events with it
            for gone in self._kept[0].events:
                self._of_events.pop(gone, None)
        for kept in events:
            self._of_events[kept] = self._total
        self._kept.append(
            EndedCall(
                number=self._total,
                ended=self._wall(),
                name=run_name(run, sample),
                session=self._session_of(run, sample)
                if self._session_of is not None
                else None,
                sample=self._sample_of(sample)
                if self._sample_of is not None and sample is not None
                else None,
                attempt=sample.attempt_number if sample is not None else None,
                stage=last,
                outcome=decided,
                reason=_reason(reason) if decided is None else None,
                mark=call_mark(outcome, reason, rejected),
                judging_time=_seconds(judging_time),
                call_id=plain_id(call_id),
                steps=tuple(steps),
                steps_begun=steps_begun,
                events=tuple(events),
            )
        )

    def read(self) -> list[EndedCall]:
        """The calls held, the one that ended latest first."""
        return list(reversed(self._kept))

    def of_session(self, session: int) -> list[EndedCall]:
        """The calls held of one session, the one that ended latest first."""
        return [call for call in reversed(self._kept) if call.session == session]

    def of_sample(self, sample: int) -> list[EndedCall]:
        """The calls held of one sample's row, the one that ended latest first."""
        return [call for call in reversed(self._kept) if call.sample == sample]

    def find(self, number: int) -> EndedCall | None:
        """The call of a number, or None where none of that number is held."""
        for call in self._kept:
            if call.number == number:
                return call
        return None

    def of_events(self) -> Mapping[int, int]:
        """The number of the call each Decisions-page event is of, for the events of the calls held. It is kept as calls are, and is not to be changed."""
        return self._of_events


def _outcome(outcome: str | None) -> Outcome | None:
    if outcome == "proceed":
        return "proceed"
    if outcome == "reject":
        return "reject"
    if outcome == "terminate":
        return "terminate"
    return None


def _action(action: str | None) -> StepAction | None:
    # only ever one of the actions the Decisions table counts
    for known in get_args(StepAction):
        if action == known:
            return known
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
