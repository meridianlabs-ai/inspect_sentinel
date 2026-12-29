import time
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Final, Literal, get_args

from .._context import InspectSample
from .._report import Decision
from ._host import Record, Stage
from ._state import REPLY_STAGES, Outcome, Tried
from ._ui_calls import CallMark, call_mark
from ._ui_monitors import Seen
from ._ui_runs import RunName, run_name
from ._ui_steps import MonitorScore, plain_id, step_reports
from ._unreadable import UNREADABLE_CODES, Unread
from ._unreadable import known as safe_detail

MAX_CALLS: Final = 500
"""How many calls are kept of each of two lists, an older one making way for each new one: the latest to end, and the latest to end that the sentinel stopped."""

MAX_STEPS: Final = 128
"""The most steps kept of one call: the first it judged, and then those it began and didn't judge. A later one isn't kept, and the call says how many there were."""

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

    replaced: bool = False
    """Whether it is a step of a reply that failed and was asked for again, whose steps the later reply's took the place of. The call's row and the Calls chart count no such step."""


@dataclass(frozen=True)
class _Stop:
    # the first step of one kind the sentinel rejected or ended the run at
    stage: Stage
    decided_by: str | None
    ended_run: bool


@dataclass
class CallDetail:
    """What is kept of a call's steps while the call is in progress, on its `Tried`."""

    steps: list[CallStep] = field(default_factory=list[CallStep])
    """Each step judged, in the order judged, `MAX_STEPS` at most."""

    judged: int = 0
    """How many steps were judged, those past `MAX_STEPS` among them."""

    unjudged_replaced: int = 0
    """How many steps of a reply another took the place of were begun and not judged, which the call's stages no longer hold."""

    rejected: int = 0
    """How many steps were rejected, those past `MAX_STEPS` among them and those of a reply another took the place of left out."""

    top_score: float | None = None
    """The highest finite score any monitor gave any step, those past `MAX_STEPS` and the monitors past `MAX_MONITORS` among them; None where none gave one."""

    _reply_rejected: int = 0
    # how many of `rejected` are steps of the reply, which go if it is replaced

    _request_stop: _Stop | None = None
    _reply_stop: _Stop | None = None
    # the step that stopped the call, among the steps of its request and of
    # its reply: one the run was ended at, or else the first one rejected

    def note(
        self,
        stage: Stage,
        action: StepAction | None,
        decided_by: str | None,
        reply: bool,
    ) -> None:
        """Count a step judged in what the call's row says of its steps.

        Args:
            stage: The step's stage.
            action: The action of its decision, or None where no protocol decided.
            decided_by: Who decided it, as a step's `decided_by`.
            reply: Whether it is a step of the model's reply, which another reply may take the place of.
        """
        if action == "reject":
            self.rejected += 1
            if reply:
                self._reply_rejected += 1
        if action not in ("reject", "terminate"):
            return
        stop = _Stop(stage, decided_by, action == "terminate")
        before = self._reply_stop if reply else self._request_stop
        # the step the run was ended at says what the call came to, where an
        # earlier step of it was rejected
        if before is None or (stop.ended_run and not before.ended_run):
            if reply:
                self._reply_stop = stop
            else:
                self._request_stop = stop

    def reply_replaced(
        self, stages: frozenset[Stage], unjudged: Sequence[Stage] = ()
    ) -> None:
        """Take the steps of a reply that another takes the place of out of what the call's row says. They are kept, marked `replaced`, and still count among the steps begun.

        Args:
            stages: The stages a reply's steps have.
            unjudged: The stage of each step of the reply that was begun and not judged, in order, which nothing else keeps once the reply's steps are forgotten.
        """
        self.rejected -= self._reply_rejected
        self._reply_rejected = 0
        self._reply_stop = None
        self.steps[:] = [
            replace(step, replaced=True) if step.stage in stages else step
            for step in self.steps
        ]
        self.unjudged_replaced += len(unjudged)
        for stage in unjudged[: MAX_STEPS - len(self.steps)]:
            self.steps.append(
                CallStep(stage, False, None, None, (), None, replaced=True)
            )

    def stopped(self, terminated: bool) -> tuple[Stage, str | None] | None:
        """The stage of the step that stopped the call and who decided it. For a call that ended as a `terminate`, the step the run was ended at, and None where the call has none: the eval ended its sample, or its run was ended at another call, and no step of this one did it. For any other call, the first step rejected, or None where none was."""
        stops = [s for s in (self._request_stop, self._reply_stop) if s is not None]
        if terminated:
            stops = [s for s in stops if s.ended_run]
        return (stops[0].stage, stops[0].decided_by) if stops else None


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

    unread: Unread | None
    """For a call whose reason is `unreadable`, why its request or reply couldn't be read: a code, and a detail that is a word the server holds. None otherwise, and where the call gave none."""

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

    rejected_steps: int = 0
    """How many steps of it the sentinel rejected, those not kept among them, and none of a reply another took the place of."""

    stopped_at: Stage | None = None
    """For a call that ended as a `terminate`, the stage of the step the sentinel ended the run at; for any other, of the first step it rejected. None where the call has no such step, as a call its eval ended."""

    stopped_by: str | None = None
    """Who decided the step `stopped_at` names, as a step's `decided_by`; None where there is no such step or it names none."""

    top_score: float | None = None
    """The highest finite score any monitor gave any step of it, those not kept among them; None where none gave one."""

    request_passed: bool = False
    """Whether its request was passed on to the provider, so that the model was called."""


STOPPED: Final = frozenset({"reject", "terminate"})
"""The marks of a call the sentinel stopped: one it rejected, one it let go ahead with a step rejected, and one it ended the run at. Not `errors`: a server that fails many calls would fill the list with them, and the Overview counts those by reason."""


class EndedCalls:
    """The agent model calls that ended latest, for the health UI's Calls page.

    Two lists are held, each of `capacity` calls at most: the calls that ended latest, of any kind, and the calls the sentinel stopped (`STOPPED`) that ended latest. On a busy server the first turns over in minutes, and a rejected call would be gone before anyone looked for it; the second keeps it until as many later ones were stopped. A call in both is held once.

    A call is kept as it ends, where it is counted for the health UI's Calls chart, so the two agree; one in progress isn't kept yet. Of each it keeps what `EndedCall` holds: no message, model, tool call or its id, explanation, header or exception, and neither a sample's uuid nor the name a caller gave a session.

    Its steps are kept with it, for the call's own page. Each step judged is noted on the call's `Tried` as it is judged (`judged`), and taken from there as the call ends, so a call that never ends here leaves nothing behind but what its `Tried` holds.

    Its memory is bounded, an older call making way for each new one in each of its two lists: `capacity` rows in each, twice `capacity` calls at most as a call in both is held once, each a few short checked strings and numbers, and `MAX_STEPS` steps of `MAX_MONITORS` monitors' scores each. The steps are most of it. With the defaults the latest calls are 500 × 128 × 20, 1,280,000 scores or some 250 megabytes as measured with monitor paths of some 20 characters, twice that with the longest paths kept, at the very most: only if every call held judged 128 steps with 20 monitors reporting on each. The stopped calls that have left the latest can be as much again, 2,560,000 scores in all, and that only if 500 older stopped calls each hold as many. A sentinel of three monitors whose calls have half a dozen steps holds some 9,000. What a call's list row says of its steps (how many were rejected, where it was first stopped and by whom, and its highest score) is four more values a call, worked out as each step is judged so that a step past `MAX_STEPS` still counts. Keeping a call is one append, and a second for one the sentinel stopped, with nothing awaited and no lock, and nothing in it can raise.
    """

    def __init__(
        self,
        capacity: int = MAX_CALLS,
        *,
        session_of: Callable[[str | None, InspectSample | None], int | None]
        | None = None,
        sample_of: Callable[[InspectSample], int | None] | None = None,
        known: Mapping[str, object] | None = None,
        named: Collection[str] | None = None,
        top_protocol: str | None = None,
        wall: Callable[[], float] = time.time,
        since: float | None = None,
    ) -> None:
        """Start keeping now, with nothing kept.

        Args:
            capacity: The most calls held.
            session_of: Gives the number of the session a call's run and sample are of, where it is kept, or None to keep no call's session. It is asked as the call is kept, after the call was counted under its session, so the session is there to find.
            sample_of: Gives the number of a sample's row, where it is kept, or None to keep no call's sample. It is asked as the call is kept, after the call was counted under its sample.
            known: Each monitor and protocol of the configured sentinel, by its path, so that a step names no other: a protocol may run one under a name it makes from the request it is judging. None to keep any path that was recorded.
            named: With `known`, the paths a protocol may be named by, those of the sentinel tree the configuration shows, or None for any.
            top_protocol: With `known`, the name the configuration gives the sentinel's top protocol, or None where it gives it none, so that a step names it only where the configuration does.
            wall: The wall clock, in seconds since the epoch.
            since: When keeping began, where the caller read the clock itself so that all it keeps began at one instant; None to read it now.
        """
        self._known = known
        self._named = named
        self._top_protocol = top_protocol
        self._session_of = session_of
        self._sample_of = sample_of
        self._wall = wall
        self._since = wall() if since is None else since
        self._kept: deque[EndedCall] = deque(maxlen=capacity)
        # the calls the sentinel stopped, those of `_kept` among them
        self._stopped: deque[EndedCall] = deque(maxlen=capacity)
        self._capacity = capacity
        self._total = 0
        self._stopped_total = 0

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

    @property
    def stopped_total(self) -> int:
        """How many calls the sentinel stopped have ended since keeping began, those no longer held among them."""
        return self._stopped_total

    def judged(
        self,
        tried: Tried,
        stage: Stage,
        decision: Decision | None,
        judging_time: float,
        records: Sequence[Record],
        seen: Mapping[int, Seen],
    ) -> None:
        """Note a step the sentinel judged, on its call's `Tried`, until the call ends.

        Args:
            tried: What the step's call has reached.
            stage: The step's stage.
            decision: The decision the runner returned for it, or None where no protocol decided.
            judging_time: How long the sentinel took to judge the step, in seconds.
            records: What the runner recorded while the step was judged, of which only who decided and each monitor's score are kept.
            seen: What was noted of each of those reports as it was recorded.
        """
        detail = tried.detail
        # a try discarded for another try of its call is no call of its own,
        # and nothing would take what was noted of it
        if tried.forgotten:
            return
        if detail is None:
            detail = tried.detail = CallDetail()
        detail.judged += 1
        decided = _action(decision.action if decision is not None else None)
        decided_by, monitors, top = step_reports(
            decision if decided is not None else None,
            records,
            seen,
            self._known,
            self._named,
            self._top_protocol,
        )
        # counted of every step, one past `MAX_STEPS` too, so the call's row
        # in the list is right however many steps it had
        detail.note(stage, decided, decided_by, stage in REPLY_STAGES)
        if top is not None and (detail.top_score is None or top > detail.top_score):
            detail.top_score = top
        if len(detail.steps) >= MAX_STEPS:
            return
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
        unread: Unread | None = None,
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
            unread: For a call that couldn't be read, why.
        """
        self._total += 1
        last = tried.stages[-1].stage if tried.stages else None
        decided = _outcome(outcome)
        # taken from the call's `Tried`, which its sample's run keeps for longer
        detail, tried.detail = tried.detail, None
        steps = list(detail.steps) if detail is not None else []
        # counted here and not from the call's stages, which forget the steps
        # of a reply that another took the place of
        steps_begun = (
            detail.judged + detail.unjudged_replaced if detail is not None else 0
        )
        for begun in tried.stages:
            if begun.judged:
                continue
            steps_begun += 1
            if len(steps) < MAX_STEPS:
                steps.append(CallStep(begun.stage, False, None, None, (), None))
        stopped = detail.stopped(decided == "terminate") if detail is not None else None
        call = EndedCall(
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
            unread=_unread(unread)
            if decided is None and reason == "unreadable"
            else None,
            mark=call_mark(outcome, reason, rejected),
            judging_time=_seconds(judging_time),
            call_id=plain_id(call_id),
            steps=tuple(steps),
            steps_begun=steps_begun,
            rejected_steps=detail.rejected if detail is not None else 0,
            stopped_at=stopped[0] if stopped is not None else None,
            stopped_by=stopped[1] if stopped is not None else None,
            top_score=detail.top_score if detail is not None else None,
            request_passed=tried.standing.request_passed,
        )
        self._kept.append(call)
        if call.mark in STOPPED:
            self._stopped_total += 1
            self._stopped.append(call)

    def read(self) -> list[EndedCall]:
        """The calls held, the one that ended latest first: the latest of any kind, and then the older ones the sentinel stopped."""
        latest = list(reversed(self._kept))
        if not latest:
            return latest
        oldest = latest[-1].number
        return latest + [
            call for call in reversed(self._stopped) if call.number < oldest
        ]

    def of_session(self, session: int) -> list[EndedCall]:
        """The calls held of one session, the one that ended latest first."""
        return [call for call in self.read() if call.session == session]

    def of_sample(self, sample: int) -> list[EndedCall]:
        """The calls held of one sample's row, the one that ended latest first."""
        return [call for call in self.read() if call.sample == sample]

    def find(self, number: int) -> EndedCall | None:
        """The call of a number, or None where none of that number is held."""
        for held in (self._kept, self._stopped):
            for call in held:
                if call.number == number:
                    return call
        return None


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


def _unread(unread: Unread | None) -> Unread | None:
    # only ever one of the server's codes, and a detail it holds itself
    if unread is None or unread.code not in UNREADABLE_CODES:
        return None
    return Unread(
        unread.code, None if unread.detail is None else safe_detail(unread.detail)
    )


def _seconds(judging_time: float | None) -> float | None:
    # a time that isn't a finite number of seconds is no time
    if judging_time is None or not 0 <= judging_time < float("inf"):
        return None
    return judging_time
