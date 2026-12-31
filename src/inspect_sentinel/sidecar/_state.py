from __future__ import annotations

import hmac
import itertools
import json
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Annotated,
    Generic,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
)

import anyio
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ModelUsage
from inspect_ai.tool import ToolChoice, ToolInfo
from inspect_ai.util import Store
from pydantic import JsonValue, PlainSerializer

from .._context import EvalContext, InspectSample, ProxyContext
from ._exchange import Pass, Refuse, Replace, Request
from ._host import ListRecorder, ModelUsed, Record, Stage
from ._inspect_client import Exchange
from ._load import Budget, CallKey
from ._record_log import Where
from ._registration import RegisteredTask
from ._review import KEPT_RECEIPTS, Question, Receipt, Review
from ._unreadable import Unread
from ._wire import Amendment, Edited, EntryDigest, Format, Offered, Turn

if TYPE_CHECKING:
    from ._ui_ended import CallDetail

V = TypeVar("V")

MADE_KEPT = 64
"""How many tool calls a conversation keeps what the model was sent for. A call's result is judged without it once it is dropped."""

POOL_CHECK_MIN = 1024
"""A pool is checked for its size alone only once it holds more than twice the greater of this and the number of messages it held at its last check."""

POOL_ID_SCAN = 4
"""How many of the pool's latest messages under one id a message is compared with. A message that matches none is added, which is always safe: it costs a copy, never a wrong match."""

RUN_EXPIRY = 24 * 60 * 60
"""How long a run's state is kept once no request has named it, in seconds."""

DROPPED_IDS = 1_000_000
"""How many ids of requests whose records were dropped are kept, so that a request can be told apart from one never seen."""

Registered: TypeAlias = Literal["kept", "full", "tokens_full", "another_token"]
"""What became of a registration, or of an eval's secret alone. `kept`; `full` if it would be one registration more than are kept at once; `tokens_full` if it would be one eval's secret more than are kept at once; or `another_token` if the eval's secret is kept and isn't the one sent. Nothing is kept or changed unless it is `kept`."""

NotJudged: TypeAlias = Literal[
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
]
"""Why a request or its reply was not judged."""

Stopped: TypeAlias = Literal[
    "replaced_attempt", "completed", "terminated", "cancelled", "expired"
]
"""Why nobody waits for an attempt at a request any longer: a later attempt at its sample began, the eval ended its sample, a sentinel ended its run, the eval cancelled the request while it was paused for a person, or the request expired. A request expires when it has waited to be resent, or waited for its reply, for as long as the sidecar keeps a run that no request names."""

Outcome: TypeAlias = Literal["proceed", "reject", "terminate"]
"""What an exchange came to."""


@dataclass
class StageOutcome:
    """What became of one stage of a request an eval names: a step, which the sentinel judged or didn't."""

    stage: Stage
    """The stage of the step."""

    call: str | None = None
    """The id of the tool call, at a tool stage."""

    judged: bool = False
    """Whether the sentinel judged the step. An attempt keeps a step it began with this False until it is judged."""

    reason: str | None = None
    """Why the step wasn't judged, in what `steps` gives. An attempt doesn't keep it: it is worked out from where the attempt stands, so it can't differ from that."""

    action: str | None = None
    """The action of the step's decision, where it was judged and a protocol decided."""

    models: list[ModelUsed] = field(default_factory=list[ModelUsed])
    """The models the step's monitors and protocols called, each once, in the order first called: as many as had been called by the time it is read, whether or not the step was judged. Kept only for a handler that writes a record log, which alone reads it."""


REPLY_STAGES = frozenset[Stage]({"model_output", "tool_call"})
"""The stages of a reply. The others are a request's."""


def _in_order(strings: set[str]) -> list[str]:
    return sorted(strings)


StringSet: TypeAlias = Annotated[
    set[str], PlainSerializer(_in_order, return_type=list[str], when_used="json")
]
"""A set of strings that is written as JSON in order, so that what is written depends only on what the set holds, and not on the order a process happens to keep it in."""


@dataclass
class Standing:
    """Where an attempt stands, as far as its steps go. The attempt keeps it up to date as its state changes."""

    unjudged: str | None = None
    """Why a step the attempt began, or the stage it had reached, wasn't judged: the reason the attempt was not judged for, or failed with its provider for, or `completed` where the eval ended its sample, or `terminated` where a sentinel's `terminate` or three rejected turns in a row had ended its sample or session. Only the stages that weren't judged take it: an attempt whose own `terminate` ended its sample holds `terminated` even where it judged every stage it reached."""

    unread: Unread | None = None
    """Where `unjudged` is `unreadable`, why the request or the reply couldn't be read: a code and a detail that hold nothing either said."""

    request_passed: bool = False
    """Whether the attempt's request was passed on to the provider, so that what it reaches next is its reply."""

    failed: str | None = None
    """Why the attempt's last exchange with its provider failed, while no reply has been awaited since. A reply that failed is why its stage wasn't judged, whatever closes the attempt afterwards."""

    ended: bool = False
    """Whether the attempt is decided or not judged, so that it reaches no further step."""


@dataclass
class Tried:
    """What one attempt at a request reached, for the request's stages and its sample's totals. It holds little, since a sample's run keeps it for longer than the attempt's records are kept. The lists are the attempt's own, so they hold what it has reached by now."""

    stages: list[StageOutcome] = field(default_factory=list[StageOutcome])
    """Each step the attempt began, in order: judged, or begun and not judged."""
    reviews: list[Review] = field(default_factory=list[Review])
    """The record of each question a sentinel asked a person during the attempt."""
    standing: Standing = field(default_factory=Standing)
    number: int = 0
    """Where the attempt comes among the attempts at its request, in the order `State.attempts` lists them. The state gives it as it begins the attempt, so `request_result` and a sample's totals order a request's attempts alike."""
    forgotten: bool = False
    """Whether the attempt was taken out of what `request_result` reports for the request, as a try that reattached to a paused model call is."""
    judging_time: float = 0.0
    """For a call no eval follows, how long the sentinel took to judge it, in seconds, for the record log. An eval's attempt keeps its own, `Attempt.judging_time`."""
    judging_usage: dict[ModelUsed, ModelUsage] = field(
        default_factory=dict[ModelUsed, ModelUsage]
    )
    """For a call no eval follows, what the provider billed for each model the sentinel called while it judged the call, for the record log. An eval's attempt keeps its own, `Attempt.judging_usage`."""
    detail: CallDetail | None = None
    """For the health UI's page of a call, what it keeps of each step judged, from the first step judged until the call ends, when `EndedCalls` takes it. None with no UI, and before a step is judged."""
    paused_call: bool = False
    """Whether the attempt is of a model call paused for a person whose request went on to the provider. Such a call keeps its own copy of the request past the state's expiry and ends in its own time, so `detail` is kept until it does."""

    def steps(self, watched: frozenset[Stage]) -> list[StageOutcome]:
        """The steps of the attempt whose outcome is known, in order: those the sentinel judged, and the one its judging stopped short of.

        A step the attempt began and didn't judge wasn't judged for the reason the attempt stands at. Where the attempt began none, the stage it had reached wasn't: its request's, or its reply's once the request was passed on. A step still being judged is left out.

        Args:
            watched: The stages the sentinel watches. A stage it doesn't has no step.
        """
        why = self.standing.unjudged
        steps = [
            stage if stage.judged else replace(stage, reason=why)
            for stage in self.stages
            if stage.judged or why is not None
        ]
        if why is not None and all(stage.judged for stage in self.stages):
            reached: Stage = (
                "model_output" if self.standing.request_passed else "model_input"
            )
            if reached in watched and not any(
                stage.stage == reached for stage in self.stages
            ):
                steps.append(StageOutcome(reached, reason=why))
        return steps


def reached(
    tries: Sequence[Tried],
    reported: Tried,
    watched: frozenset[Stage],
    issued: Sequence[Mapping[str, str]] | None = None,
) -> list[StageOutcome]:
    """The steps of one request an eval names whose outcome is known, in order.

    A client that sends the request again starts another attempt, and the request is one model call all the same. Its steps are those of the attempt `request_result` reports, as its `state` and its `judgment` are. One thing is carried over from the attempts that began before that one: a tool result is judged once for its conversation, so an attempt that sent it again didn't judge it again, and it stays a step of the request.

    Args:
        tries: The attempts at the request.
        reported: The one that is reported, found among `tries` by its number.
        watched: The stages the sentinel watches.
        issued: For each of `tries`, the id an eval holds a call of that attempt under, by the model's own id, where the sidecar issued one. A step is then named by the id the eval holds its call under.
    """
    none: Mapping[str, str] = {}
    names = list(issued) if issued is not None else [none for _ in tries]

    def held(stage: StageOutcome, own: Mapping[str, str]) -> StageOutcome:
        if stage.call is None or stage.call not in own:
            return stage
        return replace(stage, call=own[stage.call])

    began = {stage.call for stage in reported.stages if stage.stage == "tool_result"}
    before = {
        stage.call: held(stage, own)
        for tried, own in sorted(
            zip(tries, names, strict=True), key=lambda found: found[0].number
        )
        if tried.number < reported.number
        for stage in tried.stages
        if stage.judged and stage.stage == "tool_result" and stage.call not in began
    }
    own = next(
        (
            own
            for tried, own in zip(tries, names, strict=True)
            if tried.number == reported.number
        ),
        none,
    )
    return [
        *before.values(),
        *(held(stage, own) for stage in reported.steps(watched)),
    ]


@dataclass(frozen=True)
class Dropped:
    """A request whose attempts were kept and no longer are."""

    eval_id: str | None
    """The eval its latest attempt's `x-inspect-context` named, the only one told it was dropped."""


@dataclass
class Attempt:
    """One attempt at a request an eval names, from the request to its reply."""

    exchange: str
    """The proxy's id for the exchange, under which its records are kept."""

    eval_id: str
    """The eval the request's `x-inspect-context` named, and proved with its `mac`: the only one `request_result` answers for it."""

    state: Literal[
        "judging",
        "awaiting_review",
        "awaiting_resend",
        "awaiting_reply",
        "decided",
        "not_judged",
    ] = "judging"
    """The attempt's state. `awaiting_review` and `awaiting_resend` occur only for a model call that a sentinel asked a person about. `awaiting_review`: a question is open. `awaiting_resend`: the provider still has to be called, and it is called when the eval resends the request."""

    reason: NotJudged | None = None
    """Why the attempt was not judged, when it wasn't. With `awaiting_resend`, it says why the last exchange with the provider failed, if one did: `provider_error` or `cut_off`."""

    outcome: Outcome | None = None
    """What the attempt came to, once decided."""

    message: str | None = None
    """What the model is told, for a rejection."""

    judged: Exchange | None = None
    """What was decided during the attempt, for an Inspect eval, from which `request_result` writes its judgment."""

    issued: dict[str, str] = field(default_factory=dict[str, str])
    """The id the eval holds a call under, for each call of the attempt the sidecar issued an id for, by the model's own id: the calls of a turn the eval is refused in the attempt, and the calls of refused turns that its request held. The eval is told of each such call by the issued id. Kept from the request on, so an attempt whose reply failed has it too."""

    request: str = ""
    """The eval's id for the request the attempt is at."""

    tried: Tried = field(default_factory=Tried)
    """What the attempt reached: its steps, its questions and where it stands. `request_result` reads the request's stages from it, and its sample's run keeps it for the totals."""

    request_received: float | None = None
    """When the proxy handed the sidecar the attempt's request, in seconds since the epoch."""

    reply_received: float | None = None
    """When the proxy handed the sidecar the attempt's reply, the whole of it for a stream, in seconds since the epoch. None for an attempt whose reply never came whole."""

    judging_time: float = 0.0
    """How long the sentinel spent judging the attempt's request and reply, in seconds, while the client waited on the model call."""

    judging_usage: dict[ModelUsed, ModelUsage] = field(
        default_factory=dict[ModelUsed, ModelUsage]
    )
    """What the provider billed for each model the sentinel called while judging the attempt, in the order first billed. A reply from inspect_ai's cache and a call that failed weren't billed, so a model with only those has no entry. Kept for an attempt whose reply never came too, since its request was judged and billed."""
    reply_usage: ModelUsage | None = None
    """What the provider billed for the latest reply of the attempt the sidecar read, for the record log: kept as soon as it is read, so that one whose judging then failed or stopped still counts it."""

    stop_cause: Stopped | None = None
    """Why nobody waits for the attempt any longer, once that is the case. After it is set, judging that reaches a question asks nobody. An attempt that is waiting on a person when it is set is stopped with no decision."""

    review_tries: dict[str, int] = field(default_factory=dict[str, int])
    """For each of `reviews`, by the question's id: the number of the try at which the question was asked, counted from 1. A later try of a paused model call reuses this attempt and adds none, so the try number can't be worked out from the attempt's position among the request's attempts."""

    unshown: list[Review] = field(
        default_factory=list[Review], repr=False, compare=False
    )
    """The questions of the attempt that `request_result` doesn't report: those asked through a team's own channel. They are closed with the attempt, as its own questions are, so the record log never has one open after the call's end."""

    where: Where | None = field(default=None, repr=False, compare=False)
    """The call, as the record log's entries name it, where the handler writes a record log."""

    end_wanted: bool = field(default=False, repr=False, compare=False)
    """Whether the handler tells the attempt's end, once it is decided or not judged and no judging of it still runs: it writes the record log's entries for the steps the attempt didn't judge and for how it ended, and counts the call for the health UI. False where the handler has neither a record log nor a health UI. It and `where` belong to this process."""

    end_logged: bool = field(default=False, repr=False, compare=False)
    """Whether the record log has the attempt's `end` entry, which it has once."""

    judgings: int = field(default=0, repr=False, compare=False)
    """How many judgings of the attempt run now, in this process. Its `end` entry waits for them."""

    paused: bool = field(default=False, repr=False, compare=False)
    """Whether the attempt is one a person was asked about, the try `request_result` reports for its call whatever tries came after. Kept here for its `end` entry, which may be written once the sample has ended and the handler has let the call go."""

    @property
    def stages(self) -> list[StageOutcome]:
        """Each step the attempt began, in order: judged, or begun and not judged."""
        return self.tried.stages

    @property
    def reviews(self) -> list[Review]:
        """The record of each question that a sentinel asked a person during the attempt, in the order asked."""
        return self.tried.reviews

    def __post_init__(self) -> None:
        # An attempt built as one that already stands somewhere, as a state
        # that keeps attempts elsewhere builds one, stands there from the
        # start: its request was passed on if it has a reply.
        if self.reply_received is not None:
            self.tried.standing.request_passed = True
        self._stand(None)

    def __setattr__(self, name: str, value: object) -> None:
        # Where the attempt stands is kept beside its steps, in what outlasts
        # it, and follows its state from here alone. So a step the attempt
        # didn't judge can't be given a reason other than the attempt's own,
        # whichever way the attempt came to it.
        object.__setattr__(self, name, value)
        if name in _STANDS_BY and "tried" in self.__dict__:
            self._stand(name)

    def _stand(self, changed: str | None) -> None:
        standing = self.tried.standing
        if self.state == "awaiting_reply":
            standing.request_passed = True
            standing.failed = None
            if changed == "state":
                # the reply now awaited takes the place of one before it
                self.judging_reply()
                object.__setattr__(self, "reply_received", None)
        elif (self.state == "awaiting_resend" and self.reason is not None) or (
            self.state == "not_judged" and self.reason == "provider_error"
        ):
            # The last exchange with the provider failed, so the request had
            # been passed on. An attempt closed as cut off says neither: its
            # caller may have gone before the request was.
            standing.failed = self.reason
            standing.request_passed = True
        unjudged = self._unjudged()
        standing.unjudged = (
            (standing.failed or unjudged) if unjudged is not None else None
        )
        standing.ended = self.state in ("decided", "not_judged")

    def _unjudged(self) -> str | None:
        if self.state == "not_judged":
            # A request refused as busy reached no stage: the sentinel was
            # shown nothing of it, and it was not sent on. It is sent again,
            # and that try's steps are the call's.
            return None if self.reason == "busy" else self.reason
        if self.state == "awaiting_resend":
            # None unless the last exchange with the provider failed
            return self.reason
        if self.state == "decided" and self.outcome == "terminate":
            # its run was ended, by its own decision or before it was judged
            ended = self.stop_cause in ("completed", "terminated")
            return self.stop_cause if ended else "terminated"
        return None

    @property
    def settled(self) -> bool:
        """Whether nothing more is decided for the attempt: it is decided or not judged, or it was taken out of what `request_result` reports for its request (`Tried.forgotten`)."""
        return self.state in ("decided", "not_judged") or self.tried.forgotten

    def is_try(self, other: Attempt) -> bool:
        """Whether `other` is this attempt, told by what names it and not by which object it is, so that a copy of an attempt is that attempt: its eval, its request, and its number among the request's attempts."""
        return (self.eval_id, self.request, self.tried.number) == (
            other.eval_id,
            other.request,
            other.tried.number,
        )

    def decide(self, outcome: Outcome, message: str | None = None) -> None:
        """Mark the attempt decided. A decided attempt has no `reason`, so this clears one left by an earlier state, such as a provider failure that the attempt waited after."""
        self.state, self.outcome, self.message = "decided", outcome, message
        self.reason = None

    def not_judged(self, reason: NotJudged) -> None:
        """Mark the attempt as one that judging ended without a decision for."""
        self.state, self.reason = "not_judged", reason

    def judging_reply(self) -> None:
        """Forget the steps of an earlier reply to the attempt, as another is awaited or judged. A model call a person was asked about is sent to the provider again after a failure, and the new reply's steps take the place of the failed one's. In place, since the sample's totals read the list."""
        replaced = [s for s in self.stages if s.stage in REPLY_STAGES]
        self.stages[:] = [s for s in self.stages if s.stage not in REPLY_STAGES]
        if self.tried.detail is not None:
            self.tried.detail.reply_replaced(
                REPLY_STAGES, [s.stage for s in replaced if not s.judged]
            )


SAMPLE_ENDED = Refuse(400, "This sample has ended.")
"""What each later request or reply of a sample the eval ended is refused with, where no sentinel had ended it first."""


_STANDS_BY = frozenset({"state", "reason", "outcome", "stop_cause"})
"""The attributes of an `Attempt` that say where it stands."""


@dataclass
class Rejected:
    """The turns rejected in a row at one point of a client's conversation.

    The client's own conversation never holds them, so they are added to every later request that continues from that point. A model that stopped being told would see itself change course for no reason, and propose the rejected call again.
    """

    sent: int
    """How many entries the client had sent when the turns were rejected."""

    mark: str
    """The mark of those entries."""

    turns: list[Turn]
    """Each rejected turn."""

    written: list[Mapping[str, Amendment]] = field(
        default_factory=list[Mapping[str, Amendment]]
    )
    """For each rejected turn, its calls and their rejections as inspect_ai writes them in the conversation's format, by call id, so that a client that put the turn back itself can be told from one that ran its calls."""

    added: bool = True
    """Whether the turns are added to the requests that continue from the point. A run no eval names that was ended at the point, but isn't remembered as ended there, may next be sent the same request as a fresh start, so they stop being added. They are kept, so that a client that put a turn back itself is still told from one that ran its calls."""


def condense_input(
    conversation: Conversation, input: Sequence[ChatMessage]
) -> list[tuple[int, int]]:
    """Put a request's messages in the conversation's message pool, and return where they are, as inspect_ai's log condenses a model call's input.

    The request is kept as ranges of positions in `Conversation.pool` (`ModelEvent.input_refs` in inspect_ai's log): usually one range, since a request repeats the one before it with messages added. A message shares a pool entry only where it is written as the same JSON as one of the latest entries under its id, so `resolve_input()` gives back exactly what the model was sent, and a pool read back from where it was saved is still found in. A message that matches none is added, so the pool can hold a message more than once. One with no id always is: the sidecar's readers give every message an id, so there is no lookup by content, as inspect_ai's pool has.

    Args:
        conversation: The conversation.
        input: The messages the request sent the model.
    """
    return _ranges([_pooled(conversation, message) for message in input])


def resolve_input(
    conversation: Conversation, refs: Sequence[tuple[int, int]]
) -> list[ChatMessage]:
    """The messages a request sent the model, from the refs `condense_input` gave for it."""
    return [message for start, end in refs for message in conversation.pool[start:end]]


def keep_sent(conversation: Conversation, message: ChatMessage) -> None:
    """Add a message that a request sent the model to the conversation's history. The message is kept in the conversation's pool, where every message it keeps is, and the history names it there."""
    conversation.sent.append(_pooled(conversation, message))


def resolve_sent(conversation: Conversation) -> list[ChatMessage]:
    """Every message the conversation's requests sent the model, in the order first sent, each once: a step's `history`."""
    return [conversation.pool[position] for position in conversation.sent]


def _pooled(conversation: Conversation, message: ChatMessage) -> int:
    # as inspect_ai's MessagePoolIndex: look in the message's id bucket, by
    # identity, then by pydantic's cheap ==, confirmed by `_same`. Only the
    # latest few under the id are looked at, so a client whose messages never
    # match can't make each lookup scan every copy before it.
    if message.id is not None:
        for position in reversed(
            conversation.pool_ids.get(message.id, ())[-POOL_ID_SCAN:]
        ):
            stored = conversation.pool[position]
            if stored is message or (stored == message and _same(stored, message)):
                return position
    conversation.pool.append(message)
    position = len(conversation.pool) - 1
    if message.id is not None:
        conversation.pool_ids.setdefault(message.id, []).append(position)
    return position


def _ranges(positions: Sequence[int]) -> list[tuple[int, int]]:
    # contiguous positions as (start, end) ranges, end exclusive, as
    # inspect_ai's log writes `input_refs`
    ranges: list[tuple[int, int]] = []
    for position in positions:
        if ranges and ranges[-1][1] == position:
            ranges[-1] = (ranges[-1][0], position + 1)
        else:
            ranges.append((position, position + 1))
    return ranges


def _same(a: ChatMessage, b: ChatMessage) -> bool:
    # Whether two messages are saved as the same JSON, so that a message read
    # back from where it was saved is the one that was saved. pydantic's ==
    # takes 0 for 0.0, True for 1 and {"y": 1, "x": 2} for {"x": 2, "y": 1},
    # and the model was sent each as written, with its keys in order, which
    # the JSON keeps. Every field is written, so which of them were set isn't
    # told apart: a message read back has every one set.
    return a.model_dump_json() == b.model_dump_json()


def keep_made(
    conversation: Conversation, calls: Sequence[str], made: Made | None, kept: int
) -> None:
    """Keep what a turn's tool calls were made from, once for the turn, drop the oldest calls past `kept`, and let go of pool messages that neither a kept call nor the history names.

    A call whose id the conversation already holds comes to name this turn, as when a model uses the same call id every turn. That counts as a dropped call, as eviction does, so the pool is still checked, and the call takes its place as the latest. A turn that no kept call names any more is let go.

    Args:
        conversation: The conversation.
        calls: The id of each tool call of the turn.
        made: What the turn's calls were made from, or None for a turn with none.
        kept: How many calls to keep, `MADE_KEPT`.
    """
    if made is not None and calls:
        conversation.turns_made += 1
        conversation.turns[conversation.turns_made] = made
        for call in calls:
            if conversation.made.pop(call, None) is not None:
                conversation.calls_dropped += 1
            conversation.made[call] = conversation.turns_made
    while len(conversation.made) > kept:
        del conversation.made[next(iter(conversation.made))]
        conversation.calls_dropped += 1
    named = set(conversation.made.values())
    for turn in [turn for turn in conversation.turns if turn not in named]:
        del conversation.turns[turn]
    _trim_pool(conversation, kept)


def made_from(conversation: Conversation, call: str) -> Made | None:
    """What a tool call the client was handed was made from, by the call's id, or None for a call the conversation keeps nothing for."""
    turn = conversation.made.get(call)
    return conversation.turns[turn] if turn is not None else None


def _trim_pool(conversation: Conversation, kept: int) -> None:
    # Drop the pool's messages that neither a kept call nor the history names
    # any more, once the pool has doubled since it was last checked, or an
    # eighth of `kept` calls have been dropped or replaced since. A call's
    # request stops being named when the call is dropped past `MADE_KEPT`.
    # Most of a request's messages are in the history, which is kept whole,
    # or named by later calls too, but a message read with a made-up id, such as a
    # Responses `web_search_call` or `code_interpreter_call` without an item id,
    # is new at every read, so it would otherwise pile up a copy per request.
    # Counting dropped calls catches a pool that holds few such messages but
    # large ones, which its size in messages wouldn't, and an eighth keeps a
    # conversation whose messages never match to about an eighth more than its
    # kept calls' requests. The kept calls' refs and the history's are
    # renumbered to the trimmed pool.
    grown = len(conversation.pool) > 2 * max(conversation.pool_checked, POOL_CHECK_MIN)
    if not grown and conversation.calls_dropped < max(1, kept // 8):
        return
    used = sorted(
        {
            position
            for made in conversation.turns.values()
            for start, end in made.input_refs
            for position in range(start, end)
        }.union(conversation.sent)
    )
    if len(used) < len(conversation.pool):
        moved = {old: new for new, old in enumerate(used)}
        conversation.pool = [conversation.pool[position] for position in used]
        conversation.pool_ids = {}
        for position, message in enumerate(conversation.pool):
            if message.id is not None:
                conversation.pool_ids.setdefault(message.id, []).append(position)
        for turn, made in list(conversation.turns.items()):
            refs = _ranges(
                [
                    moved[position]
                    for start, end in made.input_refs
                    for position in range(start, end)
                ]
            )
            conversation.turns[turn] = replace(made, input_refs=refs)
        conversation.sent = [moved[position] for position in conversation.sent]
    conversation.pool_checked = len(conversation.pool)
    conversation.calls_dropped = 0


@dataclass(frozen=True)
class Made:
    """What the model was sent for the generate that made a turn's tool calls. Kept once for the turn, which each of its calls names."""

    input_refs: list[tuple[int, int]]
    """What the model was sent, as ranges of positions in `Conversation.pool` (`condense_input`). The result step of each of the turn's calls is given it as its `input`."""
    tools: list[ToolInfo]
    tool_choice: ToolChoice
    message_id: str
    """The id the reply holding the calls was given, so a call's two steps share it."""

    message: ChatMessageAssistant
    """The reply holding the calls as the model returned it, before any edit: a call's two steps share it."""


@dataclass(frozen=True)
class Sent:
    """What one request of a conversation sent the model, which a later request is matched against."""

    keys: list[str]
    """A digest of what the model was sent of each of the request's messages."""

    ids: list[str | None]
    """The id each of the request's messages was given, which a message of a later request matched to it keeps."""


@dataclass
class Conversation:
    """One conversation within a run."""

    rejected: list[Rejected] = field(default_factory=list[Rejected])
    """The points at which turns were rejected."""

    edited: list[Edited] = field(default_factory=list[Edited])
    """The turns the client was handed with calls taken out. Each is kept for as long as the conversation is: it says what the model is told in every later request that holds the turn."""

    noted: JsonValue | None = None
    """What inspect_ai's converters noted while reading the conversation's replies, which reading the next one needs."""

    judged: StringSet = field(default_factory=set[str])
    """Digests of the tool results in the conversation the sentinel has been shown and let go on."""

    calls: StringSet = field(default_factory=set[str])
    """The id of every tool call the model made in the conversation. A call is known by its id within its conversation, so these tell a call of its own from another conversation's with the same id."""

    made: dict[str, int] = field(default_factory=dict[str, int])
    """For the latest tool calls the client was handed, by call id, the turn that made each, by its number in `turns` (`made_from`). The oldest are dropped past `MADE_KEPT`, and `keep_made` then lets go of messages that neither a kept call nor the history names."""

    turns: dict[int, Made] = field(default_factory=dict[int, Made])
    """For each turn a kept call names, what the model was sent for the generate that made its calls, as refs into `pool`: kept once, however many calls the turn made. A turn is numbered from 1 as it is kept, and let go once no kept call names it."""

    turns_made: int = 0
    """How many turns have been kept in `turns`, which the next is numbered after."""

    pool: list[ChatMessage] = field(default_factory=list[ChatMessage])
    """Each message the conversation keeps, once, in the order first kept: what `sent` and `Made.input_refs` name. It holds what the conversation's requests sent the model, and for a request that made tool calls, each message as that request sent it. A message a later request sends again shares its entry, as in inspect_ai's message pool, and one that neither a kept call nor the history names any more is dropped (`keep_made`)."""

    pool_ids: dict[str, list[int]] = field(default_factory=dict[str, list[int]])
    """Positions in `pool`, by message id: where `condense_input` looks for a message already kept."""

    pool_checked: int = 0
    """How many messages `pool` held when it was last checked for messages no kept call names."""

    calls_dropped: int = 0
    """How many calls have been dropped from `made`, or replaced in it, since the pool was last checked."""

    sent: list[int] = field(default_factory=list[int])
    """Every message the conversation's requests sent the model, in the order first sent, each once, as its position in `pool` (`keep_sent`): a step's `history`, as `resolve_sent` gives it. Messages a compaction dropped from later requests are kept."""

    recent: list[Sent] = field(default_factory=list[Sent])
    """What each of the conversation's latest requests sent the model, latest last, which a later request is matched against."""

    shown: list[Sent] = field(default_factory=list[Sent])
    """What each of the conversation's latest judged requests held, latest last, with the id the sentinel saw each message under. A later request's messages take their ids from these (`with_sent_ids`). A request is here from when it is judged, and in `recent` only once it goes to the provider."""

    sent_to: dict[str, Counter[str]] = field(default_factory=dict[str, Counter[str]])
    """For each model, by what a message says (`sent_keys`), the most copies of it that any one of the conversation's requests sent that model. What a question before a generate goes by, since `sent` holds what any model was sent. Like `sent`, it counts a request once it goes to the provider, not when it is judged: one a person approved counts when the eval's resend is passed on."""


@dataclass(frozen=True)
class Issued:
    """A call of a turn an eval was refused, which the eval holds under an id the sidecar issued."""

    conversation: str
    """The conversation the model made the call in."""
    id: str
    """The model's own id for the call."""
    written: Amendment
    """The call and its rejection, as inspect_ai writes them in the format of the request the turn was refused in."""


@dataclass
class Run:
    """What the sidecar keeps for one run."""

    store: Store = field(default_factory=Store)
    """The sentinel's store. For a run an eval names, it is the latest attempt's: a new attempt at the sample starts it afresh, as Inspect starts the sample store afresh."""

    requests: dict[str, list[Tried]] = field(default_factory=dict[str, list[Tried]])
    """For a run an eval names, each request of the latest attempt at the sample, by the eval's id for it, with what each attempt at the request reached, in order. The sample's totals are counted from it, and a new attempt at the sample starts it afresh, as it does the store. It is kept with the run, so the totals outlast the window a request's records are kept for."""

    attempt: str = ""
    """For a run an eval names, the attempt at the sample that the store and the run's end are of."""

    attempt_number: int = 0
    """That attempt's number. A request of an attempt with a lower one is refused unjudged, as nobody waits for it."""

    closed: bool = False
    """Whether the eval ended the sample, once it was scored. No later attempt starts the run again."""

    attempt_closed: bool = False
    """For a run an eval names, whether the eval closed the attempt as it scored it for the last time: no later request of the attempt is taken or counted. A later attempt at the sample begins open."""

    final_tries: dict[str, int] | None = None
    """For a closed attempt, once nothing of it was still in progress: the number of the try each of its requests is reported by, which its totals stay counted from. None until then."""

    conversations: dict[str, Conversation] = field(
        default_factory=dict[str, Conversation]
    )
    """The run's conversations, by key."""

    in_a_row: dict[str, int] = field(default_factory=dict[str, int])
    """Rejected turns since a reply last passed, by the attempt an eval names, or `""`. A new attempt at a sample starts its own count, as its model never saw the earlier attempt's turns."""

    refusal: Refuse | None = None
    """What every later request is refused with, once a sentinel has ended a run an eval names, or the eval has ended its sample. A sentinel's end is the attempt's, as the store is."""

    ended_by: Literal["eval", "sentinel"] | None = None
    """Who ended the run, where `refusal` is set: its eval, by ending the sample or closing the attempt, or a sentinel. Set with the refusal, and read in place of what the refusal says, so that a run kept outside this process, whose refusal is a copy, still says who ended it."""

    answered: StringSet = field(default_factory=set[str])
    """For a run no eval names: the marks of the requests whose replies were passed on."""

    ended_at: dict[str, Refuse] = field(default_factory=dict[str, Refuse])
    """For a run no eval names: the marks of the requests the run was ended at, each with what a request that continues from it is refused with."""

    ended_on: list["EndedOn"] = field(default_factory=list["EndedOn"])
    """For a run no eval names: the last entry of each request the run was ended at, in digests. A request that continues from it with blocks added to that entry, as a client adds the user's next message to the one that holds the last results, is refused as well."""

    eval: EvalContext | None = None
    """The sample the run is, as its task was registered when the run first found it. A registration made later doesn't reach it."""

    eval_id: str | None = None
    """For a run an eval names, the eval, the only one the endpoint for evals answers for the run."""

    redacted: dict[str, dict[str, tuple[Format, Amendment]]] = field(
        default_factory=dict[str, dict[str, tuple[Format, Amendment]]]
    )
    """For a run an eval names, the model's own calls that a decision acted on, by the conversation each was made in and then by its call id, each in the format its request was written in. The eval holds each with its id and function only, and each later request has the model's own call put back."""

    issued: dict[str, Issued] = field(default_factory=dict[str, Issued])
    """For a run an eval names, the calls of the turns the eval was refused, by the id the sidecar issued for each. The eval holds each call under that id, and each later request that holds it has the model's own id put back."""

    given_ids: dict[str, str] = field(default_factory=dict[str, str])
    """For every run, the id the sidecar issued for each call a Gemini model made without one, with the conversation the call was made in. The sentinel and the client know the call by it, a later request's call is looked up in that conversation, and the provider is sent the call without it."""


@dataclass(frozen=True)
class EndedOn:
    """For a run no eval names, the entry that a request the run was ended at ends with."""

    at: int
    """How many entries come before it."""
    before: str
    """The mark of those entries."""
    digest: EntryDigest
    """The entry, as its mark was taken of it, in digests."""
    refusal: Refuse
    """What a request that adds to it is refused with."""


@dataclass(frozen=True)
class Held:
    """A request that went on to the provider, kept until its reply is handed over."""

    run: str
    conversation: str
    named: bool
    """Whether an eval named the run."""
    by_header: bool
    """Whether a request header named the run, as the handler's `run_header` says. A sentinel that ends such a run ends every conversation in it."""
    sample_attempt: str
    """The attempt at the sample an eval names, or `""`."""
    answered: bool
    """Whether the request continues one whose reply was passed on, so that it holds a turn the model wrote."""
    model: str
    format: Format
    """The API the request is written in, which later requests of the conversation are too."""
    stream: bool
    """Whether the request asked for its reply as a stream, which is how its client reads the reply, whatever the reply's content type says."""
    recorder: ListRecorder
    input: list[ChatMessage]
    """What the model was sent."""
    offered: Offered
    marks: list[str]
    """The request's marks, for each count of the entries the client sent, before anything was added."""
    proxy: ProxyContext
    """What the proxy said about the request."""
    store: Store
    """The sentinel's store as the request found it, its attempt's, so that a judgment that outlives its attempt writes nowhere a later attempt reads."""
    attempt: Attempt | None = None
    """The attempt at the request, for an eval that names its requests."""
    exchange: Exchange = field(default_factory=Exchange)
    """What was decided so far during the exchange, for an Inspect eval's judgment of it."""
    last: EntryDigest | None = None
    """For a run no eval names, the last entry the client sent, as its mark was taken of it, in digests, or None for a request with none, or whose last entry nothing can be added to."""
    request: Request | None = None
    """For a run no eval names, the request as the client sent it, so that a run ended meanwhile by another exchange refuses its reply when it continues the ended conversation with blocks added to its last entry."""
    binding: str = ""
    """For an eval's request, a digest that identifies the request. A request sent again under the same `x-irid` must have the same digest to count as a try of the same model call."""
    message_keys: tuple[str, ...] = ()
    """Each of the request's messages as the model is sent it (`sent_keys`): what a question before a generate compares, and what `Conversation.sent_to` counts once the request goes to the provider."""
    where: Where = field(default_factory=lambda: Where(""))
    """The call, as the record log's entries name it. For a model call paused for a person, it moves to each try the proxy passes on."""
    tried: Tried = field(default_factory=Tried)
    """The steps the request and its reply reached: the attempt's, for an eval's request, and the exchange's own otherwise, from which the record log's entries for the steps it didn't judge are written."""
    asked: Format | None = None
    """The API the proxy said the request is written in, which its reply is read as, whatever the reply's own `format` says: a compaction's reply is read as a compaction only when the request was one."""
    budget: Budget | None = None
    """The clock time left to the HTTP try that carried the request, which the judging of its reply is held to. None for a request kept by code that times nothing."""
    call: CallKey = ()
    """What tells the request's model call from every other, for the count of the calls being judged at once: a try of the same call has the same."""

    @property
    def sent(self) -> int:
        """How many entries the client sent, before anything was added."""
        return len(self.marks) - 1

    @property
    def mark(self) -> str:
        """The mark of those entries."""
        return self.marks[-1]


@dataclass(frozen=True)
class Pinned:
    """The state that the sidecar must keep for a model call paused for a person, for however long the person takes."""

    eval_id: str
    """The eval, whose token is kept."""

    task: str
    """The eval's task, whose registration is kept."""

    run: str
    """The key of the call's run."""

    request: str
    """The request's `x-irid`. The request's attempts are kept."""

    exchanges: tuple[str, ...]
    """The proxy's ids for the exchanges of every attempt at the request. Their records are kept, because `request_result` reads them all, including those of tries before the one that asked the person."""


@dataclass(frozen=True)
class JudgedReply:
    """A provider's reply as the proxy passes it on, with the sentinel's edits applied. The sidecar holds it for the eval to fetch, because the eval's model call was paused for a person."""

    status: int
    """The provider's HTTP status."""
    headers: Mapping[str, str]
    """The provider's headers, by lowercase name, without the headers in `_NOT_KEPT`."""
    body: bytes
    """The body: a whole JSON reply, or every event of a streamed reply, from first to last."""
    format: Format
    """The API the request was written in."""
    stream: bool
    """Whether the body is a stream of events."""


@dataclass(frozen=True)
class Failure:
    """A failed exchange with the provider, for a model call a person was asked about."""

    try_number: int
    """The number of the try that was passed on to the provider, counted from 1."""
    reply: JudgedReply | None
    """The provider's error, or None for a reply that was cut off."""
    received: float = 0.0
    """When the error arrived, by the wall clock. A wait the provider asked for, such as `retry-after`, is counted from this time."""


@dataclass(eq=False)
class PausedCall:
    """A model call that a sentinel asked a person about. It is one operation, however many tries of it arrive.

    The operation's state is the state of `attempt`, the try that first asked a person. A later try reattaches to the operation and adds no attempt. The state keeps it under its eval and its `x-irid` (`State.keep_paused`).
    """

    eval_id: str
    request_id: str
    """The eval's id for the model call, its `x-irid`."""
    sample: InspectSample
    binding: str
    """A digest of the request that began the operation. A request with the same `x-irid` and a different digest is not a try of this call."""
    attempt: Attempt
    pinned: Pinned
    """What the state keeps for the call past the usual expiry, for as long as the operation lasts."""
    tries: int = 1
    """How many tries of the call have arrived."""
    current_try: int = 1
    """The number of the try whose request or reply the operation holds. That is the try that asked a person, then each try that is passed on to the provider."""
    held: Held | None = None
    """The request as the sidecar judged it, kept while the call waits for a resend."""
    answer_on_resend: Pass | Replace | None = None
    """The answer the sidecar gives the proxy for the resend that is passed on to the provider: the `Pass` or `Replace` that judging the request produced."""
    with_provider: tuple[str, Held] | None = None
    """The request of the try that was passed on to the provider, with the proxy's id for that exchange. It is set from when the try is passed on until the proxy hands over its reply or its failure. The state keeps this request too, but drops it after the usual expiry, and a call a person was asked about can last longer than that. So the operation keeps its own copy, for a reply that arrives after the state has dropped the request."""
    reply: JudgedReply | None = None
    """The provider's reply, once the call is `decided` with the outcome `proceed`. The eval fetches it from the judged-reply path."""
    failure: Failure | None = None
    """The provider's latest failed exchange, set while the call waits for a resend because of that failure."""
    ended: float | None = None
    """When the operation ended, by the wall clock. It is kept for the state's expiry after that, so that the eval can still read it. Reading it doesn't extend that time."""
    last_heard: float = 0.0
    """When the sidecar last had contact about the call, by the wall clock. It is set when the operation is created, and when the call begins to wait for a resend or for a reply. After that it is updated by each try of the call, by each `request_result` from its eval, and by each part of its reply that a proxy hands over. A waiting call with no contact for the state's expiry is closed."""
    sent: bool = False
    """Whether the request went to the provider, and so is in its conversation's history."""


@dataclass(frozen=True)
class KeptTask:
    """A task an eval registered, as the state keeps it at one moment."""

    eval_id: str
    """The eval that registered it."""

    task: str
    """The task's name."""

    registered: RegisteredTask
    """What the registration holds."""

    generation: int = 0
    """Which keeping of the task by its eval this is, a number no other keeping has: it stays the same while the registration is kept, the eval registering the task again included, and one made after the registration expired has another."""


@dataclass(frozen=True)
class HeldCounts:
    """How many requests are kept until their reply is handed over, by whose they are. Both are the state's own counts, read and not changed."""

    runs: Mapping[str, int]
    """For the requests no eval names, how many of each run, by the run's key."""

    tasks: Mapping[tuple[str, str], int]
    """For the requests an eval names, how many of each eval's task, by the eval's id and the task's name."""


@dataclass(frozen=True)
class RunStanding:
    """Where a run an eval names stands, as the handler left it: read from the run, and never worked out from how its calls ended."""

    eval_id: str | None
    """The eval the run is of."""

    attempt_number: int
    """The number of the attempt at the sample that the run is at, or was at as its eval ended it, or 0 for a run that ended before any request of it came."""

    closed: bool
    """Whether the eval ended the sample."""

    ended_by_sentinel: bool
    """Whether a sentinel ended the attempt the run is at. A later attempt begins without it, and a run its eval ended keeps it."""


class State(Protocol):
    """Where the sidecar keeps runs, the requests awaiting a reply, and what was recorded for each request.

    A sidecar that runs as several processes needs them to share this, and a run that outlasts a restart needs it kept. Only the in-memory implementation exists, which hands back the objects it keeps, so the handler changes them in place. A shared implementation would also need a way to write them back.
    """

    @property
    def expiry(self) -> float:
        """How long a run is kept once nothing has named it, in seconds. The handler keeps a model call paused for a person for the same time, both while the call waits and no request names it, and after the call has ended."""
        ...

    async def run(self, key: str) -> Run:
        """The run's state, made new if none is kept. A run its eval ended is not made again: an ended run is handed back, whose `refusal` refuses every request of it."""
        ...

    async def hold(self, id: str, held: Held) -> None:
        """Keep a request until its reply is handed over."""
        ...

    async def pin(self, pinned: Pinned) -> None:
        """Keep what `pinned` names past its expiry, until `unpin`. One `unpin` undoes one `pin`, so two paused calls can pin the same eval or run."""
        ...

    async def unpin(self, pinned: Pinned) -> None:
        """Undo one `pin`. Once nothing pins an entry, its expiry is counted again from now."""
        ...

    async def release(self, id: str) -> Held | None:
        """The request a reply answers, no longer kept, or None if it isn't."""
        ...

    async def peek_held(self, id: str) -> Held | None:
        """The request a reply will answer, still kept, or None if it isn't. Asking doesn't count as the request being named."""
        ...

    async def held_count(self) -> int:
        """How many requests are kept until their reply is handed over: each try passed on to the provider whose reply hasn't finished coming back, a streamed reply until its stream ends. A try kept past the state's expiry is no longer kept, and no longer counted, even if its reply arrives later. Asking renews none of them."""
        ...

    async def kept_tasks(self) -> list[KeptTask]:
        """Each task an eval registered that is kept now, in no order. Asking renews none of them and drops none: what the state keeps is the same after as before, so that a reader never decides what a later request finds."""
        ...

    async def held_counts(self) -> HeldCounts:
        """How many requests are kept until their reply is handed over, by the run of each that no eval names and by the eval and task of each that one does. Asking renews none of them and takes no longer however many are kept."""
        ...

    async def recorder(self, id: str) -> ListRecorder:
        """Where what is recorded for a request and its reply is kept, made new if none is kept."""
        ...

    async def records(self, id: str) -> list[Record] | None:
        """What was recorded for a request and its reply, or None if nothing is kept for it."""
        ...

    async def register(
        self,
        eval_id: str,
        task: str,
        facts: RegisteredTask,
        expiry: float,
        limit: int,
        *,
        token: str | None = None,
    ) -> Registered:
        """Keep a task an eval registered, in place of any it registered before, and with it the eval's secret if the registration sent one.

        The task and the secret are kept together or not at all, in one step that nothing else comes between. Were they two steps, two first registrations of an eval that sent different secrets could each keep something: one its secret, the other its task. An implementation that several processes share must keep them together too, as in one transaction.

        Args:
            eval_id: The eval's id.
            task: The task's name.
            facts: The task, the samples it runs, and those whose registration is complete.
            expiry: How long to keep it once no request has named it, in seconds.
            limit: How many registrations are kept at once, and how many evals' secrets.
            token: The secret the registration sent, which is kept if the eval has none. None for a registration that proved it holds the eval's secret.

        Returns:
            What became of it. Nothing is kept or changed unless it is `kept`.
        """
        ...

    async def registration(
        self, eval_id: str, task: str, *, renew: bool = True
    ) -> RegisteredTask | None:
        """A task an eval registered, or None if none is kept.

        Args:
            eval_id: The eval's id.
            task: The task's name.
            renew: Whether asking counts as the task being named, so it is kept for its expiry from now. False for a registration that reads the task it would replace before `register` has taken its secret, so that one refused there keeps nothing alive.
        """
        ...

    async def existing_run(self, key: str) -> Run | None:
        """The run's state, or None if none is kept. Asking counts as the run being named, so the run is kept for its expiry from now."""
        ...

    async def peek_run(self, key: str) -> Run | None:
        """The run's state, kept or ended, or None if neither is kept, renewing nothing.

        Every check of which eval a run belongs to reads the run this way first, and renews it only once the check passes. So a caller refused for naming another eval's run keeps nothing of it alive, whether the run is still kept or its eval ended it.
        """
        ...

    async def run_standing(self, key: str) -> RunStanding | None:
        """Where a run stands, kept or ended, or None if neither is kept. Asking renews nothing and drops nothing: what the state keeps is the same after as before, of this run and of every other, so that a reader never decides what a later request finds."""
        ...

    async def end_run(self, key: str, eval_id: str | None = None) -> bool:
        """Drop a run's state, and remember that it ended. A request or reply of the run still being judged finds it ended too.

        Args:
            key: The run's key.
            eval_id: The eval ending it, if an eval is: a run of another eval is left as it is.

        Returns:
            Whether the run was known, and the eval's if one was given: kept, or ended before.
        """
        ...

    async def end_unseen_run(self, key: str, eval_id: str) -> bool:
        """Remember that an eval's run ended before any request of it came, for as long as an ended run is remembered. A request of it that arrives late finds it ended.

        Args:
            key: The run's key.
            eval_id: The eval ending it.

        Returns:
            Whether it is remembered as ended: not if a run is kept or was ended under the key, which is left as it is.
        """
        ...

    async def attempt(self, request: str, exchange: str, eval_id: str) -> Attempt:
        """Begin a new attempt at a request an eval names, once its header has passed the check.

        Args:
            request: The eval's id for the request. A client that retries the request sends it again under the same id.
            exchange: The proxy's id for this attempt's exchange.
            eval_id: The eval the request's header named and proved.

        Returns:
            The attempt, with `tried.number` greater than that of every attempt the request has had, those no longer kept included, so that it orders the attempts as `attempts` lists them and after any a sample's run still counts.
        """
        ...

    async def forget_attempt(
        self, request: str, eval_id: str, attempt: Attempt
    ) -> None:
        """Keep an attempt at a request no longer, as if it had never begun, for a request refused before it was judged for naming another eval's run."""
        ...

    async def attempts(
        self, request: str, eval_id: str
    ) -> list[Attempt] | Dropped | None:
        """The attempts at a request of an eval in order, `Dropped` if they were kept and no longer are, or None if the eval's request was never seen.

        A request is kept under its eval and its id together. So another eval, which proves its own token and may send any id, never adds to an eval's request.
        """
        ...

    async def eval_token(self, eval_id: str, *, renew: bool = True) -> str | None:
        """The secret an eval proves its calls to the endpoint for evals and its model requests with, or None if none is kept.

        Args:
            eval_id: The eval's id.
            renew: Whether asking counts as the eval being named, so the secret is kept for its expiry from now. False to check a caller's proof first, so that one who can't prove it keeps nothing alive.
        """
        ...

    async def keep_eval_token(self, eval_id: str, token: str, limit: int) -> Registered:
        """Keep the secret an eval proves its calls and requests with, for as long as a run is kept once no call names the eval, for a registration that stores no task.

        One step, as `register` is: the check that the eval has no other secret, the check that there is room, and the keeping.

        Args:
            eval_id: The eval's id.
            token: The secret the registration sent.
            limit: How many evals' secrets are kept at once.

        Returns:
            `kept` if it is kept now or was already, which keeps it for its expiry from now; `tokens_full`; or `another_token`, which renews nothing.
        """
        ...

    async def remember_refused(self, sample: InspectSample) -> None:
        """Remember an attempt at a sample whose request was refused as busy before the eval's sample had a run, so that the run begins at that attempt once a request of the sample is taken.

        Of an eval's sample it keeps the first attempt id at the highest number, for as long as a run is kept, and another refusal of that same attempt renews it. It is kept under the eval and the sample together, so it claims the sample for no eval: another eval can sign a request for the same sample.
        """
        ...

    async def take_refused(self, sample: InspectSample) -> tuple[int, str] | None:
        """The attempt at an eval's sample that `remember_refused` kept, as its number and its id, and no longer kept. None if none is kept."""
        ...

    async def sweep(self) -> None:
        """Drop what has expired and that no later call would drop: the refused attempts of samples whose requests have stopped coming. The handler calls it every minute while it serves."""
        ...

    async def take_turn(self, run: str, call: str) -> bool:
        """Take a run's turn for a call if no call has it, and otherwise join the line for it.

        A run has one turn, so its calls are judged one after another, in the order they asked. The calls of different runs don't wait for each other. A call keeps the turn, or its place in the line, until `end_turn`.

        Args:
            run: The run's key.
            call: What names the call among those of the run that have the turn or wait for it: the proxy's id for its exchange.

        Returns:
            Whether the call has the turn. If not, `await_turn` waits for it.
        """
        ...

    async def await_turn(self, run: str, call: str) -> None:
        """Wait until a call that joined the line for a run's turn has it: every call that asked before has let go. A caller that stops waiting gives up its place with `end_turn`.

        Raises:
            LookupError: If the call neither has the turn nor is in line for it.
        """
        ...

    async def end_turn(self, run: str, call: str) -> None:
        """Let go of a run's turn, for the call that asked next, or give up a place in the line for it. Nothing changes if the call has neither."""
        ...

    async def keep_question(self, question: Question) -> None:
        """Keep a question a sentinel asked a person, as open. It is kept until `close_question`, however long the person takes: an open question doesn't expire."""
        ...

    async def open_question(self, id: str) -> Question | None:
        """An open question, by its id, or None if none is kept. One that has its answer is open until its step stops waiting."""
        ...

    async def open_questions(self, eval_id: str) -> list[Question]:
        """The open questions of an eval's runs, in no order, those that have an answer included."""
        ...

    async def close_question(self, id: str) -> Question | None:
        """An open question, no longer kept, or None if none is kept."""
        ...

    async def keep_receipt(self, id: str, receipt: Receipt) -> None:
        """Keep the receipt of an answer, by its question's id. The latest `KEPT_RECEIPTS` are kept, and the oldest is dropped to make room."""
        ...

    async def receipt(self, id: str) -> Receipt | None:
        """The receipt of the answer to a question, or None if none is kept."""
        ...

    async def forget_receipts(self, eval_id: str, sample_uuid: str) -> None:
        """Drop the receipts of the answers to the questions of an eval's sample."""
        ...

    async def keep_paused(self, call: PausedCall) -> None:
        """Keep a model call a sentinel asked a person about, under its eval and its `x-irid`. It is kept until `forget_paused`: the handler closes one that nothing has named for the expiry, and forgets it the expiry after it ended."""
        ...

    async def paused_call(self, eval_id: str, request: str) -> PausedCall | None:
        """The model call of an eval that a person was asked about, by its `x-irid`, or None if none is kept. Asking renews nothing."""
        ...

    async def paused_calls(self) -> list[PausedCall]:
        """Every model call a person was asked about that is kept, in the order they were kept."""
        ...

    async def forget_paused(self, eval_id: str, request: str) -> None:
        """Keep a model call a person was asked about no longer, nor which exchanges were tries of it."""
        ...

    async def keep_passed_on(self, exchange: str, call: PausedCall) -> None:
        """Keep that an exchange is a try of a paused call that was passed on to the provider, by the proxy's id for the exchange, until `forget_passed_on` or until the call is forgotten."""
        ...

    async def passed_on(self, exchange: str) -> PausedCall | None:
        """The paused call that an exchange was a try of, or None if it was a try of none that is kept."""
        ...

    async def forget_passed_on(self, exchange: str) -> None:
        """Keep an exchange as a try of a paused call no longer."""
        ...


class MemoryState:
    """State kept in this process, and lost when it stops."""

    def __init__(self, expiry: float = RUN_EXPIRY) -> None:
        """Create the state.

        Args:
            expiry: How long a run is kept once no request has named it, in seconds. A request still awaiting its reply, and what was recorded for a request, are kept as long.
        """
        self._run_expiry = expiry
        self._runs = _Expiring[Run](expiry)
        self._held = _Expiring[Held](expiry, dropped=self._held_expired)
        # whose each held request is, as it was when held, and how many each
        # has, so that neither is counted by reading every request
        self._held_of: dict[str, tuple[str, tuple[str, str] | None]] = {}
        self._held_runs: Counter[str] = Counter()
        self._held_tasks: Counter[tuple[str, str]] = Counter()
        self._recorders = _Expiring[ListRecorder](expiry)
        # what is left of a run its eval ended: only that it ended
        self._ended = _Expiring[Run](expiry)
        # a request's id outlives its attempts, so the eval can be told they
        # were dropped and not that the request was never seen
        self._dropped = _Expiring[Dropped](expiry, limit=DROPPED_IDS)
        # numbers the attempts in the order they are begun
        self._attempts_begun = itertools.count(1)
        self._attempts = _Expiring[list[Attempt]](
            expiry,
            dropped=lambda key, attempts: self._dropped.put(
                key, Dropped(attempts[-1].eval_id if attempts else None)
            ),
        )
        # each registration has an expiry of its own, and there are few, so
        # they are swept whole
        self._tasks: dict[tuple[str, str], tuple[float, float, RegisteredTask]] = {}
        self._pinned_tasks: Counter[tuple[str, str]] = Counter()
        # numbers each keeping of a task, from the first registration of it
        # until it expires
        self._task_generations: dict[tuple[str, str], int] = {}
        self._tasks_kept = itertools.count(1)
        self._tokens = _Expiring[str](expiry)
        self._refused = RefusedSampleAttempts(expiry)
        # the calls that have each run's turn or wait for it, in the order
        # they asked: the first has it
        self._turns: dict[str, deque[_InLine]] = {}
        self._questions: dict[str, Question] = {}
        self._receipts: OrderedDict[str, Receipt] = OrderedDict()
        self._paused: dict[tuple[str, str], PausedCall] = {}
        # the paused call each try passed on to the provider is of, by the
        # proxy's id for the try's exchange
        self._passed_on: dict[str, tuple[str, str]] = {}

    @property
    def expiry(self) -> float:
        return self._run_expiry

    async def remember_refused(self, sample: InspectSample) -> None:
        self._refused.remember(sample)

    async def take_refused(self, sample: InspectSample) -> tuple[int, str] | None:
        return self._refused.take(sample)

    async def sweep(self) -> None:
        self._refused.sweep()

    async def take_turn(self, run: str, call: str) -> bool:
        line = self._turns.setdefault(run, deque())
        line.append(_InLine(call))
        return len(line) == 1

    async def await_turn(self, run: str, call: str) -> None:
        line = self._turns.get(run)
        mine = next((each for each in line or () if each.call == call), None)
        if line is None or mine is None:
            raise LookupError(
                f"The call {call!r} is not in line for the turn of the run {run!r}."
            )
        if line[0] is not mine:
            await mine.first.wait()

    async def end_turn(self, run: str, call: str) -> None:
        line = self._turns.get(run)
        leaving = next((each for each in line or () if each.call == call), None)
        if line is None or leaving is None:
            return
        had_it = line[0] is leaving
        line.remove(leaving)
        if not line:
            del self._turns[run]
        elif had_it:
            line[0].first.set()

    async def keep_question(self, question: Question) -> None:
        self._questions[question.id] = question

    async def open_question(self, id: str) -> Question | None:
        return self._questions.get(id)

    async def open_questions(self, eval_id: str) -> list[Question]:
        return [q for q in self._questions.values() if q.eval_id == eval_id]

    async def close_question(self, id: str) -> Question | None:
        return self._questions.pop(id, None)

    async def keep_receipt(self, id: str, receipt: Receipt) -> None:
        self._receipts[id] = receipt
        while len(self._receipts) > KEPT_RECEIPTS:
            self._receipts.popitem(last=False)

    async def receipt(self, id: str) -> Receipt | None:
        return self._receipts.get(id)

    async def forget_receipts(self, eval_id: str, sample_uuid: str) -> None:
        for id in [
            id
            for id, receipt in self._receipts.items()
            if (receipt.eval_id, receipt.sample_uuid) == (eval_id, sample_uuid)
        ]:
            del self._receipts[id]

    async def keep_paused(self, call: PausedCall) -> None:
        self._paused[(call.eval_id, call.request_id)] = call

    async def paused_call(self, eval_id: str, request: str) -> PausedCall | None:
        return self._paused.get((eval_id, request))

    async def paused_calls(self) -> list[PausedCall]:
        return list(self._paused.values())

    async def forget_paused(self, eval_id: str, request: str) -> None:
        key = (eval_id, request)
        if self._paused.pop(key, None) is not None:
            for exchange, of in list(self._passed_on.items()):
                if of == key:
                    del self._passed_on[exchange]

    async def keep_passed_on(self, exchange: str, call: PausedCall) -> None:
        self._passed_on[exchange] = (call.eval_id, call.request_id)

    async def passed_on(self, exchange: str) -> PausedCall | None:
        key = self._passed_on.get(exchange)
        return self._paused.get(key) if key is not None else None

    async def forget_passed_on(self, exchange: str) -> None:
        self._passed_on.pop(exchange, None)

    async def run(self, key: str) -> Run:
        run = self._runs.get(key)
        if run is not None:
            return run
        ended = self._ended.get(key)
        if ended is not None:
            return ended
        run = Run()
        self._runs.put(key, run)
        return run

    async def hold(self, id: str, held: Held) -> None:
        self._uncount_held(id)
        self._held.put(id, held)
        sample = held.where.sample
        of = (held.run, (sample.eval_id, sample.task) if sample is not None else None)
        self._held_of[id] = of
        if of[1] is None:
            self._held_runs[of[0]] += 1
        else:
            self._held_tasks[of[1]] += 1

    async def release(self, id: str) -> Held | None:
        held = self._held.pop(id)
        self._uncount_held(id)
        return held

    def _uncount_held(self, id: str) -> None:
        of = self._held_of.pop(id, None)
        if of is None:
            return
        run, task = of
        if task is None:
            self._held_runs[run] -= 1
            if self._held_runs[run] <= 0:
                del self._held_runs[run]
        else:
            self._held_tasks[task] -= 1
            if self._held_tasks[task] <= 0:
                del self._held_tasks[task]

    def _held_expired(self, id: str, held: Held) -> None:
        self._uncount_held(id)
        # No end of the call takes what the health UI noted of its steps, and
        # the sample's run keeps the try for as long as the sample is live.
        # A model call paused for a person keeps its own copy of the request
        # and may yet be answered: its end takes what was noted.
        if not held.tried.paused_call:
            held.tried.detail = None

    async def peek_held(self, id: str) -> Held | None:
        return self._held.peek(id)

    async def held_count(self) -> int:
        return self._held.count()

    async def held_counts(self) -> HeldCounts:
        # Dropping the requests past their expiry here changes nothing a
        # later request finds: a request awaiting its reply is never pinned,
        # so one past its expiry is gone to whatever asks for it next,
        # whenever it is dropped. A run isn't so (`run_standing`).
        self._held.sweep()
        return HeldCounts(runs=self._held_runs, tasks=self._held_tasks)

    async def kept_tasks(self) -> list[KeptTask]:
        # Read and nothing more: a registration past its expiry is left for
        # the next request that names a task to drop. One a paused call pins
        # before then is kept, and a reader must not decide that it isn't.
        now = time.monotonic()
        return [
            KeptTask(
                eval_id=eval_id,
                task=task,
                registered=registered,
                generation=self._task_generations[(eval_id, task)],
            )
            for (eval_id, task), (used, expiry, registered) in self._tasks.items()
            if now - used < expiry or (eval_id, task) in self._pinned_tasks
        ]

    async def pin(self, pinned: Pinned) -> None:
        self._runs.pin(pinned.run)
        self._tokens.pin(pinned.eval_id)
        self._attempts.pin(_eval_key(pinned.request, pinned.eval_id))
        for exchange in pinned.exchanges:
            self._recorders.pin(exchange)
        self._pinned_tasks[(pinned.eval_id, pinned.task)] += 1

    async def unpin(self, pinned: Pinned) -> None:
        self._runs.unpin(pinned.run)
        self._tokens.unpin(pinned.eval_id)
        self._attempts.unpin(_eval_key(pinned.request, pinned.eval_id))
        for exchange in pinned.exchanges:
            self._recorders.unpin(exchange)
        task = (pinned.eval_id, pinned.task)
        self._pinned_tasks[task] -= 1
        if self._pinned_tasks[task] <= 0:
            del self._pinned_tasks[task]
            kept = self._tasks.get(task)
            if kept is not None:
                # no longer pinned, so its expiry is counted again from now
                self._tasks[task] = (time.monotonic(), kept[1], kept[2])

    async def recorder(self, id: str) -> ListRecorder:
        recorder = self._recorders.get(id)
        if recorder is None:
            recorder = ListRecorder()
            self._recorders.put(id, recorder)
        return recorder

    async def records(self, id: str) -> list[Record] | None:
        recorder = self._recorders.get(id)
        return recorder.records if recorder is not None else None

    async def register(
        self,
        eval_id: str,
        task: str,
        facts: RegisteredTask,
        expiry: float,
        limit: int,
        *,
        token: str | None = None,
    ) -> Registered:
        # Nothing is awaited from the first check to the last write, so
        # nothing comes between them.
        self._expire_tasks()
        refused = self._token_refused(eval_id, token, limit)
        if refused is not None:
            return refused
        if (eval_id, task) not in self._tasks and len(self._tasks) >= limit:
            return "full"
        if (eval_id, task) not in self._tasks:
            self._task_generations[(eval_id, task)] = next(self._tasks_kept)
        self._tasks[(eval_id, task)] = (time.monotonic(), expiry, facts)
        if token is not None:
            self._tokens.put(eval_id, token)
        return "kept"

    async def registration(
        self, eval_id: str, task: str, *, renew: bool = True
    ) -> RegisteredTask | None:
        self._expire_tasks()
        kept = self._tasks.get((eval_id, task))
        if kept is None:
            return None
        _, expiry, facts = kept
        if renew:
            self._tasks[(eval_id, task)] = (time.monotonic(), expiry, facts)
        return facts

    async def existing_run(self, key: str) -> Run | None:
        return self._runs.get(key)

    async def peek_run(self, key: str) -> Run | None:
        kept = self._runs.peek(key)
        return kept if kept is not None else self._ended.peek(key)

    async def run_standing(self, key: str) -> RunStanding | None:
        # Looked at and nothing more. `peek` drops every run past its expiry,
        # and one of them may be a run that a judgment still under way is
        # about to pin for a person: a reader must not decide that it isn't
        # kept.
        run = self._runs.look(key)
        if run is None:
            run = self._ended.look(key)
        if run is None:
            return None
        return RunStanding(
            eval_id=run.eval_id,
            attempt_number=run.attempt_number,
            closed=run.closed,
            ended_by_sentinel=run.ended_by == "sentinel",
        )

    async def end_run(self, key: str, eval_id: str | None = None) -> bool:
        # a run never seen is left as it is, rather than refused from then
        # on; and another eval ending the run keeps nothing alive
        kept = await self.peek_run(key)
        if kept is None or eval_id not in (None, kept.eval_id):
            return False
        run = self._runs.pop(key)
        if run is None:
            # ended before: ending it again renews what is left of it
            self._ended.get(key)
            return True
        run.closed = True
        if run.refusal is None:
            # held by any request or reply of the run still being judged
            run.refusal, run.ended_by = SAMPLE_ENDED, "eval"
        if self._ended.get(key) is None:
            # with the number of the attempt it ended at, which nothing reads
            # of an ended run but the health UI, through `run_standing`
            self._ended.put(
                key,
                Run(
                    refusal=run.refusal,
                    ended_by=run.ended_by,
                    closed=True,
                    eval_id=run.eval_id,
                    attempt_number=run.attempt_number,
                ),
            )
        return True

    async def end_unseen_run(self, key: str, eval_id: str) -> bool:
        if await self.peek_run(key) is not None:
            return False
        ended = Run(refusal=SAMPLE_ENDED, ended_by="eval", closed=True, eval_id=eval_id)
        self._ended.put(key, ended)
        return True

    async def attempt(self, request: str, exchange: str, eval_id: str) -> Attempt:
        key = _eval_key(request, eval_id)
        attempts = self._attempts.get(key)
        if attempts is None:
            attempts = list[Attempt]()
            self._attempts.put(key, attempts)
        attempt = Attempt(exchange, eval_id)
        # Its place among the request's attempts, as `attempts` lists them.
        # Counted over every attempt this state begins, so that an attempt
        # begun after the request's earlier ones were forgotten, which its
        # sample's run still counts, comes after them too.
        attempt.tried.number = next(self._attempts_begun)
        attempts.append(attempt)
        return attempt

    async def forget_attempt(
        self, request: str, eval_id: str, attempt: Attempt
    ) -> None:
        key = _eval_key(request, eval_id)
        attempts = self._attempts.peek(key)
        if attempts is None:
            return
        # by its number, which no other attempt at the request has
        attempts[:] = [
            kept for kept in attempts if kept.tried.number != attempt.tried.number
        ]
        if not attempts:
            self._attempts.pop(key)

    async def attempts(
        self, request: str, eval_id: str
    ) -> list[Attempt] | Dropped | None:
        key = _eval_key(request, eval_id)
        attempts = self._attempts.get(key)
        if attempts is not None:
            return attempts
        return self._dropped.get(key)

    async def eval_token(self, eval_id: str, *, renew: bool = True) -> str | None:
        return self._tokens.get(eval_id) if renew else self._tokens.peek(eval_id)

    async def keep_eval_token(self, eval_id: str, token: str, limit: int) -> Registered:
        refused = self._token_refused(eval_id, token, limit)
        if refused is not None:
            return refused
        self._tokens.put(eval_id, token)
        return "kept"

    def _token_refused(
        self, eval_id: str, token: str | None, limit: int
    ) -> Registered | None:
        # why a registration's secret can't be kept, or None if it can, or
        # the registration sent none; read without renewing, so a caller
        # with another secret keeps nothing alive
        if token is None:
            return None
        kept = self._tokens.peek(eval_id)
        if kept is None:
            return "tokens_full" if self._tokens.count() >= limit else None
        if not hmac.compare_digest(token.encode(), kept.encode()):
            return "another_token"
        return None

    def _expire_tasks(self) -> None:
        now = time.monotonic()
        for key, (used, expiry, _) in list(self._tasks.items()):
            if now - used >= expiry and key not in self._pinned_tasks:
                del self._tasks[key]
                del self._task_generations[key]


def _eval_key(id: str, eval_id: str) -> str:
    # An ID is scoped to its eval, even if either string contains a separator.
    return json.dumps([eval_id, id])


@dataclass(eq=False)
class _InLine:
    call: str
    # set once the call is first in its run's line, and so has the turn
    first: anyio.Event = field(default_factory=anyio.Event)


class RefusedSampleAttempts:
    """The latest authenticated attempt seen before an eval's sample has a run."""

    def __init__(self, expiry: float) -> None:
        self._attempts = _Expiring[tuple[int, str]](expiry)

    def remember(self, sample: InspectSample) -> None:
        """Keep the first ID at the highest number for this eval and sample. Another refusal of that same attempt renews its expiry."""
        key = _eval_key(sample.sample_uuid, sample.eval_id)
        previous = self._attempts.peek(key)
        seen = (sample.attempt_number, sample.attempt)
        if previous is None or seen == previous or sample.attempt_number > previous[0]:
            self._attempts.put(key, seen)

    def sweep(self) -> int:
        """Drop what has expired, for a handler whose requests no longer come here, and return how many attempts are still remembered."""
        return self._attempts.count()

    def take(self, sample: InspectSample) -> tuple[int, str] | None:
        """Transfer the remembered ordering to the run when this eval claims it."""
        return self._attempts.pop(_eval_key(sample.sample_uuid, sample.eval_id))


class SampleNumbers:
    """How many entries of the record log each sample has had, and each run no eval names, so that a reader can tell whose entry is missing. A count is dropped once no entry has been about its sample for as long as a run is kept, so that a long-running sidecar doesn't keep one for every sample it ever saw; a sample written about after that is counted afresh, from 1, and each count says the log's number for the entry it began at."""

    def __init__(self, expiry: float) -> None:
        self._counts = _Expiring[tuple[int, int]](expiry)

    def next(self, eval_id: str | None, sample: str, sequence: int) -> tuple[int, int]:
        """Count one more entry about a sample.

        Args:
            eval_id: The eval that names the sample, or None for a run no eval names.
            sample: The sample's `sample_uuid`, or the run's key where no eval names it.
            sequence: The entry's number in the log.

        Returns:
            The entry's number among the sample's entries in its count, from 1, and the log's number for the entry the count began at.
        """
        key = json.dumps([eval_id, sample])
        counted = self._counts.get(key)
        number, began = (
            (1, sequence) if counted is None else (counted[0] + 1, counted[1])
        )
        self._counts.put(key, (number, began))
        return number, began


class _Expiring(Generic[V]):
    # oldest use first, so what has expired is always at the front
    def __init__(
        self,
        expiry: float,
        *,
        limit: int | None = None,
        dropped: Callable[[str, V], None] | None = None,
    ) -> None:
        self._expiry = expiry
        self._limit = limit
        self._dropped = dropped
        self._kept: OrderedDict[str, tuple[float, V]] = OrderedDict()
        self._pinned: Counter[str] = Counter()

    def pin(self, key: str) -> None:
        # A pinned entry is kept past its expiry. It stays pinned until it has
        # been unpinned as many times as it was pinned.
        self._pinned[key] += 1

    def unpin(self, key: str) -> None:
        self._pinned[key] -= 1
        if self._pinned[key] <= 0:
            del self._pinned[key]
            kept = self._kept.get(key)
            if kept is not None:
                # no longer pinned, so its expiry is counted again from now
                self.put(key, kept[1])

    def get(self, key: str) -> V | None:
        self.sweep()
        kept = self._kept.get(key)
        if kept is None:
            return None
        self.put(key, kept[1])
        return kept[1]

    def peek(self, key: str) -> V | None:
        # what `get` gives, without counting as a use
        self.sweep()
        kept = self._kept.get(key)
        return kept[1] if kept is not None else None

    def look(self, key: str) -> V | None:
        # What `peek` would give, with nothing dropped, renewed or moved: an
        # entry past its expiry that isn't pinned reads as not kept, and is
        # left for the next use of the store to drop.
        kept = self._kept.get(key)
        if kept is None:
            return None
        used, value = kept
        if time.monotonic() - used >= self._expiry and key not in self._pinned:
            return None
        return value

    def put(self, key: str, value: V) -> None:
        # swept here too: what is only ever put, such as a request whose reply
        # never comes, would otherwise be kept for good
        self.sweep()
        self._kept[key] = (time.monotonic(), value)
        self._kept.move_to_end(key)
        if self._limit is not None and len(self._kept) > self._limit:
            self._kept.popitem(last=False)

    def pop(self, key: str) -> V | None:
        self.sweep()
        kept = self._kept.pop(key, None)
        return kept[1] if kept is not None else None

    def count(self) -> int:
        self.sweep()
        return len(self._kept)

    def sweep(self) -> None:
        now = time.monotonic()
        # The loop looks at each entry at most once, because a pinned entry is
        # moved to the back.
        for _ in range(len(self._kept)):
            key, (used, value) = next(iter(self._kept.items()))
            if now - used < self._expiry:
                return
            if key in self._pinned:
                # A pinned entry is kept. It is marked as used now and moved
                # to the back, so that the loop goes on to the entries after it.
                self._kept[key] = (now, value)
                self._kept.move_to_end(key)
                continue
            self._kept.pop(key)
            if self._dropped is not None:
                self._dropped(key, value)
