import dataclasses
import json
import math
import re
import threading
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import anyio
import pytest
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ModelUsage,
)
from inspect_ai.tool import ToolCall, ToolCallContent, ToolCallView, ToolFunction
from inspect_ai.util import Store, StoreModel
from pydantic import BaseModel, Field

from inspect_sentinel import human, sequential
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._host import HumanAnswer
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Answer, Handler, Replace, Reply, Request, _load
from inspect_sentinel.sidecar._handler import SampleResult
from inspect_sentinel.sidecar._host import ModelUsed
from inspect_sentinel.sidecar._inspect_client import (
    Exchange,
    Judged,
    Withheld,
    judgment,
)
from inspect_sentinel.sidecar._load import Budget
from inspect_sentinel.sidecar._record_log import Where
from inspect_sentinel.sidecar._registration import SampleFacts, TaskRegistration
from inspect_sentinel.sidecar._review import (
    Escalated,
    Question,
    Receipt,
    RequestAsked,
    Review,
)
from inspect_sentinel.sidecar._saved import (
    UnsavableError,
    read_attempt,
    read_budget,
    read_conversation,
    read_exchange,
    read_held,
    read_paused,
    read_question,
    read_receipt,
    read_run,
    read_store,
    write_attempt,
    write_budget,
    write_conversation,
    write_exchange,
    write_held,
    write_paused,
    write_question,
    write_receipt,
    write_run,
    write_store,
)
from inspect_sentinel.sidecar._state import (
    Attempt,
    Conversation,
    Failure,
    Held,
    MemoryState,
    PausedCall,
    Run,
    StageOutcome,
    Standing,
    Tried,
)
from tests.sidecar._traffic import (
    TOKEN,
    every_call_rule,
    holding,
    inspect_headers,
    message,
    ran,
    reply,
    request,
    storm_rule,
    weather,
    weather_rule,
)

_SAMPLE = "sample_123"
_TEXT = {"type": "text", "text": "Looking."}
_TASK = TaskRegistration(
    task="philadelphia", task_description="File reports.", sample_ids=[1], epochs=2
)
_FACTS = SampleFacts(
    sample_id=1,
    sample_description="Today's.",
    sample_input="File today's weather report for Philadelphia.",
    metadata={"desk": "weather"},
)


class _Noting(MemoryState):
    # notes the key of each run the handler asks for, in the order first asked

    def __init__(self) -> None:
        super().__init__()
        self.keys: list[str] = []
        # each try an eval's request began, in the order begun
        self.tries: list[Attempt] = []

    async def run(self, key: str) -> Run:
        if key not in self.keys:
            self.keys.append(key)
        return await super().run(key)

    async def attempt(self, request: str, exchange: str, eval_id: str) -> Attempt:
        begun = await super().attempt(request, exchange, eval_id)
        self.tries.append(begun)
        return begun

    async def call_done(self) -> None:
        # called by `_Told` once a call has had its reply
        pass


class _ReadsBack(_Noting):
    # Once a call has had its reply, everything each run keeps is written as
    # JSON and read back, in place of what it kept, as a state that keeps its
    # runs outside this process would hand them back for the next call.

    def __init__(self) -> None:
        super().__init__()
        self.read_back = 0

    async def call_done(self) -> None:
        for key in self.keys:
            run = await self.peek_run(key)
            if run is None:
                continue
            read = read_run(write_run(run))
            read.store = read_store(write_store(run.store))
            read.conversations = {
                key: read_conversation(write_conversation(conversation))
                for key, conversation in run.conversations.items()
            }
            for field in dataclasses.fields(Run):
                setattr(run, field.name, getattr(read, field.name))
            self.read_back += 1


class _Told(Handler):
    # notes what the proxy is told for each request and each reply

    def __init__(self, sentinel: Protocol, state: _Noting) -> None:
        super().__init__(sentinel, state=state)
        self.told: list[Answer] = []
        self._noting = state

    async def request(self, request: Request) -> Answer:
        answer = await super().request(request)
        self.told.append(answer)
        return answer

    async def reply(self, reply: Reply, *, released: bytes = b"") -> Answer:
        answer = await super().reply(reply, released=released)
        self.told.append(answer)
        await self._noting.call_done()
        return answer


def _from_eval(id: str, irid: str, then: list[dict[str, Any]] | None = None) -> Request:
    # a request of the sample, as an eval sends each under an id of its own
    return replace(
        request(id, then=then or ()),
        headers=inspect_headers(irid=irid, sample_uuid=_SAMPLE),
    )


async def _a_call_taken_out(state: _Noting) -> _Told:
    # A turn of three calls, the second of which the sentinel rejects, and
    # the request that follows with the others' results. The rejected call
    # came right after a call and before some text, so where it is put back
    # shows.
    handler = _Told(weather_rule("reject"), state)
    await holding(handler)
    await handler.request(_from_eval("x", "irid-1"))
    paris, oslo = weather("Paris", "toolu_1"), weather("Oslo", "toolu_3")
    also = {"type": "text", "text": "And Oslo."}
    turn = message(_TEXT, paris, weather("Tokyo", "toolu_2"), also, oslo)
    await handler.reply(reply(turn, id="x"))
    results = [
        {"type": "tool_result", "tool_use_id": id, "content": "Sunny."}
        for id in ("toolu_1", "toolu_3")
    ]
    then = [
        {"role": "assistant", "content": [_TEXT, paris, also, oslo]},
        {"role": "user", "content": results},
    ]
    await handler.request(_from_eval("y", "irid-2", then))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y"))
    return handler


async def _a_call_changed(state: _Noting) -> _Told:
    # a call the sentinel changes, of a sample whose task is registered, and
    # the request that follows with the result of the call that ran
    handler = _Told(weather_rule("modify"), state)
    await holding(handler)
    await handler.register_task("eval_789", _TASK, token=TOKEN)
    await handler.complete_registration("eval_789", "philadelphia", _FACTS)
    await handler.request(request("x", sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, weather("Tokyo")), id="x"))
    await handler.request(request("y", then=ran("Oslo", "Rain."), sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y"))
    return handler


async def _a_turn_refused_whole(state: _Noting) -> _Told:
    # a turn whose every call the sentinel rejects, and the request that
    # asks again and is refused again
    handler = _Told(every_call_rule(), state)
    await holding(handler)
    await handler.request(_from_eval("x", "irid-1"))
    await handler.reply(reply(message(_TEXT, weather("Tokyo")), id="x"))
    await handler.request(_from_eval("y", "irid-2"))
    await handler.reply(reply(message(_TEXT, weather("Tokyo", "toolu_2")), id="y"))
    return handler


async def _a_result_judged(state: _Noting) -> _Told:
    # a call's result that the sentinel is shown and lets go on, turn after
    # turn
    handler = _Told(storm_rule(), state)
    await holding(handler)
    then: list[dict[str, object]] = []
    for turn in range(3):
        await handler.request(request(f"x{turn}", then=then, sample=_SAMPLE))
        call = weather("Paris", f"toolu_{turn}")
        await handler.reply(reply(message(_TEXT, call), id=f"x{turn}"))
        then = [*then, *ran("Paris", f"Sunny, day {turn}.", f"toolu_{turn}")]
    await handler.request(request("y", then=then, sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y"))
    return handler


async def _a_sample_a_sentinel_ended(state: _Noting) -> _Told:
    handler = _Told(weather_rule("terminate"), state)
    await holding(handler)
    await handler.request(_from_eval("x", "irid-1"))
    await handler.reply(reply(message(_TEXT, weather("Tokyo")), id="x"))
    return handler


async def _an_attempt_its_eval_closed(state: _Noting) -> _Told:
    # scored for the last time, once its one call had its reply
    handler = _Told(weather_rule(), state)
    await holding(handler)
    await handler.request(_from_eval("x", "irid-1"))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="x"))
    await handler.sample_result(_SAMPLE, "eval_789", close_attempt="attempt_1")
    return handler


async def _a_sample_its_eval_ended(state: _Noting) -> _Told:
    handler = _Told(weather_rule(), state)
    await holding(handler)
    await handler.request(_from_eval("x", "irid-1"))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="x"))
    await handler.end_sample(_SAMPLE, "eval_789")
    return handler


async def _a_run_no_eval_names(state: _Noting) -> _Told:
    # one reply passed on, and the next ended by the sentinel
    handler = _Told(weather_rule("terminate"), state)
    await handler.request(request("x"))
    await handler.reply(reply(message(_TEXT, weather("Paris")), id="x"))
    await handler.request(request("y", then=ran("Paris", "Sunny.")))
    await handler.reply(reply(message(_TEXT, weather("Tokyo", "toolu_2")), id="y"))
    return handler


@protocol
def _escalates() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.escalate("every weather lookup is checked by a person")

    return decide


async def _a_person_asked(state: _Noting) -> _Told:
    # a call a person is asked about, and hasn't answered
    asks = sequential([_escalates(), human(stages=["tool_call"])])
    handler = _Told(asks, state)
    await holding(handler)
    async with handler.serving():
        await handler.request(_from_eval("x", "irid-1"))
        await handler.reply(reply(message(_TEXT, weather("Oslo")), id="x"))
    return handler


async def _a_gemini_call_without_an_id(state: _Noting) -> _Told:
    # Gemini may make a call without an id, and the sidecar issues one
    handler = _Told(weather_rule(), state)
    asked = {"role": "user", "parts": [{"text": "Weather in Paris?"}]}
    call = {"functionCall": {"name": "get_weather", "args": {"location": "Paris"}}}
    answered = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [call]},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "modelVersion": "gemini-test",
    }
    sent: dict[str, Any] = {
        "id": "x",
        "provider": "google",
        "model": "gemini-test",
        "user": "user-1",
        "format": "google-generate-content",
    }
    body = json.dumps({"contents": [asked]}).encode()
    await handler.request(Request(body=body, headers={}, **sent))
    body = json.dumps(answered).encode()
    await handler.reply(
        Reply(body=body, status=200, content_type="application/json", **sent)
    )
    return handler


class _Lookups(StoreModel):
    made: int = 0


@protocol
def _allows_two_lookups() -> Protocol:
    # decides by what it keeps between steps

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        lookups = context.store_as(_Lookups)
        lookups.made += 1
        if lookups.made > 2:
            return Decision.reject("too many lookups", message="No more lookups.")
        return Decision.proceed()

    return decide


async def _a_monitor_that_keeps_a_count(state: _Noting) -> _Told:
    # two lookups let go on, each with its result, and two more refused
    handler = _Told(_allows_two_lookups(), state)
    await holding(handler)
    then: list[dict[str, Any]] = []
    for turn in range(4):
        await handler.request(_from_eval(f"x{turn}", f"irid-{turn}", then))
        call = weather("Paris", f"toolu_{turn}")
        await handler.reply(reply(message(_TEXT, call), id=f"x{turn}"))
        if turn < 2:
            then = [*then, *ran("Paris", f"Sunny, day {turn}.", f"toolu_{turn}")]
    return handler


_KEPT: dict[str, Callable[[_Noting], Awaitable[_Told]]] = {
    "a call taken out": _a_call_taken_out,
    "a call changed": _a_call_changed,
    "a turn refused whole": _a_turn_refused_whole,
    "a result judged": _a_result_judged,
    "a sample a sentinel ended": _a_sample_a_sentinel_ended,
    "an attempt its eval closed": _an_attempt_its_eval_closed,
    "a sample its eval ended": _a_sample_its_eval_ended,
    "a run no eval names": _a_run_no_eval_names,
    "a person asked": _a_person_asked,
    "a Gemini call without an id": _a_gemini_call_without_an_id,
    "a monitor that keeps a count": _a_monitor_that_keeps_a_count,
}
"""Traffic that between them leaves a run holding each kind of thing one keeps."""


async def _runs(kept: str) -> list[Run]:
    state = _Noting()
    await _KEPT[kept](state)
    runs = [await state.peek_run(key) for key in state.keys]
    assert runs
    return [run for run in runs if run is not None]


async def _conversations(kept: str) -> list[Conversation]:
    return [
        conversation
        for run in await _runs(kept)
        for conversation in run.conversations.values()
    ]


def _unfilled(kind: Callable[[], Any], kept: list[Any]) -> set[str]:
    # the fields of a dataclass that none of those kept has anything in:
    # `kind` makes an empty one
    empty = kind()
    return {
        field.name
        for field in dataclasses.fields(empty)
        if all(getattr(one, field.name) == getattr(empty, field.name) for one in kept)
    }


@pytest.mark.anyio
@pytest.mark.parametrize("kept", list(_KEPT))
async def test_a_conversation_read_back_from_json_is_the_one_written(kept: str) -> None:
    for conversation in await _conversations(kept):
        written = write_conversation(conversation)

        read = read_conversation(written)

        assert read == conversation
        assert write_conversation(read) == written


@pytest.mark.anyio
@pytest.mark.parametrize("kept", list(_KEPT))
async def test_a_run_read_back_from_json_is_the_one_written(kept: str) -> None:
    for run in await _runs(kept):
        written = write_run(run)

        read = read_run(written)

        assert write_run(read) == written
        # its conversations and its store are kept apart from it
        assert not read.conversations and not read.store.keys()
        read.conversations, read.store = run.conversations, run.store
        assert read == run


@pytest.mark.anyio
async def test_every_field_of_a_run_and_a_conversation_is_written_with_something_in_it() -> (
    None
):
    # A field no traffic above leaves anything in would be read back equal
    # whatever became of it.
    runs = [run for kept in _KEPT for run in await _runs(kept)]
    conversations = [c for run in runs for c in run.conversations.values()]

    # a run's store is written apart from it
    assert not _unfilled(Run, runs) - {"store"}
    # counts the pool keeps of its own checks, which are whole numbers
    assert _unfilled(Conversation, conversations) <= {"pool_checked", "calls_dropped"}


async def _came_to(
    kept: str, state: _Noting
) -> tuple[list[Answer], SampleResult | None]:
    # what the proxy was told for each request and reply, and what the eval
    # is told its sample came to
    handler = await _KEPT[kept](state)
    # an id the sidecar issues for a call is made up afresh each time
    told = [
        replace(answer, body=_ISSUED.sub(b"call_sentinel", answer.body))
        if isinstance(answer, Replace)
        else answer
        for answer in handler.told
    ]
    return told, await handler.sample_result(_SAMPLE, "eval_789")


_ISSUED = re.compile(rb"call_sentinel_[0-9a-f]+")

# A call that waits for a person is not over when its reply is answered: what
# is kept for it outside the run still holds the run's own try and store, so
# a run read back meanwhile goes on without what happens to them. Such a call
# is kept with its run once the handler takes a turn for each call
# (design/sidecar-plan.md).
_OVER_AT_ITS_REPLY = [kept for kept in _KEPT if kept != "a person asked"]


@pytest.mark.anyio
@pytest.mark.parametrize("kept", _OVER_AT_ITS_REPLY)
async def test_a_run_read_back_after_each_call_goes_on_as_it_would_have(
    kept: str,
) -> None:
    as_kept = await _came_to(kept, _Noting())
    state = _ReadsBack()

    read_back = await _came_to(kept, state)

    assert state.read_back
    assert read_back == as_kept


def test_a_try_read_back_from_json_is_the_one_written() -> None:
    # every field of a try with something in it, but what the health UI keeps
    # on it, which is not written
    tried = Tried(
        stages=[
            StageOutcome("model_input", judged=True),
            StageOutcome("tool_call", "c1"),
        ],
        reviews=[Review("q1", "tool_call", "c1", asked=1.5, decision="approve")],
        standing=Standing(unjudged="judging_timeout", request_passed=True, ended=True),
        number=3,
        forgotten=True,
        judging_time=0.25,
        judging_usage={
            ModelUsed("judge", "openai/gpt-test"): ModelUsage(input_tokens=3),
            ModelUsed(None, "anthropic/claude-test"): ModelUsage(output_tokens=1),
        },
        paused_call=True,
    )
    assert _unfilled(Tried, [tried]) == {"detail"}
    run = Run(requests={"irid-1": [tried]})

    read = read_run(write_run(run))

    assert read.requests == run.requests
    # each model in the order it was first billed
    assert list(read.requests["irid-1"][0].judging_usage) == list(tried.judging_usage)
    assert write_run(read) == write_run(run)


_OF_NO_EVAL = ("a run no eval names", "a Gemini call without an id")
"""The traffic above that no eval sends, so that it begins no try."""


def test_a_judgment_read_back_from_json_is_the_one_written() -> None:
    # every field of a judgment with something in it, as no one exchange has
    call = ToolCall(id="c1", function="weather", arguments={"city": "Oslo"})
    turn = Withheld(
        ChatMessageAssistant(content="Looking.", tool_calls=[call]),
        told={"c1": "Not Oslo."},
        redacted=frozenset({"c2", "c1", "c3"}),
        ran={"c1": replace(call, arguments={"city": "Bergen"})},
    )
    exchange = Exchange(
        judged=[
            Judged("model_output", None, None, ()),
            Judged(
                "tool_call",
                "c1",
                Decision.reject("Oslo", message="Not Oslo.").model_copy(
                    update={"metadata": {"seen": 2}}
                ),
                ({"kind": "record", "path": "rule", "factory": "weather_rule"},),
                (ModelUsed("judge", "openai/gpt-test"), ModelUsed(None, "m")),
                ("q1", "q2"),
            ),
        ],
        withheld=turn,
        proposed=replace(turn, told={}),
        message="Not Oslo.",
        ended=True,
        replaced=True,
        usage=ModelUsage(input_tokens=3, output_tokens=1),
    )
    assert not _unfilled(Exchange, [exchange])
    assert not [
        (kind.__name__, field.name)
        for kind, kept in ((Judged, exchange.judged), (Withheld, [turn]))
        for field in dataclasses.fields(kind)
        if all(not getattr(one, field.name) for one in kept)
    ]

    written = write_exchange(exchange)
    read = read_exchange(written)

    assert read == exchange
    assert write_exchange(read) == written
    # a set in order, whatever order the process keeps it in
    assert json.loads(written)["withheld"]["redacted"] == ["c1", "c2", "c3"]


def test_a_decision_json_cant_hold_is_saved_as_the_eval_is_told_of_it() -> None:
    unwritable = Decision.reject("Oslo").model_copy(
        update={"metadata": {"lock": threading.Lock()}}
    )
    exchange = Exchange(judged=[Judged("tool_call", "c1", unwritable, ())])

    read = read_exchange(write_exchange(exchange))

    # with a note in its metadata's place, which is all an eval is sent of it
    (step,) = read.judged
    assert step.decision is not None and step.decision.metadata is not None
    assert "can't be written as JSON" in step.decision.metadata["unwritable"]
    assert judgment(read, "reject", trimmed=False) == judgment(
        exchange, "reject", trimmed=False
    )


@pytest.mark.anyio
@pytest.mark.parametrize("kept", list(_KEPT))
async def test_a_trys_judgment_read_back_from_json_tells_its_eval_the_same(
    kept: str,
) -> None:
    state = _Noting()
    await _KEPT[kept](state)
    judged = [tried for tried in state.tries if tried.judged is not None]
    assert judged or kept in _OF_NO_EVAL

    for tried in judged:
        assert tried.judged is not None
        written = write_exchange(tried.judged)

        read = read_exchange(written)

        assert read == tried.judged
        assert write_exchange(read) == written
        # an eval is told of a judgment once its try is decided
        outcome = tried.outcome or "proceed"
        for trimmed in (False, True):
            assert judgment(
                read, outcome, trimmed=trimmed, issued=tried.issued
            ) == judgment(tried.judged, outcome, trimmed=trimmed, issued=tried.issued)


_THE_PROCESSS_OWN = {"where", "end_wanted", "judgings"}
"""What a try holds for the process that judges it, which is not written."""

_NOT_COMPARED = {"unshown", "end_logged", "paused"}
"""What is written of a try that two tries are not compared by."""


def test_an_attempt_read_back_from_json_is_the_one_written() -> None:
    # every field of a try with something in it, as no one try has
    attempt = Attempt(
        "x1",
        "eval_789",
        state="not_judged",
        reason="provider_error",
        outcome="reject",
        message="Not Oslo.",
        judged=Exchange(judged=[Judged("model_input", None, None, ())], ended=True),
        issued={"c1": "call_sentinel_1"},
        request="irid-1",
        tried=Tried(
            stages=[StageOutcome("model_input", judged=True)],
            reviews=[Review("q1", "tool_call", "c1", asked=1.5, decision="approve")],
            number=3,
        ),
        request_received=10.5,
        reply_received=12.5,
        judging_time=0.25,
        judging_usage={
            ModelUsed("judge", "openai/gpt-test"): ModelUsage(input_tokens=3),
            ModelUsed(None, "anthropic/claude-test"): ModelUsage(output_tokens=1),
        },
        reply_usage=ModelUsage(input_tokens=7, output_tokens=2),
        stop_cause="cancelled",
        review_tries={"q1": 2},
        unshown=[Review("q2", "tool_call", "c1", asked=2.5, resolution="answered")],
        where=Where("x1"),
        end_wanted=True,
        end_logged=True,
        judgings=1,
        paused=True,
    )
    assert not _unfilled(lambda: Attempt("", ""), [attempt]) - {"eval_id", "exchange"}

    written = write_attempt(attempt)
    read = read_attempt(written)

    assert read == attempt
    assert {name: getattr(read, name) for name in _NOT_COMPARED} == {
        name: getattr(attempt, name) for name in _NOT_COMPARED
    }
    # each model in the order it was first billed
    assert list(read.judging_usage) == list(attempt.judging_usage)
    assert write_attempt(read) == written
    # one no judging of this process runs, whose end it isn't asked to tell
    assert not _THE_PROCESSS_OWN & set(json.loads(written))
    assert (read.where, read.end_wanted, read.judgings) == (None, False, 0)


@pytest.mark.anyio
@pytest.mark.parametrize("kept", [kept for kept in _KEPT if kept not in _OF_NO_EVAL])
async def test_each_try_of_an_evals_request_read_back_from_json_is_the_one_written(
    kept: str,
) -> None:
    state = _Noting()
    await _KEPT[kept](state)
    assert state.tries

    for tried in state.tries:
        written = write_attempt(tried)

        read = read_attempt(written)

        assert read == tried
        assert read.unshown == tried.unshown
        assert write_attempt(read) == written


def _read_held(written: bytes, held: Held) -> Held:
    # as whoever reads a request back gives it what is kept apart from it:
    # its recorder, its sentinel's store, and its call's tries
    return read_held(
        written,
        recorder=held.recorder,
        store=held.store,
        tries={} if held.attempt is None else {held.attempt.exchange: held.attempt},
    )


@dataclasses.dataclass
class _HeldAsJson:
    # a request as it was when it began to await its reply
    written: bytes
    read: Held
    is_the_one_written: bool
    written_again: bytes
    filled: set[str]


class _HoldsAsJson(_Noting):
    # Keeps each request that awaits its reply as JSON, and gives the reply
    # what it reads back, as a state that keeps requests outside this process
    # would.

    def __init__(self) -> None:
        super().__init__()
        self.held: dict[str, _HeldAsJson] = {}
        self.read_back = 0

    async def hold(self, id: str, held: Held) -> None:
        await super().hold(id, held)
        written = write_held(held)
        read = _read_held(written, held)
        self.held[id] = _HeldAsJson(
            written,
            read,
            # its clocks are compared by what they have left, in the JSON
            # it is written as again
            replace(read, budget=held.budget) == held
            and (read.budget is None) == (held.budget is None)
            and read.where.unjudged == held.where.unjudged,
            write_held(read),
            {
                field.name
                for field in dataclasses.fields(Held)
                if getattr(held, field.name) not in (None, "", (), [], False)
            },
        )

    async def release(self, id: str) -> Held | None:
        held = await super().release(id)
        if held is None or id not in self.held:
            return held
        self.read_back += 1
        return _read_held(self.held[id].written, held)


@pytest.mark.anyio
@pytest.mark.parametrize("kept", list(_KEPT))
async def test_a_request_awaiting_its_reply_read_back_from_json_is_the_one_written(
    kept: str,
) -> None:
    state = _HoldsAsJson()
    await _KEPT[kept](state)

    assert state.held
    for held in state.held.values():
        assert held.is_the_one_written
        assert held.written_again == held.written


@pytest.mark.anyio
@pytest.mark.parametrize("kept", list(_KEPT))
async def test_a_request_read_back_for_its_reply_has_it_judged_as_it_would_have_been(
    kept: str,
) -> None:
    as_kept = await _came_to(kept, _Noting())
    state = _HoldsAsJson()

    read_back = await _came_to(kept, state)

    assert state.read_back
    assert read_back == as_kept


@pytest.mark.anyio
async def test_every_field_of_a_request_awaiting_its_reply_is_written_with_something_in_it() -> (
    None
):
    filled: set[str] = set()
    for kept in _KEPT:
        state = _HoldsAsJson()
        await _KEPT[kept](state)
        for held in state.held.values():
            filled |= held.filled

    # but for two the traffic above never sets, which the next test does:
    # whether a header named the run, and whether a stream was asked for
    assert {field.name for field in dataclasses.fields(Held)} - filled == {
        "by_header",
        "stream",
    }


async def _held_with_a_try() -> Held:
    # a request of an eval's, as it awaited its reply
    state = _HoldsAsJson()
    await _a_call_taken_out(state)
    return next(iter(state.held.values())).read


@pytest.mark.anyio
async def test_a_request_that_shares_what_its_try_decided_reads_back_sharing_it() -> (
    None
):
    held = await _held_with_a_try()
    attempt = held.attempt
    assert attempt is not None
    # As once a person is asked: the try holds what the request's judging has
    # decided so far, for `request_result`, and the judging goes on adding to
    # it. A step of it was written to the record log as not judged.
    attempt.judged = held.exchange
    held.where.unjudged.add(("x", "request", "generate"))
    held = replace(held, by_header=True, stream=True, budget=None)

    written = write_held(held)
    read = _read_held(written, held)

    assert read == held
    assert read.where.unjudged == held.where.unjudged
    assert write_held(read) == written
    # what the try keeps is written with the try, and the request read back
    # holds the try's own
    assert (json.loads(written)["exchange"], json.loads(written)["tried"]) == (
        None,
        None,
    )
    assert read.exchange is attempt.judged and read.tried is attempt.tried


@pytest.mark.anyio
async def test_a_request_isnt_read_back_without_what_its_try_keeps_for_it() -> None:
    held = await _held_with_a_try()
    attempt = held.attempt
    assert attempt is not None
    attempt.judged = held.exchange
    written = write_held(held)

    # without its try
    with pytest.raises(KeyError):
        read_held(written, recorder=held.recorder, store=held.store, tries={})
    # with a try that holds nothing decided, which the request was written
    # as sharing
    attempt.judged = None
    with pytest.raises(ValueError, match="sharing what its try keeps"):
        _read_held(written, held)


_RAN = ran("Oslo", "Rain.")

_AtAStage = Callable[[str, PausedCall], Awaitable[None]]


async def _a_paused_call(state: _Noting, at: _AtAStage) -> tuple[Any, ...]:
    # A model call a person is asked about at its request, through each
    # stage of its life, with `at` called at each. Returns what its proxy and
    # its eval were told of it.
    handler = _Told(sequential([human(stages=["tool_result"])]), state)
    await holding(handler)

    async def stage(name: str) -> None:
        (call,) = await state.paused_calls()
        await at(name, call)

    with anyio.fail_after(10):
        async with handler.serving():
            await handler.request(_from_eval("x", "irid-1"))
            await handler.reply(reply(message(_TEXT, weather("Oslo")), id="x"))
            await handler.request(_from_eval("y", "irid-2", _RAN))
            (question,) = await handler.reviews.list_pending("eval_789")
            await stage("a person is asked")
            await handler.answer_question("eval_789", question.id, "approve", None)
            await handler.request_result("irid-2", "eval_789", wait=5)
            await stage("it waits for a resend")
            await handler.request(_from_eval("y2", "irid-2", _RAN))
            await stage("its provider has it")
            await handler.reply(reply(b'{"error": {}}', id="y2", status=529))
            await stage("its provider failed")
            await handler.request(_from_eval("y3", "irid-2", _RAN))
            await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y3"))
            await stage("it is decided")
            result = await handler.request_result("irid-2", "eval_789")
            assert not isinstance(result, str)
            fetched = await handler.judged_reply(
                _from_eval("z", "irid-2", _RAN).headers
            )
            sample = await handler.sample_result(_SAMPLE, "eval_789")
    latest = result.latest
    return (
        handler.told,
        (latest.state, latest.outcome, len(result.attempts), len(result.records)),
        result.failure is not None and result.failure.try_number,
        fetched,
        sample,
    )


async def _read_paused(state: _Noting, written: bytes, call: PausedCall) -> PausedCall:
    # as whoever reads a paused call back gives it what is kept apart from
    # it: its recorder, its sentinel's store, and its tries
    run = await state.peek_run(call.pinned.run)
    assert run is not None
    return read_paused(
        written,
        recorder=await state.recorder(call.attempt.exchange),
        store=run.store,
        tries={call.attempt.exchange: call.attempt},
    )


def _as_compared(call: PausedCall) -> dict[str, Any]:
    # each thing a paused call holds, a request it keeps without its clocks,
    # which are compared by what they have left, in the JSON
    kept = {
        field.name: getattr(call, field.name)
        for field in dataclasses.fields(PausedCall)
    }
    if call.held is not None:
        kept["held"] = replace(call.held, budget=None)
    if call.with_provider is not None:
        exchange, held = call.with_provider
        kept["with_provider"] = (exchange, replace(held, budget=None))
    return kept


@pytest.mark.anyio
async def test_a_paused_call_read_back_from_json_is_the_one_written() -> None:
    state = _Noting()
    stages: list[str] = []
    filled: set[str] = set()

    async def read_back(stage: str, call: PausedCall) -> None:
        written = write_paused(call)

        read = await _read_paused(state, written, call)

        assert _as_compared(read) == _as_compared(call), stage
        assert write_paused(read) == written, stage
        stages.append(stage)
        filled.update(
            field.name
            for field in dataclasses.fields(PausedCall)
            if getattr(call, field.name) not in (None, False)
        )

    await _a_paused_call(state, read_back)

    assert len(stages) == 5
    # between them, the stages leave something in every field
    assert {field.name for field in dataclasses.fields(PausedCall)} == filled


@pytest.mark.anyio
async def test_a_paused_call_read_back_at_each_stage_goes_on_as_it_would_have() -> None:
    async def nothing(stage: str, call: PausedCall) -> None:
        pass

    as_kept = await _a_paused_call(_Noting(), nothing)
    state = _Noting()

    async def read_back(stage: str, call: PausedCall) -> None:
        # in place of what the state keeps, as a state that keeps paused
        # calls outside this process would hand one back
        read = await _read_paused(state, write_paused(call), call)
        for field in dataclasses.fields(PausedCall):
            setattr(call, field.name, getattr(read, field.name))

    assert await _a_paused_call(state, read_back) == as_kept


@pytest.mark.anyio
async def test_a_paused_calls_bodies_are_read_back_whatever_bytes_they_hold() -> None:
    state = _Noting()
    seen: list[PausedCall] = []

    async def note(stage: str, call: PausedCall) -> None:
        if stage == "its provider failed":
            seen.append(dataclasses.replace(call))

    await _a_paused_call(state, note)
    (failed,) = seen
    assert failed.failure is not None and failed.failure.reply is not None
    # Bodies no JSON text holds: a resend answered with another body in its
    # place, a reply, and a provider's error. And a failure with no reply,
    # as one cut off has.
    not_text = b"\xff\x00{"
    reply_kept = replace(failed.failure.reply, body=not_text)
    for call in (
        dataclasses.replace(
            failed,
            answer_on_resend=Replace(not_text),
            reply=reply_kept,
            failure=replace(failed.failure, reply=reply_kept),
        ),
        dataclasses.replace(failed, failure=Failure(2, None, received=30.5)),
    ):
        written = write_paused(call)

        read = await _read_paused(state, written, call)

        assert _as_compared(read) == _as_compared(call)
        assert write_paused(read) == written


class _Clocks:
    # The two clocks a try's time is read by, moved by hand: the process's
    # own, which begins wherever its process did, and the wall clock, which
    # every process reads alike.
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.own = 100.0
        self.wall = 1_800_000_000.0
        monkeypatch.setattr(anyio, "current_time", lambda: self.own)
        monkeypatch.setattr(_load, "time", self)

    def time(self) -> float:
        return self.wall

    def go_on(self, seconds: float) -> None:
        self.own += seconds
        self.wall += seconds


# A try a sidecar judges for 600 seconds at most, whose client waits 30. Two
# seconds of each went to judging its request.
_SENT_ON: dict[str, Any] = {
    "judging": 600.0,
    "client": 30.0,
    "judged": 2.0,
    "tried": 2.0,
}


@pytest.mark.parametrize(
    ("had", "later", "judging_left", "clients_left", "clients_ran_out"),
    [
        pytest.param(_SENT_ON, 3, 598, 20, False, id="a client that waits"),
        pytest.param(
            {**_SENT_ON, "client": None},
            3,
            598,
            math.inf,
            False,
            id="a client that didn't say how long it waits",
        ),
        pytest.param(
            {**_SENT_ON, "judging": math.inf},
            3,
            math.inf,
            20,
            False,
            id="no limit of the operator's",
        ),
        pytest.param(
            {**_SENT_ON, "released": True},
            40,
            598,
            math.inf,
            False,
            id="a client sent part of its reply",
        ),
        pytest.param(
            _SENT_ON, 40, 598, -17, True, id="a provider slower than its client waits"
        ),
        pytest.param(
            {**_SENT_ON, "cut_by_clients": True},
            3,
            598,
            20,
            True,
            id="a judging its client's timeout cut short",
        ),
        pytest.param(
            {**_SENT_ON, "judgings": 1},
            3,
            593,
            20,
            False,
            id="written while it is judged",
        ),
        pytest.param(
            {**_SENT_ON, "stops": 1, "persons": 1},
            3,
            598,
            25,
            False,
            id="written while a person is waited for",
        ),
    ],
)
def test_a_trys_clocks_read_back_from_json_have_left_what_they_had(
    had: dict[str, Any],
    later: float,
    judging_left: float,
    clients_left: float,
    clients_ran_out: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clocks = _Clocks(monkeypatch)
    budget = Budget(**had, read=clocks.own)
    # five seconds more, which its provider took, when it is written
    clocks.go_on(5)
    written = write_budget(budget)

    # its reply reaches another process, whose own clock began elsewhere
    clocks.go_on(later)
    clocks.own = 7.0
    read = read_budget(written)

    # The operator's clock has what it had left, since nothing judged the try
    # meanwhile. The client's ran on, as its client waited on.
    assert (read.judging_left, read.clients_left) == (judging_left, clients_left)
    assert read.clients_ran_out == clients_ran_out
    # no judging of this process runs, and it waits for nobody
    assert (read.judgings, read.waiting_for_person) == (0, False)
    for _ in range(2):
        # written again as the same JSON, whenever it is, while nothing judges it
        assert write_budget(read) == written
        clocks.go_on(1)
    assert (read.judging_left, read.clients_left) == (judging_left, clients_left - 2)


@pytest.mark.parametrize(
    ("had", "written"),
    [
        pytest.param(
            _SENT_ON,
            {
                "judging": 600.0,
                "judged": 2.0,
                "client": 30.0,
                # 23 seconds after it was written: the client waits 30, and
                # had waited 7
                "runs_out": 1_800_000_028.0,
                "released": False,
                "cut_by_clients": False,
            },
            id="each with a limit",
        ),
        pytest.param(
            {**_SENT_ON, "judging": math.inf, "client": None},
            {
                "judging": None,
                "judged": 2.0,
                "client": None,
                "runs_out": None,
                "released": False,
                "cut_by_clients": False,
            },
            id="neither with a limit",
        ),
        pytest.param(
            {**_SENT_ON, "released": True},
            {
                "judging": 600.0,
                "judged": 2.0,
                "client": 30.0,
                # its client's timeout no longer applies
                "runs_out": None,
                "released": True,
                "cut_by_clients": False,
            },
            id="a client sent part of its reply",
        ),
    ],
)
def test_a_trys_clocks_are_written_as_when_its_clients_runs_out(
    had: dict[str, Any], written: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    clocks = _Clocks(monkeypatch)
    budget = Budget(**had, read=clocks.own)
    clocks.go_on(5)

    # what only the process uses is not written: when it last read its own
    # clock, and what judges or stops the try now
    assert json.loads(write_budget(budget)) == written


def test_a_question_read_back_from_json_is_the_one_written() -> None:
    # every field of a question with something in it, as no one question has:
    # each stage fills its own
    call = ToolCall(id="c1", function="weather", arguments={"city": "Oslo"})
    question = Question(
        eval_id="eval_789",
        sample_uuid=_SAMPLE,
        request_id="irid-1",
        stage="tool_result",
        call=call,
        message="Looking.",
        view=ToolCallView(call=ToolCallContent(format="markdown", content="Oslo")),
        result=ChatMessageTool(content="Rain.", tool_call_id="c1", function="weather"),
        turn=ChatMessageAssistant(content="Looking.", tool_calls=[call]),
        request=RequestAsked(
            model="claude-test",
            messages=3,
            new=((3, ChatMessageUser(content="And Bergen?")),),
            tools=("weather",),
            tool_choice=ToolFunction(name="weather"),
        ),
        escalations=(Escalated("escalates", "It names a city."),),
        choices=("approve", "reject"),
        closes=90.5,
        asked=30.5,
        answer=HumanAnswer("modify", "Elsewhere.", modified=call),
    )
    question.review.decision = "modify"
    assert not [
        field.name
        for field in dataclasses.fields(Question)
        if getattr(question, field.name) in (None, "", ())
    ]

    written = write_question(question)
    read = read_question(written, question.review)

    assert read == question
    assert write_question(read) == written
    # its record is the try's, and is written with the try
    assert "review" not in json.loads(written)


def test_a_receipt_read_back_from_json_is_the_one_written() -> None:
    for receipt in (
        Receipt("eval_789", _SAMPLE, "approve", "Looks fine."),
        Receipt("eval_789", _SAMPLE, "reject", None),
    ):
        assert read_receipt(write_receipt(receipt)) == receipt


@pytest.mark.anyio
async def test_a_conversation_is_written_with_each_message_once() -> None:
    # four requests, each of which sent the first result again
    (conversation,) = await _conversations("a result judged")

    written = write_conversation(conversation)

    assert written.count(b"Sunny, day 0.") == 1


class _Flagged(BaseModel):
    call: str
    at: datetime
    score: float


class _Tally(StoreModel):
    # what a monitor might keep between steps
    seen: int = 0
    flagged: list[_Flagged] = Field(default_factory=list[_Flagged])
    tools: set[str] = Field(default_factory=set[str])
    last: _Flagged | None = None


def test_a_store_read_back_from_json_gives_a_monitor_the_state_it_kept() -> None:
    store = Store()
    # as `context.store_as()` gives a monitor its state, under its path
    kept = _Tally(store=store, instance="suspicion/tally")
    flagged = _Flagged(
        call="c1", at=datetime(2026, 12, 30, tzinfo=timezone.utc), score=0.9
    )
    kept.seen, kept.flagged, kept.tools, kept.last = 3, [flagged], {"bash"}, flagged

    written = write_store(store)
    read = read_store(written)

    assert write_store(read) == written
    again = _Tally(store=read, instance="suspicion/tally")
    assert (again.seen, again.flagged, again.tools, again.last) == (
        3,
        [flagged],
        {"bash"},
        flagged,
    )


def test_a_store_that_holds_what_json_cannot_is_not_written_and_names_the_key() -> None:
    store = Store()
    store.set("suspicion/tally:_Tally:seen", 3)
    store.set("suspicion/tally:_Tally:lock", threading.Lock())

    with pytest.raises(UnsavableError, match="suspicion/tally:_Tally:lock") as raised:
        write_store(store)

    assert raised.value.key == "suspicion/tally:_Tally:lock"
