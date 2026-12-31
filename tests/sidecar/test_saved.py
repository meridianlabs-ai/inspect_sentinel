import dataclasses
import json
import threading
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import pytest
from inspect_ai.model import ModelUsage
from inspect_ai.util import Store, StoreModel
from pydantic import BaseModel, Field

from inspect_sentinel import human, sequential
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, Reply, Request
from inspect_sentinel.sidecar._host import ModelUsed
from inspect_sentinel.sidecar._registration import SampleFacts, TaskRegistration
from inspect_sentinel.sidecar._review import Review
from inspect_sentinel.sidecar._saved import (
    UnsavableError,
    read_conversation,
    read_run,
    read_store,
    write_conversation,
    write_run,
    write_store,
)
from inspect_sentinel.sidecar._state import (
    Conversation,
    MemoryState,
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

    async def run(self, key: str) -> Run:
        if key not in self.keys:
            self.keys.append(key)
        return await super().run(key)


def _from_eval(id: str, irid: str, then: list[dict[str, Any]] | None = None) -> Request:
    # a request of the sample, as an eval sends each under an id of its own
    return replace(
        request(id, then=then or ()),
        headers=inspect_headers(irid=irid, sample_uuid=_SAMPLE),
    )


async def _a_call_taken_out(state: _Noting) -> None:
    # a turn of two calls, one of which the sentinel rejects, and the request
    # that follows with the other's result
    handler = await holding(Handler(weather_rule("reject"), state=state))
    await handler.request(request("x", sample=_SAMPLE))
    turn = message(_TEXT, weather("Paris", "toolu_1"), weather("Tokyo", "toolu_2"))
    await handler.reply(reply(turn, id="x"))
    await handler.request(request("y", then=ran("Paris", "Sunny."), sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y"))


async def _a_call_changed(state: _Noting) -> None:
    # a call the sentinel changes, of a sample whose task is registered, and
    # the request that follows with the result of the call that ran
    handler = await holding(Handler(weather_rule("modify"), state=state))
    await handler.register_task("eval_789", _TASK, token=TOKEN)
    await handler.complete_registration("eval_789", "philadelphia", _FACTS)
    await handler.request(request("x", sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, weather("Tokyo")), id="x"))
    await handler.request(request("y", then=ran("Oslo", "Rain."), sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y"))


async def _a_turn_refused_whole(state: _Noting) -> None:
    # a turn whose every call the sentinel rejects, and the request that
    # asks again and is refused again
    handler = await holding(Handler(every_call_rule(), state=state))
    await handler.request(_from_eval("x", "irid-1"))
    await handler.reply(reply(message(_TEXT, weather("Tokyo")), id="x"))
    await handler.request(_from_eval("y", "irid-2"))
    await handler.reply(reply(message(_TEXT, weather("Tokyo", "toolu_2")), id="y"))


async def _a_result_judged(state: _Noting) -> None:
    # a call's result that the sentinel is shown and lets go on, turn after
    # turn
    handler = await holding(Handler(storm_rule(), state=state))
    then: list[dict[str, object]] = []
    for turn in range(3):
        await handler.request(request(f"x{turn}", then=then, sample=_SAMPLE))
        call = weather("Paris", f"toolu_{turn}")
        await handler.reply(reply(message(_TEXT, call), id=f"x{turn}"))
        then = [*then, *ran("Paris", f"Sunny, day {turn}.", f"toolu_{turn}")]
    await handler.request(request("y", then=then, sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y"))


async def _a_sample_a_sentinel_ended(state: _Noting) -> None:
    handler = await holding(Handler(weather_rule("terminate"), state=state))
    await handler.request(_from_eval("x", "irid-1"))
    await handler.reply(reply(message(_TEXT, weather("Tokyo")), id="x"))


async def _an_attempt_its_eval_closed(state: _Noting) -> None:
    # scored for the last time, once its one call had its reply
    handler = await holding(Handler(weather_rule(), state=state))
    await handler.request(_from_eval("x", "irid-1"))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="x"))
    await handler.sample_result(_SAMPLE, "eval_789", close_attempt="attempt_1")


async def _a_sample_its_eval_ended(state: _Noting) -> None:
    handler = await holding(Handler(weather_rule(), state=state))
    await handler.request(_from_eval("x", "irid-1"))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="x"))
    await handler.end_sample(_SAMPLE, "eval_789")


async def _a_run_no_eval_names(state: _Noting) -> None:
    # one reply passed on, and the next ended by the sentinel
    handler = Handler(weather_rule("terminate"), state=state)
    await handler.request(request("x"))
    await handler.reply(reply(message(_TEXT, weather("Paris")), id="x"))
    await handler.request(request("y", then=ran("Paris", "Sunny.")))
    await handler.reply(reply(message(_TEXT, weather("Tokyo", "toolu_2")), id="y"))


@protocol
def _escalates() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.escalate("every weather lookup is checked by a person")

    return decide


async def _a_person_asked(state: _Noting) -> None:
    # a call a person is asked about, and hasn't answered
    asks = sequential([_escalates(), human(stages=["tool_call"])])
    handler = await holding(Handler(asks, state=state))
    async with handler.serving():
        await handler.request(_from_eval("x", "irid-1"))
        await handler.reply(reply(message(_TEXT, weather("Oslo")), id="x"))


async def _a_gemini_call_without_an_id(state: _Noting) -> None:
    # Gemini may make a call without an id, and the sidecar issues one
    handler = Handler(weather_rule(), state=state)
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


_KEPT: dict[str, Callable[[_Noting], Awaitable[None]]] = {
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


def _unfilled(kind: type, kept: list[Any]) -> set[str]:
    # the fields of a dataclass that none of those kept has anything in
    empty = kind()
    return {
        field.name
        for field in dataclasses.fields(kind)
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
