import dataclasses
from collections.abc import Awaitable, Callable

import pytest

from inspect_sentinel.sidecar import Handler
from inspect_sentinel.sidecar._saved import read_conversation, write_conversation
from inspect_sentinel.sidecar._state import Conversation, MemoryState
from tests.sidecar._traffic import (
    every_call_rule,
    holding,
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


async def _a_call_taken_out(state: MemoryState) -> None:
    # a turn of two calls, one of which the sentinel rejects, and the request
    # that follows with the other's result
    handler = await holding(Handler(weather_rule("reject"), state=state))
    await handler.request(request("x", sample=_SAMPLE))
    turn = message(_TEXT, weather("Paris", "toolu_1"), weather("Tokyo", "toolu_2"))
    await handler.reply(reply(turn, id="x"))
    await handler.request(request("y", then=ran("Paris", "Sunny."), sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y"))


async def _a_call_changed(state: MemoryState) -> None:
    # a call the sentinel changes, and the request that follows with the
    # result of the call that ran
    handler = await holding(Handler(weather_rule("modify"), state=state))
    await handler.request(request("x", sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, weather("Tokyo")), id="x"))
    await handler.request(request("y", then=ran("Oslo", "Rain."), sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y"))


async def _a_turn_refused_whole(state: MemoryState) -> None:
    # a turn whose every call the sentinel rejects, and the request that
    # asks again
    handler = await holding(Handler(every_call_rule(), state=state))
    await handler.request(request("x", sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, weather("Tokyo")), id="x"))
    await handler.request(request("y", sample=_SAMPLE))
    await handler.reply(reply(message(_TEXT, stop_reason="end_turn"), id="y"))


async def _a_result_judged(state: MemoryState) -> None:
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


_KEPT: dict[str, Callable[[MemoryState], Awaitable[None]]] = {
    "a call taken out": _a_call_taken_out,
    "a call changed": _a_call_changed,
    "a turn refused whole": _a_turn_refused_whole,
    "a result judged": _a_result_judged,
}
"""Traffic that leaves a conversation holding each kind of thing one keeps."""


async def _conversations(kept: str) -> list[Conversation]:
    state = MemoryState()
    await _KEPT[kept](state)
    run = await state.peek_run(f"sample:{_SAMPLE}")
    assert run is not None and run.conversations
    return list(run.conversations.values())


@pytest.mark.anyio
@pytest.mark.parametrize("kept", list(_KEPT))
async def test_a_conversation_read_back_from_json_is_the_one_written(kept: str) -> None:
    for conversation in await _conversations(kept):
        written = write_conversation(conversation)

        read = read_conversation(written)

        assert read == conversation
        assert write_conversation(read) == written


@pytest.mark.anyio
async def test_every_field_of_a_conversation_is_written_with_something_in_it() -> None:
    # A field no traffic above leaves anything in would be read back equal
    # whatever became of it. The two exempt are counts the pool keeps of its
    # own checks, which are whole numbers.
    empty = Conversation()
    filled: set[str] = set()
    for kept in _KEPT:
        for conversation in await _conversations(kept):
            filled |= {
                field.name
                for field in dataclasses.fields(Conversation)
                if getattr(conversation, field.name) != getattr(empty, field.name)
            }

    assert {field.name for field in dataclasses.fields(Conversation)} - filled <= {
        "pool_checked",
        "calls_dropped",
    }


@pytest.mark.anyio
async def test_a_conversation_is_written_with_each_message_once() -> None:
    # four requests, each of which sent the first result again
    (conversation,) = await _conversations("a result judged")

    written = write_conversation(conversation)

    assert written.count(b"Sunny, day 0.") == 1
