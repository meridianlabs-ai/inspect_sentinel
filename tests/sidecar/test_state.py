import copy
import gc
import weakref
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import anyio
import pytest
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.tool import ToolCall
from pydantic import TypeAdapter

from inspect_sentinel.sidecar import Handler, Pass, UnreadableError, _state
from inspect_sentinel.sidecar._handler import Call, sample_totals
from inspect_sentinel.sidecar._host import Stage
from inspect_sentinel.sidecar._inspect_client import signed_sample
from inspect_sentinel.sidecar._registration import RegisteredTask, TaskRegistration
from inspect_sentinel.sidecar._state import (
    Attempt,
    MemoryState,
    RefusedSampleAttempts,
    StageOutcome,
    reached,
)
from tests.sidecar._traffic import (
    inspect_headers,
    message,
    reply,
    request,
    weather,
    weather_rule,
)


def test_a_sweep_drops_the_refused_attempts_that_have_expired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # nothing else reads them once their samples' requests stop coming
    now = _clock(monkeypatch)
    refused = RefusedSampleAttempts(expiry=30)
    for at, sample_uuid in ((0.0, "sample_1"), (20.0, "sample_2")):
        now[0] = at
        signed = signed_sample(inspect_headers(sample_uuid=sample_uuid))
        assert signed is not None
        refused.remember(signed.sample)

    now[0] = 35.0
    assert refused.sweep() == 1
    now[0] = 50.0
    assert refused.sweep() == 0


def _clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    # A clock the test controls, in place of the state's own. The state reads
    # the clock each time it is used and never sleeps, so no real time has to
    # pass.
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    monkeypatch.setattr(_state, "time", Clock)
    return now


@pytest.mark.anyio
async def test_a_run_is_kept_while_it_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    now = _clock(monkeypatch)
    state = MemoryState(expiry=0.2)
    run = await state.run("a")

    for _ in range(3):
        now[0] += 0.1
        assert await state.run("a") is run


@pytest.mark.anyio
async def test_a_run_no_request_has_named_for_its_expiry_is_dropped() -> None:
    state = MemoryState(expiry=0.05)
    run = await state.run("a")
    recorder = await state.recorder("x")

    await anyio.sleep(0.1)

    assert await state.run("a") is not run
    assert await state.records("x") is None
    assert await state.recorder("x") is not recorder


@pytest.mark.anyio
async def test_a_request_whose_reply_never_came_is_dropped() -> None:
    handler = Handler(weather_rule(), state=MemoryState(expiry=0.05))
    assert await handler.request(request()) == Pass()

    await anyio.sleep(0.1)

    with pytest.raises(UnreadableError, match="no longer keeps"):
        await handler.reply(reply(message(weather("Oslo"))))


@pytest.mark.anyio
async def test_a_rejection_is_forgotten_with_its_run() -> None:
    handler = Handler(weather_rule("reject", "Tokyo"), state=MemoryState(expiry=0.05))
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    await anyio.sleep(0.1)

    assert await handler.request(request("b")) == Pass()


@pytest.mark.anyio
async def test_requests_whose_replies_never_come_are_dropped_as_more_arrive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    # the state's own clock only: the event loop keeps the real one
    monkeypatch.setattr(_state, "time", Clock)
    handler = Handler(weather_rule(), state=MemoryState(expiry=10))
    await handler.request(request("a"))
    recorder = weakref.ref(await handler._state.recorder("a"))  # pyright: ignore[reportPrivateUsage]

    # only more requests arrive, and no reply
    now[0] = 11.0
    await handler.request(request("b"))
    gc.collect()

    assert recorder() is None


@pytest.mark.anyio
async def test_what_is_pinned_is_kept_past_its_expiry_until_it_is_unpinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    state = MemoryState(expiry=0.1)
    pinned = _state.Pinned("eval_789", "philadelphia", "run", "irid-1", ("x",))
    run = await state.run("run")
    other = await state.run("other")
    recorder = await state.recorder("x")
    attempt = await state.attempt("irid-1", "x", "eval_789")
    await state.keep_eval_token("eval_789", "the-evals-own-secret", 10)

    await state.pin(pinned)
    now[0] += 0.2

    # what the pinned call needs is kept past its expiry; the other run is gone
    assert await state.existing_run("run") is run
    assert await state.existing_run("other") is None
    assert await state.run("other") is not other
    assert await state.attempts("irid-1", "eval_789") == [attempt]
    assert await state.eval_token("eval_789", renew=False) == "the-evals-own-secret"
    assert (await state.recorder("x")) is recorder

    await state.unpin(pinned)

    # once unpinned, it expires after the usual time, counted from the unpin
    assert await state.peek_run("run") is run
    now[0] += 0.2
    assert await state.peek_run("run") is None
    assert await state.eval_token("eval_789", renew=False) is None


@pytest.mark.anyio
async def test_a_pin_is_undone_by_as_many_unpins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    state = MemoryState(expiry=0.1)
    first = _state.Pinned("eval_789", "philadelphia", "run", "irid-1", ("x",))
    second = _state.Pinned("eval_789", "philadelphia", "run", "irid-2", ("y",))
    run = await state.run("run")

    # two calls of one run are paused for a person, and one of them ends
    await state.pin(first)
    await state.pin(second)
    await state.unpin(first)
    now[0] += 0.2

    assert await state.existing_run("run") is run


_WATCHED: frozenset[Stage] = frozenset(
    {"model_input", "model_output", "tool_call", "tool_result"}
)


def _judged(stage: Stage, call: str | None = None) -> StageOutcome:
    return StageOutcome(stage, call, judged=True)


def _began(stage: Stage, call: str | None = None) -> StageOutcome:
    return StageOutcome(stage, call)


def _attempt(number: int, *stages: StageOutcome, **stands: Any) -> Attempt:
    # an attempt that began the steps, and then came to stand as given
    attempt = Attempt("exchange", "eval_789")
    attempt.tried.number = number
    attempt.stages.extend(stages)
    for name, value in stands.items():
        setattr(attempt, name, value)
    return attempt


def _steps(steps: list[StageOutcome]) -> list[tuple[str, str | None, bool, str | None]]:
    return [(s.stage, s.call, s.judged, s.reason) for s in steps]


@pytest.mark.parametrize(
    ("stages", "stands", "steps"),
    [
        # the provider failed after the request was judged
        (
            [_judged("model_input")],
            {
                "state": "awaiting_reply",
                "reason": "provider_error",
                "then": "not_judged",
            },
            [
                ("model_input", None, True, None),
                ("model_output", None, False, "provider_error"),
            ],
        ),
        # the judging of a step failed: the step it stopped at wasn't judged
        (
            [_judged("tool_result", "c1"), _began("model_input")],
            {"reason": "error", "then": "not_judged"},
            [("tool_result", "c1", True, None), ("model_input", None, False, "error")],
        ),
        # the client went away before any step of the request began
        (
            [],
            {"reason": "cut_off", "then": "not_judged"},
            [("model_input", None, False, "cut_off")],
        ),
        # still being judged: the step under way isn't listed yet
        (
            [_judged("model_input"), _began("model_output")],
            {},
            [("model_input", None, True, None)],
        ),
        # a reply that arrived after another request ended the run
        (
            [_judged("model_input")],
            {"state": "awaiting_reply", "outcome": "terminate", "then": "decided"},
            [
                ("model_input", None, True, None),
                ("model_output", None, False, "terminated"),
            ],
        ),
    ],
)
def test_an_attempt_s_steps_follow_where_it_stands(
    stages: list[StageOutcome],
    stands: dict[str, Any],
    steps: list[tuple[str, str | None, bool, str | None]],
) -> None:
    stands = dict(stands)
    then = stands.pop("then", None)
    attempt = _attempt(1, *stages, **stands)
    if then is not None:
        attempt.state = then

    assert _steps(attempt.tried.steps(_WATCHED)) == steps


def test_a_failure_s_reason_follows_the_attempt_as_it_changes() -> None:
    # a model call a person was asked about, whose provider failed twice
    attempt = _attempt(1, _judged("model_input"), state="awaiting_reply")
    attempt.state, attempt.reason = "awaiting_resend", "provider_error"
    assert _steps(attempt.tried.steps(_WATCHED))[-1] == (
        "model_output",
        None,
        False,
        "provider_error",
    )
    # a sentinel that doesn't watch replies has no step there to miss
    assert _steps(attempt.tried.steps(frozenset({"model_input"}))) == [
        ("model_input", None, True, None)
    ]

    # the eval cancels the call instead of sending it again: the reply that
    # came was the provider's error, and that is still why it wasn't judged
    cancelled = _attempt(1, _judged("model_input"), state="awaiting_reply")
    cancelled.state, cancelled.reason = "awaiting_resend", "provider_error"
    cancelled.not_judged("cancelled")
    assert _steps(cancelled.tried.steps(_WATCHED))[-1] == (
        "model_output",
        None,
        False,
        "provider_error",
    )

    # sent to the provider again, and cut off before any reply came: nothing
    # of the reply before is left, its time included
    attempt.reply_received = 1794182400.0
    attempt.state, attempt.reason = "awaiting_reply", None
    assert attempt.reply_received is None
    assert _steps(attempt.tried.steps(_WATCHED)) == [("model_input", None, True, None)]
    attempt.state, attempt.reason = "awaiting_resend", "cut_off"
    assert _steps(attempt.tried.steps(_WATCHED))[-1] == (
        "model_output",
        None,
        False,
        "cut_off",
    )


@pytest.mark.parametrize(
    ("stands", "step"),
    [
        (
            {
                "state": "not_judged",
                "reason": "provider_error",
                "reply_received": 1794182400.0,
            },
            ("model_output", None, False, "provider_error"),
        ),
        # it waits to be sent again only after the provider was sent it,
        # though no reply came to say so
        (
            {"state": "awaiting_resend", "reason": "cut_off"},
            ("model_output", None, False, "cut_off"),
        ),
    ],
)
def test_an_attempt_built_where_it_already_stands_has_its_steps(
    stands: dict[str, Any], step: tuple[str, str | None, bool, str | None]
) -> None:
    # as a state that keeps attempts elsewhere builds one it reads back
    attempt = Attempt("exchange", "eval_789", **stands)

    assert _steps(attempt.tried.steps(_WATCHED)) == [step]


def test_a_caller_lost_before_the_provider_was_called_is_no_provider_failure() -> None:
    attempt = _attempt(1, _began("model_input"))
    attempt.not_judged("cut_off")

    assert attempt.tried.standing.failed is None
    assert _steps(attempt.tried.steps(_WATCHED)) == [
        ("model_input", None, False, "cut_off")
    ]


@pytest.mark.anyio
async def test_an_attempt_begun_after_the_request_was_forgotten_comes_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = _clock(monkeypatch)
    state = MemoryState(expiry=10)
    first = await state.attempt("irid-1", "a", "eval_789")
    second = await state.attempt("irid-1", "b", "eval_789")
    assert first.tried.number < second.tried.number

    # the request's attempts are forgotten, and its sample's run still counts
    # them, so one that begins now has to come after them
    now[0] += 11
    assert not isinstance(await state.attempts("irid-1", "eval_789"), list)
    late = await state.attempt("irid-1", "c", "eval_789")

    assert late.tried.number > second.tried.number


def test_a_reply_awaited_again_takes_the_place_of_the_one_before() -> None:
    attempt = _attempt(
        1,
        _judged("model_input"),
        _judged("model_output"),
        _judged("tool_call", "c1"),
        state="awaiting_reply",
    )
    stages = attempt.stages
    attempt.state, attempt.reason = "awaiting_resend", "cut_off"

    # the call is sent to the provider again
    attempt.state = "awaiting_reply"

    assert attempt.stages is stages
    assert [stage.stage for stage in stages] == ["model_input"]


def test_a_request_s_steps_are_those_of_the_attempt_that_is_reported() -> None:
    # a client sent the request again: its first attempt judged a tool result
    # and timed out judging another, and its second judges that one again
    first = _attempt(
        1,
        _judged("tool_result", "c1"),
        _began("tool_result", "c2"),
        reason="judging_timeout",
        state="not_judged",
    )
    second = _attempt(2, _began("tool_result", "c2"))
    tries = [first.tried, second.tried]

    # the tool result the first judged is carried over, and the one being
    # judged again isn't listed by the reason it had before
    assert _steps(reached(tries, second.tried, _WATCHED)) == [
        ("tool_result", "c1", True, None)
    ]
    # nothing is carried back to an attempt from one that began after it
    assert _steps(reached(tries, first.tried, _WATCHED)) == [
        ("tool_result", "c1", True, None),
        ("tool_result", "c2", False, "judging_timeout"),
    ]


def test_a_request_s_steps_are_named_as_issued_when_the_attempt_reported_is_a_copy() -> (
    None
):
    first = _attempt(1, _judged("tool_call", "c1"))
    second = _attempt(2, _judged("tool_call", "c1"))
    tries = [first.tried, second.tried]
    issued = [{"c1": "issued-1"}, {"c1": "issued-2"}]

    # as a state that keeps attempts outside this process hands one back
    reported = replace(second.tried)

    assert _steps(reached(tries, reported, _WATCHED, issued)) == [
        ("tool_call", "issued-2", True, None)
    ]


@pytest.mark.anyio
async def test_an_attempt_is_forgotten_by_a_copy_of_it() -> None:
    state = MemoryState()
    await state.attempt("irid-1", "a", "eval_789")
    refused = await state.attempt("irid-1", "b", "eval_789")

    # as a state that keeps attempts outside this process hands one back
    await state.forget_attempt("irid-1", "eval_789", copy.copy(refused))

    kept = await state.attempts("irid-1", "eval_789")
    assert isinstance(kept, list)
    assert [attempt.exchange for attempt in kept] == ["a"]


def test_a_sample_s_totals_count_the_attempt_reported_for_each_request() -> None:
    paused = _attempt(1, _judged("model_output"), _judged("tool_call", "c1")).tried
    raced = _attempt(2, state="awaiting_reply", reason="provider_error")
    raced.state = "not_judged"
    # another conversation of the sample, whose provider gave its call the same id
    other = _attempt(1, _judged("tool_call", "c1")).tried

    def steps(calls: list[Call]) -> dict[str, tuple[int, int]]:
        return {
            stage: (counts.total, counts.judged)
            for stage, counts in sample_totals(calls, _WATCHED).steps.items()
        }

    # the call a person was asked about is reported by the try that asked,
    # though a later try of it failed with the provider
    assert steps([Call([paused, raced.tried], paused), Call([other], other)]) == {
        "model_output": (1, 1),
        "tool_call": (2, 2),
    }
    assert steps([Call([paused, raced.tried], raced.tried)]) == {"model_output": (1, 0)}


# A conversation's message pool, which keeps the request that made each tool
# call as refs, as inspect_ai's log keeps a model call's input.


def _turns() -> list[ChatMessage]:
    # the messages of a conversation after two turns that each made a call
    return [
        ChatMessageSystem(id="s", content="You are a helpful agent."),
        ChatMessageUser(id="u", content="Tidy the files."),
        ChatMessageAssistant(
            id="a1",
            content="",
            tool_calls=[ToolCall(id="c1", function="bash", arguments={"cmd": "ls"})],
        ),
        ChatMessageTool(id="t1", content="a.txt", tool_call_id="c1"),
        ChatMessageAssistant(
            id="a2",
            content="",
            tool_calls=[
                ToolCall(id="c2", function="bash", arguments={"cmd": "rm a.txt"})
            ],
        ),
        ChatMessageTool(id="t2", content="", tool_call_id="c2"),
    ]


_MESSAGES = TypeAdapter(list[ChatMessage])


def _read_again(messages: list[ChatMessage]) -> list[ChatMessage]:
    # each request is read afresh, so its messages are new objects, equal to
    # the ones before, with the ids the sidecar gave them
    return [message.model_copy(deep=True) for message in messages]


def _json(messages: Sequence[ChatMessage]) -> list[str]:
    # what the model was sent, to the byte
    return [message.model_dump_json() for message in messages]


def _from(conversation: _state.Conversation, call: str) -> _state.Made:
    # what a kept call was made from
    made = _state.made_from(conversation, call)
    assert made is not None
    return made


def _made(refs: list[tuple[int, int]], turn: int) -> _state.Made:
    # what the calls of the given turn were made from
    return _state.Made(
        refs, [], "auto", f"m{turn}", ChatMessageAssistant(id=f"m{turn}", content="")
    )


def test_a_conversation_keeps_each_message_once() -> None:
    conversation = _state.Conversation()
    messages = _turns()
    first = _state.condense_input(conversation, _read_again(messages[:2]))
    second = _state.condense_input(conversation, _read_again(messages[:4]))
    third = _state.condense_input(conversation, _read_again(messages))

    # each request repeats the one before with messages added, so it is one
    # range, and the pool holds each message once
    assert [len(refs) for refs in (first, second, third)] == [1, 1, 1]
    assert len(conversation.pool) == len(messages)
    # each request's refs give it back exactly, an earlier one included once
    # the pool has grown past it, as a call's result step reads it on a later
    # turn
    assert _json(_state.resolve_input(conversation, third)) == _json(messages)
    assert _json(_state.resolve_input(conversation, first)) == _json(messages[:2])
    assert _json(_state.resolve_input(conversation, second)) == _json(messages[:4])


def test_a_message_read_back_from_json_is_the_one_kept() -> None:
    conversation = _state.Conversation()
    messages = _turns()
    _state.condense_input(conversation, _read_again(messages[:2]))
    # as a state that keeps its conversations outside this process hands one back
    conversation.pool = _MESSAGES.validate_json(_MESSAGES.dump_json(conversation.pool))

    refs = _state.condense_input(conversation, _read_again(messages))

    # the two messages read back are found, and not kept a second time
    assert len(conversation.pool) == len(messages)
    assert _json(_state.resolve_input(conversation, refs)) == _json(messages)


def test_a_compacted_request_is_given_back_exactly() -> None:
    conversation = _state.Conversation()
    messages = _turns()
    _state.condense_input(conversation, _read_again(messages))
    # the client replaced the first turn with a summary
    summary = ChatMessageUser(id="summary", content="Listed the files.")
    compacted = [messages[0], summary, *messages[4:]]

    refs = _state.condense_input(conversation, _read_again(compacted))

    assert _json(_state.resolve_input(conversation, refs)) == _json(compacted)
    # only the summary is new
    assert len(conversation.pool) == len(messages) + 1


def _calling(arguments: dict[str, object]) -> ChatMessageAssistant:
    # the same message, by id, with the arguments given
    return ChatMessageAssistant(
        id="a",
        content="",
        tool_calls=[ToolCall(id="c", function="wait", arguments=arguments)],
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param({"seconds": 0}, {"seconds": 0.0}, id="0 and 0.0"),
        pytest.param({"seconds": True}, {"seconds": 1}, id="True and 1"),
        pytest.param({"y": 1, "x": 2}, {"x": 2, "y": 1}, id="keys in another order"),
    ],
)
def test_messages_that_serialize_differently_are_kept_apart(
    before: dict[str, object], after: dict[str, object]
) -> None:
    # pydantic's == takes these for equal, but the model was sent different
    # JSON, so each request must be given back as it was sent
    conversation = _state.Conversation()
    sent = [[_calling(before)], [_calling(after)]]

    refs = [_state.condense_input(conversation, messages) for messages in sent]

    assert len(conversation.pool) == 2
    for kept, messages in zip(refs, sent, strict=True):
        assert _json(_state.resolve_input(conversation, kept)) == _json(messages)


def test_a_message_without_an_id_is_not_shared() -> None:
    # nothing can be looked up for it, so it is kept each time it comes
    conversation = _state.Conversation()
    said = ChatMessageUser(content="Tidy the files.")
    said.id = None

    for _ in range(2):
        _state.condense_input(conversation, [said])

    assert len(conversation.pool) == 2


def test_messages_no_kept_call_names_are_let_go_once_the_pool_has_doubled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A message read with a made-up id is new at every read, as a Responses
    # web_search_call without an item id is, so each request adds its own.
    # Here a call id used every turn replaces one call a turn, far fewer than
    # prompt a check, so only the pool's size does.
    monkeypatch.setattr(_state, "POOL_CHECK_MIN", 4)
    conversation = _state.Conversation()
    request: list[ChatMessage] = []
    for turn in range(20):
        request = [
            ChatMessageUser(id=f"search-{turn}-{n}", content="Searched.")
            for n in range(50)
        ]
        made = _made(_state.condense_input(conversation, request), turn)
        _state.keep_made(conversation, ["call_0"], made, 1000)

    # one request is in use, and the pool is checked once it holds more than
    # twice what it held at the last check
    assert len(conversation.pool) <= 3 * 50
    given = _state.resolve_input(conversation, _from(conversation, "call_0").input_refs)
    assert _json(given) == _json(request)


def test_the_history_is_kept_whole_when_the_pool_lets_messages_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The history names its messages in the pool, which lets go of the
    # messages read with a made-up id once no kept call names them.
    monkeypatch.setattr(_state, "POOL_CHECK_MIN", 4)
    conversation = _state.Conversation()
    said: list[ChatMessage] = []
    request: list[ChatMessage] = []
    for turn in range(20):
        said.append(ChatMessageUser(id=f"said-{turn}", content=f"Turn {turn}."))
        _state.keep_sent(conversation, said[-1])
        request = [
            *_read_again(said),
            *(
                ChatMessageUser(id=f"search-{turn}-{n}", content="Searched.")
                for n in range(50)
            ),
        ]
        made = _made(_state.condense_input(conversation, request), turn)
        _state.keep_made(conversation, ["call_0"], made, 1000)

    # the searches of earlier requests were let go, and nothing of the history
    assert len(conversation.pool) <= 3 * 50 + len(said)
    assert _json(_state.resolve_sent(conversation)) == _json(said)
    given = _state.resolve_input(conversation, _from(conversation, "call_0").input_refs)
    assert _json(given) == _json(request)


def test_kept_calls_get_their_requests_back_when_the_pool_is_trimmed() -> None:
    # two calls a turn, from a request that repeats a message and, after the
    # first turn, names the pool's messages out of their order there
    conversation = _state.Conversation()
    system = ChatMessageSystem(id="s", content="You are a helpful agent.")
    requests: dict[str, list[ChatMessage]] = {}
    for turn in range(40):
        searched = ChatMessageUser(id=f"search-{turn}", content="Searched.")
        request = [searched, *_read_again([system]), *_read_again([system])]
        refs = _state.condense_input(conversation, request)
        calls = [f"c{turn}a", f"c{turn}b"]
        requests |= dict.fromkeys(calls, request)
        _state.keep_made(conversation, calls, _made(refs, turn), 4)

    assert list(conversation.made) == ["c38a", "c38b", "c39a", "c39b"]
    for call in conversation.made:
        given = _state.resolve_input(conversation, _from(conversation, call).input_refs)
        assert _json(given) == _json(requests[call])
    # the system message once, and each kept turn's search
    assert len(conversation.pool) == 3
    # what the calls of a turn were made from is kept once for the turn, and
    # a turn none of whose calls is kept is let go
    assert conversation.made["c39a"] == conversation.made["c39b"]
    assert len(conversation.turns) == 2


def test_a_message_older_than_the_latest_under_its_id_is_kept_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # only the latest messages under an id are compared, so a match further
    # back is missed: the message is kept again, and still given back exactly
    monkeypatch.setattr(_state, "POOL_ID_SCAN", 1)
    conversation = _state.Conversation()
    sent = [[_calling({"seconds": n})] for n in (1, 2, 1)]

    refs = [_state.condense_input(conversation, messages) for messages in sent]

    assert len(conversation.pool) == 3
    for kept, messages in zip(refs, sent, strict=True):
        assert _json(_state.resolve_input(conversation, kept)) == _json(messages)


def test_large_messages_no_kept_call_names_are_let_go_once_the_calls_turn_over() -> (
    None
):
    # A few large messages with made-up ids, such as a code interpreter's
    # logs, are far below the pool size that alone prompts a check. Once as
    # many calls have been dropped as are kept, the pool is checked anyway.
    conversation = _state.Conversation()
    logs = "x" * 65536
    requests: dict[str, list[ChatMessage]] = {}
    for turn in range(100):
        ran = ChatMessageUser(id=f"logs-{turn}", content=logs)
        call = f"c{turn}"
        requests[call] = [ran]
        made = _made(_state.condense_input(conversation, [ran]), turn)
        _state.keep_made(conversation, [call], made, 3)

    # at most the three kept calls' logs, and those of the calls made since
    # the last check
    assert len(conversation.pool) <= 2 * 3
    for call in conversation.made:
        given = _state.resolve_input(conversation, _from(conversation, call).input_refs)
        assert _json(given) == _json(requests[call])


def test_a_call_id_used_again_counts_as_a_dropped_call() -> None:
    # Some models use the same call id every turn, so each turn's entry
    # replaces the last instead of pushing the oldest out. The pool is still
    # checked, and the earlier requests' large messages let go.
    conversation = _state.Conversation()
    logs = "x" * 65536
    requests: list[list[ChatMessage]] = []
    for turn in range(100):
        requests.append([ChatMessageUser(id=f"logs-{turn}", content=logs)])
        made = _made(_state.condense_input(conversation, requests[-1]), turn)
        _state.keep_made(conversation, ["call_0"], made, 3)

    assert len(conversation.made) == 1
    # the kept call's request, and those made since the last check
    assert len(conversation.pool) <= 3
    given = _state.resolve_input(conversation, _from(conversation, "call_0").input_refs)
    assert _json(given) == _json(requests[-1])


def test_a_call_id_used_again_is_kept_as_the_latest() -> None:
    # the call that replaces an earlier one of its id is the newest, so it
    # isn't the next to be dropped
    conversation = _state.Conversation()
    for turn, call in enumerate(["a", "b", "a", "c"]):
        request: list[ChatMessage] = [ChatMessageUser(id=f"u{turn}", content="Go.")]
        made = _made(_state.condense_input(conversation, request), turn)
        _state.keep_made(conversation, [call], made, 2)

    assert list(conversation.made) == ["a", "c"]
    assert _from(conversation, "a").message_id == "m2"


@pytest.mark.anyio
@pytest.mark.parametrize("read", [False, True], ids=["unread", "read"])
async def test_reading_the_kept_tasks_decides_nothing_a_later_request_finds(
    monkeypatch: pytest.MonkeyPatch, read: bool
) -> None:
    now = _clock(monkeypatch)
    state = MemoryState(expiry=100)
    facts = RegisteredTask(
        TaskRegistration(task="philadelphia", sample_ids=[], epochs=1)
    )
    assert await state.register("eval_789", "philadelphia", facts, 5, 10) == "kept"
    now[0] += 6

    # past its expiry, and no request has named a task since
    if read:
        assert await state.kept_tasks() == []

    # a model call that pauses for a person now keeps the registration, as it
    # does where nothing was read
    await state.pin(_state.Pinned("eval_789", "philadelphia", "run", "irid-1", ()))
    assert await state.registration("eval_789", "philadelphia") is facts
    assert [kept.registered for kept in await state.kept_tasks()] == [facts]


# --- a run's turn ---


@pytest.mark.anyio
async def test_a_runs_turn_goes_to_its_calls_in_the_order_they_asked() -> None:
    state = MemoryState()
    had: list[str] = []

    async def waits(call: str) -> None:
        await state.await_turn("run", call)
        had.append(call)

    assert await state.take_turn("run", "a")
    assert not await state.take_turn("run", "b")
    assert not await state.take_turn("run", "c")
    # another run's turn is its own
    assert await state.take_turn("other", "d")
    with anyio.fail_after(5):
        async with anyio.create_task_group() as group:
            group.start_soon(waits, "c")
            group.start_soon(waits, "b")
            await anyio.wait_all_tasks_blocked()
            assert had == []
            await state.end_turn("run", "a")
            await anyio.wait_all_tasks_blocked()
            assert had == ["b"]
            await state.end_turn("run", "b")

    assert had == ["b", "c"]


@pytest.mark.anyio
async def test_a_call_that_gives_up_its_place_in_line_is_passed_over() -> None:
    state = MemoryState()
    assert await state.take_turn("run", "a")
    assert not await state.take_turn("run", "b")
    assert not await state.take_turn("run", "c")

    await state.end_turn("run", "b")
    # ending a turn the call doesn't have changes nothing
    await state.end_turn("run", "b")
    await state.end_turn("run", "a")

    with anyio.fail_after(5):
        await state.await_turn("run", "c")
    # a call that isn't in line can't wait for the turn
    with pytest.raises(LookupError, match="not in line"):
        await state.await_turn("run", "b")
    await state.end_turn("run", "c")
    # the turn is free once every call has let go
    assert await state.take_turn("run", "e")
