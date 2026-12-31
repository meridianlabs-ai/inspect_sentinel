import json
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, cast

import anyio
import pytest
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    messages_to_openai,
    messages_to_openai_responses,
)
from inspect_ai.model._openai import fill_empty_assistant_content
from inspect_ai.model._providers._litellm_proxy_caching import (  # pyright: ignore[reportMissingTypeStubs]
    with_cache_breakpoints,
)
from inspect_ai.model._providers._litellm_proxy_reasoning import (  # pyright: ignore[reportMissingTypeStubs]
    litellm_messages_to_openai,
)
from inspect_ai.tool import ToolCallError
from inspect_ai.util import StoreModel

from inspect_sentinel import _times
from inspect_sentinel._context import Context, InspectSample, ProxyContext
from inspect_sentinel._decorators import protocol
from inspect_sentinel._protocols import concurrent
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import (
    AfterGenerate,
    AfterToolCall,
    BeforeGenerate,
    BeforeToolCall,
    Step,
)
from inspect_sentinel._types import Protocol, ProtocolGroup
from inspect_sentinel.sidecar import (
    Handler,
    Pass,
    Refuse,
    Replace,
    Reply,
    Request,
    UnreadableError,
    _handler,
    _sign,
    _state,
    read_reply,
)
from inspect_sentinel.sidecar._handler import _ENDED, RequestResult
from inspect_sentinel.sidecar._host import ListRecorder, SidecarHost
from inspect_sentinel.sidecar._inspect_client import judgment, withheld_turn
from inspect_sentinel.sidecar._state import MemoryState
from tests.sidecar._traffic import (
    JSON,
    SAMPLE,
    STREAM,
    anthropic_recorded,
    every_call_rule,
    holding,
    inspect_headers,
    message,
    openai_recorded,
    openai_request,
    ran,
    reply,
    request,
    storm_rule,
    weather,
    weather_rule,
)


def _from_inspect(asked: Request, irid: str | None = None, **changes: Any) -> Request:
    headers = inspect_headers(**({"irid": irid} if irid else {}), **changes)
    return replace(asked, headers=headers)


async def _not_judged(handler: Handler, irid: str) -> tuple[str, str | None, bool]:
    # what `request_result` says of a request: its state, why it wasn't
    # judged, and whether it has a judgment
    found = await handler.request_result(irid, "eval_789")
    assert not isinstance(found, str)
    latest = found.latest
    return (
        latest.state,
        latest.reason,
        latest.judged is not None and latest.outcome is not None,
    )


# each calls get_weather for Paris, then Tokyo, then Lima
_EXCHANGES = [
    "anthropic",
    "anthropic stream",
    *(
        f"openai {name}"
        for name in (
            "chat",
            "chat stream",
            "responses",
            "responses stream",
        )
    ),
]


def _exchange(name: str, id: str = "x") -> tuple[Request, Reply]:
    if name.startswith("anthropic"):
        # each request asks for its reply in the mode the reply comes in
        if name.endswith("stream"):
            asked = request(id, stream=True)
            content_type, body = STREAM, anthropic_recorded("parallel-tool-calls")
        else:
            asked = request(id)
            content_type, body = (
                JSON,
                message(
                    weather("Paris", "toolu_1"),
                    weather("Tokyo", "toolu_2"),
                    weather("Lima", "toolu_3"),
                ),
            )
        return _from_inspect(asked), reply(body, id=id, content_type=content_type)
    recorded = name.removeprefix("openai ")
    content_type, body = openai_recorded(recorded)
    asked = Request(
        id=id,
        provider="openai",
        model="gpt-test",
        user="user-1",
        body=json.dumps(
            openai_request(recorded.split()[0], stream=recorded.endswith("stream"))
        ).encode(),
        headers=inspect_headers(),
    )
    answered = Reply(
        id=id,
        provider="openai",
        model="gpt-test",
        user="user-1",
        status=200,
        content_type=content_type,
        body=body,
    )
    return asked, answered


async def _judgments(
    handler: Handler, irid: str = "request_456"
) -> list[dict[str, Any]]:
    # what an eval is told of each attempt at the request, as `request_result`
    # writes the latest's
    attempts = await handler._state.attempts(irid, "eval_789")  # pyright: ignore[reportPrivateUsage]
    assert isinstance(attempts, list)
    return [
        judgment(
            attempt.judged,
            attempt.outcome,
            trimmed=not handler.eval_results,
            issued=attempt.issued,
        ).model_dump(mode="json", exclude_none=True)
        for attempt in attempts
        if attempt.judged is not None and attempt.outcome is not None
    ]


async def _judged(handler: Handler) -> dict[str, Any]:
    # what an eval is told of the latest attempt
    return (await _judgments(handler))[-1]


async def _issued(handler: Handler, irid: str = "request_456") -> dict[str, str]:
    # the id the eval holds each call under, where the sidecar issued one in
    # the latest attempt at the request, by the model's own id
    attempts = await handler._state.attempts(irid, "eval_789")  # pyright: ignore[reportPrivateUsage]
    assert isinstance(attempts, list)
    return dict(attempts[-1].issued)


def _under(issued: Mapping[str, str], entries: Any) -> Any:
    # entries as an eval holds them: each call the sidecar issued an id for,
    # and its result, under that id
    text = json.dumps(entries)
    for own, handed in issued.items():
        text = text.replace(json.dumps(own), json.dumps(handed))
    return json.loads(text)


def _stages(field: dict[str, Any]) -> list[tuple[str, str]]:
    return [(step["stage"], step["decision"]["action"]) for step in field["steps"]]


@pytest.mark.anyio
@pytest.mark.parametrize("name", _EXCHANGES)
async def test_a_reply_that_goes_on_is_judged_at_every_step(
    name: str,
) -> None:
    handler = await holding(Handler(weather_rule("reject", "Cairo")))
    asked, answered = _exchange(name)
    assert await handler.request(asked) == Pass()

    answer = await handler.reply(answered)

    # handed on as the provider sent it, as to any client
    assert answer == Pass()
    field = await _judged(handler)
    assert (field["version"], field["outcome"]) == (1, "proceed")
    assert "withheld" not in field
    assert _stages(field) == [
        ("tool_call", "proceed"),
        ("tool_call", "proceed"),
        ("tool_call", "proceed"),
    ]
    calls = (
        await read_reply(answered.provider, answered.content_type, answered.body)
    ).message.tool_calls or []
    assert [step.get("call") for step in field["steps"]] == [
        *(call.id for call in calls),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("name", _EXCHANGES)
async def test_a_refused_turn_is_told_redacted_with_what_was_recorded(
    name: str,
) -> None:
    asked, answered = _exchange(name)
    output = await read_reply(answered.provider, answered.content_type, answered.body)
    calls = output.message.tool_calls or []
    # the recorded streams name the cities in more than one way
    cities = [call.arguments["location"] for call in calls]
    handler = await holding(Handler(every_call_rule()))
    await handler.request(asked)

    answer = await handler.reply(answered)

    assert isinstance(answer, Refuse)
    field = await _judged(handler)
    assert field["outcome"] == "reject"
    assert _stages(field) == [("tool_call", "reject")] * 3
    # the whole turn is withheld, every call in it, with what the model is told
    # of each when the sidecar adds it to the next request; each call was
    # rejected, so none of their arguments reaches the eval
    withheld = field["withheld"]
    # the eval holds each call under an id the sidecar issued for it, not the
    # model's own, and is told of the call by that id throughout
    issued = await _issued(handler)
    assert list(issued) == [call.id for call in calls]
    assert len(set(issued.values()) - set(issued)) == len(calls)
    assert [
        (call["id"], call["function"], call["arguments"])
        for call in withheld["message"]["tool_calls"]
    ] == [(issued[call.id], "get_weather", {}) for call in calls]
    assert withheld["redacted"] == [issued[call.id] for call in calls]
    assert withheld["message"]["role"] == "assistant"
    assert withheld["results"] == {
        issued[call.id]: f"{city} is not allowed."
        for call, city in zip(calls, cities, strict=True)
    }
    rejected = field["steps"][1]
    assert rejected["call"] == issued[calls[1].id]
    assert rejected["decision"] == {
        "action": "reject",
        "explanation": f"lookup of {cities[1]}",
        "message": f"{cities[1]} is not allowed.",
    }
    assert [
        (record["kind"], record["path"], record["name"], record["call"])
        for record in rejected["recorded"]
    ] == [("record", "", "every_call_rule", rejected["call"])]
    assert rejected["recorded"][0]["report"] == rejected["decision"]
    # no step carries a call as the model proposed it
    assert all("original" not in step for step in field["steps"])
    # what the provider billed for the reply, which the refusal can't carry
    assert output.usage is not None
    assert field["usage"] == output.usage.model_dump(mode="json", exclude_none=True)


@pytest.mark.anyio
@pytest.mark.parametrize("name", _EXCHANGES)
async def test_a_turn_with_a_call_taken_out_is_told_with_the_call_redacted(
    name: str,
) -> None:
    asked, answered = _exchange(name)
    output = await read_reply(answered.provider, answered.content_type, answered.body)
    calls = output.message.tool_calls or []
    city = calls[1].arguments["location"]
    handler = await holding(Handler(weather_rule("reject", city)))
    await handler.request(asked)

    answer = await handler.reply(answered)

    # the turn goes on without the rejected call
    assert isinstance(answer, Replace)
    handed = await read_reply(answered.provider, answered.content_type, answer.body)
    assert [call.id for call in handed.message.tool_calls or []] == [
        calls[0].id,
        calls[2].id,
    ]
    field = await _judged(handler)
    assert field["outcome"] == "proceed"
    assert _stages(field) == [
        ("tool_call", "proceed"),
        ("tool_call", "reject"),
        ("tool_call", "proceed"),
    ]
    assert "original" not in field["steps"][1]
    # the turn for the eval to put back what was taken out, which it holds
    # without the call's arguments
    proposed = field["proposed"]
    assert [
        (call["id"], call["arguments"]) for call in proposed["message"]["tool_calls"]
    ] == [
        (calls[0].id, calls[0].arguments),
        (calls[1].id, {}),
        (calls[2].id, calls[2].arguments),
    ]
    assert proposed["redacted"] == [calls[1].id]
    assert proposed["results"] == {calls[1].id: f"{city} is not allowed."}
    assert "withheld" not in field
    # the reply that goes on carries its own usage
    assert "usage" not in field


@pytest.mark.anyio
async def test_a_run_ended_at_a_call_is_the_last_step() -> None:
    handler = await holding(Handler(weather_rule("terminate", "Tokyo")))
    asked, answered = _exchange("anthropic")
    await handler.request(asked)

    answer = await handler.reply(answered)

    assert isinstance(answer, Refuse)
    field = await _judged(handler)
    assert field["outcome"] == "terminate"
    assert _stages(field)[-1] == ("tool_call", "terminate")
    # the turn the run ended at, which the client records; none of it ran,
    # and the call it ended at is redacted
    withheld = field["withheld"]
    assert [
        (call["id"], call["arguments"]) for call in withheld["message"]["tool_calls"]
    ] == [
        ("toolu_1", {"location": "Paris"}),
        ("toolu_2", {}),
        ("toolu_3", {"location": "Lima"}),
    ]
    assert withheld["redacted"] == ["toolu_2"]
    assert set(withheld["results"].values()) == {_ENDED}
    output = await read_reply(answered.provider, answered.content_type, answered.body)
    assert output.usage is not None
    assert field["usage"]["input_tokens"] == output.usage.input_tokens


@protocol
def acts_on_paris_and_ends_at_tokyo(action: str = "reject") -> Protocol:
    """Reject or change a lookup of Paris, end the run at one of Tokyo, and let the rest go."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        city = step.call.arguments.get("location")
        if city == "Tokyo":
            return Decision.terminate("a lookup of Tokyo")
        if city != "Paris":
            return Decision.proceed()
        if action == "reject":
            return Decision.reject("a lookup of Paris", message="Paris is not allowed.")
        changed = replace(step.call, arguments={"location": "Oslo"})
        return Decision(action="modify", modified=changed)

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("action", ["reject", "modify"])
async def test_a_run_ended_at_a_call_redacts_the_calls_decided_before_it(
    action: str,
) -> None:
    handler = await holding(Handler(acts_on_paris_and_ends_at_tokyo(action)))
    asked, answered = _exchange("anthropic")
    await handler.request(asked)

    answer = await handler.reply(answered)

    assert isinstance(answer, Refuse)
    field = await _judged(handler)
    assert field["outcome"] == "terminate"
    # judging stopped at the call the run ended at: the third was never judged
    assert _stages(field) == [("tool_call", action), ("tool_call", "terminate")]
    # none of the turn ran, so the call decided before the end is redacted
    # too, whether rejected or changed, and the call never judged keeps its
    # arguments
    withheld = field["withheld"]
    assert [
        (call["id"], call["arguments"]) for call in withheld["message"]["tool_calls"]
    ] == [
        ("toolu_1", {}),
        ("toolu_2", {}),
        ("toolu_3", {"location": "Lima"}),
    ]
    assert withheld["redacted"] == ["toolu_1", "toolu_2"]
    assert set(withheld["results"].values()) == {_ENDED}


@protocol
def ends_at_the_reply() -> Protocol:
    """End the run at the model's reply."""

    async def decide(
        context: Context, step: AfterGenerate, escalations: Escalations
    ) -> Decision | None:
        return Decision.terminate("the reply")

    return decide


@pytest.mark.anyio
async def test_a_run_ended_at_the_reply_carries_the_turn() -> None:
    handler = await holding(Handler(ends_at_the_reply()))
    asked, answered = _exchange("anthropic")
    await handler.request(asked)

    answer = await handler.reply(answered)

    assert isinstance(answer, Refuse)
    field = await _judged(handler)
    assert field["outcome"] == "terminate"
    assert _stages(field) == [("model_output", "terminate")]
    # the whole turn was judged, so every call in it is redacted
    withheld = field["withheld"]
    assert [call["arguments"] for call in withheld["message"]["tool_calls"]] == [{}] * 3
    assert len(withheld["redacted"]) == 3
    assert set(withheld["results"].values()) == {_ENDED}


@pytest.mark.anyio
async def test_the_rejection_that_ends_the_run_says_the_run_ended() -> None:
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    answers: list[Any] = []
    for id in ("a", "b", "c"):
        await handler.request(_from_inspect(request(id)))
        answers.append(await handler.reply(reply(message(weather("Tokyo")), id=id)))

    judgments = await _judgments(handler)
    assert all(isinstance(answer, Refuse) for answer in answers)
    assert [field["outcome"] for field in judgments] == [
        "reject",
        "reject",
        "terminate",
    ]
    # the step itself was a rejection, the third in a row
    assert _stages(judgments[-1])[-1] == ("tool_call", "reject")


@pytest.mark.anyio
async def test_a_run_ended_at_a_result_is_refused_with_the_result_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at = datetime.fromtimestamp(1000, timezone.utc)
    monkeypatch.setattr(_times, "now", lambda: _times.Instant(at, 0.0))
    handler = await holding(Handler(storm_rule()))
    asked = _from_inspect(request(then=ran("Oslo", "A storm.")))

    answer = await handler.request(asked)

    assert isinstance(answer, Refuse)
    assert await _judged(handler) == {
        "version": 1,
        "outcome": "terminate",
        "steps": [
            {
                "stage": "tool_result",
                "call": "toolu_1",
                "decision": {"action": "terminate", "explanation": "a storm"},
                "recorded": [
                    {
                        "kind": "record",
                        "path": "",
                        "factory": "storm_rule",
                        "name": "storm_rule",
                        "function": "decide",
                        "report": {"action": "terminate", "explanation": "a storm"},
                        "call": "toolu_1",
                        "timestamp": 1000.0,
                        "completed": 1000.0,
                        "working_time": 0.0,
                    }
                ],
            }
        ],
    }


@protocol
def ends_before_the_model() -> ProtocolGroup:
    async def result(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed()

    async def before(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        return Decision.terminate("never")

    return ProtocolGroup(result, before)


@protocol
def watches_every_stage() -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_reply_is_told_with_the_request_steps_before_its_own() -> None:
    handler = await holding(Handler(watches_every_stage()))
    asked, answered = _exchange("anthropic")
    await handler.request(replace(asked, body=request(then=ran("Oslo", "Sunny.")).body))

    answer = await handler.reply(answered)

    assert answer == Pass()
    assert _stages(await _judged(handler)) == [
        ("tool_result", "proceed"),
        ("model_input", "proceed"),
        ("model_output", "proceed"),
        ("tool_call", "proceed"),
        ("tool_call", "proceed"),
        ("tool_call", "proceed"),
    ]


@pytest.mark.anyio
async def test_a_run_ended_before_the_model_is_refused_with_the_request_steps() -> None:
    handler = await holding(Handler(ends_before_the_model()))

    answer = await handler.request(_from_inspect(request(then=ran("Oslo", "Sunny."))))

    assert isinstance(answer, Refuse)
    assert _stages(await _judged(handler)) == [
        ("tool_result", "proceed"),
        ("model_input", "terminate"),
    ]


@pytest.mark.anyio
async def test_a_request_of_an_ended_run_is_refused_with_no_steps() -> None:
    handler = await holding(Handler(storm_rule()))
    await handler.request(_from_inspect(request("a", then=ran("Oslo", "A storm."))))

    answer = await handler.request(_from_inspect(request("b", "Something else")))

    assert isinstance(answer, Refuse)
    # the sample is the run, however its conversations open
    assert (
        answer.message
        == "A sentinel ended this sample at the result of the call to get_weather."
    )
    assert await _judged(handler) == {"version": 1, "outcome": "terminate", "steps": []}


@pytest.mark.anyio
async def test_each_sample_is_a_run_of_its_own() -> None:
    handler = await holding(Handler(storm_rule()))
    await handler.request(_from_inspect(request("a", then=ran("Oslo", "A storm."))))

    # another epoch of the same sample opens the same way
    answer = await handler.request(
        _from_inspect(request("b"), epoch=3, sample_uuid="sample_124")
    )

    assert answer == Pass()


def _turn(location: str, id: str, told: str) -> list[dict[str, Any]]:
    # a rejected Anthropic turn put back in a conversation, as its client may
    return [
        {"role": "assistant", "content": [weather(location, id)]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": id,
                    "content": told,
                    "is_error": True,
                }
            ],
        },
    ]


@pytest.mark.anyio
async def test_a_client_that_put_a_withheld_turn_back_is_not_told_of_it_again() -> None:
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(reply(message(weather("Tokyo", "toolu_9")), id="a"))

    # the eval put the turn back itself, from the field
    held = _under(
        await _issued(handler), _turn("Tokyo", "toolu_9", "Tokyo is not allowed.")
    )
    answer = await handler.request(_from_inspect(request("b", then=held)))

    # sent as the model made it, and not added again
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [("toolu_9", {"location": "Tokyo"})]


@pytest.mark.anyio
async def test_a_client_that_didnt_put_a_withheld_turn_back_is_told_of_it() -> None:
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(reply(message(weather("Tokyo", "toolu_9")), id="a"))

    answer = await handler.request(_from_inspect(request("b")))

    assert isinstance(answer, Replace)
    roles = [entry["role"] for entry in json.loads(answer.body)["messages"]]
    assert roles == ["user", "assistant", "user"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "value",
    [
        "not json",
        json.dumps([SAMPLE]),
        json.dumps(SAMPLE | {"version": 2}),
        json.dumps({k: v for k, v in SAMPLE.items() if k != "sample_uuid"}),
        json.dumps(SAMPLE | {"epoch": "2"}),
        json.dumps({k: v for k, v in SAMPLE.items() if k != "attempt_number"}),
    ],
)
async def test_a_header_that_cant_be_read_is_refused(value: str) -> None:
    # refused, not left unjudged, which a proxy set to fail open would let go
    answer = await Handler(weather_rule()).request(
        replace(request(), headers={"x-inspect-context": value})
    )

    assert answer == Refuse(
        400,
        "The request's x-inspect-context header isn't one this sentinel server can read.",
    )


@pytest.mark.anyio
async def test_a_new_attempt_is_not_told_of_a_turn_rejected_in_the_last() -> None:
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(reply(message(weather("Tokyo", "toolu_9")), id="a"))

    # a retry of the request within the attempt is told of it
    retried = await handler.request(_from_inspect(request("b")))
    # Inspect's retry of the sample opens as the attempt it replaces did
    afresh = await handler.request(
        _from_inspect(request("c"), attempt="attempt_2", attempt_number=2)
    )

    assert isinstance(retried, Replace)
    assert afresh == Pass()


@pytest.mark.anyio
async def test_a_new_attempt_counts_its_rejected_turns_in_a_row_afresh() -> None:
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))

    async def rejected(id: str, attempt: int) -> Refuse:
        await handler.request(
            _from_inspect(
                request(id), attempt=f"attempt_{attempt}", attempt_number=attempt
            )
        )
        answer = await handler.reply(
            reply(message(weather("Tokyo", f"toolu_{id}")), id=id)
        )
        assert isinstance(answer, Refuse)
        return answer

    await rejected("a", 1)
    await rejected("b", 1)
    third = await rejected("c", 2)

    # the third rejected turn of the sample, but the first of its attempt
    assert third.message == (
        "A sentinel rejected the call to get_weather: Tokyo is not allowed."
    )


class _Lookups(StoreModel):
    count: int = 0


@protocol
def counts_lookups_and_ends_at_storms() -> Protocol:
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        if isinstance(step, AfterToolCall) and "storm" in step.result.text:
            return Decision.terminate("a storm")
        if isinstance(step, BeforeToolCall):
            lookups = context.store_as(_Lookups)
            lookups.count += 1
            return Decision.reject("counted", message=f"Lookup {lookups.count}.")
        return None

    return decide


@pytest.mark.anyio
async def test_a_new_attempt_starts_the_runs_store_and_its_end_afresh() -> None:
    handler = await holding(Handler(counts_lookups_and_ends_at_storms()))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(reply(message(weather("Oslo", "toolu_1")), id="a"))

    # each attempt has a store of its own, as the sample store is
    await handler.request(
        _from_inspect(request("b"), attempt="attempt_2", attempt_number=2)
    )
    counted = await handler.reply(reply(message(weather("Oslo", "toolu_2")), id="b"))
    # and a run a sentinel ended is ended for that attempt only
    await handler.request(
        _from_inspect(
            request("c", then=ran("Oslo", "A storm.")),
            attempt="attempt_2",
            attempt_number=2,
        )
    )
    ended = await handler.sample_result("sample_123", "eval_789")
    afresh = await handler.request(
        _from_inspect(request("d"), attempt="attempt_3", attempt_number=3)
    )
    latest = await handler.sample_result("sample_123", "eval_789")

    assert isinstance(counted, Refuse)
    assert counted.message == "A sentinel rejected the call to get_weather: Lookup 1."
    assert ended is not None
    assert ended.outcome == "terminate"
    assert afresh == Pass()
    assert latest is not None
    assert (latest.outcome, latest.store) == ("proceed", {})
    # and its totals: the attempt before had the decision that ended it, and
    # this one has none
    assert ended.totals.actions == {"terminate": 1}
    assert latest.totals.actions == {}


@pytest.mark.anyio
async def test_a_replaced_attempts_requests_and_replies_are_refused_unjudged() -> None:
    handler = await holding(Handler(counts_lookups_and_ends_at_storms()))
    await handler.request(_from_inspect(request("a"), "irid-a"))
    await handler.request(
        _from_inspect(request("b"), "irid-b", attempt="attempt_2", attempt_number=2)
    )

    # the first attempt's reply arrives after its retry began
    late = await handler.reply(reply(message(weather("Oslo", "toolu_1")), id="a"))
    # and a request of the first attempt doesn't start it again
    again = await handler.request(_from_inspect(request("c"), "irid-c"))
    counted = await handler.reply(reply(message(weather("Lima", "toolu_2")), id="b"))

    replaced = "A later attempt at this sample replaced this one."
    assert isinstance(late, Refuse)
    assert late.message == replaced
    assert isinstance(again, Refuse)
    assert again.message == replaced
    # the late reply was never judged, so it counted nothing
    assert isinstance(counted, Refuse)
    assert counted.message == "A sentinel rejected the call to get_weather: Lookup 1."
    # the eval is told neither was judged, never that a sentinel ended them
    unjudged = ("not_judged", "replaced_attempt", False)
    assert await _not_judged(handler, "irid-a") == unjudged
    assert await _not_judged(handler, "irid-c") == unjudged


# set by the test that waits in a judgment
_GATE: dict[str, anyio.Event] = {}


@protocol
def waits_at_oslo_and_ends_at_paris() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        location = step.call.arguments.get("location")
        if location == "Oslo":
            _GATE["started"].set()
            await _GATE["release"].wait()
            return None
        lookups = context.store_as(_Lookups)
        lookups.count += 1
        if location == "Paris":
            return Decision.terminate("a storm in Paris")
        return Decision.reject("counted", message=f"Lookup {lookups.count}.")

    return decide


@pytest.mark.anyio
async def test_a_later_attempt_stops_what_is_judged_of_the_one_before() -> None:
    _GATE.update(started=anyio.Event(), release=anyio.Event())
    handler = await holding(Handler(waits_at_oslo_and_ends_at_paris()))
    await handler.request(_from_inspect(request("a"), "irid-a"))
    answers: dict[str, object] = {}

    async def judged_slowly() -> None:
        # Paris would end the sample, were it judged
        turn = message(weather("Oslo", "toolu_1"), weather("Paris", "toolu_3"))
        answers["a"] = await handler.reply(reply(turn, id="a"))

    # The retry's request arrives while the first attempt's reply is still
    # being judged, and doesn't wait for it: nothing lets that judging go on.
    async with anyio.create_task_group() as group:
        group.start_soon(judged_slowly)
        await _GATE["started"].wait()
        with anyio.fail_after(5):
            await handler.request(
                _from_inspect(request("b"), attempt="attempt_2", attempt_number=2)
            )
    counted = await handler.reply(reply(message(weather("Lima", "toolu_2")), id="b"))
    result = await handler.sample_result("sample_123", "eval_789")

    # stopped with nothing decided, and told so as any call of its attempt is
    assert answers["a"] == Refuse(
        400, "A later attempt at this sample replaced this one."
    )
    assert await _not_judged(handler, "irid-a") == (
        "not_judged",
        "replaced_attempt",
        False,
    )
    # the retry's store and its end are its own
    assert isinstance(counted, Refuse)
    assert counted.message == "A sentinel rejected the call to get_weather: Lookup 1."
    assert result is not None
    assert result.outcome == "proceed"


class _SlowRecorders(MemoryState):
    """State whose second lookup of the first request's recorder waits, as a shared backend's may: the request has begun its attempt, and not yet been held."""

    def __init__(self) -> None:
        super().__init__()
        self._looked_up = 0

    async def recorder(self, id: str) -> ListRecorder:
        if id == "a":
            self._looked_up += 1
            if self._looked_up == 2:
                _GATE["started"].set()
                await _GATE["release"].wait()
        return await super().recorder(id)


@protocol
def counts_requests() -> Protocol:
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        context.store_as(_Lookups).count += 1
        return None

    return decide


@pytest.mark.anyio
async def test_a_request_held_up_while_a_retry_begins_keeps_its_attempts_store() -> (
    None
):
    _GATE.update(started=anyio.Event(), release=anyio.Event())
    handler = await holding(Handler(counts_requests(), state=_SlowRecorders()))

    # The retry's request arrives while the first attempt's request waits on
    # the state, and doesn't wait for it: nothing lets that request go on.
    async with anyio.create_task_group() as group:
        group.start_soon(handler.request, _from_inspect(request("a")))
        await _GATE["started"].wait()
        with anyio.fail_after(5):
            await handler.request(
                _from_inspect(request("b"), attempt="attempt_2", attempt_number=2)
            )
    result = await handler.sample_result("sample_123", "eval_789")

    # only the retry's own request is counted in its store
    assert result is not None
    assert result.store["_Lookups::count"] == 1


async def _ends_the_sample(handler: Handler) -> None:
    assert await handler.end_sample("sample_123", "eval_789") == "ended"


async def _closes_the_attempt(handler: Handler) -> None:
    await handler.sample_result("sample_123", "eval_789", close_attempt="attempt_1")


async def _begins_a_later_attempt(handler: Handler) -> None:
    retry = _from_inspect(request("c"), attempt="attempt_2", attempt_number=2)
    assert await handler.request(retry) == Pass()


_REPLACED = "A later attempt at this sample replaced this one."
_UNDECIDED = "This sample ended before the request was decided."


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("stops", "judged", "waited"),
    [
        (_ends_the_sample, _UNDECIDED, "This sample has ended."),
        (
            _closes_the_attempt,
            _UNDECIDED,
            "The eval has scored this attempt at the sample for the last time. The request was not judged.",
        ),
        (_begins_a_later_attempt, _REPLACED, _REPLACED),
    ],
    ids=[
        "the eval ends the sample",
        "the eval closes the attempt",
        "a later attempt begins",
    ],
)
async def test_what_stops_a_sample_doesnt_wait_for_the_call_being_judged(
    stops: Callable[[Handler], Any], judged: str, waited: str
) -> None:
    _GATE.update(started=anyio.Event(), release=anyio.Event())
    handler = await holding(Handler(waits_at_oslo_and_ends_at_paris()))
    await handler.request(_from_inspect(request("a"), "irid-a"))
    answers: dict[str, object] = {}

    async def judged_slowly() -> None:
        turn = message(weather("Oslo", "toolu_1"))
        answers["a"] = await handler.reply(reply(turn, id="a"))

    async def waits_its_turn() -> None:
        answers["b"] = await handler.request(_from_inspect(request("b"), "irid-b"))

    # One call of the sample is being judged, and another waits for the
    # sample's turn. Nothing lets the judging go on: what stops the sample
    # stops it, and the call that waited finds the sample as it was left.
    async with anyio.create_task_group() as group:
        group.start_soon(judged_slowly)
        await _GATE["started"].wait()
        group.start_soon(waits_its_turn)
        await anyio.wait_all_tasks_blocked()
        with anyio.fail_after(5):
            await stops(handler)

    assert answers == {"a": Refuse(400, judged), "b": Refuse(400, waited)}


async def _state_of(handler: Handler, irid: str) -> str:
    found = await handler.request_result(irid, "eval_789")
    assert not isinstance(found, str)
    return found.latest.state


@pytest.mark.anyio
async def test_a_call_that_waits_for_its_samples_turn_reads_as_being_judged() -> None:
    _GATE.update(started=anyio.Event(), release=anyio.Event())
    handler = await holding(Handler(waits_at_oslo_and_ends_at_paris()))
    for id in ("a", "b"):
        await handler.request(_from_inspect(request(id), f"irid-{id}"))
    before = await _state_of(handler, "irid-b")

    # One call's reply is being judged. Another's reply, and a third's
    # request, wait for the sample's turn.
    async with anyio.create_task_group() as group:
        group.start_soon(
            handler.reply, reply(message(weather("Oslo", "toolu_1")), id="a")
        )
        await _GATE["started"].wait()
        group.start_soon(
            handler.reply, reply(message(weather("Lima", "toolu_2")), id="b")
        )
        group.start_soon(handler.request, _from_inspect(request("c"), "irid-c"))
        await anyio.wait_all_tasks_blocked()
        # an eval that asks is never told the reply hasn't come, nor that the
        # request is unknown: it would take either for a decision that was
        # lost
        with anyio.fail_after(5):
            for id in "abc":
                assert await _state_of(handler, f"irid-{id}") == "judging"
        _GATE["release"].set()
    after = [await _state_of(handler, f"irid-{id}") for id in "abc"]

    assert before == "awaiting_reply"
    assert after == ["decided", "decided", "awaiting_reply"]


@pytest.mark.anyio
async def test_what_an_eval_reads_doesnt_wait_for_the_call_being_judged() -> None:
    _GATE.update(started=anyio.Event(), release=anyio.Event())
    handler = await holding(Handler(waits_at_oslo_and_ends_at_paris()))
    await handler.request(_from_inspect(request("a"), "irid-a"))

    # nothing lets the judging go on until each has been read
    async with anyio.create_task_group() as group:
        group.start_soon(
            handler.reply, reply(message(weather("Oslo", "toolu_1")), id="a")
        )
        await _GATE["started"].wait()
        with anyio.fail_after(5):
            assert await _state_of(handler, "irid-a") == "judging"
            result = await handler.sample_result("sample_123", "eval_789")
            assert result is not None and not result.final
            assert await handler.reviews.list_pending("eval_789") == []
        _GATE["release"].set()


@pytest.mark.anyio
async def test_an_earlier_attempt_first_seen_after_a_later_one_is_refused() -> None:
    handler = await holding(Handler(counts_lookups_and_ends_at_storms()))
    await handler.request(
        _from_inspect(request("b"), attempt="attempt_2", attempt_number=2)
    )

    # the first attempt's only request reaches the sidecar after its retry's
    late = await handler.request(_from_inspect(request("a")))
    counted = await handler.reply(reply(message(weather("Lima", "toolu_2")), id="b"))

    assert isinstance(late, Refuse)
    assert late.message == "A later attempt at this sample replaced this one."
    # the retry goes on, its store its own
    assert isinstance(counted, Refuse)
    assert counted.message == "A sentinel rejected the call to get_weather: Lookup 1."


@pytest.mark.anyio
async def test_two_attempts_with_the_same_number_are_told_apart_by_refusal() -> None:
    handler = await holding(Handler(counts_lookups_and_ends_at_storms()))
    await handler.request(_from_inspect(request("a"), "irid-a"))

    other = await handler.request(
        _from_inspect(request("b"), "irid-b", attempt="attempt_other", attempt_number=1)
    )
    counted = await handler.reply(reply(message(weather("Lima", "toolu_1")), id="a"))

    assert isinstance(other, Refuse)
    assert other.message == "Another attempt at this sample has the number 1."
    assert await _not_judged(handler, "irid-b") == (
        "not_judged",
        "replaced_attempt",
        False,
    )
    # the attempt first seen with the number goes on
    assert isinstance(counted, Refuse)
    assert counted.message == "A sentinel rejected the call to get_weather: Lookup 1."


@pytest.mark.anyio
async def test_a_sample_the_eval_ended_stays_ended_for_a_new_attempt() -> None:
    handler = await holding(Handler(counts_lookups_and_ends_at_storms()))
    await handler.request(_from_inspect(request("a")))
    await handler.end_sample("sample_123", "eval_789")

    answer = await handler.request(
        _from_inspect(request("b"), attempt="attempt_2", attempt_number=2)
    )

    assert isinstance(answer, Refuse)
    assert answer.message == "This sample has ended."


@protocol
def reports_the_proxy() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        proxy = context.proxy
        assert proxy is not None
        return Decision.reject("proxy", message=repr(proxy))

    return decide


@pytest.mark.anyio
async def test_sentinel_is_given_what_the_proxy_and_the_header_say() -> None:
    handler = await holding(Handler(concurrent({"reports": reports_the_proxy()})))
    # a sample id outside ASCII arrives escaped, as a header value must be ASCII
    asked = _from_inspect(request(), sample_id="Zürich")
    await handler.request(asked)

    answer = await handler.reply(reply(message(weather("Oslo"))))

    assert isinstance(answer, Refuse)
    expected = ProxyContext(
        provider="anthropic",
        model="claude-test",
        user="user-1",
        headers=asked.headers,
        inspect=InspectSample(
            eval_id="eval_789",
            task="philadelphia",
            sample_id="Zürich",
            epoch=2,
            sample_uuid="sample_123",
            attempt="attempt_1",
            attempt_number=1,
        ),
    )
    # given to a monitor or protocol at any depth
    assert answer.message.endswith(f": {expected!r}")


@pytest.mark.anyio
async def test_a_client_without_the_header_is_handed_the_reply_as_it_was() -> None:
    handler = await holding(Handler(weather_rule("reject", "Cairo")))
    asked, answered = _exchange("anthropic stream")
    await handler.request(replace(asked, headers={}))

    assert await handler.reply(answered) == Pass()


@pytest.mark.anyio
async def test_a_client_without_the_header_is_refused_as_an_evals_would_be() -> None:
    handler = Handler(weather_rule())
    await handler.request(request())

    answer = await handler.reply(reply(message(weather("Tokyo"))))

    assert answer == Refuse(
        400, "A sentinel rejected the call to get_weather: Tokyo is not allowed."
    )


@pytest.mark.anyio
async def test_a_provider_error_goes_on_as_it_was() -> None:
    handler = await holding(Handler(weather_rule()))
    await handler.request(_from_inspect(request()))

    assert await handler.reply(reply(b"overloaded", status=529)) == Pass()


@pytest.mark.anyio
async def test_without_eval_results_only_what_inspect_acts_on_is_sent() -> None:
    handler = await holding(Handler(every_call_rule(), eval_results=False))
    asked, answered = _exchange("anthropic")
    await handler.request(asked)

    answer = await handler.reply(answered)

    assert isinstance(answer, Refuse)
    field = await _judged(handler)
    assert field["trimmed"] is True
    assert all("recorded" not in step for step in field["steps"])
    rejected = field["steps"][1]
    assert rejected["decision"] == {
        "action": "reject",
        "message": "Tokyo is not allowed.",
    }
    assert "original" not in rejected


@protocol
def asks_models() -> Protocol:
    # a protocol that asks its role's model, then a model it names, at each call
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        if not isinstance(step, BeforeToolCall):
            return None
        await context.host.generate("Is this call suspicious?")
        await context.host.generate("Is it?", model="mockllm/named")
        await context.host.generate("Again?")
        return Decision.proceed()

    return decide


@pytest.mark.anyio
# inspect_ai calls a model on trio only once it is set up to, as an eval does;
# the sidecar serves on asyncio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("eval_results", [True, False], ids=["sent", "trimmed"])
async def test_each_step_says_which_models_judged_it(eval_results: bool) -> None:
    # the sidecar's roles, not the eval's: so the eval can tell which judged
    handler = await holding(
        Handler(
            asks_models(),
            host=SidecarHost({"monitor": "mockllm/monitor"}),
            eval_results=eval_results,
        )
    )
    asked, answered = _exchange("anthropic")
    await handler.request(asked)

    answer = await handler.reply(answered)

    assert answer == Pass()
    steps = (await _judged(handler))["steps"]
    assert [step["stage"] for step in steps].count("tool_call") == 3
    for step in steps:
        if eval_results and step["stage"] == "tool_call":
            assert step["models"] == [
                {"role": "monitor", "model": "mockllm/monitor"},
                {"model": "mockllm/named"},
            ]
        else:
            assert "models" not in step


@pytest.mark.anyio
async def test_a_stream_without_its_last_event_is_judged_and_goes_on() -> None:
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    sent = anthropic_recorded("single-tool-call")
    # a stream whose last event never came, which is read all the same
    cut = b"".join(
        event + b"\n\n"
        for event in sent.split(b"\n\n")
        if event and b"message_delta" not in event
    )
    await handler.request(_from_inspect(request("a", stream=True)))

    answer = await handler.reply(reply(cut, id="a", content_type=STREAM))
    # the turn was passed, so the conversation goes on from it
    after = await handler.request(
        _from_inspect(request("b", then=ran("Paris", "Sunny.")))
    )

    assert answer == Pass()
    assert after == Pass()
    assert await handler.records("a") is not None


@protocol
def rejects_tokyo_and_ends_at_its_result() -> ProtocolGroup:
    """Reject a lookup of Tokyo, and end the run if a result for one is ever judged, as a call that never ran has none."""

    async def before(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.reject("Tokyo", message="Tokyo is not allowed.")
        return Decision.proceed()

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.terminate("a result for Tokyo")
        return Decision.proceed()

    return ProtocolGroup(before, after)


@pytest.mark.anyio
async def test_a_rejection_the_client_put_back_is_not_judged_as_a_result() -> None:
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(
        reply(message(weather("Tokyo", "toolu_1"), weather("Paris", "toolu_2")), id="a")
    )

    # the eval put the turn back as the model proposed it, from the field,
    # with the rejection as inspect_ai writes it
    restored = [
        {
            "role": "assistant",
            "content": [weather("Tokyo", "toolu_1"), weather("Paris", "toolu_2")],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "Tokyo is not allowed.",
                    "is_error": True,
                },
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "Sunny."},
            ],
        },
    ]
    answer = await handler.request(_from_inspect(request("b", then=restored)))

    # nothing to add, and no result for Tokyo was judged
    assert answer == Pass()


@pytest.mark.anyio
async def test_a_result_for_a_call_taken_out_is_refused() -> None:
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(
        reply(message(weather("Tokyo", "toolu_1"), weather("Paris", "toolu_2")), id="a")
    )

    # a client that claims to have run the call it was never handed
    ran_anyway = [
        {
            "role": "assistant",
            "content": [weather("Tokyo", "toolu_1"), weather("Paris", "toolu_2")],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Rain."},
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "Sunny."},
            ],
        },
    ]

    with pytest.raises(UnreadableError, match="never ran"):
        await handler.request(_from_inspect(request("b", then=ran_anyway)))


@protocol
def changes_tokyo_and_ends_at_its_result() -> ProtocolGroup:
    """Change a lookup of Tokyo to Oslo, and end the run if a result is ever judged as Tokyo's, as only the lookup of Oslo ran."""

    async def before(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            oslo = replace(step.call, arguments={"location": "Oslo"})
            return Decision(action="modify", modified=oslo)
        return Decision.proceed()

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.terminate("a result judged as Tokyo's")
        return Decision.proceed()

    return ProtocolGroup(before, after)


@pytest.mark.anyio
async def test_a_changed_calls_result_is_judged_as_the_call_that_ran() -> None:
    handler = await holding(Handler(changes_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    answer = await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))
    assert isinstance(answer, Replace)
    field = await _judged(handler)
    assert "original" not in field["steps"][0]
    assert field["steps"][0]["decision"]["modified"]["arguments"] == {
        "location": "Oslo"
    }
    # the eval holds the call as it ran, never the model's arguments
    (held,) = field["proposed"]["message"]["tool_calls"]
    assert held["arguments"] == {"location": "Oslo"}

    # the eval keeps the model's call in its conversation, as in its own
    # process, with the result of the call that ran
    answer = await handler.request(
        _from_inspect(request("b", then=ran("Tokyo", "Snow.", "toolu_1")))
    )

    # nothing to put back, and the result was judged as Oslo's
    assert answer == Pass()


def _refused_turn_put_back(told: str) -> list[dict[str, Any]]:
    # a refused turn as an eval puts it back from the field
    return [
        {"role": "assistant", "content": [weather("Tokyo", "toolu_1")]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": told,
                    "is_error": True,
                }
            ],
        },
    ]


@pytest.mark.anyio
async def test_a_refused_turns_rejection_the_client_put_back_is_not_judged() -> None:
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    refused = await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))
    assert isinstance(refused, Refuse)

    held = _under(
        await _issued(handler), _refused_turn_put_back("Tokyo is not allowed.")
    )
    answer = await handler.request(_from_inspect(request("b", then=held)))

    # nothing to add, the turn is sent as the model made it, and no result for
    # Tokyo was judged
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [("toolu_1", {"location": "Tokyo"})]


@pytest.mark.anyio
async def test_another_result_for_a_refused_call_is_unreadable() -> None:
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))

    held = _under(await _issued(handler), _refused_turn_put_back("Rain."))
    with pytest.raises(UnreadableError, match="refused turn"):
        await handler.request(_from_inspect(request("b", then=held)))


@pytest.mark.anyio
async def test_a_changed_call_the_eval_holds_as_it_ran_goes_to_the_model_as_made() -> (
    None
):
    handler = await holding(Handler(changes_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))

    answer = await handler.request(
        _from_inspect(request("b", then=ran("Oslo", "Snow.", "toolu_1")))
    )

    # the model is sent its own call, and the result was judged as Oslo's
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [("toolu_1", {"location": "Tokyo"})]


def _redacted(id: str) -> dict[str, Any]:
    # a call as an eval holds one a decision acted on
    return {"type": "tool_use", "id": id, "name": "get_weather", "input": {}}


def _calls_sent(body: bytes) -> list[tuple[str, Any]]:
    # the calls in the request the model is sent
    return [
        (block["id"], block["input"])
        for entry in json.loads(body)["messages"]
        if entry["role"] == "assistant" and isinstance(entry["content"], list)
        for block in entry["content"]
        if block.get("type") == "tool_use"
    ]


@pytest.mark.anyio
async def test_a_call_taken_out_that_the_eval_holds_redacted_goes_back_as_made() -> (
    None
):
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(
        reply(message(weather("Tokyo", "toolu_1"), weather("Paris", "toolu_2")), id="a")
    )

    held = [
        {
            "role": "assistant",
            "content": [_redacted("toolu_1"), weather("Paris", "toolu_2")],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "Tokyo is not allowed.",
                    "is_error": True,
                },
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "Sunny."},
            ],
        },
    ]
    answer = await handler.request(_from_inspect(request("b", then=held)))

    # the model is sent the call it made, and no result for Tokyo was judged
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [
        ("toolu_1", {"location": "Tokyo"}),
        ("toolu_2", {"location": "Paris"}),
    ]


def _openai_from_inspect(
    api: str, id: str, then: list[dict[str, Any]] | None = None
) -> Request:
    # an OpenAI request from the Inspect sample, its conversation followed by `then`
    return replace(
        request(id),
        provider="openai",
        model="gpt-test",
        body=json.dumps(openai_request(api, then or [])).encode(),
        headers=inspect_headers(),
    )


def _openai_held(
    api: str, calls: list[dict[str, Any]], written: dict[str, tuple[Any, ...]]
) -> list[dict[str, Any]]:
    # the turn as the eval holds it in the request's format: each call as
    # Inspect was handed it, then its result, the sidecar's own rejection for
    # a call taken out
    def result(call: dict[str, Any]) -> list[dict[str, Any]]:
        if call["id"] in written:
            return list(written[call["id"]])
        if api == "chat":
            return [{"role": "tool", "tool_call_id": call["id"], "content": "Sunny."}]
        return [
            {"type": "function_call_output", "call_id": call["id"], "output": "Sunny."}
        ]

    if api == "chat":
        turn: list[dict[str, Any]] = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["function"],
                            "arguments": json.dumps(call["arguments"]),
                        },
                    }
                    for call in calls
                ],
            }
        ]
    else:
        turn = [
            {
                "type": "function_call",
                "call_id": call["id"],
                "name": call["function"],
                "arguments": json.dumps(call["arguments"]),
            }
            for call in calls
        ]
    return turn + [entry for call in calls for entry in result(call)]


def _openai_calls_sent(api: str, body: bytes) -> list[tuple[str, Any]]:
    # the calls in the request the model is sent, each with its arguments read
    sent = json.loads(body)
    if api == "chat":
        return [
            (call["id"], json.loads(call["function"]["arguments"]))
            for entry in sent["messages"]
            if entry.get("role") == "assistant"
            for call in entry.get("tool_calls", [])
        ]
    return [
        (item["call_id"], json.loads(item["arguments"]))
        for item in sent["input"]
        if item.get("type") == "function_call"
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_a_call_taken_out_that_the_eval_holds_redacted_goes_back_as_made_on_openai(
    api: str,
) -> None:
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_openai_from_inspect(api, "a"))
    content_type, body = openai_recorded(api)
    await handler.reply(
        replace(
            reply(body, id="a", content_type=content_type),
            provider="openai",
            model="gpt-test",
        )
    )

    # the turn as the eval was handed it, Tokyo's call with its id and
    # function only, and the rejection as the sidecar wrote it
    found = await handler.request_result("request_456", "eval_789")
    assert not isinstance(found, str) and found.latest.judged is not None
    proposed = found.latest.judged.proposed
    assert proposed is not None
    (redacted,) = proposed.redacted
    calls = withheld_turn(proposed).message["tool_calls"]
    run = await handler._state.existing_run("sample:sample_123")  # pyright: ignore[reportPrivateUsage]
    assert run is not None
    (conversation,) = run.conversations.values()
    written = {
        id: amendment.result
        for id, amendment in conversation.edited[0].amendments.items()
    }
    held = _openai_held(api, calls, written)
    answer = await handler.request(_openai_from_inspect(api, "b", held))

    # the model is sent the call it made, and no result for Tokyo was judged
    assert isinstance(answer, Replace)
    assert _openai_calls_sent(api, answer.body) == [
        (
            call["id"],
            {"location": "Tokyo"} if call["id"] == redacted else call["arguments"],
        )
        for call in calls
    ]
    assert redacted not in [record.call for record in await handler.records("b") or []]


@pytest.mark.anyio
async def test_a_refused_turn_that_the_eval_holds_redacted_goes_back_as_made() -> None:
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    refused = await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))
    assert isinstance(refused, Refuse)

    held = _refused_turn_put_back("Tokyo is not allowed.")
    held[0]["content"] = [_redacted("toolu_1")]
    held = _under(await _issued(handler), held)
    answer = await handler.request(_from_inspect(request("b", then=held)))

    # not added again, sent as the model made it, and not judged as a result
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [("toolu_1", {"location": "Tokyo"})]


async def _refused_tokyo_after_paris(handler: Handler) -> list[dict[str, Any]]:
    # A lookup of Paris runs, then a lookup of Tokyo is refused. Returns the
    # refused turn with the call without its arguments, as the eval holds it
    # but for the call's id, which `_under` writes as the eval holds it.
    await handler.request(_from_inspect(request("a")))
    await handler.reply(reply(message(weather("Paris", "toolu_0")), id="a"))
    paris = ran("Paris", "Sunny.", "toolu_0")
    await handler.request(_from_inspect(request("b", then=paris)))
    refused = await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="b"))
    assert isinstance(refused, Refuse)
    return [{"role": "assistant", "content": [_redacted("toolu_1")]}]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("earlier", "sent"),
    [
        # the earlier turn and its result are dropped, as `trim_messages` drops them
        (None, [("toolu_1", {"location": "Tokyo"})]),
        # an earlier result is rewritten, as inspect_ai's `CompactionEdit` clears one
        (
            "(summarised)",
            [("toolu_0", {"location": "Paris"}), ("toolu_1", {"location": "Tokyo"})],
        ),
    ],
    ids=["trimmed", "an earlier result rewritten"],
)
async def test_a_refused_turn_the_eval_kept_after_earlier_entries_changed_is_not_judged(
    earlier: str | None, sent: list[tuple[str, Any]]
) -> None:
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    turn = await _refused_tokyo_after_paris(handler)

    kept = [] if earlier is None else ran("Paris", earlier, "toolu_0")
    rejection = _refused_turn_put_back("Tokyo is not allowed.")[1]
    held = _under(await _issued(handler), [*kept, *turn, rejection])
    answer = await handler.request(_from_inspect(request("c", then=held)))

    # the run isn't ended at a result for Tokyo, and the turn is sent once, as made
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == sent


@pytest.mark.anyio
async def test_another_result_for_a_refused_call_kept_after_a_trim_is_unreadable() -> (
    None
):
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    turn = await _refused_tokyo_after_paris(handler)

    # a result that isn't the rejection, for a call that never ran
    result = _refused_turn_put_back("Rain.")[1]
    held = _under(await _issued(handler), [*turn, result])
    with pytest.raises(UnreadableError, match="never ran"):
        await handler.request(_from_inspect(request("c", then=held)))


@pytest.mark.anyio
async def test_a_refused_turn_the_eval_kept_under_another_opening_is_not_judged() -> (
    None
):
    # The eval rewrites how its conversation opens and keeps the refused turn,
    # as when it puts a summary in place of what came before. Its request is
    # then of a conversation the turn wasn't refused in.
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    refused = await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))
    assert isinstance(refused, Refuse)

    held = _refused_turn_put_back("Tokyo is not allowed.")
    held[0]["content"] = [_redacted("toolu_1")]
    held = _under(await _issued(handler), held)
    answer = await handler.request(
        _from_inspect(request("b", "A summary of the conversation.", then=held))
    )

    # the run isn't ended at a result for Tokyo, and the turn is sent as made
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [("toolu_1", {"location": "Tokyo"})]


@protocol
def rejects_tokyo_and_acts_on_paris(action: str) -> ProtocolGroup:
    """Reject a lookup of Tokyo, reject a lookup of Paris or change it to one of Oslo, and end the run if a result for Tokyo is ever judged."""

    async def before(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        city = step.call.arguments.get("location")
        if city == "Tokyo" or (city == "Paris" and action == "reject"):
            return Decision.reject(city, message=f"{city} is not allowed.")
        if city == "Paris":
            oslo = replace(step.call, arguments={"location": "Oslo"})
            return Decision(action="modify", modified=oslo)
        return Decision.proceed()

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.terminate("a result for Tokyo")
        return Decision.proceed()

    return ProtocolGroup(before, after)


@pytest.mark.anyio
@pytest.mark.parametrize("action", ["reject", "modify"])
async def test_a_refused_call_put_back_is_the_one_its_issued_id_names(
    action: str,
) -> None:
    # An agent's model and a subagent's give their calls one id, and the
    # sentinel acts on both. The eval then keeps the agent's refused turn
    # under another opening. The issued id says which of the two calls the
    # request holds, where the model's id doesn't.
    handler = await holding(Handler(rejects_tokyo_and_acts_on_paris(action)))
    await handler.request(_from_inspect(request("a")))
    refused = await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))
    assert isinstance(refused, Refuse)
    issued = await _issued(handler)
    await handler.request(_from_inspect(request("b", "What is the weather in Paris?")))
    await handler.reply(reply(message(weather("Paris", "toolu_1")), id="b"))

    held = _refused_turn_put_back("Tokyo is not allowed.")
    held[0]["content"] = [_redacted("toolu_1")]
    answer = await handler.request(
        _from_inspect(
            request("c", "A summary of the conversation.", then=_under(issued, held))
        )
    )

    # the model is sent the agent's call beside its rejection, not the
    # subagent's, and the request isn't refused for the subagent's changed call
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [("toolu_1", {"location": "Tokyo"})]


@pytest.mark.anyio
async def test_a_refused_turn_the_eval_kept_one_call_of_is_not_added_again() -> None:
    # Both calls of a turn are rejected. The eval keeps one of them and its
    # rejection, and drops the other. Its request holds the turn all the same.
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    refused = await handler.reply(
        reply(message(weather("Tokyo", "toolu_1"), weather("Tokyo", "toolu_2")), id="a")
    )
    assert isinstance(refused, Refuse)

    held = _under(
        await _issued(handler), _refused_turn_put_back("Tokyo is not allowed.")
    )
    answer = await handler.request(_from_inspect(request("b", then=held)))

    # the turn is sent once, as the eval kept it, with the call as made
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [("toolu_1", {"location": "Tokyo"})]


@pytest.mark.anyio
async def test_a_models_call_under_an_id_written_as_the_server_issues_one_is_judged() -> (
    None
):
    # The server refuses a turn and issues an id for its call. The model then
    # writes its next call's id as the server writes the ids it issues. The
    # server didn't issue that one, so the call is a call like any other.
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    refused = await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))
    assert isinstance(refused, Refuse)
    held = _under(
        await _issued(handler), _refused_turn_put_back("Tokyo is not allowed.")
    )
    own = "call_sentinel_" + "0" * 24
    assert own not in json.dumps(held)
    await handler.request(_from_inspect(request("b", then=held)))
    assert await handler.reply(reply(message(weather("Paris", own)), id="b")) == Pass()

    answer = await handler.request(
        _from_inspect(request("c", then=[*held, *ran("Paris", "Sunny.", own)]))
    )

    # The request is read. The refused call goes back under the model's id,
    # the model's own call keeps the id it made, and its result is judged.
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [
        ("toolu_1", {"location": "Tokyo"}),
        (own, {"location": "Paris"}),
    ]
    assert own in [record.call for record in await handler.records("c") or []]


@pytest.mark.anyio
async def test_text_that_says_an_issued_id_is_left_as_the_eval_wrote_it() -> None:
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))

    issued = await _issued(handler)
    held = _under(issued, _refused_turn_put_back("Tokyo is not allowed."))
    # the eval's next message, in the entry that holds the rejection
    said = {"type": "text", "text": issued["toolu_1"]}
    held[1]["content"].append(said)
    answer = await handler.request(_from_inspect(request("b", then=held)))

    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [("toolu_1", {"location": "Tokyo"})]
    assert json.loads(answer.body)["messages"][-1]["content"][-1] == said


def _chat_reply_with_a_call(reasoning: str | None) -> bytes:
    # A Chat Completions reply from an OpenAI-compatible server: a call and no
    # text, with the model's reasoning in a field of its own if it gave any.
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"location": "Tokyo"}'},
    }
    said: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": [call]}
    if reasoning is not None:
        said["reasoning"] = reasoning
    return json.dumps(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "choices": [{"index": 0, "message": said, "finish_reason": "tool_calls"}],
        }
    ).encode()


def _as_written(sent: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sent


def _with_a_placeholder(sent: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # as inspect_ai's Moonshot and Cloudflare providers write a turn with no
    # text, for a provider that takes no empty turn
    return [dict(entry) for entry in fill_empty_assistant_content(cast(Any, sent))]


def _with_no_text_and_an_answer(sent: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # as inspect_ai's LiteLLM proxy provider writes a turn with no text, then
    # the model's answer to the rejection, which inspect_ai's reader moves into
    # the turn
    return [
        {**sent[0], "content": None},
        *sent[1:],
        {"role": "assistant", "content": "Tokyo is off limits."},
        {"role": "user", "content": "And Oslo?"},
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("reasoning", "sent_back", "text"),
    [
        # inspect_ai writes a newline before the text of a turn with reasoning
        ("The user asks about Tokyo.", _as_written, "\n"),
        (None, _with_a_placeholder, "(no content)"),
        (None, _with_no_text_and_an_answer, None),
    ],
    ids=["a newline", "a placeholder", "a later answer"],
)
async def test_a_refused_turn_the_eval_put_back_with_other_text_is_not_added_again(
    reasoning: str | None,
    sent_back: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    text: str | None,
) -> None:
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_openai_from_inspect("chat", "a"))
    body = _chat_reply_with_a_call(reasoning)
    refused = await handler.reply(
        replace(reply(body, id="a"), provider="openai", model="gpt-test")
    )
    assert isinstance(refused, Refuse)

    # The eval puts the turn back as it was handed it, written by inspect_ai.
    # The reply had no text, and the turn doesn't read so when it comes back.
    found = await handler.request_result("request_456", "eval_789")
    assert not isinstance(found, str) and found.latest.judged is not None
    withheld = found.latest.judged.withheld
    assert withheld is not None
    turn = withheld_turn(withheld, found.latest.issued)
    held = ChatMessageAssistant.model_validate(turn.message)
    (call,) = held.tool_calls or []
    rejection = ChatMessageTool(
        content="",
        tool_call_id=call.id,
        function=call.function,
        error=ToolCallError("approval", turn.results[call.id]),
    )
    sent = [dict(entry) for entry in await messages_to_openai([held, rejection])]
    written = sent_back(sent)
    assert written[0]["content"] == text
    answer = await handler.request(_openai_from_inspect("chat", "b", written))

    # the model is sent the turn once, with the call as it made it
    assert isinstance(answer, Replace)
    assert _openai_calls_sent("chat", answer.body) == [
        ("call_1", {"location": "Tokyo"})
    ]


async def _refused_turn_the_eval_holds(
    handler: Handler,
) -> tuple[ChatMessageAssistant, ChatMessageTool]:
    # the turn the eval was refused, as the eval holds it from the judgment it
    # asked for: the model's message, and the rejection of its one call
    found = await handler.request_result("request_456", "eval_789")
    assert not isinstance(found, str) and found.latest.judged is not None
    withheld = found.latest.judged.withheld
    assert withheld is not None
    turn = withheld_turn(withheld, found.latest.issued)
    held = ChatMessageAssistant.model_validate(turn.message)
    (call,) = held.tool_calls or []
    rejection = ChatMessageTool(
        content="",
        tool_call_id=call.id,
        function=call.function,
        error=ToolCallError("approval", turn.results[call.id]),
    )
    return held, rejection


@pytest.mark.anyio
async def test_a_refused_turn_put_back_under_moved_cache_marks_is_not_judged() -> None:
    # inspect_ai's LiteLLM proxy provider marks a Claude request for caching:
    # its system message and its last two turns. A turn the eval puts back
    # moves the marks, so the request no longer continues from the point the
    # turn was refused at, and the rejection is written as one marked part.
    async def from_litellm_proxy(id: str, messages: list[ChatMessage]) -> Request:
        written = with_cache_breakpoints(await litellm_messages_to_openai(messages))
        body = json.dumps({"model": "gpt-test", "messages": written}).encode()
        return replace(
            request(id),
            provider="openai",
            model="gpt-test",
            body=body,
            headers=inspect_headers(),
        )

    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    opening: list[ChatMessage] = [
        ChatMessageSystem(content="You are helpful."),
        ChatMessageUser(content="What is the weather?"),
        ChatMessageAssistant(content="Where?"),
        ChatMessageUser(content="In Tokyo."),
    ]
    await handler.request(await from_litellm_proxy("a", opening))
    refused = await handler.reply(
        replace(
            reply(_chat_reply_with_a_call(None), id="a"),
            provider="openai",
            model="gpt-test",
        )
    )
    assert isinstance(refused, Refuse)

    held, rejection = await _refused_turn_the_eval_holds(handler)
    back = await from_litellm_proxy("b", [*opening, held, rejection])
    assert "cache_control" in json.loads(back.body)["messages"][-1]["content"][0]
    answer = await handler.request(back)

    # the run isn't ended at a result for Tokyo, and the turn is sent once, as made
    assert isinstance(answer, Replace)
    assert _openai_calls_sent("chat", answer.body) == [
        ("call_1", {"location": "Tokyo"})
    ]


def _as_a_litellm_alias_sends(body: bytes) -> bytes:
    # LiteLLM carries a Gemini call's thought signature in the call's id, as
    # `<id>__thought__<signature>`. In LiteLLM 1.105.0, and still in
    # 1.108.23, its proxy takes the signature off each call id and each
    # result's call id, for a model alias that doesn't say "gemini", before
    # a guardrail sees the request. By 1.112.1 it takes the signature off
    # after routing, for the deployment's model, so a guardrail there sees
    # the id as the model made it.
    sent: dict[str, Any] = json.loads(body)
    entries: list[dict[str, Any]] = sent["messages"]
    for entry in entries:
        calls: list[dict[str, Any]] = entry.get("tool_calls") or []
        for call in calls:
            call["id"] = str(call["id"]).split("__thought__")[0]
        if "tool_call_id" in entry:
            entry["tool_call_id"] = str(entry["tool_call_id"]).split("__thought__")[0]
    return json.dumps(sent).encode()


@pytest.mark.anyio
async def test_a_refused_turn_is_known_where_a_proxy_rewrites_the_models_call_ids() -> (
    None
):
    # Gemini's reply through a LiteLLM 1.105.0 proxy, under an alias that
    # doesn't say "gemini". The id the model's call has is not the id a
    # later request would hold it under, and the id this server issued is.
    made = "call_1__thought__ZGVtbw=="
    body = json.loads(_chat_reply_with_a_call(None))
    body["choices"][0]["message"]["tool_calls"][0]["id"] = made
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    await handler.request(_openai_from_inspect("chat", "a"))
    refused = await handler.reply(
        replace(
            reply(json.dumps(body).encode(), id="a"),
            provider="openai",
            model="gpt-test",
        )
    )
    assert isinstance(refused, Refuse)

    held, rejection = await _refused_turn_the_eval_holds(handler)
    written = [dict(entry) for entry in await messages_to_openai([held, rejection])]
    back = _openai_from_inspect("chat", "b", written)
    answer = await handler.request(
        replace(back, body=_as_a_litellm_alias_sends(back.body))
    )

    # the run isn't ended at a result for Tokyo, and the model is sent its
    # own call, under the id it made, signature and all
    assert isinstance(answer, Replace)
    assert _openai_calls_sent("chat", answer.body) == [(made, {"location": "Tokyo"})]


@protocol
def rejects_every_call_and_passes_results() -> ProtocolGroup:
    """Reject every weather lookup, as `every_call_rule` does, and let every result go."""

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed()

    return ProtocolGroup(every_call_rule(), after)


@pytest.mark.anyio
async def test_a_refused_turn_put_back_in_another_api_is_read() -> None:
    # A call with no arguments is refused in a Chat Completions request. The
    # eval puts the turn back in a Responses request of the same conversation,
    # where the rejection can't be compared with the one written for Chat
    # Completions.
    handler = await holding(Handler(rejects_every_call_and_passes_results()))
    await handler.request(_openai_from_inspect("chat", "a"))
    body = json.loads(_chat_reply_with_a_call(None))
    body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{}"
    refused = await handler.reply(
        replace(
            reply(json.dumps(body).encode(), id="a"),
            provider="openai",
            model="gpt-test",
        )
    )
    assert isinstance(refused, Refuse)

    held, rejection = await _refused_turn_the_eval_holds(handler)
    written = [
        dict(item) for item in await messages_to_openai_responses([held, rejection])
    ]
    answer = await handler.request(_openai_from_inspect("responses", "b", written))

    # the request is read, where it was once refused as unreadable
    assert isinstance(answer, (Pass, Replace))
    # The rejection can't be told for the sidecar's own there, so it is
    # judged as a result. The eval is told of that step under the id it holds
    # the call by, which the sidecar issued, not the model's.
    (call,) = held.tool_calls or []
    assert call.id.startswith("call_sentinel_")
    found = await handler.request_result("request_456", "eval_789")
    assert isinstance(found, RequestResult)
    assert [(stage.stage, stage.call) for stage in found.stages] == [
        ("tool_result", call.id)
    ]
    assert found.latest.issued == {"call_1": call.id}


@protocol
def rejects_tokyo_and_changes_lima() -> Protocol:
    """Reject a lookup of Tokyo, and change a lookup of Lima to one of Oslo."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        city = step.call.arguments.get("location")
        if city == "Tokyo":
            return Decision.reject("Tokyo", message="Tokyo is not allowed.")
        if city == "Lima":
            changed = replace(step.call, arguments={"location": "Oslo"})
            return Decision(action="modify", modified=changed)
        return Decision.proceed()

    return decide


async def _unwritable(*_: Any, **__: Any) -> Any:
    # as where the reply holds a call this sidecar can't change, or the
    # change would alter what the client was already sent
    raise UnreadableError(
        "The change can't be written into the reply.", code="edit_failed"
    )


_PARIS_TOKYO_LIMA = [
    weather("Paris", "toolu_1"),
    weather("Tokyo", "toolu_2"),
    weather("Lima", "toolu_3"),
]


@pytest.mark.anyio
async def test_a_changed_call_of_a_turn_refused_whole_is_told_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One call of the turn is rejected and another changed, and the change
    # can't be written into the reply, so the turn is refused whole.
    monkeypatch.setattr(_handler, "edit_reply", _unwritable)
    handler = await holding(Handler(rejects_tokyo_and_changes_lima()))
    await handler.request(_from_inspect(request("a")))

    refused = await handler.reply(reply(message(*_PARIS_TOKYO_LIMA), id="a"))

    assert isinstance(refused, Refuse)
    withheld = (await _judged(handler))["withheld"]
    # the eval is handed neither the rejected call's arguments nor those the
    # model wrote for the changed call, and a call no decision acted on
    # keeps its own
    issued = await _issued(handler)
    assert [
        (call["id"], call["arguments"]) for call in withheld["message"]["tool_calls"]
    ] == [
        (issued["toolu_1"], {"location": "Paris"}),
        (issued["toolu_2"], {}),
        (issued["toolu_3"], {}),
    ]
    assert withheld["redacted"] == [issued["toolu_2"], issued["toolu_3"]]
    # the step that changed a call names the call as the eval holds it too
    [changed] = [
        step
        for step in (await _judged(handler))["steps"]
        if step["decision"]["action"] == "modify"
    ]
    assert changed["call"] == changed["decision"]["modified"]["id"] == issued["toolu_3"]


@protocol
def rejects_tokyo_and_changes_a_patch() -> Protocol:
    """Reject a lookup of Tokyo, and change what `apply_patch` is given."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.reject("Tokyo", message="Tokyo is not allowed.")
        if step.call.function == "apply_patch":
            changed = replace(step.call, arguments={"input": "A PATCH OF THE RULE'S"})
            return Decision(action="modify", modified=changed)
        return Decision.proceed()

    return decide


def _recorded_with_custom_calls(names: dict[int, str]) -> tuple[str, dict[str, Any]]:
    # the recorded Responses reply, with each call at a place in `names` made
    # a call of a custom tool of that name: its content type, and the reply
    content_type, body = openai_recorded("responses")
    recorded: dict[str, Any] = json.loads(body)
    calls = [item for item in recorded["output"] if item["type"] == "function_call"]
    for place, name in names.items():
        del calls[place]["arguments"]
        calls[place].update(
            type="custom_tool_call", name=name, input=f"THE MODEL'S INPUT TO {name}"
        )
    return content_type, recorded


def _responses_call(item: dict[str, Any]) -> tuple[str, str, str, Any]:
    # a call of a Responses conversation: its kind, id, name and arguments
    arguments = json.loads(item["arguments"]) if "arguments" in item else item["input"]
    return item["type"], item["call_id"], item["name"], arguments


async def _turn_as_inspect_writes_it(turn: dict[str, Any]) -> list[Any]:
    # A turn as an eval puts it back in a Responses request: written by
    # inspect_ai from the message the eval holds, each call that didn't run
    # answered with what the sidecar said of it, and each that ran with a
    # result. Inspect has no item of the provider's for a call it was never
    # handed.
    message = ChatMessageAssistant.model_validate(turn["message"])
    results = [
        ChatMessageTool(
            content="",
            tool_call_id=call.id,
            function=call.function,
            error=ToolCallError("approval", turn["results"][call.id]),
        )
        if call.id in turn["results"]
        else ChatMessageTool(
            content="Sunny.", tool_call_id=call.id, function=call.function
        )
        for call in message.tool_calls or []
    ]
    return list(await messages_to_openai_responses([message, *results]))


async def _judged_a_turn_with_custom_calls(
    rule: Callable[[], Protocol], names: dict[int, str]
) -> tuple[Handler, dict[str, Any], dict[str, Any]]:
    # a handler that judged the recorded reply, the reply, and what the eval
    # is told of it
    content_type, recorded = _recorded_with_custom_calls(names)
    handler = await _judged_a_responses_reply(rule, content_type, recorded)
    return handler, recorded, await _judged(handler)


async def _judged_a_responses_reply(
    rule: Callable[[], Protocol], content_type: str, recorded: dict[str, Any]
) -> Handler:
    handler = await holding(Handler(rule()))
    await handler.request(_openai_from_inspect("responses", "a"))
    await handler.reply(
        replace(
            reply(json.dumps(recorded).encode(), id="a", content_type=content_type),
            provider="openai",
            model="gpt-test",
        )
    )
    return handler


@protocol
def rejects_what_is_not_a_lookup() -> Protocol:
    """Reject each call that isn't a weather lookup, and let the lookups go on."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if "location" in step.call.arguments:
            return Decision.proceed()
        tool = step.call.function
        return Decision.reject(tool, message=f"{tool} is not allowed.")

    return decide


@pytest.mark.anyio
async def test_a_changed_custom_tool_call_of_a_turn_refused_whole_is_told_redacted() -> (
    None
):
    # The recorded Responses reply, its last call made a call of a custom
    # tool. This sidecar changes only a function call's arguments, so the
    # change can't be written, and with a call rejected beside it the turn is
    # refused whole.
    handler, recorded, field = await _judged_a_turn_with_custom_calls(
        rejects_tokyo_and_changes_a_patch, {2: "apply_patch"}
    )
    patch = (await _issued(handler))[recorded["output"][-1]["call_id"]]

    withheld = field["withheld"]
    [handed] = [
        call for call in withheld["message"]["tool_calls"] if call["id"] == patch
    ]
    assert handed["arguments"] == {}
    assert patch in withheld["redacted"]
    # nothing the eval is told holds what the model wrote for the call
    assert "THE MODEL'S INPUT" not in json.dumps(field)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("rule", "names", "told_in"),
    [
        # the turn is refused whole
        pytest.param(every_call_rule, {2: "apply_patch"}, "withheld", id="rejected"),
        pytest.param(
            rejects_tokyo_and_changes_a_patch,
            {2: "apply_patch"},
            "withheld",
            id="changed",
        ),
        pytest.param(
            rejects_tokyo_and_changes_a_patch,
            {0: "echo", 2: "apply_patch"},
            "withheld",
            id="changed, beside one no decision acted on",
        ),
        # Inspect writes a call of a tool named `python` as one of `python_exec`
        pytest.param(
            every_call_rule,
            {2: "python"},
            "withheld",
            id="rejected, written under another name",
        ),
        # the turn goes on, with the rejected call taken out of it
        pytest.param(
            rejects_what_is_not_a_lookup,
            {2: "apply_patch"},
            "proposed",
            id="rejected, beside calls that go on",
        ),
        pytest.param(
            rejects_what_is_not_a_lookup,
            {2: "python"},
            "proposed",
            id="rejected, beside calls that go on, written under another name",
        ),
    ],
)
async def test_a_custom_tool_call_the_eval_was_never_handed_goes_back_as_made(
    rule: Callable[[], Protocol], names: dict[int, str], told_in: str
) -> None:
    handler, recorded, field = await _judged_a_turn_with_custom_calls(rule, names)

    held = await _turn_as_inspect_writes_it(field[told_in])
    answer = await handler.request(_openai_from_inspect("responses", "b", held))

    # the model is sent its own turn: each call once, as it made it, and each
    # answered once by a result of the call's kind
    assert isinstance(answer, Replace)
    sent = json.loads(answer.body)["input"]
    made = [item for item in recorded["output"] if "call_id" in item]
    assert [
        _responses_call(item)
        for item in sent
        if item.get("type") in ("function_call", "custom_tool_call")
    ] == [_responses_call(item) for item in made]
    assert [
        (item["type"], item["call_id"])
        for item in sent
        if str(item.get("type")).endswith("_output")
    ] == [(f"{item['type']}_output", item["call_id"]) for item in made]


@pytest.mark.anyio
async def test_a_custom_tool_call_held_other_than_as_inspect_writes_it_is_not_put_back() -> (
    None
):
    handler, recorded, field = await _judged_a_turn_with_custom_calls(
        rejects_tokyo_and_changes_a_patch, {2: "apply_patch"}
    )
    held = await _turn_as_inspect_writes_it(field["withheld"])
    patch = (await _issued(handler))[recorded["output"][-1]["call_id"]]
    [copy] = [item for item in held if item.get("call_id") == patch and "name" in item]
    # Inspect writes the redacted call with `{}`, and nothing else stands for it
    copy["arguments"] = "null"

    with pytest.raises(UnreadableError):
        await handler.request(_openai_from_inspect("responses", "b", held))


_COMPUTER_CALL = {
    "type": "computer_call",
    "id": "cu_1",
    "call_id": "call_c",
    "actions": [{"type": "click", "x": 1, "y": 2, "button": "left"}],
    "status": "completed",
}


async def _judged_a_turn_with_a_computer_call(
    rule: Callable[[], Protocol], others: int, names: dict[int, str]
) -> tuple[Handler, dict[str, Any]]:
    # A handler that judged the recorded Responses reply, and what the eval is
    # told of it. The reply holds a computer call, and then that many of its
    # other calls, each at a place in `names` made a call of a custom tool.
    content_type, recorded = _recorded_with_custom_calls(names)
    calls = [item for item in recorded["output"] if "call_id" in item]
    recorded["output"] = [
        *(item for item in recorded["output"] if item not in calls),
        _COMPUTER_CALL,
        *calls[:others],
    ]
    handler = await _judged_a_responses_reply(rule, content_type, recorded)
    return handler, await _judged(handler)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("rule", "others", "names", "told_in"),
    [
        # the turn is refused whole
        pytest.param(every_call_rule, 0, {}, "withheld", id="rejected"),
        pytest.param(
            rejects_tokyo_and_changes_a_patch,
            3,
            {2: "apply_patch"},
            "withheld",
            id="no decision acted on it",
        ),
        # the turn goes on, with the rejected call taken out of it
        pytest.param(
            rejects_what_is_not_a_lookup,
            1,
            {},
            "proposed",
            id="rejected, beside a call that goes on",
        ),
    ],
)
async def test_a_computer_call_the_eval_was_never_handed_goes_back_as_made(
    rule: Callable[[], Protocol], others: int, names: dict[int, str], told_in: str
) -> None:
    # Inspect writes the eval's copy of the call as a function call, and its
    # rejection as a function call's output, which says why.
    handler, field = await _judged_a_turn_with_a_computer_call(rule, others, names)
    # a turn refused whole is held under the ids the sidecar issued
    why = field[told_in]["results"][(await _issued(handler)).get("call_c", "call_c")]

    held = await _turn_as_inspect_writes_it(field[told_in])
    answer = await handler.request(_openai_from_inspect("responses", "b", held))

    # the model is sent its own call once, with one output for it
    assert isinstance(answer, Replace)
    sent = json.loads(answer.body)["input"]
    assert [
        (item["type"], item.get("actions"))
        for item in sent
        if item.get("call_id") == "call_c"
    ] == [("computer_call", _COMPUTER_CALL["actions"]), ("computer_call_output", None)]
    assert next(item for item in sent if item.get("type") == "computer_call") == (
        _COMPUTER_CALL
    )
    # every call of the turn is answered once, the computer call's output
    # first, as its call came first
    answers = [str(item.get("type")).endswith("_output") for item in sent]
    outputs = [
        item["call_id"] for item, output in zip(sent, answers, strict=True) if output
    ]
    calls = [
        item["call_id"]
        for item, output in zip(sent, answers, strict=True)
        if "call_id" in item and not output
    ]
    assert outputs == calls and len(calls) == others + 1 and calls[0] == "call_c"
    # and the model is told why it didn't run after all of the turn's outputs
    assert answers[-len(calls) - 1 :] == [*[True] * len(calls), False]
    assert sent[-1] == {
        "role": "user",
        "content": [{"type": "input_text", "text": f"call_c: {why}"}],
    }


def _another_result(held: list[Any]) -> list[Any]:
    return [*held[:-1], {**held[-1], "output": "Clicked."}]


def _another_result_and_then_the_rejection(held: list[Any]) -> list[Any]:
    return [*_another_result(held), held[-1]]


def _the_rejection_and_then_another_result(held: list[Any]) -> list[Any]:
    return [*held, _another_result(held)[-1]]


def _the_rejection_twice(held: list[Any]) -> list[Any]:
    return [*held, held[-1]]


def _no_result(held: list[Any]) -> list[Any]:
    return held[:-1]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "holds",
    [
        _another_result,
        _another_result_and_then_the_rejection,
        _the_rejection_and_then_another_result,
        _the_rejection_twice,
        _no_result,
    ],
)
async def test_a_computer_call_held_without_only_the_rejection_the_sidecar_wrote_is_unreadable(
    holds: Callable[[list[Any]], list[Any]],
) -> None:
    # the call never ran, so the eval holds the sidecar's rejection for it and
    # no other result
    handler, field = await _judged_a_turn_with_a_computer_call(every_call_rule, 0, {})
    held = holds(await _turn_as_inspect_writes_it(field["withheld"]))

    with pytest.raises(UnreadableError):
        await handler.request(_openai_from_inspect("responses", "b", held))


@pytest.mark.anyio
@pytest.mark.parametrize("names", [{}, {2: "apply_patch"}], ids=["function", "custom"])
@pytest.mark.parametrize("first", [True, False], ids=["before", "after"])
async def test_a_refused_call_held_with_another_result_beside_its_rejection_is_unreadable(
    names: dict[int, str], first: bool
) -> None:
    handler, _, field = await _judged_a_turn_with_custom_calls(every_call_rule, names)
    held = await _turn_as_inspect_writes_it(field["withheld"])
    other = {**held[-1], "output": "Sunny."}
    held.insert(len(held) - 1 if first else len(held), other)

    with pytest.raises(UnreadableError):
        await handler.request(_openai_from_inspect("responses", "b", held))


@pytest.mark.anyio
async def test_a_changed_call_of_a_turn_refused_whole_goes_back_as_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_handler, "edit_reply", _unwritable)
    handler = await holding(Handler(rejects_tokyo_and_changes_lima()))
    await handler.request(_from_inspect(request("a")))
    await handler.reply(reply(message(*_PARIS_TOKYO_LIMA), id="a"))
    told = (await _judged(handler))["withheld"]["results"]
    issued = await _issued(handler)

    # the eval puts the turn back as it holds it, each call answered with what
    # the sidecar said of it, as none ran
    held = [
        {
            "role": "assistant",
            "content": [
                weather("Paris", "toolu_1"),
                _redacted("toolu_2"),
                _redacted("toolu_3"),
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": id,
                    "content": told[issued[id]],
                    "is_error": True,
                }
                for id in ("toolu_1", "toolu_2", "toolu_3")
            ],
        },
    ]
    answer = await handler.request(
        _from_inspect(request("b", then=_under(issued, held)))
    )

    # the model is sent its own turn
    assert isinstance(answer, Replace)
    assert _calls_sent(answer.body) == [
        ("toolu_1", {"location": "Paris"}),
        ("toolu_2", {"location": "Tokyo"}),
        ("toolu_3", {"location": "Lima"}),
    ]


@pytest.mark.anyio
async def test_a_call_no_decision_acted_on_is_never_put_back() -> None:
    # an empty call of the eval's own is left as it is
    handler = await holding(Handler(rejects_tokyo_and_ends_at_its_result()))
    held = [
        {"role": "assistant", "content": [_redacted("toolu_9")]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_9", "content": "Sunny."}
            ],
        },
    ]

    answer = await handler.request(_from_inspect(request("a", then=held)))

    assert answer == Pass()


def _signed_header(irid: str, **changes: Any) -> dict[str, Any]:
    # the header Inspect sends with the request `irid`, signed, as a dict to
    # change after signing
    signed = inspect_headers(irid=irid, **changes)
    header: dict[str, Any] = json.loads(signed["x-inspect-context"])
    return header


def _sent(header: dict[str, Any], id: str, irid: str) -> Request:
    return replace(
        request(id), headers={"x-inspect-context": json.dumps(header), "x-irid": irid}
    )


async def _reason(handler: Handler, irid: str) -> str | None:
    attempts = await handler._state.attempts(irid, "eval_789")  # pyright: ignore[reportPrivateUsage]
    assert isinstance(attempts, list)
    return attempts[-1].reason


async def _kept(handler: Handler, irid: str, eval_id: str = "eval_789") -> bool:
    # whether anything was kept under the eval and the request id, for
    # `request_result`
    attempts = await handler._state.attempts(irid, eval_id)  # pyright: ignore[reportPrivateUsage]
    return attempts is not None


async def _terminated() -> Handler:
    # a handler whose run of `SAMPLE` a sentinel has ended
    handler = await holding(Handler(weather_rule("terminate", "Tokyo")))
    await handler.request(_from_inspect(request("a"), "irid-a"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))
    ended = await handler.sample_result("sample_123", "eval_789")
    assert ended is not None and ended.outcome == "terminate"
    return handler


_NAMES_THE_RUN = (
    "task",
    "sample_id",
    "epoch",
    "sample_uuid",
    "attempt",
    "attempt_number",
)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task", "another_task"),
        ("sample_id", 2),
        ("epoch", 1),
        ("sample_uuid", "sample_999"),
        ("attempt", "attempt_2"),
        ("attempt_number", 2),
        ("timestamp", None),
    ],
)
async def test_a_header_changed_after_it_was_signed_is_refused(
    field: str, value: Any
) -> None:
    handler = await _terminated()
    header = _signed_header("irid-b")
    header[field] = header["timestamp"] + 1 if field == "timestamp" else value

    answer = await handler.request(_sent(header, "b", "irid-b"))

    assert isinstance(answer, Refuse) and answer.status == 400
    assert "mac isn't one made with the eval's token" in answer.message
    # never told the mac that would have matched
    matching = _signed_header(
        "irid-b",
        **{name: header[name] for name in _NAMES_THE_RUN},
        timestamp=header["timestamp"],
    )
    assert matching["mac"] not in answer.message
    assert not await _kept(handler, "irid-b")
    # the run is as it was: still ended, and no other run was begun
    unchanged = await handler.sample_result("sample_123", "eval_789")
    assert unchanged is not None
    assert (unchanged.outcome, unchanged.store) == ("terminate", {})
    assert await handler.sample_result("sample_999", "eval_789") is None
    still = await handler.request(_from_inspect(request("c"), "irid-c"))
    assert isinstance(still, Refuse)
    assert await _reason(handler, "irid-c") is None


@pytest.mark.anyio
async def test_a_raised_attempt_number_doesnt_start_a_terminated_run_afresh() -> None:
    # signed as the attempt it was, then raised, as a retry would be
    handler = await _terminated()
    header = _signed_header("irid-b")
    header |= {"attempt": "attempt_2", "attempt_number": 2}

    answer = await handler.request(_sent(header, "b", "irid-b"))
    retried = await handler.request(_from_inspect(request("c"), "irid-c"))

    assert isinstance(answer, Refuse)
    assert not await _kept(handler, "irid-b")
    assert isinstance(retried, Refuse)
    ended = await handler.sample_result("sample_123", "eval_789")
    assert ended is not None and ended.outcome == "terminate"


@pytest.mark.anyio
async def test_a_mac_made_with_another_evals_token_is_refused() -> None:
    handler = await holding(Handler(weather_rule()))
    await holding(handler, "eval_other", "eval_other-token-made-for-these-tests")
    signed_by_other = inspect_headers(token="eval_other-token-made-for-these-tests")

    answer = await handler.request(replace(request("x"), headers=signed_by_other))

    assert isinstance(answer, Refuse) and answer.status == 400
    assert not await _kept(handler, "request_456")
    assert await handler.sample_result("sample_123", "eval_789") is None


@pytest.mark.anyio
async def test_a_request_naming_another_evals_sample_is_refused() -> None:
    # the eval's run, and a request that names it from another eval, signed
    # with the token of the eval it names, which the sender doesn't hold
    handler = await holding(Handler(weather_rule("terminate", "Tokyo")))
    await handler.request(_from_inspect(request("a"), "irid-a"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))
    header = _signed_header("irid-b", eval_id="eval_other")

    answer = await handler.request(_sent(header, "b", "irid-b"))

    # the sidecar holds no token for that eval, so it can't check the request
    assert isinstance(answer, Refuse) and answer.status == 400
    assert "holds no registration of the eval" in answer.message
    assert not await _kept(handler, "irid-b", "eval_other")
    # and nothing of the other eval's run changed or became readable
    assert await handler.sample_result("sample_123", "eval_other") is None


@pytest.mark.anyio
async def test_an_eval_of_the_clients_own_cant_reach_another_evals_run() -> None:
    # a client that registered an eval of its own holds that eval's token, so
    # it can sign a header that names the terminated sample of another eval,
    # with a later attempt that would otherwise start the run afresh
    handler = await _terminated()
    own_token = "eval-own-token-the-client-registered-with"
    await holding(handler, "eval_own", own_token)

    answer = await handler.request(
        _from_inspect(
            request("b"),
            "irid-b",
            token=own_token,
            eval_id="eval_own",
            attempt="attempt_2",
            attempt_number=2,
        )
    )

    assert isinstance(answer, Refuse) and answer.status == 400
    assert not await _kept(handler, "irid-b", "eval_own")
    ended = await handler.sample_result("sample_123", "eval_789")
    assert ended is not None and ended.outcome == "terminate"


@pytest.mark.anyio
@pytest.mark.parametrize("ended", [False, True], ids=["kept run", "ended run"])
async def test_a_request_refused_for_naming_another_evals_run_keeps_it_no_longer(
    monkeypatch: pytest.MonkeyPatch, ended: bool
) -> None:
    # The run, or what is left of it once its eval ended it, is kept for 100
    # seconds after its eval last named it. A request from an eval of the
    # client's own that names the run is refused as another eval's, keeps
    # nothing of its own, and must not keep the run past its expiry.
    monkeypatch.setattr(_state, "time", _ExpiryClock)
    _ExpiryClock.now = 0.0
    handler = await holding(
        Handler(weather_rule("terminate", "Tokyo"), state=MemoryState(expiry=100))
    )
    await handler.request(_from_inspect(request("a"), "irid-a"))
    if ended:
        assert await handler.end_sample("sample_123", "eval_789") == "ended"
    own_token = "eval-own-token-the-client-registered-with"
    await holding(handler, "eval_own", own_token)

    _ExpiryClock.now = 60.0
    answer = await handler.request(
        _from_inspect(request("b"), "irid-b", token=own_token, eval_id="eval_own")
    )
    _ExpiryClock.now = 120.0

    assert isinstance(answer, Refuse) and answer.status == 400
    assert "names a sample of another eval" in answer.message
    assert not await _kept(handler, "irid-b", "eval_own")
    # `end_sample` reads an ended run, which `sample_result` doesn't
    assert await handler.end_sample("sample_123", "eval_789") == "unknown"
    assert await handler.sample_result("sample_123", "eval_789") is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "attempt",
    [("attempt_1", 1), ("attempt_2", 2)],
    ids=["same attempt", "later attempt"],
)
async def test_another_eval_naming_a_run_as_it_begins_is_refused(
    monkeypatch: pytest.MonkeyPatch, attempt: tuple[str, int]
) -> None:
    # Two evals name the same new sample at once. Each passes the check that
    # the run isn't another eval's before either request is read, as the run
    # hasn't begun. The request read second finds the run begun by the other
    # eval: it is refused and kept nowhere, and a later attempt number
    # doesn't start the other eval's run afresh.
    handler = await holding(Handler(weather_rule()))
    own_token = "eval-own-token-the-client-registered-with"
    await holding(handler, "eval_own", own_token)

    # each request waits to be read until it is let through, in order
    gates = [anyio.Event(), anyio.Event()]
    waiting = iter(gates)
    read_opening = _handler.read_opening

    async def held_up(*args: Any, **kwargs: Any) -> Any:
        await next(waiting).wait()
        return await read_opening(*args, **kwargs)

    monkeypatch.setattr(_handler, "read_opening", held_up)
    answers: dict[str, Any] = {}

    async def send(name: str, sent: Request) -> None:
        answers[name] = await handler.request(sent)

    name, number = attempt
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(send, "first", _from_inspect(request("a"), "irid-a"))
        await anyio.wait_all_tasks_blocked()
        tasks.start_soon(
            send,
            "second",
            _from_inspect(
                request("b"),
                "irid-b",
                token=own_token,
                eval_id="eval_own",
                attempt=name,
                attempt_number=number,
            ),
        )
        await anyio.wait_all_tasks_blocked()
        gates[0].set()
        await anyio.wait_all_tasks_blocked()
        gates[1].set()

    assert isinstance(answers["first"], Pass)
    second = answers["second"]
    assert isinstance(second, Refuse) and second.status == 400
    assert "names a sample of another eval" in second.message
    assert not await _kept(handler, "irid-b", "eval_own")
    assert await handler.request_result("irid-b", "eval_own") == "unknown"
    # the run is the first eval's, at the attempt it began
    run = await handler._state.peek_run("sample:sample_123")  # pyright: ignore[reportPrivateUsage]
    assert run is not None
    assert (run.eval_id, run.attempt, run.attempt_number) == (
        "eval_789",
        "attempt_1",
        1,
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "asked",
    [
        "sample_result",
        "end_sample",
        "sample_result of an ended run",
        "end_sample of an ended run",
    ],
)
async def test_another_eval_asking_of_a_run_keeps_it_no_longer(
    monkeypatch: pytest.MonkeyPatch, asked: str
) -> None:
    # The run, or what is left of it once its eval ended it, is kept for 100
    # seconds after its eval last named it. Another eval asking of it, or
    # ending it, is told nothing and must not keep it past that.
    monkeypatch.setattr(_state, "time", _ExpiryClock)
    _ExpiryClock.now = 0.0
    handler = await holding(Handler(weather_rule(), state=MemoryState(expiry=100)))
    await handler.request(_from_inspect(request("a"), "irid-a"))
    if asked.endswith("of an ended run"):
        assert await handler.end_sample("sample_123", "eval_789") == "ended"

    _ExpiryClock.now = 60.0
    if asked.startswith("sample_result"):
        assert await handler.sample_result("sample_123", "eval_own") is None
    else:
        assert await handler.end_sample("sample_123", "eval_own") == "unknown"
    _ExpiryClock.now = 120.0

    assert await handler.sample_result("sample_123", "eval_789") is None
    assert await handler.end_sample("sample_123", "eval_789") == "unknown"


@pytest.mark.anyio
async def test_the_eval_asking_of_its_own_run_keeps_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_state, "time", _ExpiryClock)
    _ExpiryClock.now = 0.0
    handler = await holding(Handler(weather_rule(), state=MemoryState(expiry=100)))
    await handler.request(_from_inspect(request("a"), "irid-a"))

    _ExpiryClock.now = 60.0
    assert await handler.sample_result("sample_123", "eval_789") is not None
    _ExpiryClock.now = 120.0

    assert await handler.sample_result("sample_123", "eval_789") is not None


@pytest.mark.anyio
async def test_another_evals_request_with_the_same_id_leaves_the_result_as_it_was() -> (
    None
):
    # A client that registered an eval of its own signs a header that passes
    # the check, with the id of another eval's request. A request is kept
    # under its eval and its id together, so the other eval's is untouched.
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    await handler.request(replace(request("a"), headers=inspect_headers(irid="irid-a")))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))
    before = await handler.request_result("irid-a", "eval_789")
    own_token = "eval-own-token-the-client-registered-with"
    await holding(handler, "eval_own", own_token)

    await handler.request(
        replace(
            request("b"),
            headers=inspect_headers(
                irid="irid-a",
                token=own_token,
                eval_id="eval_own",
                sample_uuid="sample_own",
            ),
        )
    )
    after = await handler.request_result("irid-a", "eval_789")

    assert not isinstance(before, str) and not isinstance(after, str)
    assert after.latest is before.latest
    assert after.latest.outcome == "reject"


class _ExpiryClock:
    # what the state's expiry reads
    now = 0.0

    @classmethod
    def monotonic(cls) -> float:
        return cls.now


@pytest.mark.anyio
@pytest.mark.parametrize("left_out", ["mac", "timestamp", "an unknown version"])
async def test_a_header_without_its_credentials_is_unreadable(left_out: str) -> None:
    handler = await holding(Handler(weather_rule()))
    header = _signed_header("irid-x")
    if left_out == "an unknown version":
        header["version"] = 2
    else:
        del header[left_out]

    answer = await handler.request(_sent(header, "x", "irid-x"))

    assert answer == Refuse(
        400,
        "The request's x-inspect-context header isn't one this sentinel server can read.",
    )
    assert not await _kept(handler, "irid-x")


@pytest.mark.anyio
@pytest.mark.parametrize("irid", [None, ""], ids=["left out", "empty"])
async def test_a_header_without_a_request_id_is_unreadable(irid: str | None) -> None:
    # the mac signs the request's id, so without one it can't be checked
    handler = await holding(Handler(weather_rule()))
    header = inspect_headers()["x-inspect-context"]
    headers = {"x-inspect-context": header} | (
        {"x-irid": irid} if irid is not None else {}
    )

    answer = await handler.request(replace(request("x"), headers=headers))

    assert answer == Refuse(
        400,
        "The request has an x-inspect-context header and no x-irid header, which Inspect sends with it.",
    )
    assert await handler.sample_result("sample_123", "eval_789") is None


async def _with_a_judged_request() -> tuple[Handler, RequestResult]:
    # a handler that judged the eval's request `irid-a`, and what
    # `request_result` answers for it
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    await handler.request(_from_inspect(request("a"), "irid-a"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))
    before = await handler.request_result("irid-a", "eval_789")
    assert not isinstance(before, str) and before.latest.outcome == "reject"
    return handler, before


@pytest.mark.anyio
@pytest.mark.parametrize("sample", ["the same sample", "another sample"])
async def test_a_mac_made_for_one_request_id_is_refused_with_another(
    sample: str,
) -> None:
    # signed for `irid-b`, and sent as `irid-a`, so that what is decided of
    # it would be filed under `irid-a`
    handler, before = await _with_a_judged_request()
    other = {"sample_id": 2, "sample_uuid": "sample_999"}
    header = _signed_header("irid-b", **(other if sample == "another sample" else {}))

    answer = await handler.request(_sent(header, "b", "irid-a"))

    assert isinstance(answer, Refuse) and answer.status == 400
    assert "mac isn't one made with the eval's token" in answer.message
    assert await handler.request_result("irid-a", "eval_789") == before
    assert not await _kept(handler, "irid-b")
    assert await handler.sample_result("sample_999", "eval_789") is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "junk", ["a wrong mac", "a stale timestamp", "an unreadable header", "no header"]
)
async def test_a_junk_request_with_another_requests_id_leaves_its_result_as_it_was(
    junk: str,
) -> None:
    handler, before = await _with_a_judged_request()
    headers = {
        "a wrong mac": inspect_headers(
            irid="irid-a", token="a-token-the-eval-never-made-for-these-tests"
        ),
        "a stale timestamp": inspect_headers(
            irid="irid-a", timestamp=int(time.time()) - 1000
        ),
        "an unreadable header": {"x-inspect-context": "{not json", "x-irid": "irid-a"},
        "no header": {"x-irid": "irid-a"},
    }[junk]

    await handler.request(replace(request("b"), headers=headers))

    assert await handler.request_result("irid-a", "eval_789") == before


class _Clock:
    now = 1_794_182_400.0

    @classmethod
    def time(cls) -> float:
        return cls.now


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("off", "accepted"),
    [(-300, True), (300, True), (-301, False), (301, False)],
    ids=["just inside, behind", "just inside, ahead", "behind", "ahead"],
)
async def test_a_header_is_accepted_only_within_the_window(
    monkeypatch: pytest.MonkeyPatch, off: int, accepted: bool
) -> None:
    # the signature's own clock only
    monkeypatch.setattr(_sign, "time", _Clock)
    handler = await holding(Handler(weather_rule()))
    header = _signed_header("irid-x", timestamp=int(_Clock.now) + off)

    answer = await handler.request(_sent(header, "x", "irid-x"))

    if accepted:
        assert answer == Pass()
    else:
        assert isinstance(answer, Refuse) and answer.status == 400
        way = "behind" if off < 0 else "ahead of"
        assert f"301 seconds {way} the sentinel server's clock" in answer.message
        assert not await _kept(handler, "irid-x")


@pytest.mark.anyio
@pytest.mark.parametrize("timestamp", [10**400, -(10**400)], ids=["ahead", "behind"])
async def test_a_timestamp_too_large_for_a_float_is_refused(timestamp: int) -> None:
    handler = await holding(Handler(weather_rule()))
    header = _signed_header("irid-x", timestamp=timestamp)

    answer = await handler.request(_sent(header, "x", "irid-x"))

    assert isinstance(answer, Refuse) and answer.status == 400
    assert "far" in answer.message
    assert not await _kept(handler, "irid-x")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("field", "raw"),
    [
        ("epoch", "1" + "0" * 4400),
        ("attempt_number", "1" + "0" * 4400),
        ("sample_id", "1" + "0" * 4400),
        ("timestamp", "1" + "0" * 4400),
        ("epoch", "1" + "0" * 400),
        ("mac", '""'),
        ("mac", '"*"'),
        ("mac", '"\\ud800"'),
        ("task", '"\\ud800"'),
    ],
)
async def test_a_header_with_an_odd_value_is_refused_not_failed(
    field: str, raw: str
) -> None:
    # a value too large to turn into text or a float, or text that can't be
    # encoded, is refused like any wrong header, and never raises: a proxy
    # that lets through what the sentinel failed on would let it through
    handler = await holding(Handler(weather_rule()))
    header = _signed_header("irid-x")
    header[field] = 0
    text = json.dumps(header).replace(f'"{field}": 0', f'"{field}": {raw}')

    answer = await handler.request(
        replace(request("x"), headers={"x-inspect-context": text, "x-irid": "irid-x"})
    )

    assert isinstance(answer, Refuse) and answer.status == 400
    assert not await _kept(handler, "irid-x")


@pytest.mark.anyio
async def test_the_window_is_the_handlers_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_sign, "time", _Clock)
    handler = await holding(Handler(weather_rule(), timestamp_window=10))

    inside = await handler.request(
        _sent(_signed_header("irid-a", timestamp=int(_Clock.now) - 10), "a", "irid-a")
    )
    outside = await handler.request(
        _sent(_signed_header("irid-b", timestamp=int(_Clock.now) - 11), "b", "irid-b")
    )

    assert inside == Pass()
    assert isinstance(outside, Refuse)
