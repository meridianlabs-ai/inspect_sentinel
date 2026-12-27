import base64
import json
import re
from collections.abc import AsyncIterator
from typing import Any, Literal

import anyio
import httpx
import jsonschema
import pytest

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler
from inspect_sentinel.sidecar._json_rpc import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    JUDGING_TIMEOUT,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    SENTINEL_FAILED,
    UNKNOWN_STREAM,
    UNLOGGED,
    UNREADABLE,
    UNREGISTERED,
)
from inspect_sentinel.sidecar._proxy_endpoint import (
    PATH,
    SCHEMA_FILE,
    proxy_app,
    schema,
)
from inspect_sentinel.sidecar._registration import FileTask
from tests.sidecar._traffic import (
    JSON,
    STREAM,
    Gate,
    RecordingHandler,
    anthropic_stream,
    holding,
    inspect_headers,
    message,
    notes_headers_slowly,
    ran,
    storm_rule,
    waits_at_requests,
    weather,
    weather_rule,
)

# the methods' own description of their parameters and results, which the part
# that runs inside a proxy is written against
_SCHEMA: dict[str, Any] = json.loads(SCHEMA_FILE.read_text())

_REQUEST: dict[str, Any] = {
    "id": "x",
    "provider": "anthropic",
    "model": "claude-test",
    "user": "user-1",
    "headers": {},
    "body": {"messages": [{"role": "user", "content": "What is the weather?"}]},
}

# The answer to a request that is passed on. `release` is `whole` because a
# sidecar holds each reply whole unless it is set to release replies early.
_PASSED_ON: dict[str, Any] = {"action": "pass", "release": "whole"}
_REFUSED: dict[str, Any] = {
    "action": "refuse",
    "status": 400,
    "message": "A sentinel rejected the call to get_weather: Tokyo is not allowed.",
}


def _reply(body: bytes, **changes: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "id": "x",
        "provider": "anthropic",
        "model": "claude-test",
        "user": "user-1",
        "status": 200,
        "content_type": JSON,
        "body": base64.b64encode(body).decode(),
    }
    return params | changes


def _fits(part: dict[str, Any], value: Any) -> bool:
    try:
        jsonschema.validate(
            value, {**_SCHEMA, **part}, cls=jsonschema.Draft202012Validator
        )
    except jsonschema.ValidationError:
        return False
    return True


def _client(handler: Handler | None = None, **limits: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=proxy_app(handler or Handler(weather_rule()), **limits)
        ),
        base_url="http://sidecar",
    )


async def _call(
    client: httpx.AsyncClient, method: str, params: dict[str, Any]
) -> dict[str, Any]:
    answered = await client.post(
        PATH, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    )
    assert answered.status_code == 200
    body: dict[str, Any] = answered.json()
    assert (body["jsonrpc"], body["id"]) == ("2.0", 1)
    return body


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("city", "expected"), [("Oslo", {"action": "pass"}), ("Tokyo", _REFUSED)]
)
async def test_request_and_reply_are_judged(
    city: str, expected: dict[str, Any]
) -> None:
    async with _client() as client:
        asked = await _call(client, "judge_request", _REQUEST)
        answered = await _call(client, "judge_reply", _reply(message(weather(city))))

    assert asked == {"jsonrpc": "2.0", "id": 1, "result": _PASSED_ON}
    assert answered["result"] == expected
    assert _fits(_SCHEMA["methods"]["judge_request"]["result"], asked["result"])
    assert _fits(_SCHEMA["methods"]["judge_reply"]["result"], answered["result"])


def _from_inspect() -> dict[str, str]:
    # signed now, and as a proxy may pass the headers on: as the client wrote them
    signed = inspect_headers(epoch=1)
    return {
        "X-Inspect-Context": signed["x-inspect-context"],
        "X-Irid": signed["x-irid"],
    }


@pytest.mark.anyio
@pytest.mark.parametrize("city", ["Oslo", "Tokyo"])
async def test_an_inspect_client_is_answered_as_any_client(city: str) -> None:
    # it asks what was decided at the endpoint for evals
    async with _client(await holding(Handler(weather_rule()))) as client:
        asked = await _call(
            client, "judge_request", _REQUEST | {"headers": _from_inspect()}
        )
        answered = await _call(client, "judge_reply", _reply(message(weather(city))))

    assert asked["result"] == _PASSED_ON
    result = answered["result"]
    assert _fits(_SCHEMA["methods"]["judge_reply"]["result"], result)
    if city == "Oslo":
        assert result == {"action": "pass"}
    else:
        assert result == {
            "action": "refuse",
            "status": 400,
            "message": "A sentinel rejected the call to get_weather: Tokyo is not allowed.",
        }


@pytest.mark.anyio
async def test_request_that_carries_on_from_a_rejected_turn_is_replaced() -> None:
    async with _client() as client:
        await _call(client, "judge_request", _REQUEST)
        await _call(client, "judge_reply", _reply(message(weather("Tokyo"))))
        again = await _call(client, "judge_request", _REQUEST | {"id": "y"})

    replaced = again["result"]
    assert replaced["action"] == "replace"
    # the turn the client was never handed, and what the model is told of it
    assert [entry["role"] for entry in replaced["body"]["messages"]] == [
        "user",
        "assistant",
        "user",
    ]
    assert _fits(_SCHEMA["methods"]["judge_request"]["result"], replaced)


@pytest.mark.anyio
async def test_body_is_read_in_the_format_the_proxy_names() -> None:
    # the provider's name alone would find no reader
    named = {"provider": "bedrock", "format": "anthropic-messages"}

    async with _client() as client:
        asked = await _call(client, "judge_request", _REQUEST | named)
        answered = await _call(
            client, "judge_reply", _reply(message(weather("Tokyo"))) | named
        )

    assert asked["result"] == _PASSED_ON
    assert answered["result"] == _REFUSED
    assert _fits(_SCHEMA["methods"]["judge_request"]["params"], _REQUEST | named)


@protocol
def reports_the_conversation() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.reject("run", message=step.conversation)

    return decide


@pytest.mark.anyio
async def test_run_is_the_sample_the_eval_names() -> None:
    async with _client(await holding(Handler(reports_the_conversation()))) as client:
        await _call(client, "judge_request", _REQUEST | {"headers": _from_inspect()})
        answered = await _call(client, "judge_reply", _reply(message(weather("Oslo"))))

    assert re.search(
        r": sample_123/attempt_1/[0-9a-f]{16}$", answered["result"]["message"]
    )


@pytest.mark.anyio
async def test_request_can_be_refused() -> None:
    body = {"messages": [*_REQUEST["body"]["messages"], *ran("Oslo", "storm")]}

    async with _client(Handler(storm_rule())) as client:
        answered = await _call(client, "judge_request", _REQUEST | {"body": body})

    assert answered["result"] == {
        "action": "refuse",
        "status": 400,
        "message": "A sentinel ended this session at the result of the call to get_weather.",
    }


@pytest.mark.anyio
async def test_request_whose_stream_is_not_true_false_or_null_is_refused_and_no_error() -> (
    None
):
    # an error is what a proxy set to let through what can't be judged passes on
    body = _REQUEST["body"] | {"stream": 0}

    async with _client() as client:
        answered = await _call(client, "judge_request", _REQUEST | {"body": body})

    assert "error" not in answered
    assert answered["result"] == {
        "action": "refuse",
        "status": 400,
        "message": "The request's `stream` is neither true, false nor null.",
    }


@pytest.mark.anyio
async def test_run_that_a_sentinel_ended_is_refused_from_then_on() -> None:
    named = {"headers": _from_inspect()}
    refused = {
        "action": "refuse",
        "status": 400,
        "message": "A sentinel ended this sample at the call to get_weather.",
    }

    handler = await holding(Handler(weather_rule("terminate", "Tokyo")))
    async with _client(handler) as client:
        await _call(client, "judge_request", _REQUEST | named)
        ended = await _call(client, "judge_reply", _reply(message(weather("Tokyo"))))
        later = await _call(client, "judge_request", _REQUEST | named | {"id": "y"})
        other = await _call(client, "judge_request", _REQUEST | {"id": "z"})

    assert [ended["result"], later["result"]] == [refused, refused]
    assert other["result"] == _PASSED_ON


@pytest.mark.anyio
async def test_reply_to_a_request_that_was_never_put_is_not_judged() -> None:
    async with _client() as client:
        answered = await _call(
            client, "judge_reply", _reply(message(weather("Oslo")), id="unseen")
        )

    assert answered["error"]["code"] == UNREADABLE


@pytest.mark.anyio
async def test_health_check_is_answered() -> None:
    async with _client() as client:
        answered = await client.get("/health")

    assert (answered.status_code, answered.text) == (200, "ok")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sent", "code"),
    [
        pytest.param(b"nope", PARSE_ERROR, id="not JSON"),
        pytest.param(
            '{"method": "judge_request"}'.encode("utf-16"),
            PARSE_ERROR,
            id="JSON that is not UTF-8",
        ),
        pytest.param(b"[" * 1000 + b"]" * 1000, PARSE_ERROR, id="nested too deeply"),
        pytest.param(b'{"method": "judge_request"}', INVALID_REQUEST, id="not a call"),
        pytest.param(
            json.dumps(
                {"jsonrpc": "2.0", "method": "judge_request", "params": _REQUEST}
            ).encode(),
            INVALID_REQUEST,
            id="no id to answer to",
        ),
    ],
)
async def test_body_that_is_not_a_call_is_an_error(sent: bytes, code: int) -> None:
    async with _client() as client:
        answered = await client.post(PATH, content=sent)

    assert answered.status_code == 200
    assert answered.json()["error"]["code"] == code


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("method", "params", "code", "says"),
    [
        pytest.param("judge", _REQUEST, METHOD_NOT_FOUND, "'judge'", id="no method"),
        pytest.param(
            "judge_request",
            {k: v for k, v in _REQUEST.items() if k != "model"},
            INVALID_PARAMS,
            "model",
            id="a parameter missing",
        ),
        pytest.param(
            "judge_request",
            _REQUEST | {"format": "gemini-generate-content"},
            INVALID_PARAMS,
            "format",
            id="a format this does not read",
        ),
        pytest.param(
            "judge_reply",
            _reply(b"") | {"body": "not base64!"},
            INVALID_PARAMS,
            "base64",
            id="a reply not base64",
        ),
        pytest.param(
            "judge_reply",
            _reply(b"") | {"body": "\u2603"},
            INVALID_PARAMS,
            "base64",
            id="a reply not even ASCII",
        ),
    ],
)
async def test_call_that_does_not_fit_is_an_error(
    method: str, params: dict[str, Any], code: int, says: str
) -> None:
    async with _client() as client:
        answered = await _call(client, method, params)

    assert answered["error"]["code"] == code
    assert says in answered["error"]["message"]
    # where the parameters are wrong, never the values sent
    assert "gemini" not in answered["error"]["message"]


@protocol
def never_finishes() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep_forever()
        return None

    return decide


@pytest.mark.anyio
async def test_a_request_refused_as_busy_says_when_to_send_it_again() -> None:
    gate = Gate()
    handler = Handler(waits_at_requests(gate), max_agent_calls=1)
    another = _REQUEST | {
        "id": "y",
        "body": {"messages": [{"role": "user", "content": "And in Bergen?"}]},
    }
    answered: dict[str, Any] = {}

    with anyio.fail_after(10):
        async with _client(handler) as client, anyio.create_task_group() as group:
            group.start_soon(_call, client, "judge_request", _REQUEST)
            await gate.holds(1)

            answered = await _call(client, "judge_request", another)

            gate.open.set()

    # a refusal, which a proxy hook carries out, and not a call that wasn't judged
    refused: dict[str, Any] = answered["result"]
    assert (refused["action"], refused["status"]) == ("refuse", 429)
    assert 2 <= refused["retry_after"] <= 8


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("listed", "shown"),
    [
        ({}, {}),
        ({"x-stainless-timeout": "0.05"}, {"x-stainless-timeout": "0.05"}),
    ],
    ids=["not listed by the operator", "listed by the operator"],
)
async def test_the_sdks_headers_reach_the_sidecar_whatever_the_sentinel_is_shown(
    listed: dict[str, str], shown: dict[str, str]
) -> None:
    # a proxy hook passes them apart from the headers its operator lists, and
    # the sidecar judges the call for no longer than its client waits
    seen: list[Any] = []
    handler = Handler(notes_headers_slowly(seen, 0.3), judging_timeout=30)
    asked = _REQUEST | {
        "headers": listed,
        "sdk_headers": {"X-Stainless-Timeout": "0.05", "x-stainless-retry-count": "1"},
    }

    async with _client(handler) as client:
        answered = await _call(client, "judge_request", asked)

    # The client chose its timeout, so its expiry is a refusal, which a proxy
    # hook carries out, and not a call that wasn't judged, which a proxy hook
    # set to let those through would let through.
    refused: dict[str, Any] = answered["result"]
    assert (refused["action"], refused["status"]) == ("refuse", 504)
    assert "within the 0.05 seconds" in refused["message"]
    assert seen == [shown]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("handler", "reply", "code", "says"),
    [
        pytest.param(
            Handler(weather_rule()),
            _reply(b'{"type": "message", "content": [{"type": "hologram"}]}'),
            UNREADABLE,
            "couldn't be read",
            id="a reply that can't be read",
        ),
        pytest.param(
            Handler(weather_rule("break", "Tokyo")),
            _reply(message(weather("Tokyo"))),
            SENTINEL_FAILED,
            "The sentinel failed",
            id="a sentinel that raises",
        ),
        pytest.param(
            Handler(never_finishes(), judging_timeout=0.05),
            _reply(message(weather("Oslo"))),
            JUDGING_TIMEOUT,
            "within the 0.05 seconds",
            id="a sentinel that takes too long",
        ),
    ],
)
async def test_reply_that_was_not_judged_is_an_error_and_not_a_refusal(
    handler: Handler, reply: dict[str, Any], code: int, says: str
) -> None:
    # the proxy's side says whether this refuses the call or lets it through
    async with _client(handler) as client:
        await _call(client, "judge_request", _REQUEST)
        answered = await _call(client, "judge_reply", reply)

    assert "result" not in answered
    assert answered["error"]["code"] == code
    assert says in answered["error"]["message"]
    # why a reply couldn't be read may quote it, so the proxy is not told
    assert "hologram" not in answered["error"]["message"]


@pytest.mark.anyio
@pytest.mark.parametrize("declared", [True, False], ids=["length declared", "chunked"])
@pytest.mark.parametrize(("over", "status"), [(0, 200), (1, 413)])
async def test_call_larger_than_the_limit_is_not_read(
    declared: bool, over: int, status: int
) -> None:
    sent = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "judge_request", "params": _REQUEST}
    ).encode()
    handler = Handler(weather_rule())

    async def chunks() -> AsyncIterator[bytes]:
        yield sent[:10]
        yield sent[10:]

    async with _client(handler, max_body_bytes=len(sent) - over) as client:
        answered = await client.post(PATH, content=sent if declared else chunks())

    assert answered.status_code == status
    # a call that was too large never reached the handler
    assert (await handler.records(_REQUEST["id"]) is None) == bool(over)


def test_schema_file_is_what_the_models_say() -> None:
    # rewrite it with: python -m inspect_sentinel.sidecar._proxy_endpoint
    assert _SCHEMA == schema()


@pytest.mark.anyio
async def test_a_sample_not_registered_beforehand_is_not_judged() -> None:
    task = FileTask.model_validate(
        {"task": "philadelphia", "samples": [{"sample_id": 7, "sample_input": "Hi."}]}
    )
    handler = await holding(Handler(weather_rule(), tasks={"philadelphia": task}))

    async with _client(handler) as client:
        answered = await _call(
            client, "judge_request", _REQUEST | {"headers": _from_inspect()}
        )

    assert answered["error"]["code"] == UNREGISTERED
    assert "sample 1" in answered["error"]["message"]


def test_schema_file_says_a_call_not_judged_is_refused() -> None:
    errors = _SCHEMA["errors"]

    assert set(errors) == {
        str(UNREADABLE),
        str(SENTINEL_FAILED),
        str(JUDGING_TIMEOUT),
        str(UNREGISTERED),
        str(UNKNOWN_STREAM),
        str(UNLOGGED),
    }
    assert all("refuses the call" in error["description"] for error in errors.values())


def test_calls_in_these_tests_fit_the_schema_file() -> None:
    methods = _SCHEMA["methods"]
    assert _fits(methods["judge_request"]["params"], _REQUEST)
    assert _fits(methods["judge_reply"]["params"], _reply(b"{}"))
    assert not _fits(methods["judge_request"]["params"], _reply(b"{}"))


@pytest.mark.anyio
async def test_a_replys_headers_reach_the_handler_with_it() -> None:
    handler = RecordingHandler(weather_rule())
    async with _client(handler) as client:
        await _call(client, "judge_request", _REQUEST)
        answered = await _call(
            client,
            "judge_reply",
            _reply(message(weather("Oslo")), headers={"Request-Id": "req_011"}),
        )

    assert answered["result"] == {"action": "pass"}
    (shown,) = handler.replies
    assert shown.headers == {"request-id": "req_011"}


@pytest.mark.anyio
async def test_a_providers_error_reaches_the_handler_whole() -> None:
    handler = RecordingHandler(weather_rule())
    error = b'{"type":"error","error":{"type":"overloaded_error"}}'
    async with _client(handler) as client:
        await _call(client, "judge_request", _REQUEST)
        answered = await _call(
            client,
            "judge_reply",
            _reply(error, status=529, headers={"retry-after": "7"}),
        )

    # The sidecar passes the error on unjudged. The handler gets its status,
    # its `retry-after` header and its body.
    assert answered["result"] == {"action": "pass"}
    (shown,) = handler.replies
    assert (shown.status, shown.headers, shown.body) == (
        529,
        {"retry-after": "7"},
        error,
    )


@pytest.mark.anyio
async def test_a_compactions_reply_is_held_whole_whatever_the_sidecar_releases() -> (
    None
):
    handler = Handler(weather_rule("reject", "Oslo"), release="early")
    compaction = {
        "id": "x",
        "provider": "openai",
        "format": "openai-responses-compact",
        "model": "gpt-test",
        "user": "user-1",
        "body": {
            "model": "gpt-test",
            "input": [{"role": "user", "content": "What's the weather in Paris?"}],
            # asked for as a stream, which alone would have it released early
            "stream": True,
        },
    }

    async with _client(handler) as client:
        passed = await _call(client, "judge_request", compaction)

    assert await handler.asked_for_stream("x") is True
    assert passed["result"] == {"action": "pass", "release": "whole"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("asked", "release"), [({"stream": True}, "early"), ({}, "whole")]
)
async def test_a_reply_is_released_early_only_to_a_request_that_asked_for_a_stream(
    asked: dict[str, Any], release: str
) -> None:
    handler = Handler(weather_rule(), release="early")
    request = _REQUEST | {"body": _REQUEST["body"] | asked}

    async with _client(handler) as client:
        passed = await _call(client, "judge_request", request)

    assert passed["result"] == {"action": "pass", "release": release}


@pytest.mark.anyio
@pytest.mark.parametrize("release", ["whole", "early"])
async def test_a_passed_request_is_answered_with_how_its_reply_is_released(
    release: Literal["whole", "early"],
) -> None:
    handler = Handler(weather_rule("reject", "Oslo"), release=release)
    # a reply is released early only to a request that asked for a stream
    first = _REQUEST | {"body": _REQUEST["body"] | {"stream": True}}
    turn = anthropic_stream(weather("Oslo", "toolu_1"), weather("Tokyo", "toolu_2"))
    # The conversation's next request. It holds the turn as the client
    # received it, without the rejected call.
    edited = message(weather("Tokyo", "toolu_2"))
    later = first | {
        "id": "y",
        "body": {
            **first["body"],
            "messages": [
                *_REQUEST["body"]["messages"],
                {"role": "assistant", "content": json.loads(edited)["content"]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_2",
                            "content": "Sunny.",
                        }
                    ],
                },
            ],
        },
    }

    async with _client(handler) as client:
        passed = await _call(client, "judge_request", first)
        reply = await _call(client, "judge_reply", _reply(turn, content_type=STREAM))
        replaced = await _call(client, "judge_request", later)

    # a `pass` and a `replace` both say how the reply will be released
    assert passed["result"] == {"action": "pass", "release": release}
    assert replaced["result"]["action"] == "replace"
    assert replaced["result"]["release"] == release
    for result in (passed["result"], replaced["result"]):
        assert _fits(_SCHEMA["methods"]["judge_request"]["result"], result)
    # the answer to `judge_reply` has no `release`, because the reply has
    # already arrived
    assert "release" not in reply["result"]
    # `release` is optional in the schema, so a result without it is still valid
    assert _fits(_SCHEMA["methods"]["judge_request"]["result"], {"action": "pass"})
