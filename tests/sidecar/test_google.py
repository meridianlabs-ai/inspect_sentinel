import base64
import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, cast

import httpx
import pytest
from google.genai._api_client import HttpResponse
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ContentImage,
    ContentToolUse,
    ContentVideo,
)
from inspect_ai.tool import ToolCallError, ToolFunction

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import AfterToolCall, BeforeGenerate, BeforeToolCall
from inspect_sentinel._types import Protocol, ProtocolGroup
from inspect_sentinel.sidecar import (
    ErrorEvent,
    Finished,
    Format,
    Handler,
    Pass,
    Refuse,
    Release,
    Replace,
    Reply,
    ReplyStart,
    Request,
    UnreadableError,
    read_reply,
    read_request,
)
from inspect_sentinel.sidecar._errors import error_body
from inspect_sentinel.sidecar._inspect_ai import gemini_contents
from inspect_sentinel.sidecar._inspect_client import withheld_turn
from inspect_sentinel.sidecar._reply_stream import BLANK_KEEPALIVE, KEEPALIVE
from inspect_sentinel.sidecar._wire import offered
from tests.sidecar._traffic import (
    JSON,
    STREAM,
    google_recorded,
    holding,
    inspect_headers,
    storm_rule,
    weather_rule,
)

_WHOLE: Format = "google-generate-content"
_STREAMED: Format = "google-stream-generate-content"

_SIGNATURE = base64.b64encode(b"the model's signature").decode()

_TOOLS = [
    {
        "functionDeclarations": [
            {
                "name": "get_weather",
                "description": "The weather in a city.",
                # as google-genai writes a declaration's schema
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"location": {"type": "STRING"}},
                    "required": ["location"],
                },
            }
        ]
    }
]

_ASKED = {"role": "user", "parts": [{"text": "Weather in Paris and Tokyo?"}]}


def _call(location: str, id: str | None = None, **more: Any) -> dict[str, Any]:
    call: dict[str, Any] = {"name": "get_weather", "args": {"location": location}}
    if id is not None:
        call["id"] = id
    return {"functionCall": call, **more}


# what a request sends beside its function declarations to have Gemini search
# as well, as inspect_ai's Google provider writes it: Gemini then writes each
# search it ran into the model's turn
_WITH_SEARCH: dict[str, Any] = {
    "tools": [*_TOOLS, {"googleSearch": {}}],
    "toolConfig": {
        "functionCallingConfig": {"mode": "VALIDATED"},
        "includeServerSideToolInvocations": True,
    },
}
_QUERIES = {"queries": ["weather in Paris"]}
_FOUND = {"search_suggestions": ["Paris weather today"]}


def _searched(
    tool: str | None = "GOOGLE_SEARCH_WEB", id: str = "search_1", **more: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    # a search Gemini ran itself: its call and its response, each signed,
    # which Gemini writes around the function calls of the same step
    named = {"id": id} | ({"toolType": tool} if tool is not None else {})
    return (
        {
            "toolCall": {**named, "args": _QUERIES, **more},
            "thoughtSignature": _SIGNATURE,
        },
        {
            "toolResponse": {**named, "response": _FOUND},
            "thoughtSignature": _SIGNATURE,
        },
    )


def _response(*parts: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": list(parts)},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "totalTokenCount": 15,
        },
        "modelVersion": "gemini-test",
    }


def _streamed(*parts: dict[str, Any]) -> bytes:
    # each part in a chunk of its own, the last with the finish reason, as
    # Gemini streams a turn
    chunks = [
        {"candidates": [{"content": {"role": "model", "parts": [part]}, "index": 0}]}
        for part in parts[:-1]
    ]
    chunks.append(_response(parts[-1]))
    return b"".join(f"data: {json.dumps(chunk)}\r\n\r\n".encode() for chunk in chunks)


def _body(*parts: dict[str, Any], stream: bool) -> bytes:
    return _streamed(*parts) if stream else json.dumps(_response(*parts)).encode()


def _request(
    *contents: dict[str, Any],
    id: str = "x",
    stream: bool = False,
    headers: dict[str, str] | None = None,
    **fields: Any,
) -> Request:
    return Request(
        id=id,
        provider="google",
        model="gemini-test",
        user="user-1",
        body=json.dumps(
            {"contents": [_ASKED, *contents], "tools": _TOOLS} | fields
        ).encode(),
        format=_STREAMED if stream else _WHOLE,
        headers=headers or {},
    )


def _reply(body: bytes, *, id: str = "x", stream: bool = False) -> Reply:
    return Reply(
        id=id,
        provider="google",
        model="gemini-test",
        user="user-1",
        status=200,
        content_type=STREAM if stream else JSON,
        body=body,
        format=_STREAMED if stream else _WHOLE,
    )


def _parts(body: bytes, *, stream: bool) -> list[dict[str, Any]]:
    # the model's parts, as google-genai reads them
    chunks = _sdk_chunks(body) if stream else [json.loads(body)]
    return [
        part
        for chunk in chunks
        for candidate in chunk.get("candidates", [])
        for part in candidate["content"]["parts"]
    ]


def _sdk_chunks(body: bytes) -> list[dict[str, Any]]:
    # a stream's chunks, as google-genai's own reader reads them
    response = HttpResponse({}, response_stream=httpx.Response(200, content=body))
    return cast("list[dict[str, Any]]", list(response.segments()))


def _contents(body: bytes) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", json.loads(body)["contents"])


@protocol
def noting_calls(seen: list[str]) -> Protocol:
    """Let every call go, noting each by the id the sentinel is shown it under."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        seen.append(step.call.id)
        return Decision.proceed()

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_a_call_without_an_id_is_handed_out_under_one_the_sidecar_issued(
    stream: bool,
) -> None:
    seen: list[str] = []
    handler = Handler(noting_calls(seen))
    await handler.request(_request(stream=stream))

    answer = await handler.reply(
        _reply(
            _body(_call("Paris"), _call("Tokyo", "gemini_1"), stream=stream),
            stream=stream,
        )
    )

    # the client is handed the call under the id the sentinel judged it by;
    # a call Gemini gave an id keeps it
    assert isinstance(answer, Replace)
    handed = [part["functionCall"]["id"] for part in _parts(answer.body, stream=stream)]
    assert handed == seen
    assert handed[0].startswith("call_sentinel_") and handed[1] == "gemini_1"


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_a_reply_whose_calls_have_ids_passes_as_it_came(stream: bool) -> None:
    handler = Handler(noting_calls([]))
    await handler.request(_request(stream=stream))

    answer = await handler.reply(
        _reply(_body(_call("Paris", "gemini_1"), stream=stream), stream=stream)
    )

    assert answer == Pass()


@pytest.mark.anyio
async def test_a_reply_call_with_no_id_is_never_read() -> None:
    # the handler issues one first; inspect_ai's reader would make one up
    with pytest.raises(UnreadableError, match="without an id"):
        await read_reply(
            "google", JSON, json.dumps(_response(_call("Paris"))).encode(), _WHOLE
        )


_CODE = {"executableCode": {"language": "PYTHON", "code": "print(6 * 7)"}}
_RAN = {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "42"}}


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize(
    ("parts", "read"),
    [
        ((_CODE, _RAN, {"text": "It is 42."}), True),
        ((_RAN, {"text": "It is 42."}), False),
        ((_CODE, {"text": "Running it."}, _RAN), False),
    ],
    ids=["after its code", "alone", "apart from its code"],
)
async def test_the_result_of_code_gemini_ran_is_read_only_after_the_code(
    parts: tuple[dict[str, Any], ...], read: bool, stream: bool
) -> None:
    # inspect_ai's reader takes a result from the part right after the code
    # and leaves out any other, which the client would still be sent
    body = _body(*parts, stream=stream)
    content_type = STREAM if stream else JSON
    format = _STREAMED if stream else _WHOLE
    if not read:
        with pytest.raises(UnreadableError, match="doesn't follow the code"):
            await read_reply("google", content_type, body, format)
        return
    reply = await read_reply("google", content_type, body, format)
    used = [part for part in reply.message.content if isinstance(part, ContentToolUse)]
    assert [(part.arguments, part.result) for part in used] == [("print(6 * 7)", "42")]


@pytest.mark.anyio
async def test_a_streamed_call_on_a_candidate_with_a_null_index_is_read() -> None:
    # protobuf's JSON reads a null as the default, the first candidate, as
    # google-genai shows it to the client
    first = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [_call("Paris", "gemini_1")]},
                "index": None,
            }
        ]
    }
    body = f"data: {json.dumps(first)}\r\n\r\n".encode() + _streamed({"text": ""})

    reply = await read_reply("google", STREAM, body, _STREAMED)

    assert [call.id for call in reply.message.tool_calls or []] == ["gemini_1"]


@pytest.mark.anyio
async def test_a_call_is_judged_with_the_arguments_it_runs_with() -> None:
    # inspect_ai's reader drops `safety_decision` from any call's arguments,
    # which the client runs with
    call = _call("Paris", "gemini_1")
    call["functionCall"]["args"]["safety_decision"] = {"decision": "allowed"}
    sent = call["functionCall"]["args"]

    reply = await read_reply(
        "google", JSON, json.dumps(_response(call)).encode(), _WHOLE
    )
    request = await read_request(
        "google",
        json.dumps({"contents": [_ASKED, {"role": "model", "parts": [call]}]}).encode(),
        _WHOLE,
    )

    assert [call.arguments for call in reply.message.tool_calls or []] == [sent]
    turn = request[-1]
    assert isinstance(turn, ChatMessageAssistant)
    assert [call.arguments for call in turn.tool_calls or []] == [sent]


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_a_search_gemini_ran_goes_round_as_gemini_wrote_it(stream: bool) -> None:
    # as gemini-3.1-pro-preview orders a step that searches and calls a function
    search, found = _searched()
    seen: list[str] = []
    handler = Handler(noting_calls(seen))
    await handler.request(_request(stream=stream, **_WITH_SEARCH))

    answer = await handler.reply(
        _reply(_body(search, _call("Paris"), found, stream=stream), stream=stream)
    )

    # The function call alone is put to the sentinel as a call, and given an
    # id. The search is no call of the client's: it keeps the id Gemini gave.
    assert isinstance(answer, Replace)
    handed = _parts(answer.body, stream=stream)
    (issued,) = seen
    assert handed == [search, _call("Paris", issued), found]

    again = await handler.request(
        _request(
            {"role": "model", "parts": handed},
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": issued,
                            "name": "get_weather",
                            "response": {"output": "sunny"},
                        }
                    }
                ],
            },
            id="y",
            stream=stream,
            **_WITH_SEARCH,
        )
    )

    # the next request is read, and Gemini is sent the turn it made
    assert isinstance(again, Replace)
    turn, results = _contents(again.body)[1:]
    assert turn["parts"] == [search, _call("Paris"), found]
    assert [part["functionResponse"].get("id") for part in results["parts"]] == [None]


@pytest.mark.anyio
@pytest.mark.parametrize("tool", ["GOOGLE_SEARCH_WEB", "GOOGLE_SEARCH_IMAGE"])
async def test_a_search_gemini_ran_is_read_as_content_of_the_turn(tool: str) -> None:
    search, found = _searched(tool)
    parts = [search, _call("Paris", "gemini_1"), found]

    reply = await read_reply(
        "google", JSON, json.dumps(_response(*parts)).encode(), _WHOLE
    )
    request = await read_request(
        "google",
        json.dumps({"contents": [_ASKED, {"role": "model", "parts": parts}]}).encode(),
        _WHOLE,
    )

    # as inspect_ai's Google provider reads one: what was searched for and
    # what was found, as a server's tool use in the turn's content, and
    # never among the calls the client is to run
    for turn in (reply.message, request[-1]):
        assert isinstance(turn, ChatMessageAssistant)
        (use,) = [item for item in turn.content if isinstance(item, ContentToolUse)]
        assert (use.tool_type, use.id, use.name) == ("web_search", "search_1", tool)
        assert (json.loads(use.arguments), json.loads(use.result)) == (_QUERIES, _FOUND)
        assert [call.id for call in turn.tool_calls or []] == ["gemini_1"]


_RECORDED = google_recorded()


def _recorded(case: str) -> list[Any]:
    # the requests recorded for a case, from each client and to each API
    return [
        pytest.param(sent, id=f"{sent['client']}, {sent['api']}")
        for sent in _RECORDED
        if sent["case"] == case
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "sent",
    [
        pytest.param(sent, id=f"{sent['client']}, {sent['api']}, {sent['case']}")
        for sent in _RECORDED
    ],
)
async def test_every_request_google_genai_sends_is_read(sent: dict[str, Any]) -> None:
    # google-genai writes some fields by Gemini's JSON names and some by its
    # own, such as `mime_type` and `tool_type`, and Gemini takes both
    body = json.dumps(sent["body"]).encode()

    if sent["case"] == "a clipped video":
        # however its fields are named, Inspect's video can't hold the clip
        with pytest.raises(UnreadableError, match="videoMetadata"):
            await read_request("google", body, _WHOLE)
    else:
        assert await read_request("google", body, _WHOLE)
    offered("google", body, _WHOLE)


@pytest.mark.anyio
@pytest.mark.parametrize("sent", _recorded("function responses in a tool content"))
async def test_a_response_google_genai_sends_in_a_tool_content_is_read(
    sent: dict[str, Any],
) -> None:
    # google-genai's README sends a function's response in a content of its
    # own, in the role `tool`
    messages = await read_request("google", json.dumps(sent["body"]).encode(), _WHOLE)

    result = messages[-1]
    assert isinstance(result, ChatMessageTool) and result.tool_call_id == "call_1"
    assert result.function == "get_current_weather"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "sent",
    _recorded("media as Part objects") + _recorded("media as snake_case dicts"),
)
async def test_media_google_genai_sends_is_read(sent: dict[str, Any]) -> None:
    (asked,) = await read_request("google", json.dumps(sent["body"]).encode(), _WHOLE)

    image, video = asked.content[:2]
    assert isinstance(image, ContentImage) and isinstance(video, ContentVideo)
    assert image.image.startswith("data:image/png;base64,")
    assert (video.video, video.format) == ("gs://bucket/clip.mp4", "mp4")


@pytest.mark.anyio
@pytest.mark.parametrize("sent", _recorded("function response with media parts"))
async def test_media_in_a_response_google_genai_sends_is_read(
    sent: dict[str, Any],
) -> None:
    messages = await read_request("google", json.dumps(sent["body"]).encode(), _WHOLE)

    result = messages[-1]
    assert isinstance(result, ChatMessageTool) and result.tool_call_id == "call-1"
    assert [type(item) for item in result.content[1:]] == [ContentImage]


@pytest.mark.anyio
@pytest.mark.parametrize("sent", _recorded("replayed search parts"))
async def test_a_search_google_genai_sends_back_is_read(sent: dict[str, Any]) -> None:
    # on the Gemini API google-genai writes the search's `tool_type`
    messages = await read_request("google", json.dumps(sent["body"]).encode(), _WHOLE)

    turn = messages[1]
    assert isinstance(turn, ChatMessageAssistant)
    (use,) = [item for item in turn.content if isinstance(item, ContentToolUse)]
    assert (use.tool_type, use.id, use.name) == (
        "web_search",
        "search-1",
        "GOOGLE_SEARCH_WEB",
    )
    assert [call.id for call in turn.tool_calls or []] == ["call-1"]


@pytest.mark.parametrize(
    "sent",
    _recorded("tools and an allowed function") + _recorded("tools, one forced"),
)
def test_the_tools_google_genai_sends_are_read(sent: dict[str, Any]) -> None:
    # `parameters_json_schema`, and on Vertex AI `allowed_function_names`
    read = offered("google", json.dumps(sent["body"]).encode(), _WHOLE)

    (tool,) = read.tools
    assert (tool.name, list(tool.parameters.properties), tool.parameters.required) == (
        "get_weather",
        ["location"],
        ["location"],
    )
    assert read.tool_choice == ToolFunction(name="get_weather")
    assert read.config.max_tokens == 50


@pytest.mark.parametrize("sent", _recorded("tools, any"))
def test_every_tool_inspect_offers_is_read_with_its_parameters(
    sent: dict[str, Any],
) -> None:
    read = offered("google", json.dumps(sent["body"]).encode(), _WHOLE)

    assert [(tool.name, list(tool.parameters.properties)) for tool in read.tools] == [
        ("get_weather", ["location"]),
        ("get_time", []),
    ]
    assert read.tool_choice == "any"


@pytest.mark.parametrize("sent", _recorded("a declaration with Gemini's own schema"))
def test_a_schema_of_geminis_own_is_read_by_its_fields_and_not_its_properties(
    sent: dict[str, Any],
) -> None:
    # google-genai writes a schema's `any_of` and `min_items`, beside a
    # property the declaration itself names `max_results`
    read = offered("google", json.dumps(sent["body"]).encode(), _WHOLE)

    find = next(tool for tool in read.tools if tool.name == "find")
    assert list(find.parameters.properties) == ["max_results", "tags"]
    either = find.parameters.properties["max_results"].anyOf
    assert [held.type for held in either or []] == ["integer", "null"]
    assert find.parameters.properties["tags"].type == "array"


def test_a_schemas_types_are_read_and_the_values_it_gives_are_left() -> None:
    # A schema of Gemini's own writes its types in capitals. A value it gives
    # as a default is the declaration's own, whatever its keys are called, and
    # so is the name of a property.
    declared = {
        "functionDeclarations": [
            {
                "name": "grant",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "type": {"type": "STRING", "enum": ["ADMIN", "USER"]},
                        "role": {"type": "OBJECT", "default": {"type": "ADMIN"}},
                        "tags": {"type": "ARRAY", "items": {"type": "STRING"}},
                    },
                },
            }
        ]
    }
    body = json.dumps({"contents": [_ASKED], "tools": [declared]}).encode()

    (tool,) = offered("google", body, _WHOLE).tools

    properties = tool.parameters.properties
    assert (properties["type"].type, properties["type"].enum) == (
        "string",
        ["ADMIN", "USER"],
    )
    assert (properties["role"].type, properties["role"].default) == (
        "object",
        {"type": "ADMIN"},
    )
    items = properties["tags"].items
    assert items is not None and items.type == "string"


@pytest.mark.parametrize(
    ("field", "kind"),
    [("responseSchema", "OBJECT"), ("responseJsonSchema", "object")],
)
def test_a_response_schemas_types_are_read_and_the_values_it_gives_are_left(
    field: str, kind: str
) -> None:
    # inspect_ai's own reader lowers every `type` in a response schema, the
    # one in a value the schema gives as a default among them
    schema = {
        "type": kind,
        "properties": {
            "role": {"type": kind, "default": {"type": "ADMIN"}},
            "tags": {
                "type": kind.replace("object", "array").replace("OBJECT", "ARRAY")
            },
        },
    }
    body = json.dumps({"contents": [_ASKED], "generationConfig": {field: schema}})

    config = offered("google", body.encode(), _WHOLE).config

    assert config.response_schema is not None
    read = config.response_schema.json_schema
    properties = read.properties or {}
    assert (read.type, properties["tags"].type) == ("object", "array")
    assert (properties["role"].type, properties["role"].default) == (
        "object",
        {"type": "ADMIN"},
    )


def test_a_request_with_a_response_schema_of_each_kind_is_unreadable() -> None:
    # Gemini's API takes one or the other, so nothing says which it answers by
    schema = {"type": "object", "properties": {"role": {"type": "string"}}}
    settings = {"responseSchema": schema, "response_json_schema": schema}
    body = json.dumps({"contents": [_ASKED], "generationConfig": settings})

    with pytest.raises(UnreadableError, match="both"):
        offered("google", body.encode(), _WHOLE)


_SCHEMA = {"type": "object", "properties": {"role": {"type": "string"}}}


@pytest.mark.parametrize(
    ("format", "read"),
    [
        ({"text": {"mimeType": "TEXT_PLAIN"}}, True),
        ([{"text": {"mimeType": "text/plain"}}, {"audio": {"mimeType": "MP3"}}], True),
        ({"text": {"mimeType": "APPLICATION_JSON", "schema": _SCHEMA}}, False),
        ([{"text": {"mimeType": "application/json", "schema": _SCHEMA}}], False),
    ],
    ids=["plain text", "list", "schema", "schema in a list"],
)
def test_a_response_format_is_read_unless_it_holds_a_schema(
    format: object, read: bool
) -> None:
    # Gemini takes a response schema under `responseFormat` too
    settings = {"responseFormat": format}
    body = json.dumps({"contents": [_ASKED], "generationConfig": settings})

    if read:
        offered("google", body.encode(), _WHOLE)
        return
    with pytest.raises(UnreadableError, match="responseFormat"):
        offered("google", body.encode(), _WHOLE)


@pytest.mark.parametrize("sent", _recorded("generation settings"))
def test_the_settings_google_genai_sends_are_read(sent: dict[str, Any]) -> None:
    config = offered("google", json.dumps(sent["body"]).encode(), _WHOLE).config

    assert (config.max_tokens, config.reasoning_tokens) == (40, 128)
    assert config.response_schema is not None
    properties = config.response_schema.json_schema.properties or {}
    assert [held.type for held in properties["max_results"].anyOf or []] == [
        "integer",
        "null",
    ]


@pytest.mark.anyio
async def test_a_call_under_the_name_geminis_api_defines_is_known_by_its_id() -> None:
    # A client may write any field by the name Gemini's API definition gives
    # it, as Google's own examples do, and Gemini takes it
    seen: list[tuple[ChatMessageAssistant | None, Sequence[ChatMessage] | None]] = []
    handler = Handler(noting_results(seen))
    await handler.request(_request(id="a"))
    answer = await handler.reply(_reply(_body(_call("Paris"), stream=False), id="a"))
    assert isinstance(answer, Replace)
    (part,) = _parts(answer.body, stream=False)
    issued = part["functionCall"]["id"]

    again = await handler.request(
        _request(
            {"role": "model", "parts": [{"function_call": part["functionCall"]}]},
            {
                "role": "user",
                "parts": [
                    {
                        "function_response": {
                            "id": issued,
                            "name": "get_weather",
                            "response": {"output": "sunny"},
                        }
                    }
                ],
            },
            id="b",
        )
    )

    # the result is judged as its call's
    ((made, _),) = seen
    assert made is not None
    assert [call.id for call in made.tool_calls or []] == [issued]
    # and Gemini is sent both as the client named them, without the issued id
    assert isinstance(again, Replace)
    turn, results = _contents(again.body)[1:]
    assert turn["parts"] == [
        {"function_call": {"name": "get_weather", "args": {"location": "Paris"}}}
    ]
    assert results["parts"] == [
        {
            "function_response": {
                "name": "get_weather",
                "response": {"output": "sunny"},
            }
        }
    ]


def test_the_recorded_streams_ask_for_events() -> None:
    # google-genai asks for a stream as server-sent events, on every version
    # recorded: a request for one in Gemini's other form, a JSON array, is
    # refused before it reaches Gemini (the Envoy shim)
    asked = {sent["stream_query"] for sent in _RECORDED if "stream_query" in sent}
    assert asked == {"alt=sse"}


@protocol
def notes_input_and_ends_at_a_storm(seen: list[ChatMessage]) -> ProtocolGroup:
    """Note what each request sends the model, and end the run at a result that reports a storm."""

    async def before(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        seen.extend(step.input)
        return Decision.proceed()

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.terminate("a storm") if "storm" in step.result.text else None

    return ProtocolGroup(before, after)


@pytest.mark.anyio
async def test_a_request_call_with_no_id_is_judged_and_answered_by_no_result() -> None:
    # A call of a reply the sidecar never saw, with a response that names no
    # call: the response says its function and what a storm is, and is still
    # no call's result.
    seen: list[ChatMessage] = []
    request = _request(
        {"role": "model", "parts": [_call("Paris")]},
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "name": "get_weather",
                        "response": {"output": "storm"},
                    }
                }
            ],
        },
    )

    answer = await Handler(notes_input_and_ends_at_a_storm(seen)).request(request)

    # not unreadable, no result judged, and sent on as the client wrote it
    assert answer == Pass()
    (call,) = [
        call
        for message in seen
        if isinstance(message, ChatMessageAssistant)
        for call in message.tool_calls or []
    ]
    assert (call.function, call.arguments) == ("get_weather", {"location": "Paris"})
    # read under an id of its own that the request never holds
    assert call.id.encode() not in request.body
    (result,) = [message for message in seen if isinstance(message, ChatMessageTool)]
    assert result.tool_call_id is None


async def _issued(handler: Handler, stream: bool = False) -> str:
    # the id issued for a call to Paris Gemini gave none
    await handler.request(_request(id="a", stream=stream))
    answer = await handler.reply(
        _reply(_body(_call("Paris"), stream=stream), id="a", stream=stream)
    )
    assert isinstance(answer, Replace)
    (part,) = _parts(answer.body, stream=stream)
    return cast(str, part["functionCall"]["id"])


@pytest.mark.anyio
async def test_gemini_is_sent_no_id_it_did_not_make() -> None:
    handler = Handler(noting_calls([]))
    issued = await _issued(handler)
    # an id the sidecar didn't issue, however it looks, is the model's own
    alike = "call_sentinel_" + "0" * 24

    answer = await handler.request(
        _request(
            {
                "role": "model",
                "parts": [
                    {"text": f"I'll call {issued}."},
                    # arguments that say the id, which are left as they are
                    _call(issued, issued),
                    _call("Tokyo", "gemini_1"),
                    _call("Lima", alike),
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": id,
                            "name": "get_weather",
                            "response": {"output": f"sunny, said {issued}"},
                        }
                    }
                    for id in (issued, "gemini_1", alike)
                ],
            },
            id="b",
        )
    )

    # only the fields that name the call lose the id the sidecar issued
    assert isinstance(answer, Replace)
    turn, results = _contents(answer.body)[1:]
    assert turn["parts"] == [
        {"text": f"I'll call {issued}."},
        {"functionCall": {"name": "get_weather", "args": {"location": issued}}},
        _call("Tokyo", "gemini_1"),
        _call("Lima", alike),
    ]
    assert [part["functionResponse"].get("id") for part in results["parts"]] == [
        None,
        "gemini_1",
        alike,
    ]
    assert all(
        part["functionResponse"]["response"] == {"output": f"sunny, said {issued}"}
        for part in results["parts"]
    )


@pytest.mark.anyio
async def test_a_request_that_holds_no_issued_id_passes_as_it_came() -> None:
    handler = Handler(noting_calls([]))
    await _issued(handler)

    answer = await handler.request(
        _request({"role": "model", "parts": [_call("Tokyo", "gemini_1")]}, id="b")
    )

    assert answer == Pass()


@pytest.mark.anyio
async def test_a_gemini_request_without_its_format_is_not_judged() -> None:
    with pytest.raises(UnreadableError, match="gives its `format`"):
        await Handler(noting_calls([])).request(replace(_request(), format=None))


@pytest.mark.anyio
async def test_the_endpoint_not_the_body_says_whether_the_reply_is_a_stream() -> None:
    handler = Handler(noting_calls([]))
    # a body's `stream`, which Gemini doesn't read, names no mode
    asked = await handler.request(
        replace(
            _request(stream=True),
            body=json.dumps({"contents": [_ASKED], "stream": "yes"}).encode(),
        )
    )
    assert asked == Pass()

    with pytest.raises(UnreadableError, match="not a stream"):
        await handler.reply(_reply(_body(_call("Paris", "gemini_1"), stream=False)))


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_a_turn_with_a_rejected_call_is_refused_whole(stream: bool) -> None:
    handler = Handler(weather_rule("reject", "Tokyo"))
    await handler.request(_request(id="a", stream=stream))

    refused = await handler.reply(
        _reply(
            _body(
                _call("Paris"),
                _call("Tokyo", thoughtSignature=_SIGNATURE),
                stream=stream,
            ),
            id="a",
            stream=stream,
        )
    )
    again = await handler.request(_request(id="b", stream=stream))

    # Paris, which ran in no turn, is told it didn't run
    assert refused == Refuse(
        400, "A sentinel rejected the call to get_weather: Tokyo is not allowed."
    )
    assert isinstance(again, Replace)
    turn, results = _contents(again.body)[1:]
    # as the model made the turn: no ids, and the call's own signature
    assert turn == {
        "role": "model",
        "parts": [
            {"functionCall": {"name": "get_weather", "args": {"location": "Paris"}}},
            {
                "functionCall": {"name": "get_weather", "args": {"location": "Tokyo"}},
                "thoughtSignature": _SIGNATURE,
            },
        ],
    }
    assert [part["functionResponse"] for part in results["parts"]] == [
        {"name": "get_weather", "response": {"error": error}}
        for error in (
            "This call was not run, because another call in the same turn was rejected.",
            "Tokyo is not allowed.",
        )
    ]


@pytest.mark.anyio
async def test_a_refused_turn_goes_back_with_the_search_gemini_ran_in_it() -> None:
    search, found = _searched()
    handler = Handler(weather_rule("reject", "Paris"))
    await handler.request(_request(id="a", **_WITH_SEARCH))

    refused = await handler.reply(
        _reply(_body(search, _call("Paris"), found, stream=False), id="a")
    )
    again = await handler.request(_request(id="b", **_WITH_SEARCH))

    # in the order Gemini wrote the step, which it refuses in any other
    assert isinstance(refused, Refuse) and isinstance(again, Replace)
    turn, results = _contents(again.body)[1:]
    assert turn["parts"] == [search, _call("Paris"), found]
    assert [part["functionResponse"]["response"] for part in results["parts"]] == [
        {"error": "Paris is not allowed."}
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_a_changed_call_goes_out_with_its_new_arguments(stream: bool) -> None:
    handler = Handler(weather_rule("modify", "Tokyo"))
    await handler.request(_request(stream=stream))

    answer = await handler.reply(
        _reply(_body(_call("Paris"), _call("Tokyo"), stream=stream), stream=stream)
    )

    assert isinstance(answer, Replace)
    assert [
        part["functionCall"]["args"] for part in _parts(answer.body, stream=stream)
    ] == [{"location": "Paris"}, {"location": "Oslo"}]


# a function the client declared under the name of Inspect's computer tool,
# which inspect_ai's provider writes as one of Gemini's computer-use actions
_COMPUTER = [
    {
        "functionDeclarations": [
            {
                "name": "computer",
                "description": "Look up the weather on a computer.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"location": {"type": "STRING"}},
                },
            }
        ]
    }
]


def _computer(location: str, **more: Any) -> dict[str, Any]:
    return {
        "functionCall": {"name": "computer", "args": {"location": location}},
        **more,
    }


# a turn of signed calls to `computer`, with text between them, as Gemini 3
# signs a step's first call
_COMPUTER_TURN = (
    _computer("Paris", thoughtSignature=_SIGNATURE),
    {"text": "And now Tokyo."},
    _computer("Tokyo", thoughtSignature=_SIGNATURE),
)


@pytest.mark.anyio
@pytest.mark.parametrize("action", ["reject", "modify"])
async def test_a_function_named_computer_goes_back_under_its_own_name(
    action: str,
) -> None:
    handler = Handler(weather_rule(action, "Tokyo"))
    await handler.request(_request(id="a", tools=_COMPUTER))

    answer = await handler.reply(_reply(_body(*_COMPUTER_TURN, stream=False), id="a"))

    if action == "modify":
        assert isinstance(answer, Replace)
        parts = _parts(answer.body, stream=False)
        calls = [part["functionCall"] for part in parts if "functionCall" in part]
        assert [(call["name"], call["args"]) for call in calls] == [
            ("computer", {"location": "Paris"}),
            ("computer", {"location": "Oslo"}),
        ]
        # the client sends the turn back as it ran it, and the model is sent
        # its own turn
        ran = {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": call["id"],
                        "name": "computer",
                        "response": {"output": "Sunny."},
                    }
                }
                for call in calls
            ],
        }
        again = await handler.request(
            _request({"role": "model", "parts": parts}, ran, id="b", tools=_COMPUTER)
        )
        assert isinstance(again, Replace)
        assert _contents(again.body)[1] == {
            "role": "model",
            "parts": list(_COMPUTER_TURN),
        }
        return
    assert isinstance(answer, Refuse)
    again = await handler.request(_request(id="b", tools=_COMPUTER))
    assert isinstance(again, Replace)
    turn, results = _contents(again.body)[1:]
    # each call in its place, with its signature
    assert turn == {"role": "model", "parts": list(_COMPUTER_TURN)}
    assert [part["functionResponse"]["name"] for part in results["parts"]] == [
        "computer",
        "computer",
    ]


@pytest.mark.anyio
async def test_a_turn_with_a_call_and_audio_is_unreadable() -> None:
    # inspect_ai writes audio back only by uploading it, which a turn written
    # back with a call taken out can't do
    audio = {"inlineData": {"mimeType": "audio/wav", "data": "aGk="}}
    turn = {"role": "model", "parts": [audio, _call("Paris", "gemini_1")]}
    with pytest.raises(UnreadableError, match="media other than an image"):
        await read_request(
            "google", json.dumps({"contents": [_ASKED, turn]}).encode(), _WHOLE
        )
    # without a call, the turn is never written back, and is read
    alone = {"role": "model", "parts": [audio]}
    await read_request(
        "google", json.dumps({"contents": [_ASKED, alone]}).encode(), _WHOLE
    )


@pytest.mark.anyio
@pytest.mark.parametrize("matched", [False, True], ids=["alone", "after an end"])
async def test_a_response_that_names_no_call_the_request_holds_is_left_unmatched(
    matched: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # as google-genai's automatic function calling once wrote one, and an
    # agent that builds its responses with `Part.from_function_response`
    # does: no id
    unmatched = [
        {"functionResponse": {"name": "get_weather", "response": {"output": "storm"}}},
        {
            "functionResponse": {
                "id": "gemini_2",
                "name": "get_weather",
                "response": {"output": "storm"},
            }
        },
    ]
    # a result of the call's own, which ends the session
    ends = {
        "functionResponse": {
            "id": "gemini_1",
            "name": "get_weather",
            "response": {"output": "storm"},
        }
    }
    answer = await Handler(storm_rule()).request(
        _request(
            {"role": "model", "parts": [_call("Paris", "gemini_1")]},
            {"role": "user", "parts": [ends, *unmatched] if matched else unmatched},
        )
    )

    # neither is any call's result, so neither is judged as one, and the
    # log says so, whatever the results judged decide
    assert (answer == Pass()) != matched
    assert any(
        "2 Gemini function response(s) that match no earlier call"
        in record.getMessage()
        for record in caplog.records
    )


@protocol
def noting_results(
    seen: list[tuple[ChatMessageAssistant | None, Sequence[ChatMessage] | None]],
) -> Protocol:
    """Let every result go, noting the reply each result's call was handed out in, and what the model was sent for it."""

    async def decide(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        seen.append((step.assistant_message, step.input))
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_result_is_matched_to_its_call_in_the_conversation_it_was_made_in() -> (
    None
):
    seen: list[tuple[ChatMessageAssistant | None, Sequence[ChatMessage] | None]] = []
    handler = Handler(noting_results(seen), run_header="x-run")
    run = {"x-run": "session-1"}
    await handler.request(_request(id="a", headers=run))
    answer = await handler.reply(_reply(_body(_call("Paris"), stream=False), id="a"))
    assert isinstance(answer, Replace)
    (part,) = _parts(answer.body, stream=False)
    issued = part["functionCall"]["id"]

    # the client changed how the conversation opens, so the request is of
    # another conversation of the run
    await handler.request(
        _request(
            {"role": "model", "parts": [part]},
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": issued,
                            "name": "get_weather",
                            "response": {"output": "sunny"},
                        }
                    }
                ],
            },
            id="b",
            headers=run,
            systemInstruction={"parts": [{"text": "Answer briefly."}]},
        )
    )

    ((made, input),) = seen
    assert made is not None
    assert [call.id for call in made.tool_calls or []] == [issued]
    # what the model was sent for the call, in the conversation that made it
    assert [message.text for message in input or []] == ["Weather in Paris and Tokyo?"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("role", "field"),
    [
        ("user", "functionResponse"),
        ("tool", "functionResponse"),
        ("model", "functionResponse"),
        ("model", "function_response"),
    ],
    ids=["user", "tool", "model", "model snake_case"],
)
async def test_a_result_is_judged_in_every_role_a_response_is_sent_in(
    role: str,
    field: str,
) -> None:
    seen: list[tuple[ChatMessageAssistant | None, Sequence[ChatMessage] | None]] = []
    handler = Handler(noting_results(seen), run_header="x-run")
    run = {"x-run": "session-1"}
    await handler.request(_request(id="a", headers=run))
    answer = await handler.reply(_reply(_body(_call("Paris"), stream=False), id="a"))
    assert isinstance(answer, Replace)
    (part,) = _parts(answer.body, stream=False)
    issued = part["functionCall"]["id"]

    again = await handler.request(
        _request(
            {"role": "model", "parts": [part]},
            {
                "role": role,
                "parts": [
                    {
                        field: {
                            "id": issued,
                            "name": "get_weather",
                            "response": {"output": "sunny"},
                        }
                    }
                ],
            },
            id="b",
            headers=run,
        )
    )

    ((made, _),) = seen
    assert made is not None
    assert [call.id for call in made.tool_calls or []] == [issued]
    assert isinstance(again, Replace)
    _, results = _contents(again.body)[1:]
    assert results["role"] == role
    assert [entry[field].get("id") for entry in results["parts"]] == [None]


_AGAIN = {"text": "Please try again."}


@pytest.mark.anyio
@pytest.mark.parametrize(
    "beside", [True, False], ids=["beside the last responses", "on its own"]
)
async def test_a_run_with_no_name_stays_ended_when_the_user_writes_again(
    beside: bool,
) -> None:
    # a run no eval names, ended at its second turn
    handler = Handler(weather_rule("terminate", "Tokyo"))
    await handler.request(_request(id="a"))
    answer = await handler.reply(_reply(_body(_call("Oslo"), stream=False), id="a"))
    assert isinstance(answer, Replace)
    (part,) = _parts(answer.body, stream=False)
    turn = {"role": "model", "parts": [part]}
    ran = {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "id": part["functionCall"]["id"],
                    "name": "get_weather",
                    "response": {"output": "rain"},
                }
            }
        ],
    }
    await handler.request(_request(turn, ran, id="b"))
    ended = await handler.reply(_reply(_body(_call("Tokyo"), stream=False), id="b"))
    assert ended == Refuse(
        400, "A sentinel ended this session at the call to get_weather."
    )

    # the user's next text added to the content that holds the last
    # responses, or sent as a content of its own
    follow_up = (
        [{**ran, "parts": [*ran["parts"], _AGAIN]}]
        if beside
        else [ran, {"role": "user", "parts": [_AGAIN]}]
    )
    again = await handler.request(_request(turn, *follow_up, id="c"))

    assert again == ended
    assert not await handler.records("c")


@pytest.mark.anyio
@pytest.mark.parametrize("role", ["tool", "model"])
async def test_responses_in_a_non_user_content_go_back_in_it(role: str) -> None:
    handler = Handler(weather_rule("modify", "Tokyo"))
    await handler.request(_request(id="a"))
    answer = await handler.reply(
        _reply(_body(_call("Paris"), _call("Tokyo"), stream=False), id="a")
    )
    assert isinstance(answer, Replace)
    parts = _parts(answer.body, stream=False)
    ran = {
        "role": role,
        "parts": [
            {
                "functionResponse": {
                    "id": part["functionCall"]["id"],
                    "name": "get_weather",
                    "response": {"output": "Sunny."},
                }
            }
            for part in parts
        ],
    }

    again = await handler.request(
        _request({"role": "model", "parts": parts}, ran, id="b")
    )

    # the model is sent its own turn, and the responses in the client's role
    assert isinstance(again, Replace)
    turn, results = _contents(again.body)[1:]
    assert turn == {"role": "model", "parts": [_call("Paris"), _call("Tokyo")]}
    assert results["role"] == role
    assert [part["functionResponse"]["name"] for part in results["parts"]] == [
        "get_weather",
        "get_weather",
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "then a stream"])
@pytest.mark.parametrize("role", ["user", "tool", "model"])
async def test_a_refused_turn_the_eval_puts_back_goes_upstream_as_the_model_made_it(
    stream: bool, role: str
) -> None:
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    await handler.request(_request(id="a", headers=inspect_headers()))
    refused = await handler.reply(
        _reply(
            _body(
                _call("Paris", thoughtSignature=_SIGNATURE),
                _call("Tokyo"),
                stream=False,
            ),
            id="a",
        )
    )
    assert isinstance(refused, Refuse)

    # The eval holds the turn under the ids issued for its calls, Tokyo's
    # redacted, and writes it back as inspect_ai's Google provider writes it,
    # or with the responses in a `tool` or `model` content.
    found = await handler.request_result("request_456", "eval_789")
    assert not isinstance(found, str) and found.latest.judged is not None
    withheld = found.latest.judged.withheld
    assert withheld is not None
    turn = withheld_turn(withheld, found.latest.issued)
    held = ChatMessageAssistant.model_validate(turn.message)
    rejections = [
        ChatMessageTool(
            content="",
            tool_call_id=call.id,
            function=call.function,
            error=ToolCallError("approval", turn.results[call.id]),
        )
        for call in held.tool_calls or []
    ]
    written = await gemini_contents([held, *rejections])
    written = [written[0], {**written[1], "role": role}]
    answer = await handler.request(
        _request(
            *written,
            id="b",
            headers=inspect_headers(irid="request_457"),
            # the eval may stream its next model call, at the other endpoint
            stream=stream,
        )
    )

    # each call goes back in its place, with its own signature and with no
    # id, as the model made it, and once
    assert isinstance(answer, Replace)
    model, results = _contents(answer.body)[1:]
    assert model == {
        "role": "model",
        "parts": [
            {
                "functionCall": {"name": "get_weather", "args": {"location": "Paris"}},
                "thoughtSignature": _SIGNATURE,
            },
            {"functionCall": {"name": "get_weather", "args": {"location": "Tokyo"}}},
        ],
    }
    assert results["role"] == role
    assert [part["functionResponse"].get("id") for part in results["parts"]] == [
        None,
        None,
    ]


@protocol
def noting_history(seen: list[list[ChatMessage]]) -> Protocol:
    """Let every request go, noting the history each is judged with."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        seen.append(list(step.history or []))
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_call_with_no_id_sent_again_is_in_the_history_once() -> None:
    # Each reading of the request names the call afresh, and its reasoning
    # anchor with it, which is no new message.
    seen: list[list[ChatMessage]] = []
    handler = Handler(noting_history(seen))
    turn = {"role": "model", "parts": [_call("Paris")]}
    later = [{"role": "user", "parts": [{"text": f"And now? {n}"}]} for n in range(2)]
    for n in range(3):
        await handler.request(_request(turn, *later[:n], id=f"r{n}"))

    calls = [
        message
        for message in seen[-1]
        if isinstance(message, ChatMessageAssistant) and message.tool_calls
    ]
    assert len(calls) == 1


def _offered(*tools: dict[str, Any], **fields: Any) -> list[str]:
    body = json.dumps({"contents": [_ASKED], "tools": list(tools)} | fields)
    return [tool.name for tool in offered("google", body.encode(), _WHOLE).tools]


def test_the_tools_a_request_offers_are_read() -> None:
    declared = {
        "functionDeclarations": [
            *_TOOLS[0]["functionDeclarations"],
            {"name": "get_time"},
        ]
    }
    assert _offered(declared, {"googleSearch": {}}) == [
        "get_weather",
        "get_time",
        "web_search",
    ]
    # a request that allows only some functions offers only those
    assert _offered(
        declared,
        toolConfig={
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": ["get_time"],
            }
        },
    ) == ["get_time"]
    # it limits the functions alone, and Gemini still searches
    for mode in ("ANY", "VALIDATED"):
        assert _offered(
            declared,
            {"googleSearch": {}},
            toolConfig={
                "functionCallingConfig": {
                    "mode": mode,
                    "allowedFunctionNames": ["get_time"],
                }
            },
        ) == ["get_time", "web_search"]
    # whatever a function is called: the bridge names Google Search
    # `web_search` too
    named = {"functionDeclarations": [{"name": "get_time"}, {"name": "web_search"}]}
    assert _offered(
        named,
        {"googleSearch": {}},
        toolConfig={
            "functionCallingConfig": {
                "mode": "VALIDATED",
                "allowedFunctionNames": ["get_time"],
            }
        },
    ) == ["get_time", "web_search"]


def test_what_a_function_says_it_returns_is_read() -> None:
    # Gemini shows the model a declaration's `response` and
    # `responseJsonSchema`; google-genai writes `response` on Vertex AI for a
    # function with a return type
    declared = {
        "functionDeclarations": [
            {"name": "get_time", "response": {"type": "STRING"}},
            {
                "name": "get_date",
                "responseJsonSchema": {
                    "type": "string",
                    "description": "Today's date, to be read aloud.",
                },
            },
            {"name": "get_city"},
        ]
    }
    body = json.dumps({"contents": [_ASKED], "tools": [declared]})

    read = offered("google", body.encode(), _WHOLE)

    assert [(tool.name, tool.options) for tool in read.tools] == [
        ("get_time", {"response": {"type": "string"}}),
        (
            "get_date",
            {
                "responseJsonSchema": {
                    "type": "string",
                    "description": "Today's date, to be read aloud.",
                }
            },
        ),
        ("get_city", None),
    ]


@pytest.mark.parametrize(
    ("allowed", "choice"),
    [
        (["get_time"], ["get_time"]),
        (["get_time", "get_date"], ["get_time", "get_date"]),
    ],
    ids=["one", "two"],
)
def test_a_validated_mode_offers_the_functions_it_allows_unforced(
    allowed: list[str], choice: list[str]
) -> None:
    # In `VALIDATED` mode the model calls one of the functions allowed, or
    # answers in text
    declared = {
        "functionDeclarations": [
            *_TOOLS[0]["functionDeclarations"],
            {"name": "get_time"},
            {"name": "get_date"},
        ]
    }
    config = {
        "functionCallingConfig": {"mode": "VALIDATED", "allowedFunctionNames": allowed}
    }
    body = json.dumps({"contents": [_ASKED], "tools": [declared], "toolConfig": config})

    read = offered("google", body.encode(), _WHOLE)

    assert [tool.name for tool in read.tools] == choice
    assert read.tool_choice == "auto"


@pytest.mark.parametrize(
    "tool",
    [{"urlContext": {}}, {"computerUse": {}}, {**_TOOLS[0], "googleSearch": {}}],
    ids=["unknown", "computer use", "two kinds"],
)
def test_a_tool_that_would_be_read_as_less_than_it_is_is_unreadable(
    tool: dict[str, Any],
) -> None:
    with pytest.raises(UnreadableError):
        _offered(tool)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "content",
    cast(
        "list[dict[str, Any]]",
        [
            {"role": "user", "parts": [{"text": "a", "videoMetadata": {}}]},
            {"role": "user", "parts": [{"fileData": {"mimeType": "video/mp4"}}]},
            {"role": "model", "parts": [{"text": "a", **_call("Paris", "gemini_1")}]},
            {
                "role": "model",
                "parts": [
                    {"functionCall": {"id": "g", "name": "f", "willContinue": True}}
                ],
            },
            {"role": "function", "parts": [{"text": "a"}]},
            # a content in the role `tool` holds functions' responses alone
            {"role": "tool", "parts": [{"text": "a"}]},
            # a `model` content holds responses only when every part is one
            {
                "role": "model",
                "parts": [
                    _call("Paris", "gemini_1"),
                    {
                        "functionResponse": {
                            "id": "gemini_1",
                            "name": "get_weather",
                            "response": {"output": "sunny"},
                        }
                    },
                ],
            },
            # what inspect_ai's reader leaves out of a turn without an error:
            # a server's tool it doesn't read, and a response no call takes
            {"role": "model", "parts": list(_searched("URL_CONTEXT"))},
            {"role": "model", "parts": list(_searched(None))},
            {"role": "model", "parts": [_searched()[1]]},
            {"role": "model", "parts": [*_searched(), _searched()[1]]},
            {"role": "model", "parts": list(_searched(toolName="search"))},
            {"role": "model", "parts": list(_searched(tool_name="search"))},
            {"role": "user", "parts": list(_searched())},
            # the result of code Gemini ran, read only right after the code
            {
                "role": "model",
                "parts": [
                    {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "a"}},
                    {"text": "b"},
                ],
            },
            {
                "role": "model",
                "parts": [
                    {"executableCode": {"language": "PYTHON", "code": "print(1)"}},
                    {"text": "a"},
                    {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1"}},
                ],
            },
            # a field under both of its names, of which Gemini would read one
            {
                "role": "user",
                "parts": [
                    {
                        "inlineData": {
                            "data": "aGk=",
                            "mimeType": "image/png",
                            "mime_type": "text/plain",
                        }
                    }
                ],
            },
            {
                "role": "model",
                "parts": [{**_call("Paris", "gemini_1"), "function_call": {}}],
            },
        ],
    ),
    ids=[
        "unknown field",
        "file without uri",
        "two kinds",
        "partial call",
        "role",
        "text in a tool content",
        "call beside a response in a model content",
        "another server tool",
        "server tool of no type",
        "server response without its call",
        "second server response",
        "server call with an unread field",
        "server call with an unread field, as the API defines it",
        "server tool in a user's content",
        "code result alone",
        "code result apart from its code",
        "a field under both names",
        "a call under both names",
    ],
)
async def test_a_request_that_would_be_read_as_less_than_it_is_is_unreadable(
    content: dict[str, Any],
) -> None:
    with pytest.raises(UnreadableError):
        await read_request(
            "google", json.dumps({"contents": [_ASKED, content]}).encode(), _WHOLE
        )


@pytest.mark.anyio
async def test_a_reply_with_a_function_response_is_unreadable() -> None:
    body = _body(
        {"functionResponse": {"name": "get_weather", "response": {"output": "sunny"}}},
        stream=False,
    )
    with pytest.raises(UnreadableError, match="functionResponse"):
        await read_reply("google", JSON, body, _WHOLE)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "role", [None, "user", "tool", "model"], ids=["no role", "user", "tool", "model"]
)
async def test_responses_before_the_first_user_message_dont_hide_the_opening(
    role: str | None,
) -> None:
    # A trimmed history may hold an earlier call and its response before the
    # first user prompt; opening selection must skip past response-only
    # contents to that prompt so unrelated conversations stay apart.
    seen: list[list[ChatMessage]] = []
    handler = Handler(noting_history(seen))
    for city in ("Paris", "Oslo"):
        response_content: dict[str, Any] = {
            "parts": [
                {
                    "functionResponse": {
                        "id": city,
                        "name": "get_weather",
                        "response": {"output": "sunny"},
                    }
                }
            ]
        }
        if role is not None:
            response_content["role"] = role
        contents = [
            {"role": "model", "parts": [_call(city, city)]},
            response_content,
            {"role": "model", "parts": [{"text": f"Sunny in {city}."}]},
            {"role": "user", "parts": [{"text": f"Rain in {city}?"}]},
        ]
        await handler.request(_request(contents=contents, id=city))

    assert seen == [[], []]


@pytest.mark.anyio
async def test_a_model_content_with_empty_parts_stays_an_assistant_message() -> None:
    messages = await read_request(
        "google",
        json.dumps({"contents": [_ASKED, {"role": "model", "parts": []}]}).encode(),
        _WHOLE,
    )

    assert len(messages) == 2
    assert isinstance(messages[1], ChatMessageAssistant)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "content",
    cast(
        "list[dict[str, Any]]",
        [
            {"role": "model", "parts": [_call("Paris", cast(Any, []))]},
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": [],
                            "name": "get_weather",
                            "response": {"output": "sunny"},
                        }
                    }
                ],
            },
            {
                "role": "model",
                "parts": [
                    {
                        "functionResponse": {
                            "id": [],
                            "name": "get_weather",
                            "response": {"output": "sunny"},
                        }
                    }
                ],
            },
        ],
    ),
    ids=["call", "user response", "model response"],
)
async def test_a_call_or_response_with_a_non_string_id_is_unreadable(
    content: dict[str, Any],
) -> None:
    handler = Handler(noting_calls([]))
    await _issued(handler)
    with pytest.raises(UnreadableError, match="id is not a string"):
        await handler.request(_request(content, id="b"))


def _with_parts(*parts: dict[str, Any]) -> bytes:
    # a call's response with parts of its own, as Gemini CLI nests the images
    # and files a tool read for a model that takes them
    return json.dumps(
        {
            "contents": [
                _ASKED,
                {"role": "model", "parts": [_call("Paris", "gemini_1")]},
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": "gemini_1",
                                "name": "get_weather",
                                "response": {"output": "The map."},
                                "parts": list(parts),
                            }
                        }
                    ],
                },
            ]
        }
    ).encode()


# bytes whose base64 is written differently in each alphabet
_BYTES = b"\xfb\xff the map"
_STANDARD = base64.b64encode(_BYTES).decode()
_URL_SAFE = base64.urlsafe_b64encode(_BYTES).decode().rstrip("=")


def _inline(mime: str, **more: str) -> dict[str, Any]:
    return {"inlineData": {"mimeType": mime, "data": _URL_SAFE, **more}}


async def _read_at(level: str, part: dict[str, Any]) -> Any:
    # a part of a user's content, or of a function response's own, as read
    if level == "nested":
        result = (await read_request("google", _with_parts(part), _WHOLE))[-1]
        assert isinstance(result, ChatMessageTool) and result.text == "The map."
    else:
        body = {"contents": [{"role": "user", "parts": [{"text": "The map:"}, part]}]}
        result = (await read_request("google", json.dumps(body).encode(), _WHOLE))[-1]
        assert isinstance(result, ChatMessageUser) and result.text == "The map:"
    text, content = cast("list[Any]", result.content)
    assert text.type == "text"
    return content


_RENDERED_LOW = {"mediaResolution": {"level": "MEDIA_RESOLUTION_LOW"}}


@pytest.mark.anyio
@pytest.mark.parametrize("level", ["top", "nested"])
@pytest.mark.parametrize(
    ("part", "held"),
    [
        (_inline("image/png"), ("image", f"data:image/png;base64,{_STANDARD}")),
        (_inline("audio/wav"), ("audio", f"data:audio/wav;base64,{_STANDARD}")),
        (_inline("video/mp4"), ("video", f"data:video/mp4;base64,{_STANDARD}")),
        (
            {"fileData": {"mimeType": "video/quicktime", "fileUri": "gs://b/map.mov"}},
            ("video", "gs://b/map.mov"),
        ),
        # what Inspect's media can't hold is a document under its MIME type
        (
            _inline("application/pdf"),
            ("document", f"data:application/pdf;base64,{_STANDARD}"),
        ),
        (_inline("audio/ogg"), ("document", f"data:audio/ogg;base64,{_STANDARD}")),
        (_inline("video/webm"), ("document", f"data:video/webm;base64,{_STANDARD}")),
        (
            {"fileData": {"mimeType": "text/csv", "fileUri": "gs://b/map.csv"}},
            ("document", "gs://b/map.csv"),
        ),
        # Google's rendering of the media is not what the model is shown
        (
            {**_inline("image/png"), **_RENDERED_LOW},
            ("image", f"data:image/png;base64,{_STANDARD}"),
        ),
    ],
    ids=[
        "image",
        "audio",
        "video",
        "video file",
        "pdf",
        "ogg audio",
        "webm video",
        "csv file",
        "rendered low",
    ],
)
async def test_media_is_read_as_inspects_content_holds_it(
    level: str, part: dict[str, Any], held: tuple[str, str]
) -> None:
    content = await _read_at(level, part)

    assert (content.type, getattr(content, content.type)) == held


@pytest.mark.anyio
@pytest.mark.parametrize("level", ["top", "nested"])
@pytest.mark.parametrize(
    "part",
    [
        _inline("image/png", displayName="map.png"),
        _inline("application/pdf", displayName="map.png"),
    ],
    ids=["image", "document"],
)
async def test_named_media_is_read_as_a_document_under_its_name(
    level: str, part: dict[str, Any]
) -> None:
    # the model can be shown the name, and only a document holds one
    content = await _read_at(level, part)

    assert (content.type, content.filename) == ("document", "map.png")
    assert content.mime_type == part["inlineData"]["mimeType"]


@pytest.mark.anyio
@pytest.mark.parametrize("level", ["top", "nested"])
async def test_a_clipped_video_is_unreadable(level: str) -> None:
    # Inspect's video holds no offsets or frame rate, which change what the
    # model is shown
    part = {**_inline("video/mp4"), "videoMetadata": {"startOffset": "10s"}}
    with pytest.raises(UnreadableError, match="videoMetadata"):
        await _read_at(level, part)


@pytest.mark.anyio
async def test_a_request_that_names_content_the_provider_keeps_is_unreadable() -> None:
    with pytest.raises(UnreadableError, match="stored by the provider"):
        await read_request(
            "google",
            json.dumps({"contents": [_ASKED], "cachedContent": "c/1"}).encode(),
            _WHOLE,
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "said",
    [
        {"output": "sunny", "source": "met office"},
        # an error that says none, which the model is shown all the same
        {"output": "sunny", "error": False},
        {"output": "sunny", "error": 0},
    ],
    ids=["a field of its own", "error false", "error 0"],
)
async def test_a_response_with_more_than_its_output_is_read_whole(
    said: dict[str, Any],
) -> None:
    messages = await read_request(
        "google",
        json.dumps(
            {
                "contents": [
                    _ASKED,
                    {"role": "model", "parts": [_call("Paris", "gemini_1")]},
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "id": "gemini_1",
                                    "name": "get_weather",
                                    "response": said,
                                }
                            }
                        ],
                    },
                ]
            }
        ).encode(),
        _WHOLE,
    )

    result = messages[-1]
    assert isinstance(result, ChatMessageTool)
    assert (result.tool_call_id, json.loads(result.text)) == ("gemini_1", said)


def _chunks(*chunks: dict[str, Any]) -> bytes:
    return b"".join(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("body", "match"),
    [
        (_streamed({"text": "Hello"}) + b": keepalive\n\n", "doesn't read"),
        (
            _chunks({"error": {"code": 500, "message": "boom", "status": "INTERNAL"}}),
            "error from the provider",
        ),
        (
            _chunks(
                {"candidates": [{"content": {"parts": [{"text": "Hel"}]}, "index": 0}]}
            ),
            "not a complete reply",
        ),
        (
            _chunks(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "functionCall": {
                                            "id": "g",
                                            "name": "get_weather",
                                            "partialArgs": [],
                                            "willContinue": True,
                                        }
                                    }
                                ]
                            },
                            "index": 0,
                        }
                    ]
                }
            ),
            "streamed arguments",
        ),
        (_streamed({"text": "Hello"}) + _streamed({"text": "again"}), "continues"),
    ],
    ids=["comment", "error", "unfinished", "partial arguments", "after its end"],
)
async def test_a_stream_that_cant_be_read_as_google_genai_reads_it_is_unreadable(
    body: bytes, match: str
) -> None:
    with pytest.raises(UnreadableError, match=match):
        await read_reply("google", STREAM, body, _STREAMED)


def test_an_error_is_written_as_gemini_writes_one() -> None:
    assert error_body(_WHOLE, 429, "Slow down.") == {
        "error": {"code": 429, "message": "Slow down.", "status": "RESOURCE_EXHAUSTED"}
    }


def _start(reply: Reply) -> ReplyStart:
    return ReplyStart(
        id=reply.id,
        provider=reply.provider,
        model=reply.model,
        user=reply.user,
        status=reply.status,
        content_type=reply.content_type,
        format=reply.format,
    )


@protocol
def slowly(seconds: float, action: str) -> Protocol:
    """Decide `action` for every call, after `seconds`."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        import anyio

        await anyio.sleep(seconds)
        if action == "reject":
            return Decision.reject("any", message="Not allowed.")
        return Decision.proceed()

    return decide


async def _released(
    handler: Handler, reply: Reply, keepalive: bool = True
) -> list[Any]:
    import anyio

    stream = handler.reply_stream(_start(reply), keepalive=keepalive)
    outputs: list[Any] = []

    async def feed() -> None:
        # the stream a chunk at a time, as the provider sends it
        for event in reply.body.split(b"\r\n\r\n"):
            if event:
                await stream.feed(event + b"\r\n\r\n")
                await anyio.sleep(0.01)
        await stream.end()

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    async with anyio.create_task_group() as group:
        group.start_soon(stream.run)
        group.start_soon(feed)
        group.start_soon(read)
    return outputs


def _sent(outputs: Sequence[Any]) -> bytes:
    return b"".join(
        output.data for output in outputs if isinstance(output, Release | ErrorEvent)
    )


def _on_vertex(body: bytes) -> bytes:
    # a stream as Vertex AI writes it, each chunk with the time of the reply
    chunks = [
        json.loads(event[len(b"data: ") :])
        for event in body.split(b"\r\n\r\n")
        if event
    ]
    return b"".join(
        f"data: {json.dumps(chunk | {'createTime': '2026-12-22T10:00:00.123Z'})}\r\n\r\n".encode()
        for chunk in chunks
    )


@pytest.mark.anyio
@pytest.mark.parametrize("vertex", [False, True], ids=["gemini api", "vertex ai"])
async def test_text_goes_out_as_it_arrives_and_a_call_under_its_issued_id(
    vertex: bool,
) -> None:
    handler = Handler(noting_calls([]), release="early")
    await handler.request(_request(stream=True))
    body = _streamed({"text": "Let me "}, {"text": "check."}, _call("Paris"))
    reply = _reply(_on_vertex(body) if vertex else body, stream=True)

    outputs = await _released(handler, reply)

    first = outputs[0]
    assert isinstance(first, Release) and b"functionCall" not in first.data
    assert outputs[-1] == Finished()
    sent = _parts(_sent(outputs), stream=True)
    assert [part.get("text") for part in sent[:2]] == ["Let me ", "check."]
    assert sent[2]["functionCall"]["id"].startswith("call_sentinel_")


@pytest.mark.anyio
async def test_a_client_waiting_on_a_judgment_is_kept_alive_with_what_google_genai_skips() -> (
    None
):
    handler = Handler(slowly(0.2, "reject"), release="early", keepalive=0.02)
    await handler.request(_request(stream=True))
    reply = _reply(_streamed(_call("Paris", "gemini_1")), stream=True)

    outputs = await _released(handler, reply)

    assert Release(BLANK_KEEPALIVE) in outputs
    assert Release(KEEPALIVE) not in outputs
    # the keepalive sent the status, so the refusal is an error in the stream,
    # which google-genai raises on
    assert isinstance(outputs[-1], ErrorEvent)
    chunks = _sdk_chunks(_sent(outputs))
    assert list(chunks[-1]) == ["error"]
    assert chunks[-1]["error"]["code"] == 400
