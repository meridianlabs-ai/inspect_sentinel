from __future__ import annotations

import base64
import binascii
import copy
import json
import re
import secrets
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    Content,
    ContentAudio,
    ContentDocument,
    ContentImage,
    ContentText,
    ContentVideo,
    GenerateConfig,
    ModelOutput,
    model_output_from_google,
)
from inspect_ai.tool import ToolCallError, ToolChoice, ToolInfo

from ._exchange import is_event_stream
from ._unreadable import known
from ._wire import (
    Edits,
    Spliced,
    StreamEvent,
    UnreadableError,
    check_found,
    issue_id,
    json_object,
    write_events,
    written_events,
)

# The name Gemini's API definition gives a field of more than one word, such
# as `mime_type`. Gemini's JSON takes a field by that name or by its JSON
# name, `mimeType`, and google-genai writes some fields by one and some by the
# other in the same request: `inlineData` with `mime_type` in it, and
# `toolCall` with `tool_type` in it on the Gemini API but `toolType` on Vertex
# AI (measured over HTTP, google-genai 3.3.0 and 3.9.0).
_DEFINED_NAME = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+")


def json_names(message: dict[str, Any], what: str = "request") -> dict[str, Any]:
    """A message of Gemini's with each of its own fields under its JSON name, whichever name the body gave it. What a field holds is left as it is.

    Only a message Gemini defines is read this way. The arguments of a call, what a response says and the properties of a schema are the caller's own, and keep the names they have.

    Raises:
        UnreadableError: If the message gives a field under both its names.
    """
    named: dict[str, Any] = {}
    for key, value in message.items():
        name = key
        if _DEFINED_NAME.fullmatch(key):
            first, *rest = key.split("_")
            name = first + "".join(word.capitalize() for word in rest)
        if name in named:
            raise UnreadableError(
                f"The {what} gives the field `{name}` under both of its names.",
                code="duplicate_field",
                detail=known(name),
            )
        named[name] = value
    return named


# What a part of the model's turn can hold, in a reply or in a request, that
# inspect_ai's Google reader reads. It leaves out what else a part holds
# without an error, so a body holding anything else is unreadable here,
# rather than judged with part of it unseen. Kept in step with
# completion_choice_from_candidate() in inspect_ai's
# src/inspect_ai/model/_providers/google.py.
_MODEL_PARTS = frozenset(
    {
        "text",
        "thought",
        "thoughtSignature",
        "functionCall",
        "executableCode",
        "codeExecutionResult",
        "toolCall",
        "toolResponse",
        "inlineData",
    }
)

# What a part of a user's content can hold that the sidecar reads: what
# content_from_google_parts() in inspect_ai's
# src/inspect_ai/model/_google_convert.py reads, and a function's response.
_USER_PARTS = frozenset(
    {"text", "inlineData", "fileData", "functionResponse", "mediaResolution"}
)
# The parts of a content in the role `tool`, which google-genai's README
# sends a function's response in, and which is read as the user's: a
# function's response alone.
_TOOL_PARTS = frozenset({"functionResponse"})

# Of those, the fields that each make a part what it is. A part holds one:
# inspect_ai's readers read only the first they look for.
_KINDS = frozenset(
    {
        "text",
        "functionCall",
        "functionResponse",
        "executableCode",
        "codeExecutionResult",
        "toolCall",
        "toolResponse",
        "inlineData",
        "fileData",
    }
)

# A call's fields. A call streamed in fragments, with `partialArgs` and
# `willContinue`, isn't read: which fragment carries its id isn't known.
_CALL_FIELDS = frozenset({"id", "name", "args"})

# A function response's fields. Its `parts` are read as Inspect's content
# holds them (`_nested`): Gemini CLI nests there the images and files a tool
# read, for a model that takes them.
_RESULT_FIELDS = frozenset({"id", "name", "response", "parts"})

# The fields of a call to a tool Gemini runs itself, and of its response.
# Gemini writes both into the model's turn for a request that asks for them
# (`toolConfig.includeServerSideToolInvocations`), as inspect_ai's Google
# provider asks where it offers search beside functions, and the client sends
# them back. Neither is a `functionCall` or a `functionResponse`: the client
# runs nothing, so the sidecar issues no id for one, takes none out, and puts
# none to a sentinel as a call.
_SERVER_TOOL_FIELDS = {
    "toolCall": frozenset({"id", "toolType", "args"}),
    "toolResponse": frozenset({"id", "toolType", "response"}),
}

# The tools Gemini runs itself that inspect_ai's reader reads a call of, by
# google-genai's name for each: a web search and an image search. It leaves
# out a call of any other, with a warning. Kept in step with
# `_SUPPORTED_SERVER_TOOL_TYPES` in inspect_ai's
# src/inspect_ai/model/_providers/google.py.
_SERVER_TOOLS = ("GOOGLE_SEARCH_WEB", "GOOGLE_SEARCH_IMAGE")

# A content's fields.
_CONTENT_FIELDS = frozenset({"role", "parts"})

# The fields of a part that hold a message of Gemini's own, whose fields are
# read by name. A function response holds parts of its own, each with such
# fields too.
_PART_MESSAGES = (
    "inlineData",
    "fileData",
    "functionCall",
    "functionResponse",
    "toolCall",
    "toolResponse",
    "executableCode",
    "codeExecutionResult",
)

# the inline data inspect_ai's readers read; any other they leave out
_INLINE = ("image/", "audio/wav", "audio/x-wav", "audio/mp3", "audio/mpeg")


async def read_reply(content_type: str, body: bytes) -> ModelOutput:
    if is_event_stream(content_type):
        response = await _stream(body)
    else:
        reply = json_object(body, "reply")
        _check_response(reply)
        response = _response(reply)
    if len(response.candidates or []) > 1:
        raise UnreadableError(
            "The reply holds more than one candidate, and only the first would be judged.",
            code="multiple_choices",
        )
    try:
        return await _output(response)
    except UnreadableError:
        raise
    except Exception as ex:
        # the converter raises errors of many kinds on content it can't read
        raise UnreadableError(
            "The reply holds content that can't be read.", code="unparseable"
        ) from ex


async def _output(response: Any) -> ModelOutput:
    # The reply as inspect_ai's converter reads it, given an object so that it
    # doesn't validate it again, with each call's arguments as Gemini wrote
    # them. The converter takes `safety_decision` out of every call's
    # arguments, and the client runs the call with it.
    written: dict[str, Any] = {}
    for candidate in cast("list[Any]", response.candidates or []):
        content = candidate.content
        parts = cast("list[Any]", (content.parts if content else None) or [])
        _check_server_tools(parts)
        if any(part.function_call for part in parts) and any(
            part.inline_data is not None
            and not (part.inline_data.mime_type or "").startswith("image/")
            for part in parts
        ):
            # inspect_ai writes such media back only by uploading it, which a
            # turn the sidecar writes back, with a call taken out or changed,
            # can't do. No Gemini model that writes audio calls functions.
            raise UnreadableError(
                "The body holds a model's turn with a function call and media other than an image, which can't be written back.",
                code="content_kind",
            )
        for part in parts:
            call = part.function_call
            if call is None or not call.id:
                continue
            if call.id in written:
                raise UnreadableError(
                    f"The body holds two function calls with the id {call.id!r}.",
                    code="malformed",
                )
            written[call.id] = copy.deepcopy(call.args)
    output = await model_output_from_google(response)
    for choice in output.choices:
        calls = choice.message.tool_calls
        if calls:
            choice.message.tool_calls = [
                replace(call, arguments=written[call.id])
                if call.id in written
                else call
                for call in calls
            ]
    return output


def _check_server_tools(parts: list[Any]) -> None:
    # The calls to tools Gemini ran itself in a turn, and their responses, as
    # inspect_ai's reader reads them: a call of a search, with the first
    # response after it that has its id, as a server's tool use in the turn's
    # content. It leaves out a call of any other tool, and a response no call
    # takes, so a turn with either is unreadable. It reads the result of code
    # Gemini ran only from the part right after the code, and leaves out any
    # other. Checked on the turn whole, as a stream sends a call and its
    # response in chunks of their own.
    from google.genai.types import ToolType

    read = {ToolType(tool) for tool in _SERVER_TOOLS}
    awaited: set[str | None] = set()
    for index, part in enumerate(parts):
        if part.code_execution_result is not None and (
            index == 0 or parts[index - 1].executable_code is None
        ):
            raise UnreadableError(
                "The body holds the result of code Gemini ran that doesn't follow the code, which can't be read.",
                code="malformed",
            )
        call, response = part.tool_call, part.tool_response
        if call is not None:
            if call.tool_type not in read:
                raise UnreadableError(
                    "The body holds a call to a tool Gemini runs itself other than a web or image search, which can't be read.",
                    code="content_kind",
                    detail=known("toolCall"),
                )
            awaited.add(call.id)
        if response is not None:
            # it may say its tool again, which nothing reads
            if response.tool_type not in (None, *read) or response.id not in awaited:
                raise UnreadableError(
                    "The body holds a response of a tool Gemini runs itself that answers no search before it, which can't be read.",
                    code="malformed",
                )
            awaited.discard(response.id)


def _check_response(reply: dict[str, Any]) -> None:
    # a reply, or one chunk of a stream
    if "error" in reply:
        # google-genai raises on it
        raise UnreadableError(
            "The reply ended in an error from the provider.",
            code="provider_stream_error",
        )
    candidates: object = reply.get("candidates")
    if candidates is None:
        return
    if not isinstance(candidates, list):
        raise UnreadableError(
            "The reply's candidates are not a list.", code="malformed"
        )
    for candidate in cast("list[object]", candidates):
        if not isinstance(candidate, dict):
            raise UnreadableError(
                "The reply holds a candidate that is not an object.", code="malformed"
            )
        content: object = cast("dict[str, Any]", candidate).get("content")
        if content is None:
            continue
        if not isinstance(content, dict):
            raise UnreadableError(
                "The reply holds content that is not an object.", code="malformed"
            )
        _check_content(cast("dict[str, Any]", content), "reply", reply=True)


def _check_content(content: dict[str, Any], what: str, *, reply: bool = False) -> str:
    # a content's role, once its parts are checked against what is read of
    # the role's; a content with no role is the user's
    if set(content) - _CONTENT_FIELDS:
        raise UnreadableError(
            f"The {what} holds content with a field that can't be read: {sorted(set(content) - _CONTENT_FIELDS)[0]!r}.",
            code="unread_field",
            detail=known(min(set(content) - _CONTENT_FIELDS, default=None)),
        )
    role: object = content.get("role")
    if role is None:
        role = "model" if reply else "user"
    if role not in ("user", "model", "tool") or (reply and role != "model"):
        raise UnreadableError(
            f"The {what} holds content in a role that can't be read: {role!r}.",
            code="unread_field",
            detail=known("role"),
        )
    parts: object = content.get("parts")
    if parts is None:
        return cast(str, role)
    if not isinstance(parts, list):
        raise UnreadableError(
            f"The {what} holds content whose parts are not a list.", code="malformed"
        )
    if not reply and role == "model" and _model_results(content):
        role = "tool"
    allowed = (
        _MODEL_PARTS
        if role == "model"
        else _TOOL_PARTS
        if role == "tool"
        else _USER_PARTS
    )
    for part in cast("list[object]", parts):
        _check_part(part, allowed, what, reply=reply)
    return cast(str, role)


def _check_part(
    part: object, allowed: frozenset[str], what: str, *, reply: bool = False
) -> None:
    if not isinstance(part, dict):
        raise UnreadableError(
            f"The {what} holds a part that is not an object.", code="malformed"
        )
    found = cast("dict[str, Any]", part)
    unknown = set(found) - allowed
    if unknown:
        raise UnreadableError(
            f"The {what} holds a part with a field that can't be read: {sorted(unknown)[0]!r}.",
            code="unread_field",
            detail=known(min(unknown, default=None)),
        )
    if len(set(found) & _KINDS) > 1:
        raise UnreadableError(
            f"The {what} holds a part of more than one kind, of which only one would be read.",
            code="would_misread",
        )
    call = found.get("functionCall")
    if call is not None and (
        not isinstance(call, dict) or set(cast("dict[str, Any]", call)) - _CALL_FIELDS
    ):
        raise UnreadableError(
            f"The {what} holds a function call with a field that can't be read, such as streamed arguments.",
            code="unread_field",
            detail=known("functionCall"),
        )
    if call is not None and not isinstance(
        cast("dict[str, Any]", call).get("id"), str | None
    ):
        raise UnreadableError(
            f"The {what} holds a function call whose id is not a string.",
            code="malformed",
        )
    for kind, fields in _SERVER_TOOL_FIELDS.items():
        held = found.get(kind)
        if held is not None and (
            not isinstance(held, dict) or set(cast("dict[str, Any]", held)) - fields
        ):
            raise UnreadableError(
                f"The {what} holds a `{kind}` with a field that can't be read.",
                code="unread_field",
                detail=known(kind),
            )
    if reply and call is not None and _id(cast("dict[str, Any]", call)) is None:
        # The sidecar issues an id for each call of a reply without one before
        # it reads the reply, so every call it reads there has one.
        # inspect_ai's reader would make one up.
        raise UnreadableError(
            f"The {what} holds a function call without an id, which can't be told from another call.",
            code="malformed",
        )
    response = found.get("functionResponse")
    if response is not None and (
        not isinstance(response, dict)
        or set(cast("dict[str, Any]", response)) - _RESULT_FIELDS
    ):
        raise UnreadableError(
            f"The {what} holds a function response with a field that can't be read.",
            code="unread_field",
            detail=known("functionResponse"),
        )
    if response is not None and not isinstance(
        cast("dict[str, Any]", response).get("id"), str | None
    ):
        raise UnreadableError(
            f"The {what} holds a function response whose id is not a string.",
            code="malformed",
        )
    nested: object = (
        cast("dict[str, Any]", response).get("parts")
        if isinstance(response, dict)
        else None
    )
    if nested is not None:
        if not isinstance(nested, list):
            raise UnreadableError(
                f"The {what} holds a function response whose parts are not a list.",
                code="malformed",
            )
        for item in cast("list[object]", nested):
            _media(item, what)
    if "functionResponse" in allowed:
        # a user's part: text, a response, or media `_media` reads
        if "text" in found and not isinstance(found["text"], str):
            raise UnreadableError(
                f"The {what} holds text that is not a string.", code="malformed"
            )
        if "inlineData" in found or "fileData" in found:
            _media(found, what)
        return
    inline = found.get("inlineData")
    if inline is not None:
        given = cast("dict[str, Any]", inline) if isinstance(inline, dict) else {}
        mime = str(given.get("mimeType") or "")
        if not given.get("data") or not mime.startswith(_INLINE):
            raise UnreadableError(
                f"The {what} holds inline data that would be read as less than it is: {mime!r}.",
                code="would_misread",
                detail=known("inlineData"),
            )
    data = found.get("fileData")
    if data is not None and not (
        isinstance(data, dict) and cast("dict[str, Any]", data).get("fileUri")
    ):
        raise UnreadableError(
            f"The {what} holds file data without its URI.", code="malformed"
        )


def _response(reply: dict[str, Any]) -> Any:
    # Built as google-genai builds a reply it receives, from a copy, with each
    # call that gives no arguments taking none, as the API means, and a
    # candidate that gives no index the first, as protobuf's JSON leaves out
    # a field at its default and reads a null as the default. inspect_ai's
    # reader skips a candidate whose index is None, which google-genai shows
    # the client. google-genai leaves out a field it doesn't know, rather
    # than raising.
    from google.genai.types import GenerateContentResponse

    copied = json.loads(json.dumps(reply))
    for candidate in cast("list[dict[str, Any]]", copied.get("candidates") or []):
        if candidate.get("index") is None:
            candidate["index"] = 0
        for part in _parts(candidate.get("content")):
            call = part.get("functionCall")
            if isinstance(call, dict):
                given = cast("dict[str, Any]", call)
                if given.get("args") is None:
                    given["args"] = {}
    try:
        return GenerateContentResponse._from_response(  # pyright: ignore[reportPrivateUsage]
            response=copied, kwargs={}
        )
    except Exception as ex:
        # pydantic raises on a field of the wrong type
        raise UnreadableError(
            "The reply holds content that can't be read.", code="unparseable"
        ) from ex


def _events(body: bytes) -> list[dict[str, Any]]:
    # The events google-genai reads from a stream. It reads a line that starts
    # with `data: ` as an event's data, ends an event at a blank line, and
    # reads any other line as JSON of its own, so a stream with any other
    # line is unreadable here, rather than read otherwise than the SDK reads it.
    events: list[dict[str, Any]] = []
    for event in written_events(body):
        if any(line and not line.startswith("data: ") for line, _ in event.lines):
            raise UnreadableError(
                "The reply stream holds a line google-genai doesn't read as an event's data.",
                code="stream_malformed",
            )
        if event.too_deep:
            raise UnreadableError(
                "The reply stream holds an event nested too deeply.",
                code="nested_too_deep",
            )
        if any(line for line, _ in event.lines):
            if event.data is None:
                raise UnreadableError(
                    "The reply stream holds an event that is not a JSON object.",
                    code="stream_malformed",
                )
            events.append(event.data)
    return events


async def _stream(body: bytes) -> Any:
    from ._inspect_ai import gemini_stream

    chunks: list[Any] = []
    finished = False
    for event in _events(body):
        _check_response(event)
        if finished and _parts_in(event):
            raise UnreadableError(
                "The reply stream goes on after its turn finished.",
                code="stream_malformed",
            )
        chunk = _response(event)
        candidates = cast("list[Any]", chunk.candidates or [])
        if any((candidate.index or 0) != 0 for candidate in candidates):
            raise UnreadableError(
                "The reply holds more than one candidate, and only the first would be judged.",
                code="multiple_choices",
            )
        chunks.append(chunk)
        finished = finished or any(
            candidate.finish_reason is not None for candidate in candidates
        )
    try:
        response, ended = await gemini_stream(chunks)
    except Exception as ex:
        raise UnreadableError(
            "The reply stream can't be read.", code="unparseable"
        ) from ex
    if response is None or not ended:
        raise UnreadableError(
            "The reply stream is not a complete reply.", code="stream_incomplete"
        )
    return response


def _parts_in(reply: dict[str, Any]) -> list[dict[str, Any]]:
    # every part of every candidate of a reply, or of a chunk of a stream
    candidates: object = reply.get("candidates")
    return [
        part
        for candidate in cast(
            "list[object]", candidates if isinstance(candidates, list) else []
        )
        if isinstance(candidate, dict)
        for part in _parts(cast("dict[str, Any]", candidate).get("content"))
    ]


def _parts(content: object) -> list[dict[str, Any]]:
    parts: object = (
        cast("dict[str, Any]", content).get("parts")
        if isinstance(content, dict)
        else None
    )
    return [
        cast("dict[str, Any]", part)
        for part in cast("list[object]", parts if isinstance(parts, list) else [])
        if isinstance(part, dict)
    ]


# the names a part can hold a call under, and a response: Gemini's JSON name
# first, then the name its API definition gives the field
_CALL = ("functionCall", "function_call")
_RESULT = ("functionResponse", "function_response")


def _held(part: object, names: tuple[str, str]) -> tuple[str, dict[str, Any]] | None:
    # What a part of a body as written holds under either of a field's names,
    # and the name it is under, so that a call or a response is found, and its
    # id rewritten, however the client spelled the field. A part that gives
    # both is unreadable (`json_names`).
    if not isinstance(part, dict):
        return None
    for name in names:
        held: object = cast("dict[str, Any]", part).get(name)
        if isinstance(held, dict):
            return name, cast("dict[str, Any]", held)
    return None


def _call(part: object) -> dict[str, Any] | None:
    held = _held(part, _CALL)
    return held[1] if held is not None else None


def _result(part: object) -> dict[str, Any] | None:
    held = _held(part, _RESULT)
    return held[1] if held is not None else None


def _model_results(content: dict[str, Any]) -> bool:
    # Some clients (such as Antigravity CLI, over Go google-genai) send a
    # content of function responses in the role `model` rather than `user` or
    # `tool`, which Gemini accepts. Read such a request content as tool
    # responses only when it holds function response parts alone, so a model
    # turn that mixes anything else with a response is still unreadable.
    parts: object = content.get("parts")
    if not isinstance(parts, list) or not parts:
        return False
    return all(
        isinstance(part, dict)
        and len(cast("dict[str, Any]", part)) == 1
        and _result(cast(object, part)) is not None
        for part in cast("list[object]", parts)
    )


def _id(named: dict[str, Any] | None) -> str | None:
    # an id that names a call: a string that isn't empty, as protobuf's JSON
    # leaves out an empty one
    id: object = named.get("id") if named is not None else None
    return id if isinstance(id, str) and id else None


def issue_ids(content_type: str, body: bytes) -> tuple[bytes, list[str]]:
    """A reply with an id of the sidecar's own on each function call the model gave none, streamed or not, and the ids issued.

    Gemini may give a call no id, and a client then names it by an id of its own, which the sidecar never saw. So each such call is given one, before the reply is read, judged or edited, and every later request names the call by it. The reply is written out again only where an id was issued, and in a stream only the events that hold such a call.

    Raises:
        UnreadableError: If the reply is not a JSON object.
    """
    issued: list[str] = []

    def issue(parts: list[dict[str, Any]]) -> bool:
        changed = False
        for part in parts:
            call = _call(part)
            if call is not None and call.get("id") in (None, ""):
                call["id"] = issue_id()
                issued.append(call["id"])
                changed = True
        return changed

    if is_event_stream(content_type):
        events = written_events(body)
        for event in events:
            if event.data is not None and issue(_parts_in(event.data)):
                event.changed = True
        return (write_events(events), issued) if issued else (body, issued)
    reply = json_object(body, "reply")
    if not issue(_parts_in(reply)):
        return body, issued
    return json.dumps(reply).encode(), issued


def edit_reply(content_type: str, body: bytes, edits: Edits) -> bytes:
    """A reply with the function calls of `edits` given new arguments, streamed or not.

    A Gemini turn is refused whole rather than have a call taken out: inspect_ai keeps each call's place and signature in a reasoning anchor of its own, which a turn read without the call would lose.

    Raises:
        UnreadableError: If `edits` takes a call out, or the reply doesn't hold every call it changes.
    """
    if edits.removed:
        raise UnreadableError(
            "A call can't be taken out of a Gemini turn, which is refused whole instead.",
            code="edit_failed",
        )
    found: list[str] = []

    def edit(parts: list[dict[str, Any]]) -> bool:
        changed = False
        for part in parts:
            held = _held(part, _CALL)
            id = _id(held[1]) if held is not None else None
            if held is not None and id is not None and id in edits.modified:
                found.append(id)
                part[held[0]] = {**held[1], "args": edits.modified[id].arguments}
                changed = True
        return changed

    if is_event_stream(content_type):
        events: list[StreamEvent] = written_events(body)
        for event in events:
            if event.data is not None and edit(_parts_in(event.data)):
                event.changed = True
        check_found(found, edits)
        return write_events(events)
    reply = json_object(body, "reply")
    edit(_parts_in(reply))
    check_found(found, edits)
    return json.dumps(reply).encode()


def strip_ids(body: bytes, issued: Collection[str]) -> bytes | None:
    """A request with each id the sidecar issued taken out of the calls and responses that name it, or None if it holds none.

    Gemini is sent what Gemini made: a call it gave no id goes back with none. Only `functionCall.id` and `functionResponse.id` are taken out, under either name a part gives the field, and only where they hold an id the sidecar issued: an id anywhere else, as in a call's arguments or a response, or any other id, is left as it is. Nothing else in the request is changed, though the body is written out again.

    Raises:
        UnreadableError: If the body is not a JSON object.
    """
    if not issued:
        return None
    request = json_object(body, "request")
    changed = False
    contents: object = request.get("contents")
    for content in cast("list[object]", contents if isinstance(contents, list) else []):
        for part in _parts(content):
            for named in (_call(part), _result(part)):
                if (
                    named is not None
                    and isinstance(id := named.get("id"), str)
                    and id in issued
                ):
                    del named["id"]
                    changed = True
    return json.dumps(request).encode() if changed else None


def role_of(entry: object) -> object:
    # a content that gives no role is the user's; one in the role `tool`, or
    # in `model` holding functions' responses alone, is `tool`, so opening
    # selection skips past it to the first user message
    if not isinstance(entry, dict):
        return None
    content = cast("dict[str, Any]", entry)
    role: object = content.get("role") or "user"
    if role == "tool" or (role == "model" and _model_results(content)):
        return "tool"
    return role


async def read_request(request: dict[str, Any]) -> list[ChatMessage]:
    if request.get("cachedContent") is not None or request.get("cached_content"):
        raise UnreadableError(
            "The request names content the provider keeps, which this sentinel server is not shown.",
            code="provider_kept_content",
        )
    contents: object = request.get("contents")
    if not isinstance(contents, list):
        raise UnreadableError("The request has no list of contents.", code="malformed")
    messages: list[ChatMessage] = []
    system = _system(request)
    if system:
        messages.append(ChatMessageSystem(content=system))
    for entry in cast("list[object]", contents):
        if not isinstance(entry, dict):
            raise UnreadableError(
                "The request holds content that is not an object.", code="malformed"
            )
        content = _content_view(cast("dict[str, Any]", entry))
        role = _check_content(content, "request")
        parts = _parts(content)
        if role == "model":
            messages.append(await _assistant(parts))
        else:
            messages.extend(await _user(parts))
    return messages


def offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    # What the request offers the model, read by inspect_ai's bridge. Its
    # readers take most of these fields by Gemini's JSON name alone, and read
    # a declaration with `parameters_json_schema` as one with no parameters,
    # and `allowed_function_names` as no restriction, which are the names
    # google-genai writes (measured over HTTP, 3.3.0 and 3.9.0; the second on
    # Vertex AI). So they are given the fields under those names, and a
    # schema of Gemini's own as the JSON Schema they take (`_schema_view`).
    from ._inspect_ai import google_offered

    return google_offered(_offered_view(request))


def _offered_view(request: dict[str, Any]) -> dict[str, Any]:
    view = json_names(request)
    tools: object = view.get("tools")
    if isinstance(tools, list):
        view["tools"] = [_tool_view(tool) for tool in cast("list[object]", tools)]
    for field, inner in (
        ("toolConfig", "functionCallingConfig"),
        ("generationConfig", "thinkingConfig"),
    ):
        held: object = view.get(field)
        if not isinstance(held, dict):
            continue
        named = json_names(cast("dict[str, Any]", held))
        if isinstance(named.get(inner), dict):
            named[inner] = json_names(named[inner])
        # a response schema of Gemini's own, and one that is JSON Schema
        for schema, own in (("responseSchema", True), ("responseJsonSchema", False)):
            if field == "generationConfig" and schema in named:
                named[schema] = _schema_view(named[schema], own=own)
        view[field] = named
    return view


def _tool_view(tool: object) -> object:
    if not isinstance(tool, dict):
        return tool
    view = json_names(cast("dict[str, Any]", tool))
    declarations: object = view.get("functionDeclarations")
    if isinstance(declarations, list):
        view["functionDeclarations"] = [
            _declaration_view(declaration)
            for declaration in cast("list[object]", declarations)
        ]
    return view


def _declaration_view(declaration: object) -> object:
    # `parametersJsonSchema` and `responseJsonSchema` are JSON Schema, whose
    # names are its own, and stay
    if not isinstance(declaration, dict):
        return declaration
    view = json_names(cast("dict[str, Any]", declaration))
    for field in ("parameters", "response"):
        if field in view:
            view[field] = _schema_view(view[field])
    return view


# The fields of a schema that hold schemas of their own: by name, one, or
# several. JSON Schema's are listed, of which Gemini's own schema has some.
_SCHEMAS_BY_NAME = (
    "properties",
    "patternProperties",
    "dependentSchemas",
    "defs",
    "$defs",
    "definitions",
)
_SCHEMA = (
    "items",
    "additionalProperties",
    "unevaluatedItems",
    "unevaluatedProperties",
    "propertyNames",
    "contains",
    "not",
    "if",
    "then",
    "else",
)
_SCHEMAS = ("anyOf", "oneOf", "allOf", "prefixItems", "items")


def _schema_view(schema: object, *, own: bool = True) -> object:
    # A schema as the JSON Schema inspect_ai reads, with its type in lower
    # case, as Gemini writes `OBJECT`, and the schemas it holds read the same
    # way. A schema of Gemini's `own` is a message like any other, so its
    # fields are put under their JSON names too, as google-genai writes
    # `any_of` and `min_items` in one; one that is JSON Schema already keeps
    # its names. The names of an object's properties, and of its definitions,
    # are the declaration's own, and stay, as do the values it gives as an
    # example, a default or an enum, whatever is in them: a default of
    # `{"type": "ADMIN"}` is a value, not a schema. inspect_ai's own converter
    # lowers every `type` it finds, that one too.
    if not isinstance(schema, dict):
        return schema
    found = cast("dict[str, Any]", schema)
    view = json_names(found) if own else dict(found)
    kind: object = view.get("type")
    if isinstance(kind, str):
        view["type"] = kind.lower()
    elif isinstance(kind, list):
        view["type"] = [
            held.lower() if isinstance(held, str) else held
            for held in cast("list[object]", kind)
        ]
    for field in _SCHEMAS_BY_NAME:
        named: object = view.get(field)
        if isinstance(named, dict):
            view[field] = {
                name: _schema_view(value, own=own)
                for name, value in cast("dict[str, object]", named).items()
            }
    for field in _SCHEMA:
        if isinstance(view.get(field), dict):
            view[field] = _schema_view(view[field], own=own)
    for field in _SCHEMAS:
        several: object = view.get(field)
        if isinstance(several, list):
            view[field] = [
                _schema_view(held, own=own) for held in cast("list[object]", several)
            ]
    return view


def _content_view(content: dict[str, Any]) -> dict[str, Any]:
    # A request's content for reading, with every field of Gemini's under its
    # JSON name: the content's own, each part's, and those of the message a
    # part holds. The request itself is sent on as the client wrote it.
    view = json_names(content)
    parts: object = view.get("parts")
    if isinstance(parts, list):
        view["parts"] = [_part_view(part) for part in cast("list[object]", parts)]
    return view


def _part_view(part: object) -> object:
    if not isinstance(part, dict):
        return part
    view = json_names(cast("dict[str, Any]", part))
    for field in _PART_MESSAGES:
        held: object = view.get(field)
        if isinstance(held, dict):
            view[field] = json_names(cast("dict[str, Any]", held))
    response: object = view.get("functionResponse")
    nested: object = (
        cast("dict[str, Any]", response).get("parts")
        if isinstance(response, dict)
        else None
    )
    if isinstance(nested, list):
        cast("dict[str, Any]", response)["parts"] = [
            _part_view(item) for item in cast("list[object]", nested)
        ]
    return view


def _system(request: dict[str, Any]) -> str | None:
    camel, snake = request.get("systemInstruction"), request.get("system_instruction")
    if camel is not None and snake is not None:
        raise UnreadableError(
            "The request gives both `systemInstruction` and `system_instruction`.",
            code="duplicate_field",
            detail=known("systemInstruction"),
        )
    system = camel if camel is not None else snake
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if (
        not isinstance(system, dict)
        or set(cast("dict[str, Any]", system)) - _CONTENT_FIELDS
    ):
        raise UnreadableError(
            "The request's system instruction can't be read.", code="malformed"
        )
    texts: list[str] = []
    for part in _parts(cast(object, system)):
        if set(part) != {"text"}:
            raise UnreadableError(
                "The request's system instruction holds a part other than text, which can't be read.",
                code="system_content_kind",
                detail=known(next((kind for kind in part if kind != "text"), None)),
            )
        if not isinstance(part["text"], str):
            raise UnreadableError(
                "The request's system instruction holds text that isn't a string.",
                code="malformed",
            )
        texts.append(part["text"])
    return "\n".join(texts) or None


async def _assistant(parts: list[dict[str, Any]]) -> ChatMessageAssistant:
    # A model's turn, read as its reply is read, so that each call keeps its
    # place and signature in its reasoning anchor as the reply's did.
    #
    # A call without an id is of a reply the sidecar never saw, as every call
    # of a reply it handed out has an id. Nothing was decided of it, and
    # nothing names it: it is read as a call no result answers, never paired
    # with a response by its name, its place or anything it says. Inspect
    # holds a call by an id, so it is read under a fresh one, made for this
    # reading alone. The id is in no request, no table of the sidecar's and
    # nothing sent upstream: the request goes on with the call as the client
    # wrote it.
    reply = {
        "candidates": [
            {"content": {"role": "model", "parts": [_named(part) for part in parts]}}
        ]
    }
    try:
        output = await _output(_response(reply))
    except UnreadableError:
        raise
    except Exception as ex:
        raise UnreadableError(
            "The request holds a turn that can't be read.", code="unparseable"
        ) from ex
    return output.message


def _named(part: dict[str, Any]) -> dict[str, Any]:
    # the part, with a call that has no id given one of its reading's own
    call = _call(part)
    if call is None or _id(call) is not None:
        return part
    return {**part, "functionCall": {**call, "id": f"unnamed_{secrets.token_hex(12)}"}}


async def _user(parts: list[dict[str, Any]]) -> list[ChatMessage]:
    # A user's content, as inspect_ai's reader reads it: a function's
    # response is a tool message of its own, between the user messages of
    # the parts around it. A response keeps its id, and has none where it
    # gives none. Text is text, and media `_media` reads.
    messages: list[ChatMessage] = []
    pending: list[Content] = []

    def flush() -> None:
        if pending:
            messages.append(ChatMessageUser(content=list(pending)))
            pending.clear()

    for part in parts:
        response = _result(part)
        if response is None:
            text: object = part.get("text")
            pending.append(
                ContentText(text=text)
                if isinstance(text, str)
                else _media(part, "request")
            )
            continue
        flush()
        try:
            messages.append(_tool_message(response))
        except UnreadableError:
            raise
        except Exception as ex:
            raise UnreadableError(
                "The request holds a function response that can't be read.",
                code="unparseable",
            ) from ex
    flush()
    return messages or [ChatMessageUser(content="")]


# the audio and video Inspect's content holds, by MIME type, and the format
# it names each by
_AUDIO = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mp3": "mp3",
    "audio/mpeg": "mp3",
}
_VIDEO = {
    "video/mp4": "mp4",
    "video/mpeg": "mpeg",
    "video/quicktime": "mov",
    "video/mov": "mov",
}


# What a part of a user's, or of a function response's, may give beside its
# data that doesn't change what the model is shown: the resolution Google
# renders the media at.
_RENDERING = frozenset({"mediaResolution"})


def _media(part: object, what: str) -> Content:
    # A part of a user's or of a function response's that holds media or a
    # file, as Inspect's content holds it: inline data as a data URL, file
    # data by its URI. An image, WAV or MP3 audio, or MP4, MPEG or QuickTime
    # video is that kind of content. Anything else, audio or video in another
    # format included, is a document under its MIME type. So is a part with
    # a display name, which the model can be shown (a response refers to its
    # parts by it, and server-side tools use it) and only a document holds,
    # as its file name. `videoMetadata`, which clips a video or sets its
    # frame rate, and any other field, have nowhere to go, so a part with one
    # is unreadable.
    found = cast("dict[str, Any]", part) if isinstance(part, dict) else {}
    kinds = set(found) - _RENDERING
    if kinds == {"inlineData"}:
        fields, data = {"mimeType", "data", "displayName"}, "data"
    elif kinds == {"fileData"}:
        fields, data = {"fileUri", "mimeType", "displayName"}, "fileUri"
    else:
        raise UnreadableError(
            f"The {what} holds a part that can't be read: {sorted(kinds)!r}.",
            code="content_kind",
            detail=known(min(kinds, default=None)),
        )
    given: object = found[next(iter(kinds))]
    held = cast("dict[str, Any]", given) if isinstance(given, dict) else {}
    source, mime, name = held.get(data), held.get("mimeType"), held.get("displayName")
    if (
        set(held) - fields
        or not isinstance(source, str)
        or not source
        or not isinstance(mime, str | None)
        or not isinstance(name, str | None)
    ):
        raise UnreadableError(
            f"The {what} holds media that can't be read.", code="malformed"
        )
    kind = (mime or "").partition(";")[0].strip().lower()
    if data == "data":
        source = f"data:{kind};base64,{_standard_base64(source, what)}"
    if name is None and kind.startswith("image/"):
        return ContentImage(image=source)
    if name is None and kind in _AUDIO:
        return ContentAudio(audio=source, format=cast(Any, _AUDIO[kind]))
    if name is None and kind in _VIDEO:
        return ContentVideo(video=source, format=cast(Any, _VIDEO[kind]))
    document = ContentDocument(
        document=source, mime_type=kind or "application/octet-stream"
    )
    return document.model_copy(update={"filename": name}) if name else document


def _standard_base64(data: str, what: str) -> str:
    # Gemini takes base64 of either alphabet; a data URL holds the standard one
    try:
        decoded = base64.b64decode(
            data.replace("-", "+").replace("_", "/") + "=" * (-len(data) % 4),
            validate=True,
        )
    except (binascii.Error, ValueError) as ex:
        raise UnreadableError(
            f"The {what} holds inline data that is not base64.", code="malformed"
        ) from ex
    return base64.b64encode(decoded).decode()


def _tool_message(response: dict[str, Any]) -> ChatMessageTool:
    # As inspect_ai's reader reads a response: the value of `output`,
    # `result` or `content`, and `error` as the call's error. A response
    # that holds more than those is read whole, so nothing of it goes unread.
    # What it holds as parts of its own follows its text.
    name: object = response.get("name")
    said: object = response.get("response")
    error: ToolCallError | None = None
    if isinstance(said, dict):
        given = cast("dict[str, Any]", said)
        named = [key for key in ("output", "result", "content") if key in given]
        # an `error` that is there but says none, such as `false`, is read
        # with the rest: the model is shown it
        unsaid = "error" in given and not given["error"]
        if (
            set(given) <= {"output", "result", "content", "error"}
            and len(named) <= 1
            and not unsaid
        ):
            if given.get("error"):
                error = ToolCallError("unknown", _text(given["error"]))
            text = (
                _text(given[named[0]])
                if named
                else error.message
                if error is not None
                else _text(given)
            )
        else:
            text = _text(given)
    else:
        text = "" if said is None else _text(said)
    nested: object = response.get("parts")
    held = [
        _media(item, "request")
        for item in cast("list[object]", nested if isinstance(nested, list) else [])
    ]
    return ChatMessageTool(
        content=[ContentText(text=text), *held] if held else text,
        tool_call_id=_id(response),
        function=name if isinstance(name, str) else None,
        error=error,
    )


def _text(value: object) -> str:
    if isinstance(value, dict | list):
        return json.dumps(value)
    return str(value)


async def rejected_turn(
    message: ChatMessageAssistant, results: Sequence[ChatMessageTool]
) -> list[Any]:
    # written by inspect_ai, so each call goes back where its reasoning
    # anchor puts it, with its signature
    from ._inspect_ai import gemini_contents

    return await gemini_contents([message, *results])


def turn_at(entries: list[Any], sent: int) -> Spliced | None:
    # the model's content at `sent`, and the content after it (user, tool, or
    # model-role responses) that holds the responses to its calls
    turn: object = entries[sent] if sent < len(entries) else None
    if not isinstance(turn, dict) or role_of(cast(object, turn)) != "model":
        return None
    content = cast("dict[str, Any]", turn)
    after: object = entries[sent + 1] if sent + 1 < len(entries) else None
    following = (
        cast("dict[str, Any]", after)
        if isinstance(after, dict) and role_of(cast(object, after)) in ("user", "tool")
        else None
    )
    results: list[Any] = list(_parts(following)) if following is not None else []

    def rebuild(calls: list[Any], told: list[Any]) -> list[Any]:
        written: list[Any] = [{**content, "parts": calls}]
        if following is not None:
            written.append({**following, "parts": told})
        elif told:
            written.append({"role": "user", "parts": told})
        return written

    return Spliced(
        sent,
        sent + (2 if following is not None else 1),
        list(_parts(content)),
        results,
        rebuild,
    )


def call_ids(entry: object) -> list[str]:
    if role_of(entry) != "model":
        return []
    return [id for part in _parts(entry) if (id := _id(_call(part))) is not None]


def call_of(element: object) -> tuple[str | None, object, object, object]:
    call = _call(element)
    id = _id(call)
    if call is None or id is None:
        return None, None, None, None
    return id, "functionCall", call.get("name"), call.get("args", {})


def result_of(element: object) -> tuple[str | None, object]:
    id = _id(_result(element))
    return (id, element) if id is not None else (None, None)


def results_in(entry: object) -> list[object]:
    if role_of(entry) not in ("user", "tool"):
        return []
    return [part for part in _parts(entry) if result_of(part)[0] is not None]


def renamed(entry: object, ids: Mapping[str, str]) -> object:
    # the content with each call, and each response, naming its call by the
    # id it is renamed to
    if not isinstance(entry, dict):
        return entry
    content = cast("dict[str, Any]", entry)
    if not isinstance(content.get("parts"), list):
        return content
    parts: list[object] = []
    for part in cast("list[object]", content["parts"]):
        for names in (_CALL, _RESULT):
            held = _held(part, names)
            id = _id(held[1]) if held is not None else None
            if held is not None and id is not None and id in ids:
                part = {
                    **cast("dict[str, Any]", part),
                    held[0]: {**held[1], "id": ids[id]},
                }
        parts.append(part)
    return {**content, "parts": parts}


def pick(rendered: list[Any], id: str) -> tuple[Any, tuple[Any, ...]]:
    # a call's part, and its response's, from a turn inspect_ai wrote
    call = next(part for part in _parts(rendered[0]) if _id(_call(part)) == id)
    told = [
        part
        for content in rendered[1:]
        for part in _parts(content)
        if result_of(part)[0] == id
    ]
    return call, tuple(told)
