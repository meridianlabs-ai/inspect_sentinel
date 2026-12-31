from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, cast

from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ContentData,
    ModelOutput,
    ModelUsage,
    messages_from_openai,
    messages_from_openai_responses,
    messages_to_openai,
    messages_to_openai_responses,
    model_output_from_openai,
    model_output_from_openai_responses,
)

from ._exchange import is_event_stream
from ._inspect_ai import is_assistant_item
from ._json import read_json
from ._unreadable import known
from ._wire import (
    Edits,
    Spliced,
    StreamEvent,
    UnreadableError,
    check_found,
    check_internal_kept,
    json_object,
    sdk_events,
    write_events,
    written_events,
)


async def read_reply(
    content_type: str,
    body: bytes,
    chat: bool | None = None,
    *,
    compaction: bool | None = None,
) -> ModelOutput:
    if is_event_stream(content_type):
        if compaction:
            raise UnreadableError(
                "The compaction's reply is a stream, and a compaction is never streamed.",
                code="mode_mismatch",
            )
        events = sdk_events(body, "openai")
        if chat is None:
            chat = any(
                event.get("object") == "chat.completion.chunk" for event in events
            )
        if chat:
            _check_choices(events, "delta")
        reply = _chat_stream(events) if chat else _responses_stream(events)
        if getattr(reply, "object", None) == "response.compaction":
            raise UnreadableError(
                "The reply is a compaction, which the request didn't ask for.",
                code="mode_mismatch",
            )
    else:
        parsed = json_object(body, "reply")
        compacted = parsed.get("object") == "response.compaction"
        if compaction is None:
            compaction = compacted and not chat
        if compaction != compacted:
            # read as what the request asked for, so that a compaction's
            # reply is never judged as a turn, or a turn as a compaction
            raise UnreadableError(
                "The reply is a compaction, which the request didn't ask for."
                if compacted
                else "The compaction's reply is not a compaction.",
                code="mode_mismatch",
            )
        if compaction:
            return _compaction(parsed)
        if chat is None:
            kind = parsed.get("object")
            if kind not in ("chat.completion", "response"):
                raise UnreadableError(
                    f"This sentinel server can't read an OpenAI {kind!r} reply.",
                    code="no_reader",
                    detail=known(kind),
                )
            chat = kind == "chat.completion"
        if chat:
            _check_choices([parsed], "message")
        reply = _completion(parsed) if chat else _response(parsed)
    if chat:
        for choice in cast("list[Any]", getattr(reply, "choices", None) or []):
            said = getattr(choice, "message", None)
            if getattr(said, "content", None) and getattr(said, "refusal", None):
                raise UnreadableError(
                    "The reply has text and a refusal both, of which only the refusal would be read.",
                    code="would_misread",
                    detail=known("refusal"),
                )
            calls = getattr(said, "tool_calls", None)
            _check_calls(calls)
            for call in cast("list[Any]", calls or []):
                _check_arguments(getattr(call.function, "arguments", None), "reply")
    else:
        for item in cast("list[Any]", getattr(reply, "output", None) or []):
            if getattr(item, "type", None) == "function_call":
                _check_arguments(getattr(item, "arguments", None), "reply")

    try:
        # objects, not dicts, so that the converters don't validate them again
        output = await (
            model_output_from_openai(cast(Any, reply))
            if chat
            else model_output_from_openai_responses(cast(Any, reply))
        )
    except Exception as ex:
        # the converters raise errors of many kinds on content they can't read
        raise UnreadableError(
            "The reply has content that can't be read.", code="unparseable"
        ) from ex
    if len(output.choices) > 1:
        raise UnreadableError(
            "The reply has more than one choice, and only the first would be judged.",
            code="multiple_choices",
        )
    return output


def _compaction(reply: dict[str, Any]) -> ModelOutput:
    # The reply of OpenAI's compaction endpoint, `/v1/responses/compact`: the
    # conversation's new context, which the client sends on in its next
    # request. It keeps the user's messages it was sent and gives the rest as
    # encrypted compaction items, which only OpenAI can read. The model made
    # only the compaction, so the output is that, held as inspect_ai's OpenAI
    # provider holds it. A kept message, said before, is no part of it.
    compactions: list[ContentData] = []
    for item in cast("list[object]", reply.get("output") or []):
        entry = cast("dict[str, Any]", item) if isinstance(item, dict) else {}
        kind = entry.get("type")
        if kind == "message" and entry.get("role") in ("user", "developer", "system"):
            continue
        if kind != "compaction":
            raise UnreadableError(
                f"The compaction's reply has an item of a kind that can't be read: {kind!r}.",
                code="content_kind",
                detail=known(kind),
            )
        compactions.append(_compaction_data(entry))
    if not compactions:
        raise UnreadableError(
            "The compaction's reply has no compaction.", code="malformed"
        )
    return ModelOutput(
        model=str(reply.get("model") or ""),
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(content=list(compactions)),
                stop_reason="stop",
            )
        ],
        usage=_compaction_usage(reply.get("usage")),
    )


def _compaction_usage(usage: object) -> ModelUsage | None:
    # as inspect_ai reads a Responses reply's usage, from usage built as the
    # SDK builds a reply it receives
    from inspect_ai.model._openai_responses import model_usage_from_response_usage
    from openai._models import construct_type
    from openai.types.responses import ResponseUsage

    if usage is None:
        return None
    if not isinstance(usage, dict) or not _counts(cast("dict[str, Any]", usage)):
        raise UnreadableError("The compaction's usage can't be read.", code="malformed")
    try:
        return model_usage_from_response_usage(
            cast(
                ResponseUsage,
                construct_type(
                    type_=ResponseUsage, value=cast("dict[str, Any]", usage)
                ),
            )
        )
    except Exception as ex:
        # a count that isn't a number fails in many ways
        raise UnreadableError(
            "The compaction's usage can't be read.", code="unparseable"
        ) from ex


def _counts(usage: dict[str, Any]) -> bool:
    # whether each count given is a whole number, and not a flag, which
    # converting would count as one
    for value in usage.values():
        if isinstance(value, dict):
            if not _counts(cast("dict[str, Any]", value)):
                return False
        elif value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            return False
    return True


def _compaction_data(item: dict[str, Any]) -> ContentData:
    # as inspect_ai's OpenAI provider holds a compaction item, and replays it
    # as the same item, with inspect_ai's own function for it
    from inspect_ai.model._openai_responses import compaction_from_item

    try:
        return compaction_from_item(cast(Any, item))
    except ValueError as ex:
        raise UnreadableError(
            "The compaction can't be read.", code="unparseable"
        ) from ex


def edit_reply(
    content_type: str, body: bytes, chat: bool | None, edits: Edits
) -> bytes:
    """A reply with the calls of `edits` taken out or given new arguments, streamed or not, in either API.

    Raises:
        UnreadableError: If the reply doesn't hold every call of `edits`, a call to change is not a function call, or an edited Responses stream doesn't hold together.
    """
    if is_event_stream(content_type):
        events = written_events(body)
        if chat is None:
            chat = any(
                (event.data or {}).get("object") == "chat.completion.chunk"
                for event in events
            )
        if chat:
            return _edit_chunks(events, edits)
        edited = _edit_responses_stream(events, edits)
        _check_responses_stream(edited)
        return write_events(edited)
    reply = json_object(body, "reply")
    if chat is None:
        chat = reply.get("object") == "chat.completion"
    found: list[str] = []
    if chat:
        for choice in cast("list[dict[str, Any]]", reply.get("choices") or []):
            message = cast("dict[str, Any]", choice.get("message") or {})
            calls: object = message.get("tool_calls")
            if isinstance(calls, list):
                message["tool_calls"] = _edit_chat_calls(
                    cast("list[object]", calls), edits, found
                )
    else:
        output: object = reply.get("output")
        if isinstance(output, list):
            reply["output"] = _edit_output(cast("list[object]", output), edits, found)
    check_found(found, edits)
    return json.dumps(reply).encode()


def _edit_chat_calls(
    calls: list[object], edits: Edits, found: list[str]
) -> list[object]:
    kept: list[object] = []
    for call in calls:
        id = _id(call, "id")
        if id is None or id not in edits.targets:
            kept.append(call)
            continue
        found.append(id)
        if id in edits.removed:
            continue
        entry = cast("dict[str, Any]", call)
        function: object = entry.get("function")
        if entry.get("type", "function") != "function" or not isinstance(
            function, dict
        ):
            raise UnreadableError(
                f"The call {id!r} is not a function call, and this sentinel server can change only a function call's arguments.",
                code="edit_failed",
            )
        arguments = json.dumps(edits.modified[id].arguments)
        kept.append(
            {
                **entry,
                "function": {
                    **cast("dict[str, Any]", function),
                    "arguments": arguments,
                },
            }
        )
    return kept


def _id(entry: object, key: str) -> str | None:
    value: object = (
        cast("dict[str, Any]", entry).get(key) if isinstance(entry, dict) else None
    )
    return value if isinstance(value, str) else None


def _edit_chunks(events: list[StreamEvent], edits: Edits) -> bytes:
    # A call is told apart by its index, named with its id in its first
    # fragment. A later call's index is moved down for each call taken out
    # before it, and a changed call's arguments go out whole in its first
    # fragment.
    ids: dict[int, str] = {}
    for event in events:
        for call in _fragments(event):
            index = call.get("index")
            if not isinstance(index, int):
                raise UnreadableError(
                    "A call in the reply stream has no index.", code="stream_malformed"
                )
            if index not in ids:
                id = call.get("id")
                if not isinstance(id, str):
                    raise UnreadableError(
                        "A call in the reply stream starts without an id.",
                        code="stream_malformed",
                    )
                ids[index] = id
    removed = {index for index, id in ids.items() if id in edits.removed}
    for index, id in ids.items():
        if id in edits.modified and _fragments_kind(events, index) != "function":
            raise UnreadableError(
                f"The call {id!r} is not a function call, and this sentinel server can change only a function call's arguments.",
                code="edit_failed",
            )
    check_found(ids.values(), edits)
    started: set[int] = set()
    for event in events:
        for choice in _choices(event):
            delta = cast("dict[str, Any]", choice.get("delta") or {})
            calls = cast("list[dict[str, Any]]", delta.get("tool_calls") or [])
            if not calls:
                continue
            kept: list[dict[str, Any]] = []
            for call in calls:
                index = cast(int, call.get("index"))
                if index in removed:
                    continue
                call = dict(call)
                moved = index - sum(1 for taken in removed if taken < index)
                call["index"] = moved
                id = ids[index]
                if id in edits.modified:
                    function = dict(cast("dict[str, Any]", call.get("function") or {}))
                    if index not in started:
                        function["arguments"] = json.dumps(edits.modified[id].arguments)
                    else:
                        function.pop("arguments", None)
                    call["function"] = function
                    if not function:
                        del call["function"]
                    # A fragment that held only arguments now says nothing. An
                    # OpenAI-compatible server may repeat the call's type on
                    # every fragment, and the SDK reads no fragment of a
                    # function call that has no function.
                    if set(call) <= {"index", "type"}:
                        continue
                started.add(index)
                kept.append(call)
            if kept != calls:
                event.changed = True
            if kept:
                delta["tool_calls"] = kept
            else:
                del delta["tool_calls"]
    return write_events(events)


def _choices(event: StreamEvent) -> list[dict[str, Any]]:
    choices: object = (event.data or {}).get("choices")
    if not isinstance(choices, list):
        return []
    return [
        cast("dict[str, Any]", choice)
        for choice in cast("list[object]", choices)
        if isinstance(choice, dict)
    ]


def _fragments(event: StreamEvent) -> list[dict[str, Any]]:
    fragments: list[dict[str, Any]] = []
    for choice in _choices(event):
        calls: object = cast("dict[str, Any]", choice.get("delta") or {}).get(
            "tool_calls"
        )
        if isinstance(calls, list):
            fragments += [
                cast("dict[str, Any]", call)
                for call in cast("list[object]", calls)
                if isinstance(call, dict)
            ]
    return fragments


def _fragments_kind(events: list[StreamEvent], index: int) -> object:
    # a call's type, from the first of its fragments that names it
    for event in events:
        for call in _fragments(event):
            if call.get("index") == index and "type" in call:
                return call["type"]
    return "function"


def _call_id(item: object) -> str | None:
    # the id of a call in a Responses output, which inspect_ai reads as the
    # tool call's id; an output of a call has one too, and is left as it is
    if not isinstance(item, dict):
        return None
    entry = cast("dict[str, Any]", item)
    if str(entry.get("type", "")).endswith("_output"):
        return None
    id = entry.get("call_id")
    return id if isinstance(id, str) else None


def _edit_output(output: list[object], edits: Edits, found: list[str]) -> list[object]:
    kept: list[object] = []
    for item in output:
        id = _call_id(item)
        if id is None:
            kept.append(item)
            continue
        if id in edits.removed:
            found.append(id)
            continue
        if id in edits.modified:
            entry = cast("dict[str, Any]", item)
            if entry.get("type") != "function_call":
                raise UnreadableError(
                    f"The call {id!r} is not a function call, and this sentinel server can change only a function call's arguments.",
                    code="edit_failed",
                )
            found.append(id)
            item = {**entry, "arguments": json.dumps(edits.modified[id].arguments)}
        kept.append(item)
    return kept


_ITEM_EVENTS = ("response.output_item.added", "response.output_item.done")


def _edit_responses_stream(
    events: list[StreamEvent], edits: Edits
) -> list[StreamEvent]:
    # An item is told apart by its output index, which the later items' events
    # are moved down by for each item taken out before them, so that each
    # event's index is the item's place in the edited output. A changed call's
    # arguments go out whole in its first delta, or in the item it was added
    # with if it has none.
    # A call is found by the event it is added with, or the one it is done
    # with, since a stream may hold a call's done event alone, and a client
    # may act on either.
    _check_indexes(events)
    items: dict[int, str] = {}
    for event in events:
        data = event.data or {}
        index = data.get("output_index")
        kind = data.get("type")
        if kind not in _ITEM_EVENTS or not isinstance(index, int):
            continue
        id = _call_id(data.get("item"))
        if id is None:
            continue
        if items.setdefault(index, id) != id:
            raise UnreadableError(
                f"The reply stream names two calls at output index {index}.",
                code="stream_malformed",
            )
    removed = {index for index, id in items.items() if id in edits.removed}
    modified = {index: id for index, id in items.items() if id in edits.modified}
    deltas = {
        index
        for event in events
        if (event.data or {}).get("type") == "response.function_call_arguments.delta"
        and isinstance(index := (event.data or {}).get("output_index"), int)
    }
    found: list[str] = list(items.values())
    written: list[StreamEvent] = []
    started: set[int] = set()
    for event in events:
        data = event.data
        if data is None:
            written.append(event)
            continue
        response = data.get("response")
        if isinstance(response, dict):
            output = cast("dict[str, Any]", response).get("output")
            if isinstance(output, list) and output:
                edited = _edit_output(cast("list[object]", output), edits, found)
                if edited != output:
                    response["output"] = edited
                    event.changed = True
        index = data.get("output_index")
        if not isinstance(index, int):
            written.append(event)
            continue
        if index in removed:
            continue
        moved = index - sum(1 for taken in removed if taken < index)
        if moved != index:
            data["output_index"] = moved
            event.changed = True
        if index in modified:
            arguments = json.dumps(edits.modified[modified[index]].arguments)
            kind = data.get("type")
            item = data.get("item")
            if kind == "response.function_call_arguments.delta":
                if index in started:
                    continue
                started.add(index)
                data["delta"] = arguments
                event.changed = True
            elif kind == "response.function_call_arguments.done":
                data["arguments"] = arguments
                event.changed = True
            elif kind in ("response.output_item.added", "response.output_item.done"):
                item = cast("dict[str, Any]", item) if isinstance(item, dict) else {}
                if item.get("type") != "function_call":
                    raise UnreadableError(
                        f"The call {modified[index]!r} is not a function call, and this sentinel server can change only a function call's arguments.",
                        code="edit_failed",
                    )
                added = kind == "response.output_item.added" and index in deltas
                data["item"] = {**item, "arguments": "" if added else arguments}
                event.changed = True
        written.append(event)
    check_found(found, edits)
    return written


def _check_indexes(events: list[StreamEvent]) -> None:
    # An event is edited and checked as the item at its output index, so one
    # that names an item without a place in the output would go out as it
    # came, though a client may follow its item id to a call. Every event the
    # SDK has for an item gives its index.
    for event in events:
        data = event.data or {}
        index = data.get("output_index")
        if ("item_id" in data or "item" in data or index is not None) and (
            type(index) is not int or index < 0
        ):
            raise UnreadableError(
                "The reply stream has an event for an item without its place in the output.",
                code="stream_malformed",
            )


def _check_responses_stream(events: list[StreamEvent]) -> None:
    # What a client acts on in a Responses stream is not only the response
    # the stream ends with, which is all that is read to judge it: the SDK
    # builds each item from the events, and a client may act on an item when
    # it is done. So an edited stream must hold together: the SDK takes every
    # event, each item is at its place in the output, and each call's
    # arguments are the same in its deltas, its done events and the output.
    from openai import omit
    from openai._models import construct_type
    from openai.lib.streaming.responses._responses import ResponseStreamState
    from openai.types.responses import ResponseStreamEvent

    state: Any = ResponseStreamState(input_tools=omit, text_format=omit)
    try:
        for event in events:
            if event.data is not None:
                state.handle_event(
                    construct_type(
                        type_=cast(Any, ResponseStreamEvent), value=event.data
                    )
                )
    except Exception as ex:
        raise UnreadableError(
            "The edited reply stream's events are inconsistent.", code="edit_failed"
        ) from ex
    _check_indexes(events)
    # an item is checked whichever of its events the stream holds, since a
    # stream may hold an item's done event alone
    items: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    others: dict[int, list[dict[str, Any]]] = {}
    final: list[object] = []
    for event in events:
        data = event.data or {}
        index = data.get("output_index")
        kind = data.get("type")
        item = data.get("item")
        if kind in ("response.completed", "response.incomplete"):
            response = cast("dict[str, Any]", data.get("response") or {})
            final = cast("list[object]", response.get("output") or [])
        if not isinstance(index, int):
            continue
        if kind in _ITEM_EVENTS and isinstance(item, dict):
            items.setdefault(index, []).append((kind, cast("dict[str, Any]", item)))
        else:
            others.setdefault(index, []).append(data)
    for index in sorted(set(items) | set(others)):
        out = final[index] if index < len(final) else None
        if not isinstance(out, dict) or any(
            _identity(cast("dict[str, Any]", out)) != _identity(entry)
            for _, entry in items.get(index, [])
        ):
            raise UnreadableError(
                "The edited reply stream names an item at a place it doesn't have in the output.",
                code="edit_failed",
            )
        # a call the client runs, which the client may run as any of its
        # events gives it
        if "call_id" in out:
            _check_streamed_call(
                cast("dict[str, Any]", out), items.get(index, []), others.get(index, [])
            )


_STREAMED = {
    "function_call": ("arguments", "response.function_call_arguments"),
    "custom_tool_call": ("input", "response.custom_tool_call_input"),
}
"""The field each kind of call streams in deltas, and the prefix of the events that stream it."""


def _check_streamed_call(
    out: dict[str, Any],
    items: list[tuple[str, dict[str, Any]]],
    others: list[dict[str, Any]],
) -> None:
    field, prefix = _STREAMED.get(str(out.get("type")), ("", ""))
    heard: list[str] = []
    streamed = ""
    for kind, entry in items:
        if any(
            out.get(key) != value
            for key, value in entry.items()
            if key not in ("status", field)
        ):
            raise UnreadableError(
                "The edited reply stream gives a call other details in an event than in the output.",
                code="edit_failed",
            )
        if not field:
            continue
        if kind == "response.output_item.added":
            streamed = str(entry.get(field) or "")
        elif entry.get(field) is not None:
            heard.append(str(entry.get(field)))
    for data in others:
        kind = data.get("type")
        # a client may follow an event to its call by the item id, or by a
        # field the event shares with the call's item
        if data.get("item_id", out.get("id")) != out.get("id") or any(
            out.get(key) != value
            for key, value in data.items()
            if key in out and key not in ("type", "status", field)
        ):
            raise UnreadableError(
                "The edited reply stream gives a call other details in an event than in the output.",
                code="edit_failed",
            )
        if prefix and kind == f"{prefix}.delta":
            streamed += str(data.get("delta", ""))
        elif prefix and kind == f"{prefix}.done":
            heard.append(str(data.get(field)))
        else:
            raise UnreadableError(
                f"The edited reply stream gives a call's details in a {kind!r} event, which this sentinel server can't check.",
                code="edit_failed",
            )
    if not field:
        return
    whole = str(out.get(field))
    if streamed and streamed != whole:
        heard.append(streamed)
    if len({*heard, whole}) != 1:
        raise UnreadableError(
            "The edited reply stream gives a call different arguments in different events.",
            code="edit_failed",
        )


def _identity(item: object) -> tuple[object, object]:
    entry = cast("dict[str, Any]", item) if isinstance(item, dict) else {}
    return entry.get("type"), entry.get("call_id") or entry.get("id")


async def read_chat_request(request: dict[str, Any]) -> list[ChatMessage]:
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise UnreadableError("The request has no list of messages.", code="malformed")
    if request.get("functions") is not None or request.get("function_call") is not None:
        # declared as `tools` and `tool_choice` were before them, which
        # inspect_ai's readers don't read, so a step would be told the model
        # is offered no tools
        raise UnreadableError(
            "The request offers tools in the legacy `functions` field, which can't be read.",
            code="unsupported_feature",
            detail=known(
                "functions" if request.get("functions") is not None else "function_call"
            ),
        )
    texts: list[object] = []
    for entry in cast("list[object]", messages):
        if isinstance(entry, dict):
            message = cast("dict[str, Any]", entry)
            _check_calls(message.get("tool_calls"))
            for call in cast("list[object]", message.get("tool_calls") or []):
                function: object = (
                    cast("dict[str, Any]", call).get("function")
                    if isinstance(call, dict)
                    else None
                )
                if isinstance(function, dict):
                    _check_arguments(
                        cast("dict[str, Any]", function).get("arguments"), "request"
                    )
            if message.get("function_call") or message.get("role") == "function":
                raise UnreadableError(
                    "The request has a call in the legacy `function_call` field, or its result, which can't be read.",
                    code="unsupported_feature",
                    detail=known("function_call"),
                )
            # inspect_ai's reader drops the model's earlier audio, which the
            # model is sent by its id; a user's input_audio is read
            if message.get("role") == "assistant" and message.get("audio"):
                raise UnreadableError(
                    "The request has audio from the model, which can't be read.",
                    code="unsupported_feature",
                    detail=known("audio"),
                )
            texts.extend(_chat_texts(message))
            if (
                message.get("role") == "assistant"
                # the refusal is read only when there is no content at all
                and message.get("content") is not None
                and message.get("refusal")
            ):
                raise UnreadableError(
                    "The request has an assistant's text and refusal both, of which only the text would be read.",
                    code="would_misread",
                    detail=known("refusal"),
                )
    _check_merged(cast("list[object]", messages))
    try:
        read = await messages_from_openai(cast(Any, messages), _model(request))
    except Exception as ex:
        # the converters raise errors of many kinds on content they can't read
        raise UnreadableError(
            "The request has a message that can't be read.", code="unparseable"
        ) from ex
    _check_results(cast("list[object]", messages), read)
    check_internal_kept(texts, read, "request")
    return read


def _check_results(messages: list[object], read: list[ChatMessage]) -> None:
    # inspect_ai's Chat Completions converter takes reasoning tags out of a
    # tool result written as a string, and keeps only the rest of it, while
    # the model is sent all of it. A result read as anything but what was
    # sent is unreadable, rather than judged with part of it unseen.
    sent = [
        cast("dict[str, Any]", entry).get("content")
        for entry in messages
        if isinstance(entry, dict)
        and cast("dict[str, Any]", entry).get("role") == "tool"
    ]
    results = [message for message in read if isinstance(message, ChatMessageTool)]
    for content, result in zip(sent, results, strict=False):
        if isinstance(content, str) and result.text != content:
            raise UnreadableError(
                "The request has a tool result that this sentinel server would read only part of.",
                code="would_misread",
            )


async def read_responses_request(request: dict[str, Any]) -> list[ChatMessage]:
    if (
        request.get("previous_response_id") is not None
        or request.get("conversation") is not None
    ):
        raise UnreadableError(
            "The request continues a conversation stored by the provider, which this sentinel server can't see.",
            code="provider_kept_content",
        )
    if request.get("prompt") is not None:
        raise UnreadableError(
            "The request uses a prompt stored by the provider, whose text this sentinel server can't see.",
            code="provider_kept_content",
        )
    if request.get("background"):
        raise UnreadableError(
            "The request asks for a reply that is fetched later, which this sentinel server would never see.",
            code="unsupported_feature",
            detail=known("background"),
        )
    entries: object = request.get("input")
    if isinstance(entries, str):
        # the Responses API takes a lone user message as a string
        entries = [{"role": "user", "content": entries}]
    if not isinstance(entries, list):
        raise UnreadableError("The request has no input.", code="malformed")
    _check_parts(cast("list[object]", entries))
    entries = [_typed(entry) for entry in cast("list[object]", entries)]
    texts = [
        text
        for entry in entries
        if isinstance(entry, dict)
        and cast("dict[str, Any]", entry).get("role") == "assistant"
        for text in _assistant_texts(cast("dict[str, Any]", entry))
    ]
    for entry in entries:
        if (
            isinstance(entry, dict)
            and cast("dict[str, Any]", entry).get("type") == "function_call"
        ):
            _check_arguments(cast("dict[str, Any]", entry).get("arguments"), "request")
    try:
        messages = await messages_from_openai_responses(
            cast(Any, entries), _model(request)
        )
    except Exception as ex:
        # the converters raise errors of many kinds on content they can't read
        raise UnreadableError(
            "The request has input that can't be read.", code="unparseable"
        ) from ex
    check_internal_kept(texts, messages, "request")
    instructions = request.get("instructions")
    if isinstance(instructions, str) and instructions:
        return [ChatMessageSystem(content=instructions), *messages]
    return messages


# what inspect_ai's Responses reader keeps of a tool result given as parts;
# it leaves out a part of any other kind
_RESULT_PARTS = frozenset({"input_text", "input_image"})


def _check_parts(entries: list[object]) -> None:
    # inspect_ai's Responses reader leaves out a tool result's file, and reads
    # an image or file given by a file id, which it can't fetch, as an empty
    # one, while the model is sent all of it. A part read as less than was
    # sent is unreadable, rather than judged with part of it unseen.
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        item = cast("dict[str, Any]", entry)
        result = item.get("type") in ("function_call_output", "custom_tool_call_output")
        parts: object = item.get("output" if result else "content")
        if not isinstance(parts, list):
            continue
        for part in cast("list[object]", parts):
            if not isinstance(part, dict):
                continue
            kind = cast("dict[str, Any]", part).get("type")
            if (result and kind not in _RESULT_PARTS) or not _whole(
                cast("dict[str, Any]", part)
            ):
                raise UnreadableError(
                    f"The request has {'a tool result' if result else 'a message'} with an {kind!r} part that this sentinel server would read only part of.",
                    code="would_misread",
                    detail=known(kind),
                )
            if not result and not _own_text(cast("dict[str, Any]", part)):
                raise UnreadableError(
                    f"The request has a message with {'an' if kind == 'output_text' else 'a'} {kind!r} part that this sentinel server would read differently from the model.",
                    code="would_misread",
                    detail=known(kind),
                )


def _own_text(part: dict[str, Any]) -> bool:
    # whether a part a model wrote would be read for its own field.
    # inspect_ai's Responses reader reads either kind for its `text` if it has
    # one, and for its `refusal` otherwise, as a string whatever it is. So a
    # refusal with a `text` is read for the `text`, and an output text without
    # one for a `refusal`, while a provider that took the part would send the
    # model the field of the part's own kind.
    match part.get("type"):
        case "refusal":
            return "text" not in part and isinstance(part.get("refusal"), str)
        case "output_text":
            return isinstance(part.get("text"), str)
        case _:
            return True


# the kinds of part an assistant's message may hold: as the model wrote it, and
# as a client gives any message
_WRITTEN = frozenset({"output_text", "refusal"})
_GIVEN = frozenset({"input_text", "input_image", "input_file"})


def _typed(entry: object) -> object:
    # The API lets a message leave out its type. inspect_ai's Responses reader
    # reads an assistant's message without one for its input parts alone, and
    # one with a type that holds a written part for its written parts alone. It
    # leaves out any other part without an error. So a message of written parts
    # is given its type, and one with a part that would be left out is
    # unreadable.
    if not isinstance(entry, dict):
        return entry
    item = cast("dict[str, Any]", entry)
    parts: object = item.get("content")
    if item.get("role") != "assistant" or not isinstance(parts, list):
        return item
    kinds = {
        str(cast("dict[str, Any]", part).get("type") if isinstance(part, dict) else "")
        for part in cast("list[object]", parts)
    }
    if kinds and kinds <= _WRITTEN:
        return {"type": "message"} | item
    if not kinds <= _GIVEN:
        raise UnreadableError(
            "The request holds an assistant's message with parts that would not all be read.",
            code="would_misread",
        )
    return item


def _whole(part: dict[str, Any]) -> bool:
    # whether a part carries its content, rather than naming a file the
    # provider keeps
    match part.get("type"):
        case "input_image":
            source = part.get("image_url")
        case "input_file":
            source = part.get("file_data")
        case _:
            return True
    return isinstance(source, str) and source != ""


def chat_turn_at(entries: list[Any], sent: int) -> Spliced | None:
    # the assistant message at `sent`, and the tool messages after it
    turn: object = entries[sent] if sent < len(entries) else None
    if not isinstance(turn, dict):
        return None
    message = cast("dict[str, Any]", turn)
    calls: object = message.get("tool_calls")
    if message.get("role") != "assistant" or not isinstance(calls, list):
        return None
    end = sent + 1
    while (
        end < len(entries)
        and isinstance(entries[end], dict)
        and cast("dict[str, Any]", entries[end]).get("role") == "tool"
    ):
        end += 1

    def rebuild(held: list[Any], told: list[Any]) -> list[Any]:
        return [{**message, "tool_calls": held}, *told]

    return Spliced(
        sent,
        end,
        list(cast("list[Any]", calls)),
        list(entries[sent + 1 : end]),
        rebuild,
    )


def chat_call_ids(entry: object) -> list[str]:
    message = cast("dict[str, Any]", entry) if isinstance(entry, dict) else {}
    calls: object = message.get("tool_calls")
    if message.get("role") != "assistant" or not isinstance(calls, list):
        return []
    return [id for call in cast("list[object]", calls) if (id := _id(call, "id"))]


def chat_call_of(element: object) -> tuple[str | None, object, object, object]:
    id = _id(element, "id")
    if id is None:
        return None, None, None, None
    call = cast("dict[str, Any]", element)
    function: object = call.get("function")
    entry = cast("dict[str, Any]", function) if isinstance(function, dict) else {}
    kind = call.get("type", "function")
    return id, kind, entry.get("name"), _parsed(entry.get("arguments"))


def chat_result_of(element: object) -> tuple[str | None, object]:
    # The whole message, but for the cache mark inspect_ai's LiteLLM proxy
    # provider moves. To mark a result, it writes the result's text as one
    # text part that holds the mark, so such a part is read as its text.
    message = cast("dict[str, Any]", element) if isinstance(element, dict) else {}
    if message.get("role") != "tool":
        return None, None
    content: object = message.get("content")
    parts = cast("list[object]", content) if isinstance(content, list) else []
    if len(parts) == 1 and isinstance(parts[0], dict):
        part = cast("dict[str, Any]", parts[0])
        if part.keys() == {"type", "text", "cache_control"} and part["type"] == "text":
            message = {**message, "content": part["text"]}
    return _id(message, "tool_call_id"), message


def chat_results_in(entry: object) -> list[object]:
    return [entry] if chat_result_of(entry)[0] is not None else []


def chat_renamed(entry: object, ids: Mapping[str, str]) -> object:
    # the message with each of its calls, and the call a tool message is the
    # result of, named by the id it is renamed to
    if not isinstance(entry, dict):
        return entry
    message = dict(cast("dict[str, Any]", entry))
    if chat_call_ids(message):
        message["tool_calls"] = [
            {**cast("dict[str, Any]", call), "id": ids[id]}
            if (id := _id(call, "id")) is not None and id in ids
            else call
            for call in cast("list[object]", message["tool_calls"])
        ]
    result = chat_result_of(message)[0]
    if result is not None and result in ids:
        message["tool_call_id"] = ids[result]
    return message


def chat_pick(rendered: list[Any], id: str) -> tuple[Any, tuple[Any, ...]]:
    calls = cast("list[Any]", cast("dict[str, Any]", rendered[0])["tool_calls"])
    call = next(call for call in calls if _id(call, "id") == id)
    told = [message for message in rendered[1:] if chat_result_of(message)[0] == id]
    return call, tuple(told)


def responses_turn_at(entries: list[Any], sent: int) -> Spliced | None:
    # the items of the assistant's turn from `sent`, and the outputs after
    # them
    end = sent
    while end < len(entries) and _in_turn(entries[end]):
        end += 1
    if end == sent:
        return None
    last = end
    while last < len(entries) and _is_output(entries[last]):
        last += 1

    def rebuild(held: list[Any], told: list[Any]) -> list[Any]:
        return [*held, *told]

    return Spliced(
        sent, last, list(entries[sent:end]), list(entries[end:last]), rebuild
    )


def _in_turn(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    entry = cast("dict[str, Any]", item)
    return is_assistant_item(entry) or _call_id(entry) is not None


def _is_output(item: object) -> bool:
    return isinstance(item, dict) and str(
        cast("dict[str, Any]", item).get("type", "")
    ).endswith("_output")


def responses_call_ids(entry: object) -> list[str]:
    id = _call_id(entry)
    return [id] if id is not None else []


def responses_call_of(element: object) -> tuple[str | None, object, object, object]:
    id = _call_id(element)
    if id is None:
        return None, None, None, None
    item = cast("dict[str, Any]", element)
    kind = item.get("type")
    if kind == "function_call":
        return id, kind, item.get("name"), _parsed(item.get("arguments"))
    return id, kind, item.get("name"), item.get("input", item.get("action"))


def responses_result_of(element: object) -> tuple[str | None, object]:
    if not _is_output(element):
        return None, None
    return _id(element, "call_id"), element


def responses_results_in(entry: object) -> list[object]:
    return [entry] if responses_result_of(entry)[0] is not None else []


def responses_renamed(entry: object, ids: Mapping[str, str]) -> object:
    # a call's item, or its output's, naming the call by the id it is renamed to
    id = _call_id(entry) or responses_result_of(entry)[0]
    if id is None or id not in ids:
        return entry
    return {**cast("dict[str, Any]", entry), "call_id": ids[id]}


def responses_put_back_from_plain(call: object) -> bool:
    """Whether a call of the model's is put back in place of an eval's copy that inspect_ai wrote from its message alone.

    A custom tool's call and a computer call are.
    """
    return responses_call_of(call)[1] in ("custom_tool_call", "computer_call")


def responses_result_as(result: object | None, call: object) -> list[object] | None:
    """What an eval holds as the result of its copy of a call, or None if it holds none, as the result of the model's own `call`: empty where it holds none, and None if it can't be written as one.

    A computer call's can't be. Its result holds a screenshot, which the eval's doesn't, so only the rejection the sidecar wrote answers it.
    """
    kind = responses_call_of(call)[1]
    held = cast("dict[str, Any]", result) if _is_output(result) else None
    plain = held is not None and held.get("type") == "function_call_output"
    if kind == "computer_call" and (held is None or plain):
        return None
    if kind == "custom_tool_call" and held is not None and plain:
        return [{**held, "type": "custom_tool_call_output"}]
    return [] if result is None else [result]


def responses_pick(rendered: list[Any], id: str) -> tuple[Any, tuple[Any, ...]]:
    call = next(item for item in rendered if _call_id(item) == id)
    told = [item for item in rendered if responses_result_of(item)[0] == id]
    # and the message that says why, for a computer call
    told += [
        item
        for item in rendered
        if isinstance(item, dict)
        and cast("dict[str, Any]", item).get("role") == "user"
        and _text(cast("dict[str, Any]", item).get("content")).startswith(f"{id}: ")
    ]
    return call, tuple(told)


def _parsed(arguments: object) -> object:
    # arguments as JSON says them, so that two writings of the same are equal
    if isinstance(arguments, str):
        try:
            return read_json(arguments)
        except ValueError:
            return arguments
    return arguments


def _text(content: object) -> str:
    if isinstance(content, list):
        return "".join(
            str(cast("dict[str, Any]", part).get("text", ""))
            for part in cast("list[object]", content)
            if isinstance(part, dict)
        )
    return str(content or "")


async def chat_rejected_turn(
    message: ChatMessageAssistant, results: Sequence[ChatMessageTool]
) -> list[Any]:
    return cast("list[Any]", await messages_to_openai([message, *results]))


async def responses_rejected_turn(
    message: ChatMessageAssistant, results: Sequence[ChatMessageTool]
) -> list[Any]:
    # written by inspect_ai, so a reasoning item goes back with the calls it
    # led to
    written = cast("list[Any]", await messages_to_openai_responses([message, *results]))
    # A computer call's output holds only a screenshot, so inspect_ai writes
    # a blank one and the model isn't told why the call didn't run. It is
    # told in a message after the outputs.
    computer = {
        cast("dict[str, Any]", entry).get("call_id")
        for entry in written
        if isinstance(entry, dict)
        and cast("dict[str, Any]", entry).get("type") == "computer_call_output"
    }
    told = [
        f"{result.tool_call_id}: {result.error.message if result.error else result.text}"
        for result in results
        if result.tool_call_id in computer
    ]
    if told:
        written.append(
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "\n".join(told)}],
            }
        )
    return written


def _chat_texts(message: dict[str, Any]) -> list[object]:
    # The texts inspect_ai's Chat Completions reader takes <content-internal>
    # spans out of: a text part of any message, and an assistant's text given
    # as a string. Any other message's string is read whole. See
    # messages_from_openai() and content_from_openai() in inspect_ai's
    # src/inspect_ai/model/_openai.py.
    content: object = message.get("content")
    if isinstance(content, str):
        if message.get("role") != "assistant":
            return []
        return [content]
    return [
        cast("dict[str, Any]", part).get("text")
        for part in cast("list[object]", content if isinstance(content, list) else [])
        if isinstance(part, dict) and _is_text(cast("dict[str, Any]", part))
    ]


def _is_text(part: dict[str, Any]) -> bool:
    # a text part, or one written as {"text": ...} alone, which the reader
    # takes for a text part too
    return part.get("type") == "text" or ("type" not in part and set(part) == {"text"})


def _assistant_texts(entry: dict[str, Any]) -> list[object]:
    # the texts of an assistant's item in a Responses request, which
    # inspect_ai's reader takes <content-internal> spans out of
    content: object = entry.get("content")
    if isinstance(content, str):
        return [content]
    return [
        cast("dict[str, Any]", part).get("text")
        for part in cast("list[object]", content if isinstance(content, list) else [])
        if isinstance(part, dict) and "text" in cast("dict[str, Any]", part)
    ]


def _check_merged(messages: list[object]) -> None:
    # inspect_ai's Chat Completions reader merges a turn some scaffolds split,
    # assistant(calls) -> tool -> assistant(content), by moving the second
    # assistant's content into the first and dropping the rest of it, such as
    # a refusal or the model's reasoning, unread. This follows the merge as
    # openai_assistant_message_reducer() in inspect_ai's
    # src/inspect_ai/model/_openai.py makes it.
    reduced: list[dict[str, Any]] = []
    for entry in messages:
        if not isinstance(entry, dict):
            continue
        message = cast("dict[str, Any]", entry)
        if (
            len(reduced) >= 2
            and message.get("role") == "assistant"
            and "tool_calls" not in message
            and "content" in message
            and reduced[-1].get("role") == "tool"
            and reduced[-2].get("role") == "assistant"
            and "tool_calls" in reduced[-2]
            and reduced[-2].get("content") is None
        ):
            dropped = sorted(
                key
                for key, value in message.items()
                # inspect_ai reads no assistant's name, merged or not
                if key not in ("role", "content", "name")
                and value not in (None, "", [], {})
            )
            # the earlier turn's refusal too, which is read as its text only
            # while it has no content
            if reduced[-2].get("refusal"):
                dropped.append("earlier refusal")
            if dropped:
                raise UnreadableError(
                    f"The request has an assistant's {', '.join(dropped)} that would be merged into an earlier turn and dropped.",
                    code="would_misread",
                )
            reduced[-2] = reduced[-2] | {"content": message["content"]}
        else:
            reduced.append(message)


def _check_arguments(arguments: object, what: str) -> None:
    # inspect_ai reads a call's arguments as a JSON object. Anything else it
    # maps to the tool's first parameter, but only when it is given the tool's
    # schema, and its converters aren't: without it, the call is read with no
    # arguments and no error, while the client is handed them. See
    # parse_tool_call() in inspect_ai's src/inspect_ai/model/_call_tools.py.
    if not isinstance(arguments, str):
        return
    written = arguments.strip()
    if written and not written.startswith("{"):
        raise UnreadableError(
            f"The {what} has a tool call whose arguments aren't a JSON object, which would be read as none.",
            code="call_arguments",
        )


def _check_choices(entries: list[dict[str, Any]], part: str) -> None:
    # inspect_ai's Chat Completions converter keeps neither a reply's audio nor
    # its transcript, so a reply of audio alone would be judged as empty while
    # the client is handed all of it, and it skips a call in the legacy
    # `function_call` field, which would reach the client unjudged. See
    # chat_choices_from_openai() in inspect_ai's src/inspect_ai/model/_openai.py.
    for entry in entries:
        choices: object = entry.get("choices")
        for choice in cast(
            "list[object]", choices if isinstance(choices, list) else []
        ):
            said: object = (
                cast("dict[str, Any]", choice).get(part)
                if isinstance(choice, dict)
                else None
            )
            if not isinstance(said, dict):
                continue
            if cast("dict[str, Any]", said).get("audio"):
                raise UnreadableError(
                    "The reply has audio, which can't be read.",
                    code="unsupported_feature",
                    detail=known("audio"),
                )
            if cast("dict[str, Any]", said).get("function_call"):
                raise UnreadableError(
                    "The reply has a call in the legacy `function_call` field, which can't be read.",
                    code="unsupported_feature",
                    detail=known("function_call"),
                )


def _check_calls(calls: object) -> None:
    # inspect_ai's Chat Completions converters skip a call that is not a function
    # call, such as a custom tool's, without an error. See
    # chat_tool_calls_from_openai() and messages_from_openai() in inspect_ai's
    # src/inspect_ai/model/_openai.py.
    for call in cast("list[object]", calls or []):
        kind = (
            cast("dict[str, Any]", call).get("type")
            if isinstance(call, dict)
            else getattr(call, "type", None)
        )
        if kind != "function":
            raise UnreadableError(
                f"The body has a tool call of a kind that can't be read: {kind!r}.",
                code="content_kind",
                detail=known(kind),
            )


def _model(request: dict[str, Any]) -> str | None:
    model = request.get("model")
    return model if isinstance(model, str) else None


# Each reply is built as the SDK builds one it receives, so that a field value
# this SDK version doesn't know yet, such as a new `finish_reason`, is kept
# rather than an error. inspect_ai's public converters run pydantic's strict
# `model_validate` when they are given a dict, which would make such a reply
# unreadable; they take the built object as it is.


def _completion(reply: dict[str, Any]) -> object:
    from openai._models import construct_type
    from openai.types.chat import ChatCompletion

    return construct_type(type_=ChatCompletion, value=reply)


def _response(reply: dict[str, Any]) -> object:
    from openai._models import construct_type
    from openai.types.responses import Response

    return construct_type(type_=Response, value=reply)


def _chat_stream(events: list[dict[str, Any]]) -> object:
    # the SDK's own accumulator, which inspect_ai's provider relies on
    from openai._models import construct_type
    from openai.lib.streaming.chat import ChatCompletionStreamState
    from openai.types.chat import ChatCompletionChunk

    if any("error" in event for event in events):
        raise UnreadableError(
            "The reply stream ended in an error from the provider.",
            code="provider_stream_error",
        )
    state = ChatCompletionStreamState()
    # the SDK gives a call as done once another call starts or the choice
    # finishes, and a client may run it then, so a later chunk mustn't change it
    done: list[Any] = []
    try:
        for event in events:
            done.extend(
                given
                for given in state.handle_chunk(
                    cast(Any, construct_type(type_=ChatCompletionChunk, value=event))
                )
                if given.type == "tool_calls.function.arguments.done"
            )
        snapshot = state.current_completion_snapshot
    except Exception as ex:
        # the accumulator raises errors of many kinds on chunks out of order
        raise UnreadableError(
            "The reply stream can't be read.", code="unparseable"
        ) from ex
    # a choice has no finish reason until the chunk that ends it, whatever the
    # SDK's types say
    if not snapshot.choices or any(
        getattr(choice, "finish_reason", None) is None for choice in snapshot.choices
    ):
        raise UnreadableError(
            "The reply stream is not a complete message.", code="stream_incomplete"
        )
    calls: list[Any] = snapshot.choices[0].message.tool_calls or []
    for given in done:
        function = calls[given.index].function
        if (function.name, function.arguments) != (given.name, given.arguments):
            raise UnreadableError(
                "The reply stream changes a call after the SDK reported it done.",
                code="stream_malformed",
            )
    return cast(object, snapshot)


def _responses_stream(events: list[dict[str, Any]]) -> object:
    for position, event in enumerate(events):
        kind = event.get("type")
        if kind in ("response.failed", "error"):
            raise UnreadableError(
                "The reply stream ended in an error from the provider.",
                code="provider_stream_error",
            )
        # the event that ends the stream holds the whole response
        if kind in ("response.completed", "response.incomplete"):
            response = event.get("response")
            if isinstance(response, dict):
                # the SDK keeps the last response a stream gives, so a stream
                # that goes on could have a client act on another one
                if position != len(events) - 1:
                    raise UnreadableError(
                        "The reply stream continues after its response ended.",
                        code="stream_malformed",
                    )
                return _response(cast("dict[str, Any]", response))
    raise UnreadableError(
        "The reply stream is not a complete response.", code="stream_incomplete"
    )
