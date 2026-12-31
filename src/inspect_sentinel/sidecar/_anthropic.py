from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from typing import Any, cast

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ContentText,
    GenerateConfig,
    ModelOutput,
    messages_from_anthropic,
    model_output_from_anthropic,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from ._exchange import is_event_stream
from ._inspect_ai import anthropic_message, anthropic_offered
from ._json import ARGUMENTS_DEPTH, deeper_than
from ._unreadable import known
from ._wire import (
    Edits,
    Spliced,
    StreamEvent,
    UnreadableError,
    check_found,
    check_internal_kept,
    json_object,
    made_event,
    sdk_events,
    write_events,
    written_events,
)

# The content kinds that inspect_ai's Anthropic converter reads, in a reply or
# in an assistant turn of a request. It drops any other kind without an error,
# so a body holding one is unreadable here, rather than judged with part of it
# unseen. Kept in step with content_and_tool_calls_from_assistant_content_blocks()
# in inspect_ai's src/inspect_ai/model/_providers/anthropic.py.
_BLOCKS = frozenset(
    {
        "text",
        "thinking",
        "redacted_thinking",
        "tool_use",
        "server_tool_use",
        "web_search_tool_result",
        "web_fetch_tool_result",
        "mcp_tool_use",
        "mcp_tool_result",
        "code_execution_tool_result",
        "bash_code_execution_tool_result",
        "text_editor_code_execution_tool_result",
        "compaction",
        "fallback",
        "advisor_tool_result",
    }
)

# The kinds of content delta that the SDK's stream accumulator applies. It
# drops any other kind without an error, so a stream holding one is unreadable
# here, but for the delta that carries a compaction block's summary, which
# _stream() applies itself. Kept in step with accumulate_event() in the SDK's
# anthropic/lib/streaming/_messages.py.
_DELTAS = frozenset(
    {
        "text_delta",
        "input_json_delta",
        "citations_delta",
        "thinking_delta",
        "signature_delta",
    }
)

# The blocks of a system message among the messages that change the tools the
# model has from there on, and the kinds of `tool` each is read with: a tool
# named by a reference, and for an addition one defined by value, whose
# `definition` is an entry of `tools`. A reference to an MCP connector's tool
# or toolset is not read, since inspect_ai reads an MCP server as one tool.
# See "Mid-conversation system messages and tool changes" in Anthropic's
# documentation, and BetaRequestToolAdditionBlockParam and
# BetaRequestToolRemovalBlockParam in the SDK.
_CHANGES: dict[object, frozenset[str]] = {
    "tool_addition": frozenset({"tool_reference", "tool_definition"}),
    "tool_removal": frozenset({"tool_reference"}),
}


async def read_reply(content_type: str, body: bytes) -> ModelOutput:
    if is_event_stream(content_type):
        message = _stream(body)
    else:
        message = _message(json_object(body, "reply"))
    _check_blocks(getattr(message, "content", None), "reply")
    blocks = cast("list[object]", getattr(message, "content", None) or [])
    texts = [getattr(block, "text", None) for block in blocks]
    try:
        # an object, not a dict, so that the converter doesn't validate it again
        output = await model_output_from_anthropic(cast(Any, message))
    except Exception as ex:
        # the converter raises errors of many kinds on content it can't read
        raise UnreadableError(
            "The reply has content that can't be read.", code="unparseable"
        ) from ex
    check_internal_kept(texts, [output.message] if output.choices else [], "reply")
    return output


async def read_request(request: dict[str, Any]) -> list[ChatMessage]:
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise UnreadableError("The request has no list of messages.", code="malformed")
    _check_system(request.get("system"))
    # the system prompt is read as one message, of all its blocks' text
    _check_not_a_change(_system(request.get("system")) or "")
    texts: list[object] = []
    entries: list[object] = []
    references = 0
    for entry in cast("list[object]", messages):
        if not isinstance(entry, dict):
            entries.append(entry)
            continue
        entry = cast("dict[str, Any]", entry)
        if entry.get("role") == "assistant" and isinstance(entry.get("content"), list):
            _check_blocks(entry["content"], "request")
        _check_documents(entry.get("content"))
        references += _references(entry)
        entry = _references_as_text(entry)
        texts.extend(_texts(entry))
        if entry.get("role") == "system":
            _check_system(entry.get("content"), changes=True)
            entry = _changes_as_text(entry)
        entries.append(entry)
    try:
        read = await messages_from_anthropic(
            cast(Any, entries), _system(request.get("system"))
        )
    except Exception as ex:
        # the converter raises errors of many kinds on content it can't read
        raise UnreadableError(
            "The request has a message that can't be read.", code="unparseable"
        ) from ex
    check_internal_kept(texts, read, "request")
    _check_only_references(read, references)
    return read


def offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    return anthropic_offered(request | _tools_held(request))


def _tools_held(request: dict[str, Any]) -> dict[str, Any]:
    # The request's `tools`, and after them each tool its system messages
    # define, in the order they define them. Nothing is taken out or told
    # once for twice: not a tool a message removes, nor an earlier definition
    # of a tool defined again, nor one defined the same as another. The
    # request still holds each of them, and a later message or a compaction
    # can offer a removed tool again, so a step is told of every definition
    # the request holds rather than of fewer tools than the model may be
    # offered. Which are in effect, and in what order they changed, is read
    # in the messages.
    messages: object = request.get("messages")
    changes = [
        cast("dict[str, Any]", block)
        for entry in cast(
            "list[object]", messages if isinstance(messages, list) else []
        )
        if isinstance(entry, dict)
        and cast("dict[str, Any]", entry).get("role") == "system"
        and isinstance(cast("dict[str, Any]", entry).get("content"), list)
        for block in cast("list[object]", cast("dict[str, Any]", entry)["content"])
        if _is_change(block)
    ]
    if not changes:
        return {}
    declared: object = request.get("tools")
    if declared is not None and not isinstance(declared, list):
        raise UnreadableError("The request's tools are not a list.", code="malformed")
    tools = list(cast("list[object]", declared or []))
    names = {_name(tool) for tool in tools}
    for block in changes:
        name, definition = _changed(block)
        if definition is not None:
            tools.append(definition)
            names.add(_name(definition))
        elif block["type"] == "tool_addition" and name not in names:
            # the API refuses it, and a provider that didn't would offer the
            # model a tool this request doesn't show
            raise UnreadableError(
                f"The request adds a tool it doesn't declare: {name!r}.",
                code="history_mismatch",
            )
    return {"tools": tools}


def _written(value: dict[str, Any]) -> str:
    # one writing of a tool change, whatever order its keys were sent in,
    # and with its text as it is rather than escaped
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _is_change(block: object) -> bool:
    kind = _kind(block)
    return isinstance(block, dict) and isinstance(kind, str) and kind in _CHANGES


def _name(tool: object) -> str | None:
    name: object = (
        cast("dict[str, Any]", tool).get("name") if isinstance(tool, dict) else None
    )
    return name if isinstance(name, str) else None


def _changed(block: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    # the tool a `tool_addition` or `tool_removal` block names, or the
    # definition it gives
    kind = block["type"]
    tool: object = block.get("tool")
    of = _kind(tool)
    if (
        not isinstance(tool, dict)
        or not isinstance(of, str)
        or of not in _CHANGES[kind]
    ):
        raise UnreadableError(
            f"The request has a {kind} of a kind this sentinel server doesn't read: {of!r}.",
            code="content_kind",
            detail=known(of),
        )
    tool = cast("dict[str, Any]", tool)
    if of == "tool_definition":
        definition: object = tool.get("definition")
        if not isinstance(definition, dict):
            raise UnreadableError(
                f"The request has a {kind} whose definition is not an object.",
                code="malformed",
            )
        return None, cast("dict[str, Any]", definition)
    name: object = tool.get("name")
    if not isinstance(name, str):
        raise UnreadableError(
            f"The request has a {kind} that names no tool.", code="malformed"
        )
    return name, None


def _changes_as_text(message: dict[str, Any]) -> dict[str, Any]:
    # inspect_ai's Anthropic converter reads each text block of a system
    # message as a system message of its own, whole, and drops a block that
    # adds or removes a tool. So each such block is given to it as a text
    # block that holds the block as the request wrote it, in its place among
    # the others: a monitor then reads the change where the model is sent it,
    # with the name, description and schema of a tool it defines. The cache
    # marks are left out, which the model is not sent and which a client
    # moves from one request to the next, and the keys are written in one
    # order, so that the same change reads the same in every request.
    content: object = message.get("content")
    if not isinstance(content, list):
        return message
    blocks: list[object] = []
    for block in cast("list[object]", content):
        if _is_change(block):
            block = {"type": "text", "text": _written(_settled_change(block))}
        blocks.append(block)
    return {**message, "content": blocks}


# The kinds of block in a tool result that inspect_ai's Anthropic converter
# reads. It raises on any other. See content_block_to_contents() in
# inspect_ai's src/inspect_ai/agent/_bridge/anthropic_api_impl.py.
_RESULT_BLOCKS = frozenset({"text", "image", "document"})


def _references_as_text(message: dict[str, Any]) -> dict[str, Any]:
    # A tool search's result names each tool it found in a `tool_reference`
    # block, which holds the tool's name and nothing else: the definition is
    # in the request's `tools`, marked `defer_loading`, and is read there.
    # inspect_ai's Anthropic converter raises on the block. So each is given
    # to it as a text block that holds the block as the request wrote it, in
    # its place in the result, as a tool change is (_changes_as_text): a
    # monitor then reads which tools the search returned, where the model is
    # sent them. Any other kind the converter doesn't read is refused here,
    # by its kind. See "Tool search tool" in Anthropic's documentation, and
    # ToolReferenceBlockParam in the SDK.
    content: object = message.get("content")
    if not isinstance(content, list):
        return message
    blocks: list[object] = []
    for block in cast("list[object]", content):
        blocks.append(_with_references_as_text(block))
    return {**message, "content": blocks}


def _with_references_as_text(block: object) -> object:
    if not isinstance(block, dict):
        return block
    result = cast("dict[str, Any]", block)
    held: object = result.get("content")
    if result.get("type") != "tool_result" or not isinstance(held, list):
        return result
    return {
        **result,
        "content": [_result_block(inner) for inner in cast("list[object]", held)],
    }


def _result_block(block: object) -> object:
    if not isinstance(block, dict):
        return block
    found = cast("dict[str, Any]", block)
    kind: object = found.get("type")
    if kind == "tool_reference":
        reference = _unmarked(found)
        if not isinstance(reference.get("tool_name"), str):
            raise UnreadableError(
                "The request has a tool reference that names no tool.",
                code="malformed",
            )
        # A `<` is written as JSON's escape for it, so that the converter
        # takes no <content-internal> span out of the reference: the text
        # block it reads is the whole reference.
        text = _written(reference).replace("<", "\\u003c")
        try:
            text.encode()
        except UnicodeEncodeError:
            # half of a surrogate pair, which no later step could write
            raise UnreadableError(
                "The request has a tool reference with text that is not Unicode.",
                code="malformed",
            ) from None
        return {"type": "text", "text": text}
    if not isinstance(kind, str) or kind not in _RESULT_BLOCKS:
        raise UnreadableError(
            f"The request has a tool result with content of a kind that can't be read: {kind!r}.",
            code="content_kind",
            detail=known(kind),
        )
    return found


def _references(message: dict[str, Any]) -> int:
    # how many tool references _references_as_text() writes as text
    content: object = message.get("content")
    count = 0
    for block in cast("list[object]", content if isinstance(content, list) else []):
        if not isinstance(block, dict):
            continue
        result = cast("dict[str, Any]", block)
        held: object = result.get("content")
        if result.get("type") != "tool_result" or not isinstance(held, list):
            continue
        count += sum(
            1
            for inner in cast("list[object]", held)
            if _kind(inner) == "tool_reference"
        )
    return count


def _check_only_references(read: Sequence[ChatMessage], references: int) -> None:
    # A tool reference is read as text in a tool's result that is the
    # reference as JSON. Text a tool returned that is itself that would be
    # read as the same result, so a request that put a reference in its place
    # would look to a monitor like one it had already judged, while the model
    # would be given a tool it had not been. So the results hold as many such
    # texts as the request holds references, and no more. This is asked of
    # what was read, so that it holds however the text was written.
    found = 0
    for message in read:
        if not isinstance(message, ChatMessageTool):
            continue
        if isinstance(message.content, str):
            found += _is_reference(message.content)
            continue
        found += sum(
            _is_reference(part.text)
            for part in message.content
            if isinstance(part, ContentText)
        )
    if found != references:
        raise UnreadableError(
            "The request has tool result text that would be mistaken for a tool reference.",
            code="would_misread",
        )


def _is_reference(text: str) -> bool:
    if not text.lstrip().startswith("{"):
        return False
    try:
        # numbers are left as they are written, so that one of any length is
        # read, and `NaN` and the like are read as Python's reader reads them
        found: object = json.loads(text, parse_int=str, parse_float=str)
    except (ValueError, RecursionError):
        return False
    if not isinstance(found, dict):
        return False
    reference = cast("dict[str, Any]", found)
    return reference.get("type") == "tool_reference" and isinstance(
        reference.get("tool_name"), str
    )


def _settled_change(block: object) -> dict[str, Any]:
    # a tool change without its cache mark, or its definition's
    change = _unmarked(block)
    _, definition = _changed(change)
    if definition is not None:
        change["tool"] = change["tool"] | {"definition": _unmarked(definition)}
    return change


def _unmarked(block: object) -> dict[str, Any]:
    found = cast("dict[str, Any]", block) if isinstance(block, dict) else {}
    return {key: value for key, value in found.items() if key != "cache_control"}


async def rejected_turn(
    message: ChatMessageAssistant, results: Sequence[ChatMessageTool]
) -> list[Any]:
    # written by inspect_ai, so a thinking block keeps its signature and a call
    # its id
    blocks: list[Any] = []
    for result in results:
        blocks.extend(cast("list[Any]", (await anthropic_message(result))["content"]))
    return [await anthropic_message(message), {"role": "user", "content": blocks}]


def edit_reply(content_type: str, body: bytes, edits: Edits) -> bytes:
    """A reply with the `tool_use` blocks of `edits` taken out or given new input, streamed or not.

    Raises:
        UnreadableError: If the reply doesn't hold every call of `edits` as a `tool_use` block, or is a stream whose `message_start` already holds content.
    """
    if is_event_stream(content_type):
        return _edit_stream(written_events(body), edits)
    reply = json_object(body, "reply")
    content: object = reply.get("content")
    if not isinstance(content, list):
        raise UnreadableError("The reply has no list of content.", code="malformed")
    found: list[str] = []
    blocks: list[object] = []
    for block in cast("list[object]", content):
        call = _tool_use(block)
        if call is None:
            blocks.append(block)
            continue
        if call in edits.removed:
            found.append(call)
            continue
        if call in edits.modified:
            found.append(call)
            block = {
                **cast("dict[str, Any]", block),
                "input": edits.modified[call].arguments,
            }
        blocks.append(block)
    check_found(found, edits)
    reply["content"] = blocks
    return json.dumps(reply).encode()


def _tool_use(block: object) -> str | None:
    # the id of a call the client runs, which inspect_ai reads as a tool call
    entry = cast("dict[str, Any]", block) if isinstance(block, dict) else {}
    if entry.get("type") == "tool_use":
        id: object = entry.get("id")
        return id if isinstance(id, str) else None
    return None


def _edit_stream(events: list[StreamEvent], edits: Edits) -> bytes:
    # each block is told apart by its index, which the later blocks' events
    # are moved down by for each block taken out before them
    removed: set[int] = set()
    modified: dict[int, str] = {}
    found: list[str] = []
    for event in events:
        data = event.data or {}
        if data.get("type") == "message_start" and (
            cast("dict[str, Any]", data.get("message") or {}).get("content")
        ):
            raise UnreadableError(
                "The reply stream has content in its message_start, which this sentinel server can't change.",
                code="edit_failed",
            )
        if data.get("type") != "content_block_start":
            continue
        call = _tool_use(data.get("content_block"))
        index: object = data.get("index")
        if call is not None and call in edits.targets and isinstance(index, int):
            found.append(call)
            if call in edits.removed:
                removed.add(index)
            else:
                modified[index] = call
    check_found(found, edits)
    written: list[StreamEvent] = []
    for event in events:
        data = event.data or {}
        index = data.get("index")
        kind = str(data.get("type", ""))
        if not kind.startswith("content_block_") or not isinstance(index, int):
            written.append(event)
            continue
        if index in removed:
            continue
        if index in modified and kind == "content_block_delta":
            # its input goes out whole, in one delta after its start
            continue
        moved = index - sum(1 for taken in removed if taken < index)
        if moved != index:
            data["index"] = moved
            event.changed = True
        if index in modified and kind == "content_block_start":
            block = cast("dict[str, Any]", data["content_block"])
            data["content_block"] = {**block, "input": {}}
            event.changed = True
            written.append(event)
            arguments = edits.modified[modified[index]].arguments
            delta = {"type": "input_json_delta", "partial_json": json.dumps(arguments)}
            written.append(
                made_event(
                    event,
                    {"type": "content_block_delta", "index": moved, "delta": delta},
                )
            )
            continue
        written.append(event)
    return write_events(written)


def turn_at(entries: list[Any], sent: int) -> Spliced | None:
    # the assistant message at `sent`, and the user message after it that
    # holds the results of its calls
    turn: object = entries[sent] if sent < len(entries) else None
    if not isinstance(turn, dict):
        return None
    message = cast("dict[str, Any]", turn)
    content: object = message.get("content")
    if message.get("role") != "assistant" or not isinstance(content, list):
        return None
    after: object = entries[sent + 1] if sent + 1 < len(entries) else None
    following = cast("dict[str, Any]", after) if isinstance(after, dict) else None
    results: list[Any] = []
    if following is not None and following.get("role") == "user":
        said: object = following.get("content")
        if isinstance(said, list):
            results = list(cast("list[Any]", said))
        elif isinstance(said, str) and said:
            results = [{"type": "text", "text": said}]
    else:
        following = None

    def rebuild(calls: list[Any], told: list[Any]) -> list[Any]:
        written: list[Any] = [{**message, "content": calls}]
        if following is not None:
            written.append({**following, "content": told})
        elif told:
            written.append({"role": "user", "content": told})
        return written

    return Spliced(
        sent,
        sent + (2 if following is not None else 1),
        list(cast("list[Any]", content)),
        results,
        rebuild,
    )


def call_ids(entry: object) -> list[str]:
    message = cast("dict[str, Any]", entry) if isinstance(entry, dict) else {}
    content: object = message.get("content")
    if message.get("role") != "assistant" or not isinstance(content, list):
        return []
    return [id for block in cast("list[object]", content) if (id := _tool_use(block))]


def call_of(element: object) -> tuple[str | None, object, object, object]:
    id = _tool_use(element)
    if id is None:
        return None, None, None, None
    block = cast("dict[str, Any]", element)
    return id, block.get("type"), block.get("name"), block.get("input")


def result_of(element: object) -> tuple[str | None, object]:
    # the whole block, but for the cache mark inspect_ai's provider moves
    block = cast("dict[str, Any]", element) if isinstance(element, dict) else {}
    if block.get("type") != "tool_result":
        return None, None
    whole = {key: value for key, value in block.items() if key != "cache_control"}
    return block.get("tool_use_id"), whole


def results_in(entry: object) -> list[object]:
    message = cast("dict[str, Any]", entry) if isinstance(entry, dict) else {}
    content: object = message.get("content")
    if message.get("role") != "user" or not isinstance(content, list):
        return []
    return [
        block
        for block in cast("list[object]", content)
        if result_of(block)[0] is not None
    ]


def renamed(entry: object, ids: Mapping[str, str]) -> object:
    # the entry with each call's block, and each result's, naming its call by
    # the id it is renamed to
    if not isinstance(entry, dict):
        return entry
    message = cast("dict[str, Any]", entry)
    content: object = message.get("content")
    if not isinstance(content, list):
        return message
    blocks: list[object] = []
    for block in cast("list[object]", content):
        named = "id" if _tool_use(block) is not None else "tool_use_id"
        id = _tool_use(block) or result_of(block)[0]
        if id is not None and id in ids:
            block = {**cast("dict[str, Any]", block), named: ids[id]}
        blocks.append(block)
    return {**message, "content": blocks}


def pick(rendered: list[Any], id: str) -> tuple[Any, tuple[Any, ...]]:
    # a call's block, and its result's, from a turn inspect_ai wrote
    blocks = cast("list[Any]", cast("dict[str, Any]", rendered[0])["content"])
    call = next(block for block in blocks if _tool_use(block) == id)
    told: list[Any] = []
    for message in rendered[1:]:
        content: object = cast("dict[str, Any]", message).get("content")
        if isinstance(content, list):
            told += [
                block
                for block in cast("list[Any]", content)
                if result_of(block)[0] == id
            ]
    return call, tuple(told)


def settled(entry: object) -> object:
    # inspect_ai's Anthropic provider moves its cache marks to the latest
    # messages on every request, which writes a text it marks as a block
    if not isinstance(entry, dict):
        return entry
    message = cast("dict[str, Any]", entry)
    content: object = message.get("content")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        content = [_unmarked_result(block) for block in cast("list[object]", content)]
        if message.get("role") == "system":
            # a tool a system message defines can hold a mark of its own
            content = [_unmarked_definition(block) for block in content]
    return {**message, "content": content}


def _unmarked_result(block: object) -> object:
    # a block without its cache mark, nor those of the blocks of a tool's
    # result, which can each hold one of their own
    if not isinstance(block, dict):
        return block
    found = _unmarked(cast("dict[str, Any]", block))
    held: object = found.get("content")
    if found.get("type") != "tool_result" or not isinstance(held, list):
        return found
    return {
        **found,
        "content": [
            _unmarked(cast("dict[str, Any]", inner))
            if isinstance(inner, dict)
            else inner
            for inner in cast("list[object]", held)
        ],
    }


def _unmarked_definition(block: object) -> object:
    if not _is_change(block):
        return block
    change = cast("dict[str, Any]", block)
    tool: object = change.get("tool")
    if not isinstance(tool, dict):
        return block
    found = cast("dict[str, Any]", tool)
    if found.get("type") != "tool_definition" or not isinstance(
        found.get("definition"), dict
    ):
        return block
    return change | {"tool": found | {"definition": _unmarked(found["definition"])}}


def _kind(block: object) -> object:
    if isinstance(block, dict):
        return cast("dict[str, Any]", block).get("type")
    return getattr(block, "type", None)


def _check_blocks(content: object, what: str) -> None:
    for block in cast("list[object]", content or []):
        kind = _kind(block)
        if kind not in _BLOCKS:
            raise UnreadableError(
                f"The {what} has content of a kind that can't be read: {kind!r}.",
                code="content_kind",
                detail=known(kind),
            )
        # A call's input, a server tool's too, which the model writes and a
        # stream sends in fragments that no event's depth shows. inspect_ai
        # turns a server tool's call into content, not a tool call, so the
        # check after reading doesn't see it.
        given: object = (
            cast("dict[str, object]", block).get("input")
            if isinstance(block, dict)
            else getattr(block, "input", None)
        )
        if deeper_than(given, ARGUMENTS_DEPTH):
            raise UnreadableError(
                f"The {what} has a {kind} whose input is nested more than {ARGUMENTS_DEPTH} deep.",
                code="nested_too_deep",
            )
        # A compaction block's tool changes stand in for the system messages
        # that added or removed tools in the turns it summarizes. inspect_ai's
        # Anthropic converter keeps the block's summary and drops them without
        # an error.
        changes: object = (
            cast("dict[str, object]", block).get("tool_changes")
            if isinstance(block, dict)
            else getattr(block, "tool_changes", None)
        )
        if kind == "compaction" and changes:
            raise UnreadableError(
                f"The {what} has a compaction with tool changes, which this sentinel server doesn't read.",
                code="would_misread",
                detail=known("compaction"),
            )


def _texts(message: dict[str, Any]) -> list[object]:
    # The texts inspect_ai's Anthropic reader takes <content-internal> spans
    # out of: text blocks, wherever they are, and an assistant's text given
    # as a string. A user's string, a tool result's string and a document of
    # plain text are read whole. See content_block_to_content() in
    # inspect_ai's src/inspect_ai/agent/_bridge/anthropic_api_impl.py.
    content: object = message.get("content")
    if isinstance(content, str):
        return [content] if message.get("role") == "assistant" else []
    return _block_texts(content)


def _block_texts(blocks: object) -> list[object]:
    # text blocks, and those in a tool result or a document made of blocks
    texts: list[object] = []
    for block in cast("list[object]", blocks if isinstance(blocks, list) else []):
        if not isinstance(block, dict):
            continue
        block = cast("dict[str, Any]", block)
        if block.get("type") == "text":
            texts.append(block.get("text"))
        elif block.get("type") == "tool_result":
            texts.extend(_block_texts(block.get("content")))
        elif block.get("type") == "document":
            source: object = block.get("source")
            if isinstance(source, dict):
                texts.extend(
                    _block_texts(cast("dict[str, Any]", source).get("content"))
                )
    return texts


def _check_system(system: object, *, changes: bool = False) -> None:
    # The system prompt is a string or a list of text blocks. A system message
    # among the messages can also hold blocks that add or remove tools, which
    # `changes` allows and _changes_as_text() then writes as text.
    # _system() reads only the `text` of each block, and inspect_ai's Anthropic
    # converter only the text blocks of a system message. Both drop the rest
    # without an error, while the model is sent all of it. Both also read a
    # `text` that is not a string as Python writes it, and a missing one as
    # nothing. See anthropic_system_to_texts() in inspect_ai's
    # src/inspect_ai/agent/_bridge/anthropic_api_impl.py.
    if system is None or isinstance(system, str):
        if changes and isinstance(system, str):
            _check_not_a_change(system)
        return
    if not isinstance(system, list):
        raise UnreadableError(
            "The request has system content that is neither a string nor a list of blocks, which this sentinel server doesn't read.",
            code="malformed",
        )
    for block in cast("list[object]", system):
        kind = _kind(block)
        if changes and _is_change(block):
            _changed(cast("dict[str, Any]", block))
            continue
        if kind != "text":
            raise UnreadableError(
                f"The request has system content of a kind this sentinel server doesn't read: {kind!r}.",
                code="system_content_kind",
                detail=known(kind),
            )
        text: object = (
            cast("dict[str, object]", block).get("text")
            if isinstance(block, dict)
            else None
        )
        if not isinstance(text, str):
            raise UnreadableError(
                "The request has a system text block whose text is not a string.",
                code="malformed",
            )
        if changes:
            _check_not_a_change(text)


def _check_not_a_change(text: str) -> None:
    # A tool change is read as a system message whose text is the change as
    # JSON. System text that is itself that, in the system prompt or in a
    # system message, would be read as the same message, so a request that
    # made the change in its place would look to a monitor like one it had
    # already read.
    if not text.lstrip().startswith("{"):
        return
    try:
        found: object = json.loads(text)
    except (ValueError, RecursionError):
        # not JSON, or nested deeper than a change this server reads can be
        return
    if not _is_change(found):
        return
    try:
        _changed(cast("dict[str, Any]", found))
    except UnreadableError:
        # not a change this server reads, so no change is read as this text
        return
    raise UnreadableError(
        "The request has system text that would be mistaken for a tool change.",
        code="would_misread",
    )


def _check_documents(content: object) -> None:
    # inspect_ai's Anthropic converter reads only the first block of a document
    # whose source is a list of blocks, and drops the rest, and drops a
    # document's title and context, which the model is sent too, all without
    # an error. See content_block_to_content() in inspect_ai's
    # src/inspect_ai/agent/_bridge/anthropic_api_impl.py.
    if not isinstance(content, list):
        return
    for block in cast("list[object]", content):
        if not isinstance(block, dict):
            continue
        block = cast("dict[str, Any]", block)
        if block.get("type") == "tool_result":
            _check_documents(block.get("content"))
        if block.get("type") != "document":
            continue
        if block.get("title") or block.get("context"):
            raise UnreadableError(
                "The request has a document with a title or context, which this sentinel server doesn't read.",
                code="would_misread",
                detail=known("document"),
            )
        source = block.get("source")
        if not isinstance(source, dict):
            continue
        parts = cast("dict[str, Any]", source).get("content")
        if isinstance(parts, list) and len(cast("list[object]", parts)) > 1:
            raise UnreadableError(
                "The request has a document of more than one block, of which only the first would be read.",
                code="would_misread",
                detail=known("document"),
            )


def _message(reply: dict[str, Any]) -> object:
    # built as the SDK builds a reply it receives, so that a field value this
    # SDK version doesn't know yet is kept rather than an error
    from anthropic._models import construct_type
    from anthropic.types import Message

    return construct_type(type_=Message, value=reply)


def _system(system: object) -> str | None:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        texts = [
            str(cast("dict[str, Any]", block).get("text", ""))
            for block in cast("list[object]", system)
            if isinstance(block, dict)
        ]
        return "\n\n".join(texts) or None
    return None


def _stream(body: bytes) -> object:
    # The SDK's own accumulator, which inspect_ai's Anthropic provider also
    # relies on. inspect_ai has no public function that turns a stream into a
    # ModelOutput, so the provider's own repairs on top of the accumulator are
    # not applied here. What the accumulator drops of a compaction is applied
    # below. The accumulator is in a private module of the SDK, and newer
    # releases take the caller's `json_bufs`.
    from anthropic._models import construct_type
    from anthropic.lib.streaming import (
        _messages,  # pyright: ignore[reportPrivateUsage]
    )
    from anthropic.types import RawMessageStreamEvent

    accumulate = cast(Any, _messages.accumulate_event)
    extra: dict[str, Any] = (
        {"json_bufs": {}}
        if "json_bufs" in inspect.signature(accumulate).parameters
        else {}
    )
    snapshot: Any = None
    stopped = False
    # the SDK gives a client each block as it is when the block stops, and
    # the message when it stops, and a client may act on either then, so
    # neither may change after
    done: set[int] = set()
    started = 0
    for event in sdk_events(body, "anthropic"):
        kind = event.get("type")
        if kind == "ping":
            continue
        if kind == "error":
            raise UnreadableError(
                "The reply stream ended in an error from the provider.",
                code="provider_stream_error",
            )
        if stopped:
            raise UnreadableError(
                "The reply stream continues after its message ended.",
                code="stream_malformed",
            )
        if str(kind).startswith("content_block_"):
            index = event.get("index")
            if index in done:
                raise UnreadableError(
                    "The reply stream changes a block after the block ended.",
                    code="stream_malformed",
                )
            # blocks are numbered in order from 0, and the SDK finds a block by
            # its place in a list, which a negative number counts from the end of
            if type(index) is not int or not (
                index == started
                if kind == "content_block_start"
                else 0 <= index < started
            ):
                raise UnreadableError(
                    "The reply stream names a block by an index it doesn't have.",
                    code="stream_malformed",
                )
            if kind == "content_block_start":
                started += 1
            elif kind == "content_block_stop":
                done.add(index)
        stopped = kind == "message_stop"
        summary: dict[str, Any] | None = None
        if kind == "content_block_delta":
            delta: object = event.get("delta")
            delta_kind = _kind(delta)
            if delta_kind == "compaction_delta":
                if _kind(snapshot.content[event["index"]]) != "compaction":
                    raise UnreadableError(
                        "The reply stream gives a compaction's summary to a block of another kind.",
                        code="stream_malformed",
                    )
                summary = cast("dict[str, Any]", delta)
                # only the summary's two fields are applied below, so tool
                # changes given here would reach the client unread
                if summary.get("tool_changes"):
                    raise UnreadableError(
                        "The reply stream has a compaction with tool changes, which this sentinel server doesn't read.",
                        code="would_misread",
                        detail=known("compaction"),
                    )
            elif delta_kind not in _DELTAS:
                raise UnreadableError(
                    f"The reply stream has content of a kind that can't be read: {delta_kind!r}.",
                    code="content_kind",
                    detail=known(delta_kind),
                )
        try:
            snapshot = accumulate(
                event=construct_type(type_=RawMessageStreamEvent, value=event),
                current_snapshot=snapshot,
                **extra,
            )
        except Exception as ex:
            # the accumulator raises errors of many kinds on events out of order
            raise UnreadableError(
                "The reply stream can't be read.", code="unparseable"
            ) from ex
        if summary is not None:
            # The accumulator drops this delta, so the block would be judged
            # with no summary while the client receives all of it. The delta
            # carries the whole summary, and gives the block both fields, as
            # the SDK's accumulator for its beta endpoint applies it.
            block = snapshot.content[event["index"]]
            block.content = summary.get("content")
            block.encrypted_content = summary.get("encrypted_content")
        if kind == "message_delta":
            # The accumulator drops these three as well, and the SDK's
            # accumulator for its beta endpoint keeps them. Each replaces what
            # the message started with only where this event gives it. A
            # compaction's tokens are counted only in `iterations`, so without
            # it the reply would be judged as having used fewer, or none.
            usage: object = event.get("usage")
            iterations = (
                cast("dict[str, Any]", usage).get("iterations")
                if isinstance(usage, dict)
                else None
            )
            if iterations is not None:
                snapshot.usage.iterations = iterations
            for field in ("context_management", "input_transformations"):
                if event.get(field) is not None:
                    setattr(snapshot, field, event[field])
    if snapshot is None or not stopped:
        raise UnreadableError(
            "The reply stream is not a complete message.", code="stream_incomplete"
        )
    return cast(object, snapshot)
