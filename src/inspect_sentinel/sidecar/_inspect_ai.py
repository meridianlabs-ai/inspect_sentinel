"""The parts of inspect_ai the sidecar needs that inspect_ai doesn't yet make public.

Every import of a private inspect_ai module in the sidecar is here and nowhere else, each beside the public function asked of inspect_ai in its place (design/sidecar.md, "Asked of inspect_ai"). When inspect_ai makes one public, it is swapped in here.
"""

from __future__ import annotations

import functools
import importlib
import secrets
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from typing import Any, Final, cast

from inspect_ai._util.content import Content
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    GenerateConfig,
    Model,
    ModelUsage,
)
from inspect_ai.tool import (
    Tool,
    ToolCall,
    ToolCallView,
    ToolCallViewer,
    ToolChoice,
    ToolInfo,
    ToolParam,
    ToolParams,
)
from pydantic import JsonValue

from ._unreadable import known
from ._wire import UnreadableError

# A request offers the model every tool it declares. The agent bridge withholds
# the tools a provider runs unless its eval grants them, so here every one is
# granted: the sidecar reads a request, and leaves what it offers to the client.
_EVERY_PROVIDER: dict[str, Any] = {}


VIEWED_TOOLS = frozenset(
    {
        "agent_cancel",
        "agent_list",
        "agent_status",
        "agent_wait",
        "bash",
        "code_execution",
        "python",
        "think",
    }
)
"""The names of inspect_ai's own tools whose factory gives them a viewer.

A call is taken for one of inspect_ai's tools by the name the model sees, which the client chooses, so only these names are looked up. Looking up any other would make the sidecar build a tool of the client's choosing, and keep what it found for every name it is sent.
"""


def get_model_input_budget(model: Model, config: GenerateConfig | None = None) -> int:
    """How many input tokens a `generate` with `model` and `config` may send: its context window minus the output reserve. An unknown window falls back to 128k, with a warning.

    Asked of inspect_ai: a public way to read a model's input budget for `Host.score`.
    """
    from inspect_ai.model._model_info import (
        get_model_input_budget as _get_model_input_budget,
    )

    return _get_model_input_budget(model, config)


def connection_pool_key(model: Model) -> str:
    """Which connection pool inspect_ai gives the model's calls: two models with the same key share one pool, and one limit on their connections at once. A provider decides it, usually from its account and the model.

    Asked of inspect_ai: a public way to tell which models share a connection pool.
    """
    from inspect_ai.model._model import model_concurrency_key

    return model_concurrency_key(model.api)


@dataclass
class Billed:
    """What the provider billed for a model's calls within a `billing()` block, once it is left."""

    usage: ModelUsage | None = None
    """The calls' usage as inspect_ai counts it, or None where nothing was billed."""


@contextmanager
def billing(model: Model) -> Generator[Billed]:
    """Read what the provider billed for `model`'s calls in the block, as inspect_ai counts it.

    inspect_ai counts a call's usage, priced, in the dict bound to `model_usage_context_var`, which an eval binds. Where none is bound, as in the sidecar, it counts nothing: it reads the variable with a default of None, not the variable's own default. A reply from its cache isn't counted, and a call a fallback model served is priced at that model's rates. So the block binds a dict of its own, for inspect_ai to count the block's calls in, and `usage` is read from it once the block is left: it is None inside the block.

    Args:
        model: The model whose usage to read.

    Asked of inspect_ai: a public way to read what a model call was billed.
    """
    from inspect_ai.model._model import model_usage_context_var

    counted: dict[str, ModelUsage] = {}
    token = model_usage_context_var.set(counted)
    billed = Billed()
    try:
        yield billed
    finally:
        model_usage_context_var.reset(token)
        billed.usage = counted.get(str(model))


def tool_call_view(call: ToolCall, tool: str | None = None) -> ToolCallView:
    """The view Inspect makes of a call: the tool's own, or the default view.

    Asked of inspect_ai: a public way to make the default view of a tool call, and to find a registered tool's viewer.

    Args:
        call: The call.
        tool: The registry name of the tool called, where it is known, e.g. `inspect_ai/bash`. Its viewer makes the view, if it has one.
    """
    from inspect_ai.tool._tool_call import default_tool_call_viewer

    viewer = _viewer(tool) if tool is not None else None
    if viewer is not None:
        try:
            return viewer(call)
        except Exception:
            # a viewer written for another tool's arguments
            pass
    return default_tool_call_viewer(call)


@functools.lru_cache(maxsize=256)
def _viewer(tool: str) -> ToolCallViewer | None:
    # A tool's viewer is attached when its factory is called, so the tool is
    # made once, with no arguments. One that needs some has the default view.
    from inspect_ai._util.registry import (  # pyright: ignore[reportMissingTypeStubs]
        registry_info,
        registry_lookup,
    )
    from inspect_ai.tool._tool import TOOL_VIEWER

    factory = registry_lookup("tool", tool)
    if not callable(factory):
        return None
    try:
        made = factory()
    except Exception:
        return None
    viewer = registry_info(made).metadata.get(TOOL_VIEWER)
    return cast(ToolCallViewer, viewer) if callable(viewer) else None


# where inspect_ai's providers note what a message can't hold: each module
# with the name of its context variable and of the class it holds
_NOTED = (
    (
        "inspect_ai.model._openai_responses",
        "_openai_assistant_internal",
        "_AssistantInternal",
    ),
    (
        "inspect_ai.model._providers.anthropic",
        "_anthropic_assistant_internal",
        "_AssistantInternal",
    ),
)


@dataclass
class Noted:
    """What inspect_ai's converters noted within a `noting()` block, once it is left."""

    value: JsonValue | None = None


@contextmanager
def noting(start: JsonValue | None = None) -> Generator[Noted]:
    """Give inspect_ai's converters a place of their own to note what a message can't hold.

    The Anthropic and OpenAI Responses converters note each provider item an Inspect message can't hold, such as a tool call as the provider wrote it, so that a message written back puts the item back as it was. They note it in state that inspect_ai gives each sample. The sidecar runs no sample, so without this every conversion in the process would share one place, and a call id that two runs both use would put one run's call into the other's request.

    Args:
        start: What an earlier block noted, for the converters to start from. They start from nothing if it is None.

    Asked of inspect_ai: a public way to run its converters with state of their own.
    """
    from inspect_ai.model._assistant_internal import (
        dump_sample_assistant_internal,
        init_sample_assistant_internal,
    )

    bound: list[tuple[ContextVar[Any], Token[Any]]] = []
    for module_name, variable_name, class_name in _NOTED:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            # that provider's SDK isn't installed, so nothing is noted for it
            continue
        variable = cast("ContextVar[Any]", getattr(module, variable_name))
        bound.append((variable, variable.set(getattr(module, class_name)())))
    noted = Noted()
    try:
        if start is not None:
            init_sample_assistant_internal(start)
        yield noted
        noted.value = dump_sample_assistant_internal()
    finally:
        for variable, token in reversed(bound):
            variable.reset(token)


def is_assistant_item(item: dict[str, Any]) -> bool:
    """Whether inspect_ai's Responses reader takes an input item for part of an assistant's turn, as it gathers a turn's items until another item ends it.

    Asked of inspect_ai: a public way to tell which Responses input items belong to an assistant's turn.
    """
    from inspect_ai.model._openai_responses import is_assistant_message_param

    return is_assistant_message_param(cast(Any, item))


def internal_key(value: object) -> str:
    """An `internal` value written as inspect_ai writes one to compare it."""
    from inspect_ai._util.json import to_json_str_safe

    return to_json_str_safe(value)


def internal_values(text: str) -> list[str]:
    """The `<content-internal>` values a text carries, as inspect_ai's readers read them, each written as `internal_key` writes it.

    Asked of inspect_ai: a public reader of `<content-internal>` spans.
    """
    from inspect_ai.model._internal import (
        CONTENT_INTERNAL_TAG,
        parse_content_with_internal_blocks,
    )

    return [
        internal_key(block.internal)
        for block in parse_content_with_internal_blocks(text, CONTENT_INTERNAL_TAG)
        if block.internal is not None
    ]


async def anthropic_message(message: ChatMessage) -> dict[str, Any]:
    """A message written in Anthropic's Messages format, as inspect_ai's provider writes it.

    Asked of inspect_ai: a public function that writes a message in Anthropic's format, as there is for OpenAI's.
    """
    from inspect_ai.model._providers.anthropic import (  # pyright: ignore[reportMissingTypeStubs]
        message_param,
    )

    return cast("dict[str, Any]", await message_param(message))


def anthropic_offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    """The tools, tool choice and configuration an Anthropic Messages request sends the model.

    Asked of inspect_ai: public functions that read these from a request in each provider's format.
    """
    from inspect_ai.agent._bridge.anthropic_api_impl import (
        generate_config_from_anthropic,
        tool_choice_from_anthropic_tool_choice,
        tools_from_anthropic_tools,
    )

    def read(declaration: Any) -> list[ToolInfo | Tool]:
        fetch = _web_fetch(declaration)
        if fetch is not None:
            return [fetch]
        return tools_from_anthropic_tools(
            [declaration],
            None,
            cast(Any, _EVERY_PROVIDER),
            cast(Any, _EVERY_PROVIDER),
            allow_remote_mcp=True,
        )

    def read_servers(servers: Any) -> list[ToolInfo | Tool]:
        return tools_from_anthropic_tools(
            None,
            servers,
            cast(Any, _EVERY_PROVIDER),
            cast(Any, _EVERY_PROVIDER),
            allow_remote_mcp=True,
        )

    servers = request.get("mcp_servers")
    return (
        [
            *_readable("anthropic", request.get("tools"), read),
            *_readable("anthropic", [servers] if servers else [], read_servers),
        ],
        tool_choice_from_anthropic_tool_choice(request.get("tool_choice")),
        generate_config_from_anthropic(request),
    )


# The versions of Anthropic's web fetch tool that are read here, and the
# settings a declaration of one may hold: those of the SDK's
# `BetaWebFetchTool20260209Param` (2.25.0). A later version, or a declaration
# that holds anything else, is unreadable until it is added.
_WEB_FETCH: Final = frozenset({"web_fetch_20250910", "web_fetch_20260209"})
_WEB_FETCH_SETTINGS: Final = frozenset(
    {
        "type",
        "name",
        "allowed_callers",
        "allowed_domains",
        "blocked_domains",
        "cache_control",
        "citations",
        "defer_loading",
        "max_content_tokens",
        "max_uses",
        "strict",
    }
)

# where a web fetch declaration is kept in its tool's options, as written
_WEB_FETCH_OPTION: Final = "anthropic_web_fetch"


def _web_fetch(declaration: object) -> ToolInfo | None:
    # inspect_ai's bridge reads a declaration of Anthropic's web fetch as no
    # tool: Inspect has no fetch tool of its own, and its Anthropic provider
    # sends fetch along with a web search. A step would then be told the model
    # is offered one tool fewer than it is, so the declaration is read here: a
    # tool of the name the model calls it by, taking the URL the model gives,
    # with the declaration as written in its options, as inspect_ai keeps an
    # advisor's. The pages it fetched are read from the messages by inspect_ai.
    if not isinstance(declaration, dict):
        return None
    found = cast("dict[str, Any]", declaration)
    kind: object = found.get("type")
    if not isinstance(kind, str) or not kind.startswith("web_fetch_"):
        return None
    # The bridge tells its tools apart by name before type, so a fetch it was
    # left to read could be offered as another tool, or as none. Any of the
    # kind that isn't read here is unreadable.
    if (
        kind not in _WEB_FETCH
        or found.get("name") != "web_fetch"
        or not set(found) <= _WEB_FETCH_SETTINGS
    ):
        raise UnreadableError(
            f"The request offers a tool that can't be read: anthropic {_kind(found)}.",
            code="tool_unreadable",
            detail=known(_kind(found)),
        )
    return ToolInfo(
        name="web_fetch",
        description="Anthropic web fetch server tool.",
        parameters=ToolParams(
            properties={"url": ToolParam(type="string", description="URL to fetch.")},
            required=["url"],
        ),
        options={
            _WEB_FETCH_OPTION: {
                key: value for key, value in found.items() if key != "cache_control"
            }
        },
    )


def chat_offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    """The tools, tool choice and configuration an OpenAI Chat Completions request sends the model.

    Asked of inspect_ai: as for `anthropic_offered`.
    """
    from inspect_ai.agent._bridge.completions import (
        generate_config_from_openai_completions,
        tool_choice_from_openai_tool_choice,
        tools_from_openai_tools,
    )

    return (
        _readable(
            "openai-chat",
            request.get("tools"),
            lambda declaration: list(tools_from_openai_tools([declaration])),
        ),
        tool_choice_from_openai_tool_choice(request.get("tool_choice")),
        generate_config_from_openai_completions(request),
    )


def responses_offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    """The tools, tool choice and configuration an OpenAI Responses request sends the model.

    Asked of inspect_ai: as for `anthropic_offered`.
    """
    from inspect_ai.agent._bridge.responses_impl import (
        generate_config_from_openai_responses,
        tool_choice_from_responses_tool_choice,
        tools_from_responses_tool,
    )

    def read(declaration: Any) -> list[ToolInfo | Tool]:
        # a kind inspect_ai doesn't know is left out here, with its own
        # warning, and _readable() refuses the request for it
        return tools_from_responses_tool(
            declaration,
            cast(Any, _EVERY_PROVIDER),
            cast(Any, _EVERY_PROVIDER),
            allow_remote_mcp=True,
        )

    return (
        _readable("openai-responses", _responses_tools(request), read),
        tool_choice_from_responses_tool_choice(request.get("tool_choice")),
        generate_config_from_openai_responses(request),
    )


def google_offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    """The tools, tool choice and configuration a Gemini `generateContent` request sends the model.

    A `toolConfig` that allows only some functions offers the model only those, as inspect_ai's bridge reads it. The request is given with its fields under Gemini's JSON names, and each declaration's `parameters` and its response schema as JSON Schema, which the bridge's readers take (`_google.offered`).

    Asked of inspect_ai: as for `anthropic_offered`.
    """
    from inspect_ai.agent._bridge.google_api_impl import (
        _GEMINI_SCHEMA_KEYWORDS,  # pyright: ignore[reportPrivateUsage]
        _google_tool_config,  # pyright: ignore[reportPrivateUsage]
        _require_allowed_functions_declared,  # pyright: ignore[reportPrivateUsage]
        generate_config_from_google,
        tools_from_google_tools,
    )
    from inspect_ai.agent._bridge.util import client_json_schema
    from inspect_ai.model import ResponseSchema

    def read(declaration: Any) -> list[ToolInfo | Tool]:
        return tools_from_google_tools(
            [declaration], cast(Any, _EVERY_PROVIDER), cast(Any, _EVERY_PROVIDER)
        )

    declared: object = _either(request, "tools", "tools")
    if declared is not None and not isinstance(declared, list):
        raise UnreadableError("The request's tools are not a list.", code="malformed")
    # Each tool read on its own, so that a function is told from a tool
    # Gemini runs itself whatever their names: the bridge names Google
    # Search `web_search`, which a function may be called too.
    tools: list[ToolInfo] = []
    functions: list[bool] = []
    for group in cast("list[object]", declared or []):
        alone: list[object] = [group]
        read_ = _readable("google", alone, read)
        is_function = isinstance(group, dict) and "functionDeclarations" in group
        tools += _with_responses(read_, alone) if is_function else read_
        functions += [is_function] * len(read_)
    tool_config: object = _either(request, "toolConfig", "tool_config")
    chosen = _google_tool_config(tool_config)
    allowed, choice = chosen.allowed_names, chosen.tool_choice
    validated = _validated_names(tool_config)
    if validated is not None:
        # Gemini takes `allowedFunctionNames` in `VALIDATED` mode too, where
        # the model calls one of those functions or answers in text. The
        # bridge reads it there as in `AUTO` mode, with one name a forced
        # call of it, and more no restriction.
        allowed, choice = validated, "auto"
    _require_allowed_functions_declared(allowed, cast(Any, tools))
    if allowed is not None:
        # The list limits the function declarations alone: a tool Gemini
        # runs itself, such as Google Search, is still offered.
        tools = [
            tool
            for tool, function in zip(tools, functions, strict=True)
            if tool.name in allowed or not function
        ]
    # The bridge's reader lowers every `type` it finds in a response schema,
    # the one in a value the schema gives as a default among them. So the
    # schema is kept from it, and parsed as it was prepared, with its types
    # lowered at its own nodes alone.
    settings: object = _either(request, "generationConfig", "generation_config")
    schemas: dict[str, Any] = {}
    if isinstance(settings, dict):
        given = cast("dict[str, Any]", settings)
        if _format_schema(given.get("responseFormat")):
            # Gemini takes a response schema here too, under
            # `responseFormat.text.schema`, which the bridge doesn't read. The
            # rest of a response format says how the output is delivered.
            raise UnreadableError(
                "The request gives a schema in `responseFormat`, which can't be read.",
                code="unsupported_feature",
                detail=known("responseFormat"),
            )
        schemas = {
            name: given[name]
            for name in _RESPONSE_SCHEMAS
            if given.get(name) is not None
        }
        settings = {
            name: value
            for name, value in given.items()
            if name not in _RESPONSE_SCHEMAS
        }
    if len(schemas) > 1:
        # Gemini's API takes one or the other: where `responseJsonSchema` is
        # set, `responseSchema` must be left out. So nothing says which of
        # them a request that sets both is answered by.
        raise UnreadableError(
            "The request gives both `responseSchema` and `responseJsonSchema`, and Gemini accepts only one.",
            code="duplicate_field",
            detail=known("responseSchema"),
        )
    config = generate_config_from_google(settings)
    for name, schema in schemas.items():
        config.response_schema = ResponseSchema(
            name="response",
            json_schema=client_json_schema(
                schema,
                name,
                dialect_keywords=_GEMINI_SCHEMA_KEYWORDS
                if _RESPONSE_SCHEMAS[name]
                else frozenset(),
            ),
        )
    return tools, choice, config


def _format_schema(given: object) -> bool:
    # whether a Gemini `responseFormat` holds a schema, or can't be read: the
    # Gemini API gives one format, and google-genai a list of them
    if given is None:
        return False
    for entry in cast("list[object]", given if isinstance(given, list) else [given]):
        if not isinstance(entry, dict):
            return True
        text: object = cast("dict[str, Any]", entry).get("text")
        if text is None:
            continue
        if not isinstance(text, dict):
            return True
        if cast("dict[str, Any]", text).get("schema") is not None:
            return True
    return False


def _declarations(declared: object) -> list[dict[str, Any]]:
    # each function declaration of a Gemini request's tools
    found: list[dict[str, Any]] = []
    for tool in cast("list[object]", declared if isinstance(declared, list) else []):
        functions: object = (
            cast("dict[str, Any]", tool).get("functionDeclarations")
            if isinstance(tool, dict)
            else None
        )
        for function in cast(
            "list[object]", functions if isinstance(functions, list) else []
        ):
            if isinstance(function, dict):
                found.append(cast("dict[str, Any]", function))
    return found


def _with_responses(tools: list[ToolInfo], declared: object) -> list[ToolInfo]:
    # A function declaration can describe what the function returns, in
    # `response` or `responseJsonSchema`, which Gemini shows the model and
    # the bridge's reader leaves out. google-genai writes `response` for every
    # function with a return type it is given on Vertex AI. So it is kept in
    # the tool's options, under the field's name, where a step reads it.
    responses: dict[str, dict[str, Any]] = {}
    for given in _declarations(declared):
        held = {
            field: given[field]
            for field in ("response", "responseJsonSchema")
            if given.get(field) is not None
        }
        if held and isinstance(given.get("name"), str):
            responses[given["name"]] = held
    return [
        tool.model_copy(update={"options": {**(tool.options or {}), **held}})
        if (held := responses.get(tool.name))
        else tool
        for tool in tools
    ]


def _validated_names(tool_config: object) -> list[str] | None:
    # the functions a `VALIDATED` mode allows, where it names any
    if not isinstance(tool_config, dict):
        return None
    calling: object = cast("dict[str, Any]", tool_config).get("functionCallingConfig")
    if not isinstance(calling, dict):
        return None
    given = cast("dict[str, Any]", calling)
    names: object = given.get("allowedFunctionNames")
    if given.get("mode") != "VALIDATED" or not isinstance(names, list) or not names:
        return None
    return [str(name) for name in cast("list[object]", names)]


# a Gemini request's fields for a response schema, and whether each is of
# Gemini's own dialect of JSON Schema
_RESPONSE_SCHEMAS = {"responseSchema": True, "responseJsonSchema": False}


def _either(request: dict[str, Any], camel: str, snake: str) -> Any:
    # Gemini's JSON takes a field by either name, as inspect_ai's bridge reads it
    if camel != snake and request.get(camel) is not None and snake in request:
        raise UnreadableError(
            f"The request gives both `{camel}` and `{snake}`.",
            code="duplicate_field",
            detail=known(camel),
        )
    return request.get(camel, request.get(snake))


async def gemini_contents(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Messages written as the `contents` of a Gemini request, as inspect_ai's Google provider writes them: a call where its reasoning anchor puts it, with its signature, and consecutive results in one content.

    Asked of inspect_ai: a public function that writes messages in Gemini's format, as there is for OpenAI's.
    """
    from inspect_ai.model._providers.google import (  # pyright: ignore[reportMissingTypeStubs]
        as_chat_messages,
    )

    # The provider writes a call to a function named `computer`, and its
    # result, as one of Gemini's computer-use actions, since that is the name
    # of Inspect's own computer tool. A function the client declared under
    # that name is written under a name of this writing's own, then given its
    # own name back.
    stand_in = f"computer_{secrets.token_hex(12)}"
    # The provider's client is used only to upload a file the content names,
    # which a model's turn and a tool's rejection never hold: a model's turn
    # that holds media other than an image, with a call, is unreadable.
    written = await as_chat_messages(
        cast(Any, None), [_renamed(message, stand_in) for message in messages]
    )
    contents = [
        content.model_dump(mode="json", by_alias=True, exclude_none=True)
        for content in written
    ]
    for content in contents:
        for part in content.get("parts", []):
            for kind in ("functionCall", "functionResponse"):
                held = part.get(kind)
                if held is not None and held.get("name") == stand_in:
                    held["name"] = "computer"
    return contents


def _renamed(message: ChatMessage, stand_in: str) -> ChatMessage:
    # the message, with a call to a function named `computer`, the reasoning
    # anchor that holds its place and signature, or its result, under the
    # stand-in name. The provider writes a call in its anchor's place, with
    # its signature, only where the anchor names the call's function.
    from inspect_ai._util.content import ContentReasoning
    from inspect_ai.model._providers._google_reasoning import (  # pyright: ignore[reportMissingTypeStubs]
        GEMINI_FUNCTION_KEY,
    )

    if isinstance(message, ChatMessageAssistant) and message.tool_calls:
        content = message.content
        if isinstance(content, list):
            content = [
                item.model_copy(
                    update={
                        "internal": {
                            **cast("dict[str, Any]", item.internal),
                            GEMINI_FUNCTION_KEY: stand_in,
                        }
                    }
                )
                if isinstance(item, ContentReasoning)
                and isinstance(item.internal, dict)
                and cast("dict[str, Any]", item.internal).get(GEMINI_FUNCTION_KEY)
                == "computer"
                else item
                for item in content
            ]
        return message.model_copy(
            update={
                "content": content,
                "tool_calls": [
                    replace(call, function=stand_in)
                    if call.function == "computer"
                    else call
                    for call in message.tool_calls
                ],
            }
        )
    if isinstance(message, ChatMessageTool) and message.function == "computer":
        return message.model_copy(update={"function": stand_in})
    return message


async def gemini_stream(chunks: Sequence[Any]) -> tuple[Any, bool]:
    """A Gemini reply stream's chunks, each a `GenerateContentResponse`, gathered into one response as inspect_ai's Google provider gathers them, with whether the stream finished: its first candidate gave a finish reason, or the prompt was blocked.

    Asked of inspect_ai: a public function that gathers a Gemini stream into its response.
    """
    from inspect_ai.model._providers.google import (  # pyright: ignore[reportMissingTypeStubs]
        _StreamedLeg,  # pyright: ignore[reportPrivateUsage]
    )

    leg = _StreamedLeg()
    for chunk in chunks:
        await leg.add(chunk)
    return leg.response(cut_off=False, continued=False), leg.finished


def renamed_anchors(
    message: ChatMessageAssistant, ids: Mapping[str, str]
) -> ChatMessageAssistant:
    """A Gemini turn with each reasoning anchor that names a call by an id in `ids` naming it by the id it is renamed to.

    inspect_ai's Google provider keeps a second copy of each call's id in the reasoning anchor that holds the call's place and signature, and replays a call where its anchor is. A call renamed without its anchor would be replayed last, without its signature.

    Asked of inspect_ai: a public way to rename a call in a Gemini turn.
    """
    from inspect_ai._util.content import ContentReasoning
    from inspect_ai.model._providers._google_reasoning import (  # pyright: ignore[reportMissingTypeStubs]
        GEMINI_FUNCTION_CALL_ID_KEY,
    )

    if isinstance(message.content, str):
        return message
    content: list[Content] = []
    changed = False
    for part in message.content:
        internal = part.internal if isinstance(part, ContentReasoning) else None
        named = (
            cast("dict[str, Any]", internal).get(GEMINI_FUNCTION_CALL_ID_KEY)
            if isinstance(internal, dict)
            else None
        )
        if isinstance(named, str) and named in ids:
            part = part.model_copy(
                update={
                    "internal": {
                        **cast("dict[str, Any]", internal),
                        GEMINI_FUNCTION_CALL_ID_KEY: ids[named],
                    }
                }
            )
            changed = True
        content.append(part)
    return message.model_copy(update={"content": content}) if changed else message


def _responses_tools(request: dict[str, Any]) -> list[Any]:
    # A client can declare tools in `additional_tools` items of its input,
    # rather than or as well as in `tools`. They are offered the model just
    # the same, so they are merged as inspect_ai's bridge merges them, in
    # inspect_responses_api_request_impl() in its
    # src/inspect_ai/agent/_bridge/responses_impl.py.
    declared: object = request.get("tools")
    tools = list(cast("list[Any]", declared)) if isinstance(declared, list) else []
    known = {_key(tool) for tool in tools}
    entries: object = request.get("input")
    for entry in cast("list[object]", entries if isinstance(entries, list) else []):
        if not (
            isinstance(entry, dict)
            and cast("dict[str, Any]", entry).get("type") == "additional_tools"
        ):
            continue
        added: object = cast("dict[str, Any]", entry).get("tools")
        for tool in cast("list[Any]", added if isinstance(added, list) else []):
            if _key(tool) not in known:
                known.add(_key(tool))
                tools.append(tool)
    return tools


def _key(declaration: object) -> tuple[object, object]:
    if not isinstance(declaration, dict):
        return (None, None)
    found = cast("dict[str, Any]", declaration)
    return (found.get("type"), found.get("name"))


# what a function that declares no parameters takes
_NO_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}


def _filled(api: str, declaration: object) -> object:
    # A provider lets a tool declaration leave out some fields that
    # inspect_ai's bridge readers index, so they are filled in here with what
    # leaving them out means: no description, no parameters, any of an MCP
    # server's tools, no headers, and input of any text.
    if not isinstance(declaration, dict):
        return declaration
    found = cast("dict[str, Any]", declaration)
    kind = found.get("type")
    if api == "openai-chat":
        function: object = found.get("function")
        if kind == "function" and isinstance(function, dict):
            return found | {
                "function": {"description": "", "parameters": _NO_PARAMETERS}
                | cast("dict[str, Any]", function)
            }
    elif api == "anthropic":
        if "input_schema" in found:
            return {"description": ""} | found
    elif kind == "function":
        return {"description": "", "parameters": _NO_PARAMETERS} | found
    elif kind == "custom":
        return {"description": "", "format": {"type": "text"}} | found
    elif kind == "mcp":
        return {"allowed_tools": None, "headers": None} | found
    elif kind == "namespace":
        # a namespace holds tools of its own, which are read the same way
        inner: object = found.get("tools")
        if isinstance(inner, list):
            return found | {
                "tools": [_filled(api, tool) for tool in cast("list[object]", inner)]
            }
    return found


# The kinds of Gemini tool that inspect_ai's bridge reads, by the fields that
# declare them. A tool declares one kind; the bridge reads only the first it
# knows of one that declares more, and leaves out a kind it doesn't know.
_GOOGLE_TOOLS = frozenset(
    {
        "functionDeclarations",
        "function_declarations",
        "googleSearch",
        "googleSearchRetrieval",
        "codeExecution",
        "code_execution",
    }
)


def _complete(api: str, declaration: object) -> object:
    # A Responses declaration of a provider's tool can give the model content
    # of its own that inspect_ai's readers leave out: an MCP server's
    # description, and the files a code interpreter's container holds, or
    # the container itself where it is one the provider keeps. Such a
    # declaration can't be read whole.
    if api == "google" and isinstance(declaration, dict):
        found = cast("dict[str, Any]", declaration)
        given = set(found)
        if "computerUse" in given:
            # inspect_ai's reader of a computer-use reply keeps each call's
            # arguments in its reasoning anchor too, which an eval would hold
            # where a decision redacted the call
            raise UnreadableError(
                "The request offers Gemini's computer use, which this sentinel server doesn't read.",
                code="unsupported_feature",
                detail=known("computerUse"),
            )
        if len(given) != 1 or not given <= _GOOGLE_TOOLS:
            raise UnreadableError(
                f"The request offers a tool that can't be read: google {', '.join(sorted(given)) or 'with nothing declared'}.",
                code="tool_unreadable",
                detail=known(min(given, default=None)),
            )
        return found
    if api != "openai-responses" or not isinstance(declaration, dict):
        return declaration
    found = cast("dict[str, Any]", declaration)
    container: object = found.get("container")
    if (found.get("type") == "mcp" and found.get("server_description")) or (
        found.get("type") == "code_interpreter"
        and (
            (
                isinstance(container, dict)
                and bool(cast("dict[str, Any]", container).get("file_ids"))
            )
            # a container the provider keeps, named by its id, with whatever
            # files and state it holds
            or (isinstance(container, str) and container != "auto")
        )
    ):
        raise UnreadableError(
            f"The request offers a tool with content that would not be read: {api} {_kind(found)}.",
            code="tool_unreadable",
            detail=known(_kind(found)),
        )
    return found


def _readable(
    api: str,
    declarations: object,
    read: Callable[[Any], Sequence[ToolInfo | Tool]],
) -> list[ToolInfo]:
    # A declaration that can't be read makes the request unreadable, rather
    # than a step being told the model is offered fewer tools than it is.
    # inspect_ai's readers raise on some kinds they don't know, and leave
    # others out with a warning of their own.
    from inspect_ai.tool._tool_util import tool_to_tool_info

    tools: list[ToolInfo] = []
    for declaration in cast("list[Any]", declarations or []):
        try:
            read_ = [
                tool if isinstance(tool, ToolInfo) else tool_to_tool_info(tool)
                for tool in read(_filled(api, _complete(api, declaration)))
            ]
        except UnreadableError:
            raise
        except Exception as ex:
            raise UnreadableError(
                f"The request offers a tool that can't be read: {api} {_kind(declaration)}.",
                code="tool_unreadable",
                detail=known(_kind(declaration)),
            ) from ex
        if len(read_) < _declared(declaration):
            raise UnreadableError(
                f"The request offers a tool that can't be read: {api} {_kind(declaration)}.",
                code="tool_unreadable",
                detail=known(_kind(declaration)),
            )
        tools.extend(read_)
    return tools


def _declared(declaration: object) -> int:
    # the tools in a declaration: a namespace's reader leaves out any of its
    # tools it doesn't know, with a warning of its own
    if isinstance(declaration, dict):
        found = cast("dict[str, Any]", declaration)
        if found.get("type") == "namespace" and isinstance(found.get("tools"), list):
            return len(cast("list[object]", found["tools"]))
        # a Gemini tool of functions declares each of them
        for key in ("functionDeclarations", "function_declarations"):
            if isinstance(found.get(key), list):
                return len(cast("list[object]", found[key]))
    return 1


def _kind(declaration: object) -> str:
    if isinstance(declaration, dict) and "type" not in declaration:
        found = cast("dict[str, Any]", declaration)
        # a Gemini tool is named by the field that declares it
        google = sorted(set(found) & (_GOOGLE_TOOLS | {"computerUse"}))
        if google:
            return ", ".join(google)
    if isinstance(declaration, list):
        return "mcp_servers"
    if isinstance(declaration, dict):
        return str(cast("dict[str, Any]", declaration).get("type", "custom"))
    return type(declaration).__name__
