"""Why a request or a reply couldn't be read: a code from a closed set, and a detail that is only ever a word this module holds, so that neither can carry anything a request or a reply said."""

from __future__ import annotations

from typing import Final, Literal, NamedTuple, NewType, get_args

UnreadableCode = Literal[
    "body_not_json",
    "nested_too_deep",
    "no_reader",
    "malformed",
    "unparseable",
    "content_kind",
    "system_content_kind",
    "unread_field",
    "would_misread",
    "duplicate_field",
    "unsupported_feature",
    "tool_unreadable",
    "provider_kept_content",
    "multiple_choices",
    "call_arguments",
    "inspect_header",
    "history_mismatch",
    "unknown_request",
    "mode_mismatch",
    "provider_stream_error",
    "stream_malformed",
    "stream_incomplete",
    "edit_failed",
    "reply_too_large",
]
"""Why a request or a reply couldn't be read, as the client, the record log and the health UI are told it.

- `body_not_json`: the body is not JSON, or not a JSON object.
- `nested_too_deep`: the body, an event of a stream or a tool call's arguments is nested deeper than the server reads.
- `no_reader`: the server has no reader for the provider or the API. Detail: the provider or the kind of reply.
- `malformed`: a part the API requires is missing or is not of the type the API gives it, as a request with no list of messages.
- `unparseable`: the reader of the provider's format couldn't read the content.
- `content_kind`: a message holds content of a kind the server doesn't read. Detail: the kind.
- `system_content_kind`: the system prompt holds content of a kind the server doesn't read. Detail: the kind.
- `unread_field`: content holds a field the server doesn't read. Detail: the field.
- `would_misread`: the content would be read as less than, or other than, what the model is sent. Detail: the kind of content, where one is named.
- `duplicate_field`: a field is given twice, under two names. Detail: the field.
- `unsupported_feature`: the request uses a feature of the API the server doesn't read, as a legacy field. Detail: the feature.
- `tool_unreadable`: the request offers a tool the server can't read. Detail: the kind of tool.
- `provider_kept_content`: the request names content the provider keeps, which the server is not shown.
- `multiple_choices`: the reply holds more than one choice or candidate.
- `call_arguments`: a tool call's arguments can't be read.
- `inspect_header`: the request's Inspect header can't be read, or came without its request id.
- `history_mismatch`: the request's conversation doesn't hold together, or doesn't match what the server did to an earlier turn of it.
- `unknown_request`: the reply answers a request the server was never shown, or no longer keeps.
- `mode_mismatch`: the reply is not of the kind the request asked for, as a stream where a whole reply was asked for.
- `provider_stream_error`: the reply ended in an error from the provider.
- `stream_malformed`: the reply's stream doesn't follow the API's protocol.
- `stream_incomplete`: the reply's stream ended before its message did.
- `edit_failed`: the change the sentinel decided couldn't be written into the reply.
- `reply_too_large`: the reply is larger than the server holds.
"""

UNREADABLE_CODES: Final[frozenset[str]] = frozenset(get_args(UnreadableCode))
"""Every code there is."""

Detail = NewType("Detail", str)
"""A word of `DETAILS`, or `UNKNOWN`. Only `known` makes one."""

UNKNOWN: Final = Detail("unknown")
"""The detail given in place of anything that isn't a word of `DETAILS`."""

_SERVER = (
    # what a proxy may find of a reply before any of it is read
    "content-encoding",
)

_PROVIDERS = (
    "anthropic",
    "openai",
    "google",
    "azure",
    "bedrock",
    "vertex",
    "mistral",
    "groq",
    "together",
    "openrouter",
    "grok",
    "deepseek",
    "ollama",
    "fireworks",
    "perplexity",
    "cohere",
)

_ANTHROPIC = (
    # content blocks
    "text",
    "image",
    "document",
    "search_result",
    "tool_use",
    "tool_result",
    "tool_reference",
    "thinking",
    "redacted_thinking",
    "server_tool_use",
    "web_search_tool_result",
    "web_fetch_tool_result",
    "code_execution_tool_result",
    "bash_code_execution_tool_result",
    "text_editor_code_execution_tool_result",
    "tool_search_tool_result",
    "mcp_tool_use",
    "mcp_tool_result",
    "container_upload",
    "compaction",
    "tool_addition",
    "tool_removal",
    "tool_definition",
    # a stream's deltas
    "text_delta",
    "input_json_delta",
    "thinking_delta",
    "signature_delta",
    "citations_delta",
    "compaction_delta",
)

_OPENAI = (
    # what a reply is
    "chat.completion",
    "chat.completion.chunk",
    "response",
    "response.compaction",
    "list",
    "error",
    # items
    "message",
    "reasoning",
    "function_call",
    "function_call_output",
    "custom_tool_call",
    "custom_tool_call_output",
    "web_search_call",
    "file_search_call",
    "computer_call",
    "computer_call_output",
    "code_interpreter_call",
    "image_generation_call",
    "mcp_call",
    "mcp_list_tools",
    "mcp_approval_request",
    "mcp_approval_response",
    "local_shell_call",
    "local_shell_call_output",
    "shell_call",
    "shell_call_output",
    "apply_patch_call",
    "apply_patch_call_output",
    "item_reference",
    # parts
    "input_text",
    "input_image",
    "input_file",
    "input_audio",
    "output_text",
    "refusal",
    "image_url",
    "file",
    "summary_text",
    "reasoning_text",
    # tools and tool calls
    "function",
    "custom",
    "web_search",
    "web_search_preview",
    "file_search",
    "computer_use_preview",
    "code_interpreter",
    "image_generation",
    "mcp",
    "local_shell",
    "shell",
    "apply_patch",
    # features
    "functions",
    "audio",
    "background",
)

_GOOGLE = (
    # a content's fields and roles
    "role",
    "parts",
    "user",
    "model",
    "tool",
    "system",
    # a part's fields
    "inlineData",
    "inline_data",
    "fileData",
    "file_data",
    "functionCall",
    "function_call",
    "functionResponse",
    "function_response",
    "executableCode",
    "executable_code",
    "codeExecutionResult",
    "code_execution_result",
    "thought",
    "thoughtSignature",
    "thought_signature",
    "videoMetadata",
    "video_metadata",
    "mediaResolution",
    "media_resolution",
    "toolCall",
    "tool_call",
    "toolResponse",
    "tool_response",
    "partMetadata",
    "part_metadata",
    # a request's fields
    "systemInstruction",
    "system_instruction",
    "generationConfig",
    "generation_config",
    "toolConfig",
    "tool_config",
    "cachedContent",
    "cached_content",
    "responseFormat",
    "responseSchema",
    "responseJsonSchema",
    # tools
    "functionDeclarations",
    "function_declarations",
    "googleSearch",
    "google_search",
    "googleSearchRetrieval",
    "google_search_retrieval",
    "codeExecution",
    "code_execution",
    "urlContext",
    "url_context",
    "computerUse",
    "computer_use",
    "googleMaps",
    "google_maps",
    "retrieval",
    "fileSearch",
    "enterpriseWebSearch",
    "enterprise_web_search",
)

DETAILS: Final[frozenset[str]] = frozenset(
    (*_SERVER, *_PROVIDERS, *_ANTHROPIC, *_OPENAI, *_GOOGLE)
)
"""Every word a detail may be: the names the providers' APIs give their own kinds of content, fields, tools and features, and the providers' names. All of it is written here and none of it is read from a request or a reply."""


def known(value: object) -> Detail:
    """A value as a detail: itself where it is a word of `DETAILS`, and otherwise `UNKNOWN`.

    A request or a reply may put any text where the name of a kind or a field goes, a credential among it. Only a name this module already holds is given back, so nothing read from one can reach a client, the record log or the health UI as a detail.

    Args:
        value: What was read, of any type.
    """
    if isinstance(value, str) and value in DETAILS:
        return Detail(value)
    return UNKNOWN


class Unread(NamedTuple):
    """Why a request or a reply couldn't be read, with nothing it said."""

    code: UnreadableCode
    detail: Detail | None = None

    def __str__(self) -> str:
        """As a client is told it: the code, and the detail after a colon where there is one."""
        return self.code if self.detail is None else f"{self.code}: {self.detail}"


class UnreadableError(Exception):
    """A request or reply couldn't be read into Inspect's types, so it can't be judged.

    Its message is for the server's own log and may quote what was read. Its `code` and `detail` never do, and are what the client, the record log and the health UI are told.
    """

    def __init__(
        self, message: str, *, code: UnreadableCode, detail: Detail | None = None
    ) -> None:
        """Say why it couldn't be read.

        Args:
            message: Why, for the server's log.
            code: Why, as one of the codes.
            detail: What the code is about, from `known`, where there is something safe to say.
        """
        super().__init__(message)
        # checked again here, so that no caller's own words reach a client
        self.code: UnreadableCode = code if code in UNREADABLE_CODES else "malformed"
        # checked again here, whatever a caller passed in place of a `Detail`
        self.detail: Detail | None = None if detail is None else known(detail)

    @property
    def unread(self) -> Unread:
        """Its code and detail."""
        return Unread(self.code, self.detail)


class TooLargeError(UnreadableError):
    """A reply was larger than the sidecar holds, so it wasn't read. Its message says so and quotes nothing of the reply, so the client may be told it."""

    def __init__(self, message: str) -> None:
        """Say that it was too large.

        Args:
            message: How large a reply the server holds, for the client.
        """
        super().__init__(message, code="reply_too_large")
