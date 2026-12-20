"""A guardrail for the LiteLLM proxy that calls a remote Inspect Sentinel endpoint over HTTPS.

LiteLLM's `guardrails` setting names the class as `inspect_sentinel_litellm.LiteLLMGuardrail`. LiteLLM creates one at startup. It then calls the guardrail with each model request before the request goes to a provider, and with the provider's reply before any of the reply goes to the caller. The guardrail sends each to the sidecar as a JSON-RPC 2.0 call, `judge_request` or `judge_reply`, and carries out the result: pass, replace or refuse. It sends a streamed reply to the sidecar as the reply arrives, as a reply stream, and sends the caller what the sidecar releases. When a request ends in an error, there is no reply to judge, so the guardrail sends the sidecar the error as a `judge_reply`, and the sidecar stops waiting for a reply. When the caller disconnects before a reply arrives, the guardrail tells the sidecar that no reply will come. Inspect Sentinel does not run in LiteLLM: only this guardrail does, and the sentinels run in the sidecar it calls.

The class runs inside LiteLLM's process, so this package stands alone: it imports nothing from `inspect_sentinel`, and needs only LiteLLM and what LiteLLM's proxy has. The calls it makes and the results it reads are described by `proxy_endpoint.schema.json` in `inspect_sentinel`'s sidecar.

It is set in LiteLLM's config, beside `guardrail`, `mode` and `default_on`:

- `api_base`: the sidecar's address for proxies, as `https://<sentinel host>:<port>`. Required.
- `unreachable_fallback`: `fail_closed` refuses a call when the sidecar gives no usable answer, and `fail_open` lets it through. `fail_closed` unless set, which is LiteLLM's own default.
- `timeout`: how many seconds the sidecar may take to answer, counted for a streamed reply from when the sidecar has the whole of it, and only while the guardrail is waiting for the sidecar rather than for its caller to read. No limit unless set, because a sentinel may ask a person.
- `sentinel_headers`: request headers the sentinel is shown besides Inspect's own, as a list of names, or prefixes ending in `*`. None unless set. `sidecar_headers`, its name before 0.5.0, is still read for one release, with a warning.
- `max_reply_bytes`: the largest reply that is held to be judged. 32 MiB unless set.
- `pass_unjudged`: the LiteLLM call types the guardrail doesn't judge that are let through unjudged, as a list of names, such as `aembedding`. None unless set, so a call of any type the guardrail doesn't judge is refused.

With `default_on`, the guardrail runs on every request LiteLLM shows it, and no request, key or team opts out: it judges the kinds of call it judges, and refuses the rest, or passes those `pass_unjudged` names. Without `default_on`, which requests reach the class is LiteLLM's own choice: those of a request or key that names the guardrail.

LiteLLM shows the guardrail a request once, before it sends any attempt at a model, and the reply it sends the caller once, whichever model wrote it, so retries and fallbacks are one exchange. A guardrail switched on only for a model that a request reaches by a fallback is never shown the request, so it refuses that attempt. Entries that share a `guardrail_name` are copies of one guardrail to LiteLLM, which may run a request's hooks on different copies, or on every copy; a request is one exchange per name, judged by the first copy whose sidecar answers, and each reply goes to the copy that judged its request. Content LiteLLM adds to a request after the guardrail judged it can't be judged, so such a request is refused: context LiteLLM retrieves from a vector store, which it shows the guardrail through `async_pre_call_hook_on_messages`, and skills LiteLLM keeps itself, named by a `litellm_skill_` id in the request's `container`, which it adds among the pre-call hooks. A copy that differs from the first in anything but `api_base` is warned of.

The guardrail makes its own id for each exchange on a route it judges, since a caller can set LiteLLM's call id, and sends it to the sidecar as `id`. Before anything else, so that a request it refuses itself carries it too, it writes the id into LiteLLM's `spend_logs_metadata`, under `inspect_sentinel_id`, in place of any value the caller set there. What LiteLLM then logs is LiteLLM's: its logging callbacks and spend logs can lack the id, as for some refused calls, or carry a value the caller set. A call of a type it doesn't judge has no exchange and so no id, and the guardrail takes out a value the caller set where it writes one. A call of a type it judges has an id even when nothing judged it: one the guardrail refuses itself, such as for a missing record, and one let through under `fail_open` when the sidecar gave no usable answer. It also sends the sidecar LiteLLM's call id, as `proxy_call_id`, which a caller can also set. The sidecar's record log holds both. Its `id` helps find a call in LiteLLM's own logs where LiteLLM kept it, and is no proof there that the sentinel judged a call; `proxy_call_id` is not one to match on.

The guardrail also adds a route to LiteLLM's app, so that an Inspect eval reaches the sidecar's endpoint for evals at LiteLLM's own address. LiteLLM checks the caller's key, and the guardrail then passes everything under `/sentinel/` on to the sidecar. An eval also uses this route to fetch a reply that the sidecar held while a person decided: it sends the model call's request to `/sentinel/v1/judged-reply`, and the sidecar answers with the provider's reply and its headers. A streamed reply comes back as a stream.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import collections
import dataclasses
import importlib
import importlib.metadata
import inspect
import json
import logging
import posixpath
import re
import sys
import uuid
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from typing import TYPE_CHECKING, Any, cast

import aiohttp
import httpx
from fastapi import Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from litellm.exceptions import BadRequestError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.llms.litellm_proxy.skills.constants import (  # pyright: ignore[reportMissingTypeStubs]
    LITELLM_SKILL_ID_PREFIX,
)
from litellm.types.guardrails import (  # pyright: ignore[reportMissingTypeStubs]
    GuardrailEventHooks,
)
from litellm.types.utils import (  # pyright: ignore[reportMissingTypeStubs]
    all_litellm_params,
)
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.utils import (  # pyright: ignore[reportMissingTypeStubs]
        CallTypesLiteral,
    )

logger = logging.getLogger("inspect_sentinel_litellm")

_RESPONSES = "openai-responses"
# OpenAI's native compaction: a Responses request with a reply of its own
_COMPACT = "openai-responses-compact"
_CHAT = "openai-chat"
# Gemini's `generateContent` and `streamGenerateContent`, which take the same
# body: the route alone says whether the reply is a stream
_GEMINI = "google-generate-content"
_GEMINI_STREAM = "google-stream-generate-content"
_GEMINI_FORMATS = frozenset({_GEMINI, _GEMINI_STREAM})
# LiteLLM's name for the route a request came in on, and what a body on that
# route is written in whichever provider serves the model: whose API, and which.
# These are the call types the guardrail judges. A call of any other type is
# refused unless `pass_unjudged` names it, since LiteLLM would send it to a
# provider with nothing judged.
_APIS: dict[str, tuple[str, str]] = {
    "anthropic_messages": ("anthropic", "anthropic-messages"),
    "acompletion": ("openai", "openai-chat"),
    "completion": ("openai", "openai-chat"),
    "aresponses": ("openai", _RESPONSES),
    "responses": ("openai", _RESPONSES),
    "acompact_responses": ("openai", _COMPACT),
    "compact_responses": ("openai", _COMPACT),
    "agenerate_content": ("google", _GEMINI),
    "generate_content": ("google", _GEMINI),
    "agenerate_content_stream": ("google", _GEMINI_STREAM),
    "generate_content_stream": ("google", _GEMINI_STREAM),
}
# The fields LiteLLM's Google routes add to a request: the model named in the
# path, and on the stream route `stream` and LiteLLM's own flags for writing
# the stream, which start with `_litellm_`. None of them is Gemini's, so the
# sidecar is shown none, and a replaced request keeps them as they were.
_GEMINI_ROUTE_FIELDS = frozenset({"model", "stream"})
_LITELLM_FLAG = "_litellm_"
# LiteLLM's name for a request on one of its passthrough routes, which forward
# any path to a provider. LiteLLM shows a guardrail the request but never the
# reply on its own passthrough routes, so a model turn on them can't be judged.
_PASSTHROUGH = "pass_through_endpoint"
# A path that asks Google for a model's reply, as LiteLLM's passthrough routes
# to Gemini and to Vertex AI forward it. Each is a path of Google's API
# discovery documents (generativelanguage v1 and v1beta, aiplatform v1 and
# v1beta1) or of its Gemini API documentation, and every path of theirs that
# ends as one of these does is a request that generates. Matched in any case,
# since refusing a path Google doesn't serve costs nothing.
_GEMINI_GENERATION = re.compile(
    r"""(?:
    # Gemini's own methods that write a reply, one at a time or as a batch.
    # The method is what asks, on whatever it is called: a model (`models/...`,
    # or `publishers/google/models/...` on Vertex AI), a tuned model
    # (`tunedModels/...`), or a Vertex AI endpoint a tuned model is deployed
    # on (`endpoints/...`). google-genai sends each as `{model}:generateContent`.
    :(?:generateContent|streamGenerateContent|batchGenerateContent)
    # the Gemini API's older methods that write a reply
    | :(?:generateAnswer|generateText)
    # the Interactions API: `interactions` on the Gemini API, and on Vertex AI
    # `interactions:create`, `interactions:createStream` and `interactionsHttp`
    | /interactions(?::create|:createStream)?
    | /interactionsHttp
    # The OpenAI-compatible paths, which serve Gemini and other models:
    # `openai/chat/completions` on the Gemini API, and on Vertex AI
    # `endpoints/{endpoint}/chat/completions`, `endpoints/openapi/completions`
    # and `responses`, and `publishers/{publisher}/v1/responses` and its
    # `compact`.
    | /(?:chat/)?completions
    | /responses(?:/compact)?
    # the Live API's websocket, which LiteLLM serves at `/vertex_ai/live`
    | \A/live
    )\Z""",
    re.IGNORECASE | re.VERBOSE,
)
# each passthrough route to Gemini, by the start of the path LiteLLM is called on
_GEMINI_PASSTHROUGH_ROUTES = ("/gemini/", "/vertex_ai/", "/vertex-ai/")
# the headers an Inspect eval puts on a model request: which sample it is for,
# and an id for the request. The sidecar is always shown them, unread, and the
# provider never is.
_INSPECT_HEADERS = frozenset({"x-inspect-context", "x-irid"})
# the headers a provider's SDK says how long it waits in, and how often it has
# tried. The sidecar is always handed them, apart from the headers it shows
# its sentinel, so that it judges a call for no longer than its caller waits.
_SDK_HEADERS = (
    "x-stainless-timeout",
    "x-stainless-read-timeout",
    "x-stainless-retry-count",
)
# never shown to the sidecar, whatever is listed. LiteLLM leaves the caller's
# own key out of the headers it keeps, but not a provider's key that a caller
# sent along.
_CREDENTIALS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "x-litellm-api-key",
    }
)
# Where the guardrails keep the exchanges they opened for a request: one
# `_Exchanges`, a Python object, in LiteLLM's own record of the request. The
# record lasts as long as the request, survives a provider's error and the
# router's retries and fallbacks, is the same object at every proxy-level hook
# of the request, and is never sent to a provider. A request body or websocket
# frame is JSON, so it can't hold a `_Exchanges`: one found there was put there
# by a guardrail in this process.
_KEPT = "inspect_sentinel"
# the key, in LiteLLM's `spend_logs_metadata`, of the guardrail's own id for
# the exchange, which reaches LiteLLM's logging callbacks and spend logs
_SPEND_LOGS_ID = "inspect_sentinel_id"
# the prefix LiteLLM adds to the name of each header a provider sent, where it
# stores those headers with a reply
_PROVIDER_HEADER_PREFIX = "llm_provider-"
# The reply headers the guardrail never shows the sidecar: a credential that a
# provider echoes or sets, and `content-type`. The guardrail sends the content
# type separately, as `content_type`. It describes the reply as LiteLLM wrote
# it, which may differ from how the provider sent it.
_REPLY_HEADERS_NOT_SHOWN = _CREDENTIALS | {"set-cookie", "content-type"}
_MAX_REPLY_BYTES = 32 * 1024 * 1024
# where the sidecar serves the methods this calls, and the version of them
_PATH = "/proxy/v1"
# a call to `next_release` waits up to 20 seconds for output, and is given as
# long again to answer
_POLL_TIMEOUT = aiohttp.ClientTimeout(total=40)
# a call to `reply_chunk` waits while the caller is slow to read what the
# sidecar has released, which says nothing of how long the sidecar takes
_CHUNK_TIMEOUT = aiohttp.ClientTimeout()
# How long the guardrail waits for a stream's first chunk before it begins the
# reply stream without it, in seconds. Waiting has two benefits: LiteLLM has
# the provider's headers by then, and an error at the first read can be sent
# to the sidecar with no reply stream to end. But a sidecar that releases
# replies early sends the caller keepalives only once the reply stream has
# begun. So the wait is short compared with the 15 seconds a sidecar leaves
# between keepalives by default. The guardrail is not told that interval.
_FIRST_CHUNK_WAIT = 5.0
# How long the sidecar may take to answer each call that tells it no reply will
# come. The limit is short because the sidecar judges nothing in these calls,
# and the caller's cancellation waits until they return.
_NO_REPLY_TIMEOUT = aiohttp.ClientTimeout(total=10)
# The status LiteLLM gives a call it cancelled because its caller disconnected,
# where its `cancel_on_disconnect` setting is on. No provider sent it.
_CALLER_DISCONNECTED_STATUS = 499
# how much a reply stream reads ahead of what it has handed to the sidecar
_PENDING_BYTES = 1024 * 1024
# the size a chunk this can't write counts as, for what is kept of it
_UNSIZED = 1024
# what an eval reaches through LiteLLM: everything under it is the sidecar's
# endpoint for evals. `_EVAL_PATHS` lists the paths an eval calls, and the
# guardrail tells LiteLLM that a key for its OpenAI routes may call them.
_EVAL_PREFIX = "/sentinel"
_EVAL_PATHS = ("/sentinel/info", "/sentinel/v1", "/sentinel/v1/judged-reply")
# The headers of the sidecar's answer that the guardrail never passes on to an
# eval: those that describe a single hop, and those that each hop's server
# writes for itself.
_SINGLE_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "date",
        "server",
    }
)
# one segment of a path under it that is passed on: never `.` or `..`
_SEGMENT = re.compile(r"(?!\.{1,2}$)[A-Za-z0-9._~-]+")
# a request's fields that carry a credential or say where a call goes, which
# the sidecar is never shown, besides every field LiteLLM keeps for itself
_NOT_SHOWN = frozenset(
    {
        "api_key",
        "api_base",
        "base_url",
        "api_version",
        "organization",
        "headers",
        "extra_headers",
        "client_secret",
        "azure_ad_token",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "vertex_credentials",
    }
)
_JSON = "application/json"

_NO_TIMEOUT = aiohttp.ClientTimeout(total=None)
"""No limit, for a call the sidecar's endpoint for evals bounds itself."""
_LINE_END = re.compile(r"\r\n|\r|\n")
_STREAM = "text/event-stream"
_TEXT = "text/plain"
# A request's own fields that LiteLLM rewrites the request from after this
# guardrail has run, so that the provider would be sent what the sidecar
# never judged. The provider's SDK merges `extra_body` over the request's
# other fields. LiteLLM's `completion()` inserts the continue messages, loads a
# stored prompt for the prompt fields, adds `litellm_system_prompt`, writes a
# custom prompt template from the template fields, and folds the system
# message into a user message when told the model has none. A client that
# calls through a provider's SDK sends none of them: the SDK merges its own
# `extra_body` before sending. Kept by hand from the LiteLLM versions CI
# tests: see `LITELLM` in the Makefile.
_REWRITTEN_FROM = frozenset(
    {
        "extra_body",
        "ensure_alternating_roles",
        "user_continue_message",
        "assistant_continue_message",
        "prompt_id",
        "prompt_variables",
        "prompt_label",
        "prompt_version",
        "prompt_environment",
        "langfuse_prompt_version",
        "litellm_system_prompt",
        "roles",
        "initial_prompt_value",
        "final_prompt_value",
        "bos_token",
        "eos_token",
        "custom_prompt_dict",
        "supports_system_message",
    }
)
# The same on LiteLLM's Google routes, where LiteLLM takes the request's
# generation settings from `config`, in place of Gemini's own
# `generationConfig`, which is what the sidecar reads. Any `config` but null
# counts, an empty one too: LiteLLM 1.105.0 and 1.108.33 send Gemini no
# settings for `"config": {}`, so a `maxOutputTokens` the sidecar judged is
# gone, where 1.113.6 and 1.114.1 fall back to `generationConfig`.
_GEMINI_CONFIG = "config"
# Gemini's name for each status of an error, as google-genai reads it; any
# other client error fails a precondition, and any other server error is
# internal
_GOOGLE_STATUSES = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    409: "ABORTED",
    429: "RESOURCE_EXHAUSTED",
    499: "CANCELLED",
    500: "INTERNAL",
    501: "UNIMPLEMENTED",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}
# the code a failed Responses stream gives for each status of a refusal, as
# LiteLLM's own failed event gives them; any other client error is an
# invalid request, and only a server error is one a client tries again
_ERROR_CODES = {
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    408: "request_timeout",
    429: "rate_limit_exceeded",
}


_GEMINI_PASSTHROUGH_REFUSED = (
    "LiteLLM never shows a guardrail the reply on its Gemini and Vertex AI "
    "passthrough routes, so a model request on them can't be judged, and is "
    "refused. Send it to a route the sentinel judges: LiteLLM's own Gemini "
    "route, /v1beta/models/<model>:generateContent or :streamGenerateContent, "
    "or its /chat/completions or /responses route."
)
# The refusal of an attempt at a model that LiteLLM serves on a Gemini route
# by writing the request again in another provider's API, after the sidecar
# judged it. What it writes is not what was judged: of a request as
# google-genai sends it, LiteLLM 1.105.0 and 1.113.6 leave out the parameters
# of each tool, the searches Gemini ran, and which functions are allowed, and
# 1.105.0 the images and files too (measured through LiteLLM's own app, with a
# stand-in OpenAI provider).
_GEMINI_REWRITTEN = (
    "LiteLLM serves this model on its Gemini route by writing the request "
    "again for another provider, after the sentinel judged it, and what it "
    "writes is not what was judged: it can leave out a tool's parameters, "
    "images and files. So the call is refused. Send it on the route for the "
    "model's own API, such as /chat/completions, or serve LiteLLM's Gemini "
    "routes with a Gemini model."
)
_GATEWAY_TOOLS = (
    "A request with an MCP tool that LiteLLM's MCP gateway would run can't be "
    "judged, so it is refused."
)

# the refusal of content LiteLLM adds to a request after the sidecar was shown
# it, such as context retrieved from a vector store
_ADDED_AFTER = (
    "Content LiteLLM adds to a request after the sentinel judged it, such as "
    "context retrieved from a vector store, can't be judged, so the request is "
    "refused."
)

# the refusal of a request that names skills LiteLLM keeps and adds to it
_KEPT_SKILLS = (
    "Skills LiteLLM keeps and adds to a request can't be judged, so the request "
    "is refused."
)

# the refusal of a call of a judged kind that LiteLLM kept no record of
_NO_RECORD = (
    "A request with no record of it kept by LiteLLM's own handling of requests "
    "can't be judged, so it is refused."
)


# the refusal of an attempt at a model that LiteLLM shows the guardrail only
# as it sends the attempt, as on a fallback
def _not_shown(kind: str) -> str:
    # LiteLLM applies a guardrail switched on only for a model as it sends an
    # attempt to that model, without showing it the request first: so on a
    # fallback, and on some routes for every call. The refusal can't tell
    # which, so it says what works for both.
    return (
        f"The sentinel is switched on for the model this `{kind}` call was sent "
        "to, but it was never shown the request, so the call is refused. LiteLLM "
        "applies a guardrail switched on only for a model as it sends the call to "
        "that model, as on a fallback and on the image generation, moderation, "
        "speech and rerank routes. Switch the sentinel on for the whole proxy "
        "(`default_on`), for the key or team, or by the request."
    )


def _json(value: object) -> bool:
    # what a request's own fields can hold, since a request is JSON
    return value is None or isinstance(value, (dict, list, str, int, float, bool))


def _containers(data: dict[str, Any]) -> list[object]:
    # the request's `container`, and the one in LiteLLM's record of what the
    # caller sent. LiteLLM's skills hook takes the field out of the request
    # once it has added the skills, which a guardrail LiteLLM registered
    # after the hook, as on a reload of its guardrails, runs after.
    kept: object = data.get("proxy_server_request")
    sent = cast("dict[str, Any]", kept).get("body") if isinstance(kept, dict) else None
    return [
        data.get("container"),
        cast("dict[str, Any]", sent).get("container")
        if isinstance(sent, dict)
        else None,
    ]


def _keeps_skills(container: object) -> bool:
    # whether the request names a skill LiteLLM keeps itself, by LiteLLM's own
    # prefix for their ids, which LiteLLM's skills hook adds to the request
    # among the pre-call hooks. A provider's own skills go to it as they are.
    if not isinstance(container, dict):
        return False
    skills = cast("dict[str, Any]", container).get("skills")
    return isinstance(skills, list) and any(
        isinstance(skill, dict)
        and isinstance(id := cast("dict[str, Any]", skill).get("skill_id"), str)
        and id.startswith(LITELLM_SKILL_ID_PREFIX)
        for skill in cast("list[Any]", skills)
    )


def _gateway_runs(tools: object) -> bool:
    # whether LiteLLM's MCP gateway would take the request's MCP tools, by
    # the test LiteLLM itself makes before handing them to it, on every route
    if not isinstance(tools, list) or not tools:
        return False
    listed = cast("list[Any]", tools)
    try:
        module = importlib.import_module(
            "litellm.responses.mcp.litellm_proxy_mcp_handler"
        )
        claims: Any = module.LiteLLM_Proxy_MCP_Handler._should_use_litellm_mcp_gateway
    except (ImportError, AttributeError):
        # a LiteLLM that doesn't make the test might hand any MCP tool to it
        for tool in listed:
            if (
                isinstance(tool, dict)
                and cast("dict[str, Any]", tool).get("type") == "mcp"
            ):
                return True
        return False
    return bool(claims(tools=listed))


def _litellm_rewrites(sent: dict[str, Any]) -> bool:
    # Whether LiteLLM would write a Gemini request again in another API for
    # the model of an attempt, by the test LiteLLM itself makes before it
    # sends one: whether it has a handler of Gemini's API for the model and
    # its provider. False where that can't be told: where the attempt names
    # no provider, LiteLLM's test can't be asked, or the provider is a handler
    # of the operator's own, which later releases may hand the request as it
    # is. The attempt LiteLLM then makes in another API is refused instead.
    provider, model = sent.get("custom_llm_provider"), sent.get("model")
    if not isinstance(provider, str) or not isinstance(model, str):
        return False
    try:
        litellm: Any = importlib.import_module("litellm")
        test: Any = importlib.import_module(
            "litellm.utils"
        ).ProviderConfigManager.get_provider_google_genai_generate_content_config
        if any(
            item.get("provider") == provider for item in litellm.custom_provider_map
        ):
            return False
        asked: dict[str, Any] = {
            "model": model.removeprefix(f"{provider}/"),
            "provider": litellm.LlmProviders(provider),
        }
    except (ImportError, AttributeError, ValueError):
        return False
    if "litellm_params" in inspect.signature(test).parameters:
        # what later releases tell a Gemini model on Vertex AI by
        asked["litellm_params"] = {
            name: sent.get(name) for name in ("base_model", "api_base")
        }
    return test(**asked) is None


def _refuse_gemini_passthrough_generation(route: object) -> None:
    # `route` is the path LiteLLM was called on, which LiteLLM sets on the
    # caller's key. A passthrough route forwards the rest of the path as
    # LiteLLM's route reads it: the path of it as a URL, with `..` and `.`
    # resolved and a doubled `/` joined. A path that asks for no model's reply
    # is not refused here: it is a passthrough call like any other, refused
    # unless `pass_unjudged` names its call type.
    if not isinstance(route, str):
        return
    for prefix in _GEMINI_PASSTHROUGH_ROUTES:
        if not route.startswith(prefix):
            continue
        forwarded = posixpath.normpath(
            "/" + httpx.URL(route[len(prefix) :]).path.lstrip("/")
        )
        if _GEMINI_GENERATION.search(forwarded):
            # Refused whatever `unreachable_fallback` says, since nothing
            # could judge the reply.
            raise HTTPException(400, _GEMINI_PASSTHROUGH_REFUSED)
        return


class _Written(BaseModel):
    """An event as the sidecar wrote it, every field kept.

    Every LiteLLM version writes an object for the caller as `data:` and its JSON, while bytes are passed on as they are only by later versions. LiteLLM's own classes are not used, since it writes some of them without a field the class doesn't have.
    """

    model_config = ConfigDict(extra="allow")


class SidecarError(Exception):
    """The sidecar could not be asked, or its answer could not be read or carried out."""


class SettingsError(RuntimeError):
    """A setting of the guardrail's makes no sense.

    Not a `ValueError` or `TypeError`: LiteLLM's loader logs either of those from a guardrail and starts the proxy without the guardrail. It lets this one through, so LiteLLM doesn't start.
    """


@dataclasses.dataclass(eq=False)
class _Entry:
    """One exchange a guardrail opened with its sidecar for a request."""

    # the guardrail that asked its sidecar about the request, and so judges
    # the reply with its own settings and sidecar
    owner: LiteLLMGuardrail
    # its `guardrail_name`: LiteLLM may run a reply hook on another entry of
    # the same name than the one it ran the pre-call hook on
    name: str | None
    # what the sidecar was told of the request
    told: dict[str, Any]
    # how the sidecar will release the reply, `whole` or `early`, from its
    # answer to `judge_request`; None from an older sidecar, which holds
    # each reply whole
    release: object
    # the guardrail whose reply hooks took the exchange, so that each
    # exchange is taken by one guardrail's hooks
    claimed_by: LiteLLMGuardrail | None = None
    # the reply was handed over as a stream; the request's own `stream`
    # field is the caller's, and LiteLLM streams only for `True`
    streamed: bool = False
    # the sidecar has been shown how the request ended, with a reply or an
    # error, so that it is shown only once: LiteLLM calls the failure hook
    # for a refused reply as well as for a provider's error
    replied: bool = False


class _Exchanges:
    """The exchanges the guardrails opened for one request, kept in LiteLLM's record of it."""

    def __init__(self) -> None:
        self.entries: list[_Entry] = []
        # the guardrails whose pre-call hook let the request through, judged
        # or not, so that the hook LiteLLM runs as it sends each attempt to a
        # model can tell a request the guardrail was shown from one it wasn't
        self.passed: list[LiteLLMGuardrail] = []
        # the guardrails whose sidecar answered about the request. Some
        # LiteLLM releases run every entry of a `guardrail_name`, and the
        # request is judged once for the name; one whose sidecar gave no
        # answer is in `passed` alone, so the next entry asks its own.
        self.answered: list[LiteLLMGuardrail] = []


# the settings of the first guardrail made with each `guardrail_name`, which
# LiteLLM treats as copies of one guardrail. A later one whose settings differ
# but for `api_base` is warned of, and runs as it is set.
_SETTINGS_BY_NAME: dict[str, dict[str, Any]] = {}


class LiteLLMGuardrail(CustomGuardrail):
    """Puts each of LiteLLM's model requests and replies to a sentinel sidecar.

    The requests it reads are those to LiteLLM's `/v1/messages`, `/chat/completions`, `/responses` and `/responses/compact` routes, and to its Gemini routes. A model request on LiteLLM's passthrough routes to Gemini and Vertex AI is refused, since LiteLLM never shows a guardrail its reply, even when `pass_unjudged` names `pass_through_endpoint`. A call of any other LiteLLM call type is refused, unless `pass_unjudged` names its type, and then it goes on unread.

    A sentinel that is on by default, with LiteLLM's `default_on`, runs on every request LiteLLM shows it, and no request, key or team opts out. It judges the kinds of call above, and refuses the rest, or passes those `pass_unjudged` names. One that is not on by default is shown the requests LiteLLM chooses, those of a request or key that names it.

    Args:
        api_base: The sidecar's address for proxies. The path of the methods this calls is added to it.
        unreachable_fallback: `fail_closed` refuses a call when the sidecar gives no usable answer, and `fail_open` lets it through.
        timeout: How many seconds the sidecar may take to answer, counted for a streamed reply from when the sidecar has the whole of it, and only while the guardrail is waiting for the sidecar rather than for its caller to read. No limit when None.
        sentinel_headers: Request headers the sentinel is shown besides Inspect's own, as names, or prefixes ending in `*`. A comma-separated string is read as a list.
        sidecar_headers: The old name of `sentinel_headers`, read for one release, with a warning.
        max_reply_bytes: The largest reply that is held to be judged.
        pass_unjudged: The LiteLLM call types the guardrail doesn't judge that are let through unjudged, as names, such as `aembedding`. A comma-separated string is read as a list. A call of any other type the guardrail doesn't judge is refused.
        **kwargs: LiteLLM's own settings for a guardrail, which it passes to every one.

    Raises:
        SettingsError: A setting makes no sense, which stops LiteLLM starting.
    """

    def __init__(
        self,
        *,
        api_base: str | None = None,
        unreachable_fallback: str = "fail_closed",
        timeout: float | None = None,
        sentinel_headers: str | list[str] | tuple[str, ...] | None = None,
        sidecar_headers: str | list[str] | tuple[str, ...] | None = None,
        max_reply_bytes: int = _MAX_REPLY_BYTES,
        pass_unjudged: str | list[str] | tuple[str, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(api_base, str) or not api_base:
            raise SettingsError("api_base must say where the sentinel server listens.")
        # compared, not hashed, so a value of any kind is refused here
        if unreachable_fallback not in ("fail_closed", "fail_open"):
            raise SettingsError(
                f"unreachable_fallback is 'fail_closed' or 'fail_open', not {unreachable_fallback!r}."
            )
        if timeout is not None and not _positive(timeout, float):
            raise SettingsError(
                f"timeout is a number of seconds above 0, not {timeout!r}."
            )
        if not _positive(max_reply_bytes, int):
            raise SettingsError(
                f"max_reply_bytes is a whole number of bytes above 0, not {max_reply_bytes!r}."
            )
        # a sentinel judges tool calls in a reply, so one that is shown only
        # requests would look installed and decide nothing. A mode by tag is
        # refused: which hooks run would then turn on each request's tags.
        mode = kwargs.get("event_hook")
        if isinstance(mode, str):
            modes: list[Any] = [mode]
        elif isinstance(mode, (list, tuple)):
            modes = list(cast("Iterable[Any]", mode))
        else:
            raise SettingsError(
                "mode must be a list naming both pre_call and post_call, not a mode by tag."
            )
        if not {"pre_call", "post_call"} <= {
            str(getattr(m, "value", m)) for m in modes
        }:
            raise SettingsError("mode must list both pre_call and post_call.")
        self._base = api_base.rstrip("/")
        self._url = self._base + _PATH
        self._let_through = unreachable_fallback == "fail_open"
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        key = "sentinel_headers"
        if sidecar_headers is not None:
            if sentinel_headers is not None:
                raise SettingsError(
                    "sidecar_headers is the deprecated name of sentinel_headers: give only sentinel_headers."
                )
            logger.warning(
                "sidecar_headers is deprecated, and will be removed in a later release: use sentinel_headers."
            )
            key, sentinel_headers = "sidecar_headers", sidecar_headers
        self._shown_headers = _listed(sentinel_headers, key)
        self._max_reply_bytes = max_reply_bytes
        self._pass_unjudged = _call_types(pass_unjudged)
        # the setting lets through what the guardrail can't judge, and is no
        # way to stop it judging what it can
        judged = sorted(self._pass_unjudged & _APIS.keys())
        if judged:
            raise SettingsError(
                f"pass_unjudged may not list {judged[0]!r}, which is a call type the sentinel judges."
            )
        # made on first use, when LiteLLM's event loop is running
        self._session: aiohttp.ClientSession | None = None
        super().__init__(**kwargs)  # pyright: ignore[reportUnknownMemberType]
        name = getattr(self, "guardrail_name", None)
        self._name: str | None = name if isinstance(name, str) and name else None
        if self._name is not None:
            _warn_of_differing_copies(
                self._name,
                {
                    "unreachable_fallback": unreachable_fallback,
                    "timeout": timeout,
                    "sentinel_headers": self._shown_headers,
                    "max_reply_bytes": max_reply_bytes,
                    "pass_unjudged": sorted(self._pass_unjudged),
                }
                | {k: v for k, v in kwargs.items() if k != "guardrail_name"},
            )
        # LiteLLM's proxy makes its guardrails once its app exists. Anywhere
        # else, such as a test that makes the class, there is no app to add to.
        if "litellm.proxy.proxy_server" in sys.modules:
            self.serve_eval_routes()

    def get_disable_global_guardrail(self, data: Mapping[str, object]) -> bool:
        """Answer LiteLLM that the request doesn't turn the sentinel off. A sentinel that is on by default runs on every request LiteLLM shows it, and no request, key or team opts out."""
        return False

    def get_opted_out_global_guardrails_from_metadata(
        self, data: Mapping[str, object]
    ) -> list[str]:
        """Answer LiteLLM that no key or team has opted out of the sentinel, as no request, key or team opts out of one that is on by default."""
        return []

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, Any],
        call_type: CallTypesLiteral,
    ) -> dict[str, Any]:
        """Put a request to the sidecar. LiteLLM sends on `data`, which is changed in place when the sidecar replaces the request.

        Raises:
            HTTPException: The request is refused, by the sidecar, because its call type is one the guardrail doesn't judge and `pass_unjudged` doesn't name, because it asks Google for a model's reply on one of LiteLLM's passthrough routes to Gemini or Vertex AI, because LiteLLM kept no record of the request as the caller sent it, because it sets a field LiteLLM rewrites it from, such as `extra_body`, or because it has an MCP tool that LiteLLM's MCP gateway would run, or because it names a skill LiteLLM keeps and would add to it, or the sidecar gave no usable answer and `unreachable_fallback` is `fail_closed`. LiteLLM answers the caller with it in the error format of the route.
        """
        _withhold_inspect_headers(data)
        if call_type == _PASSTHROUGH:
            # LiteLLM never shows a guardrail the reply on a passthrough route,
            # so a request for a model's reply on one to Gemini or Vertex AI is
            # refused even when `pass_unjudged`
            # lets the rest of the route's traffic through
            _refuse_gemini_passthrough_generation(
                getattr(user_api_key_dict, "request_route", None)
            )
        kept_already = _exchanges(data)
        if kept_already is not None and any(
            self._same_name(g) for g in kept_already.answered
        ):
            # The sidecar of a guardrail of this name already answered about
            # this request. Some LiteLLM releases run every entry of one
            # `guardrail_name`, others one of them; either way the request is
            # judged once for the name. One whose sidecar gave no answer isn't
            # counted, so the next entry asks its own.
            return data
        api = _APIS.get(call_type)
        if api is None:
            # A call of a type not judged has no exchange and so no id: the
            # guardrail gives it none, and takes out one the caller set where
            # it writes one. LiteLLM's logs can still show a caller's value.
            _note_in_spend_logs(data, None)
            if call_type in self._pass_unjudged:
                # marked let through, so the hook LiteLLM runs as it sends the
                # call to a model knows it, whatever LiteLLM names it there
                exchanges = _exchanges(data, make=True)
                if exchanges is not None:
                    exchanges.passed.append(self)
                return data
            # LiteLLM would send the call to a provider with nothing judged.
            # Refused whatever `unreachable_fallback` says, since the sidecar
            # is never asked about it.
            raise HTTPException(
                400,
                f"A call of type `{call_type}` isn't one the sentinel judges, so it is refused. To let such calls through unjudged, name `{call_type}` in the guardrail's `pass_unjudged` setting.",
            )
        # LiteLLM's own id for the call is the caller's to set, so two requests
        # in flight could share it. The guardrail's own goes into LiteLLM's
        # logs first, so that a request refused here carries it too, and never
        # a value the caller put there under its name.
        exchange = str(uuid.uuid4())
        _note_in_spend_logs(data, exchange)
        rewritten = sorted(
            # `False` counts, as `supports_system_message: false` is one
            name
            for name in _REWRITTEN_FROM
            if data.get(name) not in (None, "", {}, [])
        )
        if api[1] in _GEMINI_FORMATS and data.get(_GEMINI_CONFIG) is not None:
            rewritten = sorted([*rewritten, _GEMINI_CONFIG])
        if rewritten:
            # Refused whatever `unreachable_fallback` says, since nothing could
            # judge what the provider would be sent
            named = ", ".join(f"`{name}`" for name in rewritten)
            raise HTTPException(
                400, f"A request that sets {named} can't be judged, so it is refused."
            )
        if _gateway_runs(data.get("tools")):
            # LiteLLM's MCP gateway would run the model's calls to these tools
            # itself, and send the provider requests no guardrail is shown,
            # so the sidecar could judge neither. Refused whatever
            # `unreachable_fallback` says.
            raise HTTPException(400, _GATEWAY_TOOLS)
        if any(_keeps_skills(c) for c in _containers(data)):
            # LiteLLM would add the text of skills it keeps to the request
            # after the sidecar has judged it, and may add a tool it runs
            # itself. Refused whatever `unreachable_fallback` says.
            raise HTTPException(400, _KEPT_SKILLS)
        kept: object = data.get("proxy_server_request")
        if (
            not isinstance(kept, dict)
            or not isinstance(cast("dict[str, Any]", kept).get("body"), dict)
            or _json(data.get("litellm_logging_obj"))
        ):
            # The sidecar is shown the request as LiteLLM kept it from the
            # caller, and only the fields that record names. With no such
            # record there is nothing to show it. A record is LiteLLM's only
            # where LiteLLM's own handling of requests made it, in place of
            # any the caller sent; that handling also gives the request its
            # logging object, which no request can carry, being JSON. Some
            # calls LiteLLM shows a guardrail come another way, such as the
            # turns of a Responses websocket on some releases, whose fields
            # are the caller's, a record among them. Either way the call is
            # refused whatever `unreachable_fallback` says, as LiteLLM would
            # send it to a provider unjudged, or judged on what the caller
            # chose to show.
            raise HTTPException(400, _NO_RECORD)
        exchanges = _exchanges(data, make=True)
        if exchanges is None:
            # something other than a guardrail's `_Exchanges` is where they
            # are kept, which LiteLLM's own record never has
            raise HTTPException(400, _NO_RECORD)
        try:
            record = _record(data)
            sent = _body(data, record, api[1])
            shown, as_sent = _readable_request(api[1], sent)
            headers = _headers(record)
            told: dict[str, Any] = {
                "id": exchange,
                "provider": api[0],
                "format": api[1],
                "model": str(data.get("model") or ""),
                "user": getattr(user_api_key_dict, "user_id", None),
            }
            call_id = data.get("litellm_call_id")
            answer = await self._ask(
                "judge_request",
                told
                | {
                    "headers": {
                        name: value
                        for name, value in headers.items()
                        if self._shows(name)
                    },
                    "sdk_headers": {
                        name: headers[name] for name in _SDK_HEADERS if name in headers
                    },
                    "body": shown,
                }
                # what LiteLLM's own logs name the call by, for the sidecar's
                # record log; an older sidecar ignores it
                | ({"proxy_call_id": call_id} if isinstance(call_id, str) else {}),
            )
            if answer["action"] == "replace":
                _replace_request(data, sent, _restored(answer.get("body"), as_sent))
        except SidecarError:
            self._unanswered()
            exchanges.passed.append(self)
            return data
        exchanges.answered.append(self)
        exchanges.entries.append(_Entry(self, self._name, told, answer.get("release")))
        exchanges.passed.append(self)
        return data

    async def async_pre_call_hook_on_messages(
        self,
        request_data: Mapping[str, object],
        messages: Sequence[Any],
    ) -> tuple[Any, ...]:
        """Refuse messages LiteLLM adds to a request after the guardrail judged it, such as context retrieved from a vector store.

        LiteLLM calls this with each message it retrieves from a vector store the request names, after the pre-call hook has judged the request. The sidecar judges a request once, before it goes to a provider, so what LiteLLM adds can't be judged. LiteLLM's failure hook then tells the sidecar how the request ended.

        Raises:
            HTTPException: Always, whatever `unreachable_fallback` says.
        """
        raise HTTPException(400, _ADDED_AFTER)

    async def async_post_call_success_hook(
        self,
        data: dict[str, Any],
        user_api_key_dict: UserAPIKeyAuth,
        response: Any,
    ) -> Any:
        """Put a reply that was not streamed to the sidecar. LiteLLM sends the caller the reply returned, or the reply as it is for None.

        Raises:
            HTTPException: The reply is refused, or the sidecar gave no usable answer and `unreachable_fallback` is `fail_closed`.
        """
        entry = self._claim(data)
        if entry is None:
            return None
        return await entry.owner._judge_whole(data, response, entry)

    async def _judge_whole(
        self, data: dict[str, Any], response: Any, entry: _Entry
    ) -> Any:
        told = entry.told
        if entry.streamed:
            # LiteLLM 1.83 shows a streamed reply here too, put together once
            # it has gone out, where it can't be stopped. The stream was judged
            # as it went, and the sidecar has let go of its request.
            return None
        # Set before the guardrail asks the sidecar, because a refusal of the
        # reply is raised, and LiteLLM then calls the failure hook with it.
        entry.replied = True
        try:
            answer = await self._ask_about_reply(
                told, _JSON, _whole(response), _provider_headers(response, data)
            )
            if answer["action"] == "replace":
                return _replaced_whole(response, _replacement(answer))
        except SidecarError:
            self._unanswered()
        return None

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: Any,
        request_data: dict[str, Any],
    ) -> AsyncGenerator[Any, None]:
        """Hand a streamed reply to the sidecar as it arrives, and send on what the sidecar releases.

        The reply goes to the sidecar's reply stream as LiteLLM yields it, and what the sidecar releases is yielded as it is released: the whole reply once judged, or, where the sidecar releases replies early, the text and reasoning before the turn's first call as they arrive, and the rest once the turn is judged. LiteLLM sends the caller nothing, the status included, until this yields.

        The guardrail begins the reply stream once the stream's first chunk has arrived, because LiteLLM has the provider's headers only then, and LiteLLM calls some providers only at that first read. If the stream fails at that read, before the reply stream has begun, the failure hook sends the sidecar the error, as it does for a request that wasn't streamed. There is one case in which the guardrail doesn't wait for the first chunk. If the sidecar's answer to `judge_request` said that it releases the reply early, and the route can carry a keepalive, the guardrail waits only `_FIRST_CHUNK_WAIT` seconds. It then begins the reply stream without the first chunk, with the headers LiteLLM has by then, so that the sidecar's keepalives reach the caller while the provider is silent. If the stream then fails at its first read, the guardrail still sends the sidecar the provider's error, and raises it. LiteLLM answers with the error's own status if nothing has gone out, and writes the error into the stream if a keepalive has. On the Responses route, the event LiteLLM writes is one the OpenAI SDK doesn't raise on. So after a keepalive the guardrail ends the stream with a `response.failed` event of its own, whose error code follows the provider's status.

        If the caller disconnects while the guardrail waits for the first chunk, the guardrail tells the sidecar that no reply will come, so that the sidecar stops waiting for one.

        A reply refused while nothing has gone out is answered with an error event in place of the reply, which LiteLLM sends the caller as an error under the refusal's status. Once something has gone out, a refusal is an error event in the stream, which the provider's SDK raises on. Where the sidecar gives no usable answer, `unreachable_fallback` decides while nothing has gone out; after that, the reply ends with an error event, since what went out can't be matched to what LiteLLM yielded.
        """
        entry = self._claim(request_data)
        if entry is None:
            async for chunk in cast("AsyncIterator[Any]", response):
                yield chunk
            return
        judged = entry.owner._judge_stream(response, request_data, entry)
        try:
            async for chunk in judged:
                yield chunk
        finally:
            # so that its clean-up, such as telling the sidecar the caller
            # left, is done before this hook's own ends
            await judged.aclose()

    async def _judge_stream(
        self,
        response: Any,
        request_data: dict[str, Any],
        entry: _Entry,
    ) -> AsyncGenerator[Any, None]:
        told = entry.told
        chunks = cast("AsyncIterator[Any]", response)
        # before the stream is read, so that the failure hook leaves a stream
        # the reply stream reports itself
        entry.streamed = True
        # LiteLLM passes in something to iterate, which may not be an iterator
        # itself. A separate task reads its first chunk, so that the guardrail
        # can stop waiting before the chunk arrives.
        chunks = aiter(chunks)
        first = asyncio.ensure_future(_first_chunk(chunks))
        first.add_done_callback(_consume_exception)
        try:
            try:
                # The sidecar sends keepalives only for a reply it releases
                # early, which it said in its answer to `judge_request`, and
                # only some routes can carry a keepalive to the caller. In any
                # other case, beginning the reply stream without the first
                # chunk gains nothing, so the guardrail waits for the chunk
                # with no limit.
                keepalive_expected = (
                    entry.release == "early"
                    and _route_carries_keepalive(told["format"])
                )
                await asyncio.wait(
                    {first},
                    timeout=_FIRST_CHUNK_WAIT if keepalive_expected else None,
                )
            except asyncio.CancelledError:
                # The caller disconnected before the provider's first chunk,
                # and LiteLLM cancelled this wait. LiteLLM calls no hook for a
                # cancellation, so the guardrail tells the sidecar here that
                # no reply will come. Otherwise the sidecar would go on
                # waiting for one.
                first.cancel()
                await asyncio.wait({first})
                await self._report_no_reply_to_sidecar(told, _STREAM)
                raise
            if first.done():
                if first.cancelled():
                    # The read of the provider's stream was itself cancelled,
                    # so no reply will come in this case either.
                    await self._report_no_reply_to_sidecar(told, _STREAM)
                    raise asyncio.CancelledError
                failure = first.exception()
                if failure is not None:
                    # The provider's call failed before its stream began. For
                    # some providers, such as Gemini and Vertex, LiteLLM makes
                    # the call only at the stream's first read, so their
                    # errors arrive here. The guardrail has sent the sidecar
                    # nothing yet. LiteLLM calls the failure hook with the
                    # error, and that hook sends it to the sidecar as it does
                    # for a request that wasn't streamed. Clearing `streamed`
                    # lets the hook do so.
                    entry.streamed = False
                    raise failure
            # LiteLLM has the provider's headers only once it has made the
            # call, so a reply stream begun before the first chunk may have none.
            relay = _Relay(
                self,
                told,
                _whole_stream(first, chunks),
                _provider_headers(response, request_data),
            )
            try:
                async for chunk in relay.released():
                    yield chunk
            finally:
                await _run_shielded(relay.close())
        finally:
            if not first.done():
                # The read of the first chunk is still running, and nothing
                # else will end it.
                first.cancel()
                await _run_shielded(asyncio.wait({first}))

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, Any],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException | None:
        """Tell the sidecar that a request it let through ended in an error, so there is no reply to judge.

        LiteLLM calls this hook with whatever stopped a call: a provider's error, a provider it could not reach, or a refusal by LiteLLM or by a guardrail. The guardrail tells the sidecar only about a request that the sidecar let through, and only if the guardrail has shown the sidecar no reply for it. The sidecar already knows about a reply it refused, and about a stream that failed after its reply stream had begun. A stream that failed before then, such as one whose provider LiteLLM calls only at the first read, is reported here as an error, like a request that wasn't streamed. The guardrail sends the error as a `judge_reply`, with the status LiteLLM answers its caller with, the provider's headers where LiteLLM kept them, and what LiteLLM kept of the provider's body. The sidecar then stops waiting for a reply. If the model call was paused for a person, the sidecar lets the eval resend the request, and tells the eval what failed.

        One error is not a provider's: the 499 that LiteLLM raises for a call it cancelled because its caller disconnected, where its `cancel_on_disconnect` setting is on. The provider sent nothing. So the guardrail tells the sidecar that no reply will come, as for a lost connection, and the sidecar holds no error that an eval could take for the provider's.

        LiteLLM answers the caller with its own error whatever the sidecar says. So this hook returns nothing, and a sidecar that gives no usable answer changes nothing.
        """
        entry = self._claim(request_data)
        if entry is None:
            return None
        await entry.owner._report_end(original_exception, entry)
        return None

    async def _report_end(self, original_exception: Exception, entry: _Entry) -> None:
        if entry.streamed or entry.replied:
            return
        entry.replied = True
        if _caller_disconnected(original_exception):
            await self._report_no_reply_to_sidecar(entry.told, _JSON)
        else:
            await self._report_error_to_sidecar(entry.told, original_exception)

    async def async_pre_call_deployment_hook(self, kwargs: Any, call_type: Any) -> Any:
        """Refuse an attempt at a model that LiteLLM shows the guardrail only as it sends the attempt.

        LiteLLM runs this as it sends each attempt at a request to a model, its retries and fallbacks among them. A guardrail switched on for the request, proxy-wide, by the request, key or team, or on the first model asked for, was shown the request before any attempt, and lets the attempt go. One switched on only for a model that LiteLLM applies only here, on a fallback, or for every call on the image generation, moderation, speech and rerank routes, was never shown the request, and its reply hooks may never run, so the attempt is refused with an error that names the call type and says how to switch the guardrail on.

        It also refuses an attempt LiteLLM wrote again in another provider's API from a Gemini request the sentinel judged.

        Raises:
            HTTPException: The guardrail was switched on only for this model, and was never shown the request, or LiteLLM would write the attempt's Gemini request again for another provider.
            BadRequestError: The attempt is a Gemini request that LiteLLM wrote again for another provider. It is LiteLLM's own error for a bad request.
        """
        if not isinstance(kwargs, dict):
            return kwargs
        sent = cast("dict[str, Any]", kwargs)
        self._refuse_rewritten_gemini(sent, call_type)
        named: Any = sent.get("guardrails")
        # LiteLLM takes a model's guardrails as a list or as one name
        if isinstance(named, str):
            named = [named]
        if not isinstance(named, list):
            return sent
        if "proxy_server_request" not in sent:
            # not a request to the proxy, such as LiteLLM's own health checks
            # of a model, so not one a fallback reached. A record of another
            # kind, null among them, is no proof of that, and is refused below.
            return sent
        exchanges = _exchanges(sent)
        if exchanges is not None and any(self._same_name(g) for g in exchanges.passed):
            return sent
        # asked of a copy, so the attempt LiteLLM sends keeps its own spelling
        asked: dict[str, Any] = (
            sent if named is sent.get("guardrails") else {**sent, "guardrails": named}
        )
        if (
            self.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]
                data=asked, event_type=GuardrailEventHooks.pre_call
            )
            is not True
        ):
            return sent
        raise HTTPException(
            400, _not_shown(str(getattr(call_type, "value", call_type)))
        )

    def _refuse_rewritten_gemini(self, sent: dict[str, Any], call_type: Any) -> None:
        # LiteLLM serves a model that isn't Gemini on its Gemini routes by
        # writing the request again as a chat completion, after the sidecar
        # judged it. It runs this hook twice for such an attempt: with the
        # Gemini request and the model's provider, and then, inside its own
        # call, with what it wrote, under that API's call type. An attempt at
        # a model LiteLLM serves as Gemini comes once, and goes on.
        api = _APIS.get(str(getattr(call_type, "value", call_type)))
        if api is None:
            return
        exchanges = _exchanges(sent)
        if exchanges is None or not any(
            self._same_name(entry.owner) and entry.told["format"] in _GEMINI_FORMATS
            for entry in exchanges.entries
        ):
            # not a request this guardrail's sidecar judged as Gemini's
            return
        # Both refusals hold whatever `unreachable_fallback` says, since
        # nothing judged what the provider would be sent.
        if api[1] in _GEMINI_FORMATS:
            if _litellm_rewrites(sent):
                raise HTTPException(400, _GEMINI_REWRITTEN)
            return
        # A model turn in another API than the one judged: LiteLLM's own
        # rewriting, whatever its test said above. LiteLLM writes any error
        # from inside its call but one of its own as a provider's failure. Its
        # own bad request goes to the caller as a 400 from LiteLLM 1.113.6;
        # 1.105.0 writes that too as a failure, a 500 it tries again, which
        # is why the attempt is refused above where that can be told.
        raise BadRequestError(
            message=_GEMINI_REWRITTEN,
            model=str(sent.get("model") or ""),
            llm_provider=str(sent.get("custom_llm_provider") or ""),
        )

    async def async_post_call_success_deployment_hook(
        self, request_data: Any, response: Any, call_type: Any
    ) -> Any:
        """Leave each attempt's reply as it is. The guardrail judges the reply LiteLLM sends the caller, in the proxy-level hooks, once."""
        return None

    def _same_name(self, other: LiteLLMGuardrail) -> bool:
        # this guardrail, or another entry of its `guardrail_name`
        return other is self or (self._name is not None and other._name == self._name)

    def _claim(self, data: dict[str, Any]) -> _Entry | None:
        # The exchange this guardrail's reply hooks act on, or None where there
        # is none for them. In order: one these hooks took already, one this
        # guardrail opened, or one another entry of its `guardrail_name`
        # opened that no guardrail's hooks have taken, as where LiteLLM ran the
        # pre-call hook on another entry of the name. It is marked taken with
        # no wait between finding and marking it, so that no two guardrails'
        # hooks take one exchange, and none is judged twice. The reply then
        # goes to the guardrail that opened it, whose sidecar was asked about
        # the request.
        exchanges = _exchanges(data)
        if exchanges is None:
            return None
        entries = exchanges.entries
        found = next((e for e in entries if e.claimed_by is self), None)
        if found is not None:
            return found
        untaken = [
            e
            for e in entries
            if e.claimed_by is None
            and (e.owner is self or (self._name is not None and e.name == self._name))
        ]
        found = next((e for e in untaken if e.owner is self), None) or next(
            iter(untaken), None
        )
        if found is not None:
            found.claimed_by = self
        return found

    async def aclose(self) -> None:
        """Close the connection to the sidecar."""
        if self._session is not None:
            await self._session.close()
            self._session = None

    def serve_eval_routes(self) -> None:
        """Pass everything under `/sentinel/` in LiteLLM's app on to the sidecar, behind LiteLLM's check of the caller's key.

        An Inspect eval knows only the base URL of the model API it calls, which here is LiteLLM's, and reaches the sidecar's endpoint for evals there. LiteLLM's own routes would otherwise answer these paths first, or forward them to a provider, so the route is put ahead of them. A key that may call LiteLLM's OpenAI routes may call these too.

        The guardrail sends the sidecar the request's body, its `content-type`, and Inspect's own `x-irid` and `x-inspect-context` headers. A fetch of a judged reply names its model call with those two headers. The guardrail sends no other header, so the sidecar never sees the caller's key. The guardrail returns the sidecar's answer with its status and its headers, apart from the single-hop headers, and passes an event stream on as it arrives.

        LiteLLM's proxy calls this when it makes the guardrail. Calling it again adds nothing.
        """
        from litellm.proxy._types import LiteLLMRoutes
        from litellm.proxy.auth.user_api_key_auth import (  # pyright: ignore[reportMissingTypeStubs]
            user_api_key_auth,
        )
        from litellm.proxy.proxy_server import app

        path = _EVAL_PREFIX + "/{rest:path}"
        routes = cast("list[Any]", app.router.routes)
        if any(getattr(route, "path", None) == path for route in routes):
            return

        # FastAPI reads this function's annotations by name in this module, so
        # what they name is imported at its top
        async def forward(request: Request, rest: str) -> Response:
            # FastAPI has decoded the path, so `%2e%2e` is `..` here, and the
            # address it is passed on to would leave `/sentinel/`: only plain
            # segments are passed on
            if not all(_SEGMENT.fullmatch(part) for part in rest.split("/")):
                return Response(
                    content=json.dumps({"error": "Not found."}),
                    status_code=404,
                    media_type=_JSON,
                )
            session = self._session_to_sidecar()
            url = f"{self._base}{_EVAL_PREFIX}/{rest}"
            # The guardrail sends the sidecar only the body, its content type,
            # and Inspect's own headers, which name the model call and prove
            # which eval sent it. LiteLLM has checked the caller's key, and
            # the sidecar never sees it. `accept-encoding: identity` asks the
            # sidecar not to compress its answer, because the caller that
            # receives it may not have asked for compression.
            headers = {
                "content-type": request.headers.get("content-type", _JSON),
                "accept-encoding": "identity",
            }
            for name in _INSPECT_HEADERS:
                if name in request.headers:
                    headers[name] = request.headers[name]
            # Not the guardrail's timeout, which is for judging a call: the
            # sidecar bounds these itself, and `request_result` holds its
            # answer for up to 30 seconds while a call is still being judged.
            # `auto_decompress=False` passes the answer's bytes on undecoded,
            # so that they still match the answer's `content-encoding` header.
            try:
                answer = await session.request(
                    request.method,
                    url,
                    params=list(request.query_params.multi_items()),
                    data=await request.body(),
                    headers=headers,
                    timeout=_NO_TIMEOUT,
                    auto_decompress=False,
                )
                # A streamed judged reply is passed on as it arrives, as the
                # provider's own stream would be. `_SidecarStreamResponse` closes the
                # sidecar's answer when the stream ends or the caller
                # disconnects. Any other answer is read whole here, and closed
                # at once.
                if answer.content_type == _STREAM:
                    return _with_answer_headers(_SidecarStreamResponse(answer), answer)
                async with answer:
                    return _with_answer_headers(
                        Response(
                            content=await answer.read(), status_code=answer.status
                        ),
                        answer,
                    )
            except (aiohttp.ClientError, asyncio.TimeoutError) as ex:
                logger.warning(
                    "The sentinel server could not be reached (%s).", type(ex).__name__
                )
                return Response(
                    content=json.dumps(
                        {"error": "The sentinel server could not be reached."}
                    ),
                    status_code=502,
                    media_type=_JSON,
                )

        app.add_api_route(
            path,
            forward,
            methods=["GET", "POST"],
            dependencies=[Depends(user_api_key_auth)],
            include_in_schema=False,
        )
        # ahead of LiteLLM's own routes, some of which match any path
        routes.insert(0, routes.pop())
        allowed: list[str] = LiteLLMRoutes.openai_routes.value
        allowed.extend(p for p in _EVAL_PATHS if p not in allowed)

    def _shows(self, name: str) -> bool:
        # what the sidecar is shown of the caller's headers: Inspect's own, and
        # any that are listed
        return name not in _CREDENTIALS and (
            name in _INSPECT_HEADERS
            or any(_covers(pattern, name) for pattern in self._shown_headers)
        )

    def _session_to_sidecar(self) -> aiohttp.ClientSession:
        # one session for every call to the sidecar, made on first use, when
        # LiteLLM's event loop is running. A reply stream keeps a call to
        # `next_release` waiting beside its chunks, so its connections are not
        # limited to aiohttp's default of 100, which would leave chunks queued
        # behind waiting calls.
        if self._session is None:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=0)
            )
        return self._session

    async def _report_error_to_sidecar(
        self, told: dict[str, Any], ex: BaseException
    ) -> None:
        # A request the sidecar let through ended in this error, so there is no
        # reply to judge. The guardrail sends the sidecar the error as a
        # `judge_reply`, with the status, headers and body that LiteLLM kept.
        body = _error_body(ex)
        try:
            await self._call(
                "judge_reply",
                told
                | {
                    "status": _error_status(ex),
                    "content_type": _JSON if _is_json_object(body) else _TEXT,
                    "headers": _error_headers(ex),
                    "body": base64.b64encode(body).decode("ascii"),
                },
            )
        except SidecarError:
            # `_failed` has logged it. LiteLLM answers the caller with its own
            # error either way.
            pass

    async def _report_no_reply_to_sidecar(
        self, told: dict[str, Any], content_type: str
    ) -> None:
        # No reply will come for a request the sidecar let through, and no
        # provider's error either, as when the caller disconnected first. The
        # endpoint for proxies has one way to say so: begin a reply stream,
        # then abort it. The sidecar records that as a reply that was cut off.
        # The status is 200, as for any reply stream, because the sidecar
        # would take another status for a provider's error. The guardrail asks
        # for no keepalive, because no caller is left to receive one.
        try:
            await self._call(
                "begin_reply",
                told
                | {
                    "status": 200,
                    "content_type": content_type,
                    "headers": {},
                    "keepalive": False,
                },
                _NO_REPLY_TIMEOUT,
            )
            await self._call("abort_reply", {"id": told["id"]}, _NO_REPLY_TIMEOUT)
        except SidecarError:
            # `_failed` has logged it. If the reply stream was begun and never
            # aborted, the sidecar aborts it itself once no call has named it
            # for a while.
            pass

    def _unanswered(self) -> None:
        # the sidecar gave no usable answer, and the reason is already logged
        if not self._let_through:
            raise HTTPException(503, "The sentinel server gave no usable answer.")

    async def _ask_about_reply(
        self,
        told: dict[str, Any],
        content_type: str,
        body: bytes,
        headers: dict[str, str],
    ) -> dict[str, Any]:
        return await self._ask(
            "judge_reply",
            told
            | {
                # LiteLLM calls the success hook only with a reply the
                # provider gave, so the status is 200. A provider's error goes
                # to the failure hook.
                "status": 200,
                "content_type": content_type,
                "headers": headers,
                "body": base64.b64encode(body).decode("ascii"),
            },
        )

    async def _ask(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        # the result returned is to pass or to replace; a refusal is raised
        answer = await self._call(method, params)
        if answer.get("action") == "refuse":
            raise _refusal(answer)
        if answer.get("action") not in ("pass", "replace"):
            raise _failed("an answer with no action this class knows")
        return answer

    async def _call(
        self,
        method: str,
        params: dict[str, Any],
        timeout: aiohttp.ClientTimeout | None = None,
    ) -> dict[str, Any]:
        # the result of a call; a call the sidecar didn't answer with one is
        # raised as `SidecarError`
        session = self._session_to_sidecar()
        # each call stands alone, so the call's own id tells nothing apart
        call = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        try:
            async with session.post(
                self._url, json=call, timeout=timeout or self._timeout
            ) as response:
                if response.status != 200:
                    raise _failed(f"status {response.status}")
                read: Any = await response.json()
        # before Python 3.11 asyncio's timeout is not the built-in one
        except (
            aiohttp.ClientError,
            asyncio.TimeoutError,
            TypeError,
            ValueError,
        ) as ex:
            raise _failed(type(ex).__name__) from None

        if not isinstance(read, dict):
            raise _failed("an answer that is not a JSON object")
        answered = cast("dict[str, Any]", read)
        error: Any = answered.get("error")
        if error is not None:
            # the sidecar did not judge it, and its code says why
            code: Any = (
                cast("dict[str, Any]", error).get("code")
                if isinstance(error, dict)
                else None
            )
            raise _failed(f"error {code}" if isinstance(code, int) else "an error")
        answer = answered.get("result")
        if not isinstance(answer, dict):
            raise _failed("an answer with no result")
        return cast("dict[str, Any]", answer)


_NO_CHUNK = object()
"""Stands in for the first chunk of a stream that had no chunks."""


async def _first_chunk(chunks: AsyncIterator[Any]) -> Any:
    # a stream's first chunk, or `_NO_CHUNK` for a stream that has none
    try:
        return await anext(chunks)
    except StopAsyncIteration:
        return _NO_CHUNK


def _consume_exception(first: asyncio.Future[Any]) -> None:
    # Read the exception of the first read. Otherwise asyncio logs it as never
    # retrieved when the caller disconnects before anything awaits the task.
    if not first.cancelled():
        first.exception()


_CLEAN_UP_WAIT = 10.0
"""How long the clean-up at a stream's end may take, in seconds.

The clean-up calls the sidecar to tell it that the guardrail is done with the stream, and it keeps running after the caller has disconnected. The guardrail's own `timeout` is unset by default, so without this limit the clean-up could wait indefinitely on a sidecar that never answers. The limit is the same as `_NO_REPLY_TIMEOUT`. If the sidecar isn't told in that time, it drops the request itself once no call has named it for a while.
"""

_clean_up_tasks: set[asyncio.Future[None]] = set()
"""The clean-up tasks that are still running. asyncio keeps only a weak reference to a task, so a task that nothing awaits any more is kept here until it is done."""


async def _run_shielded(clean_up: Coroutine[Any, Any, Any]) -> None:
    # Run a stream's clean-up where cancelling the stream can't cut it short.
    # Starlette sends LiteLLM's streamed response. When the caller disconnects,
    # Starlette stops the response by cancelling a cancel scope. That cancels
    # every later await in the response's task, not only the one in progress.
    # So a clean-up awaited in that task would end at its first await, and the
    # guardrail would never tell the sidecar. The clean-up therefore runs in a
    # task of its own, which the scope doesn't reach, for at most
    # `_CLEAN_UP_WAIT` seconds.
    async def bounded() -> None:
        try:
            await asyncio.wait_for(clean_up, _CLEAN_UP_WAIT)
        except asyncio.TimeoutError:
            # The sidecar drops the request itself once no call has named it
            # for a while.
            pass

    task = asyncio.ensure_future(bounded())
    _clean_up_tasks.add(task)
    task.add_done_callback(_clean_up_tasks.discard)

    # The code that called `_run_shielded` waits for the clean-up. If that wait is
    # cancelled, the clean-up still runs to its end.
    await asyncio.shield(task)


async def _whole_stream(
    first: asyncio.Future[Any], chunks: AsyncIterator[Any]
) -> AsyncIterator[Any]:
    # The whole stream again: its first chunk, which was read separately, and
    # then the rest.
    chunk = await first
    if chunk is not _NO_CHUNK:
        yield chunk
    async for chunk in chunks:
        yield chunk


class _Relay:
    """One streamed reply, handed to the sidecar's reply stream as LiteLLM yields it, and what the sidecar releases of it."""

    def __init__(
        self,
        guardrail: LiteLLMGuardrail,
        told: dict[str, Any],
        chunks: AsyncIterator[Any],
        headers: dict[str, str] | None = None,
    ) -> None:
        self._guardrail = guardrail
        self._told = told
        self._chunks = chunks
        # the provider's headers, where LiteLLM kept them with the stream
        self._headers = headers or {}
        self._format: str = told["format"]
        # a chunk of each kind LiteLLM yielded, which released events are made
        # in the classes of, and the stream's opening and its latest chunk,
        # which a failed Responses stream is built on
        self._kinds: dict[Any, Any] = {}
        self._context: list[Any] = []
        # the chunks not yet yielded of a reply that may be let through
        # unjudged, with their sizes: kept only where the guardrail lets such
        # a reply through, and only while nothing has gone out
        self._unsent: collections.deque[tuple[Any, int]] = collections.deque()
        self._unsent_bytes = 0
        self._keeping = guardrail._let_through  # pyright: ignore[reportPrivateUsage]
        self._room = asyncio.Event()
        self._pending = bytearray()
        self._size = 0
        self._read_all = False
        # whether LiteLLM yielded any chunk, which distinguishes a stream that
        # failed at its first read from one that failed part way through
        self._any_chunk_read = False
        # LiteLLM's own error while reading, and the reason handing over
        # stopped, either of which ends the relay at once
        self._raised: Exception | None = None
        self._stopped: SidecarError | None = None
        self._failed = asyncio.Event()
        # what the reader wakes: the handing over, and a reply let through
        self._to_upload = asyncio.Event()
        self._to_yield = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []
        self._begun = False
        # set once the guardrail has told the sidecar that it stopped before
        # the reply's end
        self._aborted = False
        # once the sidecar has given the reply's end, how many outputs that
        # makes, which it is told the guardrail has, so it lets go of them
        self._ended_at: int | None = None
        # the guardrail's timeout, counted from when the sidecar has the whole
        # reply, as for a reply that isn't streamed, and only while waiting for
        # the sidecar: what of it is left once counting has begun, and since
        # when the relay has been waiting
        self._timer: asyncio.TimerHandle | None = None
        self._time_left: float | None = None
        self._waiting_since: float | None = None

    async def released(self) -> AsyncIterator[Any]:
        """The chunks to yield to LiteLLM, as the sidecar releases them."""
        guardrail, told = self._guardrail, self._told
        # whether any of the reply's content has gone out, after which it
        # can't be let through unjudged, and whether anything has, a keepalive
        # included, after which the status has gone and a refusal is an error
        # event in the stream
        sent = committed = False
        # read from the start, so that a reply let through is read whatever
        # becomes of the stream
        self._tasks.append(asyncio.ensure_future(self._read()))
        try:
            await guardrail._call(  # pyright: ignore[reportPrivateUsage]
                "begin_reply",
                told
                | {
                    "status": 200,
                    "content_type": _STREAM,
                    "headers": self._headers,
                    "keepalive": _route_carries_keepalive(self._format),
                },
            )
            self._begun = True
            self._tasks.append(asyncio.ensure_future(self._upload()))
            position = 0
            while True:
                answer = await self._next(position)
                outputs = cast("list[dict[str, Any]]", answer.get("outputs") or [])
                position_given = answer.get("position")
                if not isinstance(position_given, int):
                    raise _failed("a release with no position")
                position = position_given
                for output in outputs:
                    kind = output.get("kind")
                    if kind == "release":
                        data = _decoded(output)
                        if _only_keepalive(data):
                            # a keepalive holds nothing, so the reply may still
                            # be let through unjudged after it
                            committed = True
                            yield _whole_event(data)
                            continue
                        for chunk in _released(data, self._format, self._samples()):
                            if not sent:
                                sent = committed = True
                                self._keep_nothing()
                            yield chunk
                    elif kind == "error_event":
                        self._ended_at = position
                        if (
                            output.get("not_judged")
                            and not sent
                            and guardrail._let_through  # pyright: ignore[reportPrivateUsage]
                        ):
                            # the reply wasn't judged, and nothing but keepalives
                            # went out, so it goes through as set to
                            self._stop(_failed("a reply not judged"))
                            async for chunk in self._unjudged():
                                yield chunk
                            return
                        for chunk in _released(
                            _decoded(output), self._format, self._samples()
                        ):
                            yield chunk
                        return
                    elif kind == "refuse":
                        self._ended_at = position
                        raise _refusal(output)
                    elif kind == "finished":
                        self._ended_at = position
                        return
                    else:
                        raise _failed("a release of a kind this class doesn't know")
        except HTTPException as refused:
            yield self._refused(refused, committed)
        except SidecarError as why:
            # nothing more is handed over, so nothing waits to be, whether or
            # not handing over ever began
            self._stop(why)
            if sent:
                # what went out can't be matched to what LiteLLM yielded, so
                # the reply can't go on unjudged from where it is
                yield _refused_mid_stream(
                    self._context,
                    HTTPException(503, "The sentinel server gave no usable answer."),
                    self._format,
                )
                return
            try:
                guardrail._unanswered()  # pyright: ignore[reportPrivateUsage]
            except HTTPException as refused:
                yield self._refused(refused, committed)
                return
            # let through unjudged, as LiteLLM yields it
            async for chunk in self._unjudged():
                yield chunk
        except Exception as failure:
            if not (
                failure is self._raised
                and not self._any_chunk_read
                and committed
                and self._format == _RESPONSES
            ):
                # Any other error is raised unchanged, and LiteLLM answers
                # its caller with it.
                raise
            # The provider failed at a Responses stream's first read, after a
            # keepalive had already sent the status. LiteLLM would write an
            # error raised now into a `response.failed` event of its own, and
            # the OpenAI SDK passes that event on without raising. So the
            # guardrail ends the stream with its own `response.failed` event
            # instead, as it does for a refused stream. That event has a
            # top-level error whose code follows the provider's status, and
            # the SDK raises on it. The guardrail sends the sidecar the error
            # first, in `_abort`, because the caller disconnects when the SDK
            # raises, before `close` could tell the sidecar anything.
            await self._abort()
            yield _response_failed(
                self._context,
                HTTPException(_error_status(failure), _error_message(failure)),
            )

    def _refused(self, refused: HTTPException, committed: bool) -> Any:
        # The first event of a stream that is an error is answered as that
        # error, with its status, by LiteLLM. Once a keepalive has gone first,
        # the status has gone, and only the error event a provider's SDK
        # raises on refuses the reply.
        if committed:
            return _refused_mid_stream(self._context, refused, self._format)
        return _refused_stream(self._context, refused, self._format)

    async def close(self) -> None:
        """Stop reading the reply and sending it to the sidecar, and tell the sidecar that the guardrail is done with the stream: either it has the reply's end, or it stopped before the end. If the provider failed at the stream's first read, the guardrail sends the sidecar that error first, as the request's error."""
        if self._timer is not None:
            self._timer.cancel()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.wait(self._tasks)
        if not self._begun:
            return
        if self._ended_at is None:
            await self._abort()
            return
        try:
            await self._guardrail._call(  # pyright: ignore[reportPrivateUsage]
                "next_release", {"id": self._told["id"], "after": self._ended_at}
            )
        except SidecarError:
            # The sidecar drops the reply stream itself once no call has named
            # it for a while.
            pass

    async def _abort(self) -> None:
        # Tell the sidecar, once, that the guardrail stopped before the reply's
        # end.
        if self._aborted:
            return
        self._aborted = True
        guardrail = self._guardrail
        if self._raised is not None and not self._any_chunk_read:
            # The provider's call failed at the stream's first read, after the
            # guardrail had begun the reply stream so that keepalives could
            # flow. No reply came, so the guardrail sends the sidecar the
            # error, as it does for a request that wasn't streamed. It sends
            # the error before the abort. The sidecar stops waiting for the
            # request's reply when it gets the error, so the abort that
            # follows has no reply to record as cut off.
            await guardrail._report_error_to_sidecar(self._told, self._raised)  # pyright: ignore[reportPrivateUsage]
        try:
            await guardrail._call("abort_reply", {"id": self._told["id"]})  # pyright: ignore[reportPrivateUsage]
        except SidecarError:
            # the sidecar lets go of it once no call names it
            pass

    async def _next(self, position: int) -> dict[str, Any]:
        # the next release, or why the relay can't go on, whichever comes first
        self._waiting_since = asyncio.get_running_loop().time()
        self._start_timer()
        polling = asyncio.ensure_future(
            self._guardrail._call(  # pyright: ignore[reportPrivateUsage]
                "next_release",
                {"id": self._told["id"], "after": position},
                _POLL_TIMEOUT,
            )
        )
        failing = asyncio.ensure_future(self._failed.wait())
        try:
            done, _ = await asyncio.wait(
                {polling, failing}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            # neither outlives the wait, however it ends
            for racing in (polling, failing):
                if not racing.done():
                    racing.cancel()
            await _run_shielded(asyncio.wait({polling, failing}))
            self._stop_timer()
        if polling not in done:
            if self._raised is not None:
                # LiteLLM's own error, which LiteLLM sees as it would have
                raise self._raised
            assert self._stopped is not None
            raise self._stopped
        return polling.result()

    async def _read(self) -> None:
        # LiteLLM's chunks, handed over as the caller would be sent them while
        # the reply is no larger than is held to be judged, and kept while it
        # may be let through unjudged. The reader waits while what it has read
        # waits on the handing over, or on the caller of a reply let through.
        limit = self._guardrail._max_reply_bytes  # pyright: ignore[reportPrivateUsage]
        try:
            async for chunk in self._chunks:
                self._any_chunk_read = True
                self._note(chunk)
                written = _written_or_none(chunk)
                size = len(written) if written is not None else _UNSIZED
                if self._keeping:
                    self._unsent.append((chunk, size))
                    self._unsent_bytes += size
                if self._stopped is None:
                    if written is None:
                        self._stop(_failed("a reply stream of a kind this can't write"))
                    else:
                        self._size += size
                        if self._size > limit:
                            self._stop(_failed("a reply larger than max_reply_bytes"))
                        else:
                            self._pending += written
                self._to_upload.set()
                self._to_yield.set()
                await self._wait_for_room(limit)
        except Exception as ex:
            self._raised = ex
            self._failed.set()
        finally:
            self._read_all = True
            self._to_upload.set()
            self._to_yield.set()

    async def _upload(self) -> None:
        # what has arrived while the last chunk was being sent goes as one
        seq = 0
        try:
            while True:
                await self._to_upload.wait()
                self._to_upload.clear()
                if self._stopped is not None or self._raised is not None:
                    return
                if self._pending:
                    data, self._pending = bytes(self._pending), bytearray()
                    self._room.set()
                    await self._guardrail._call(  # pyright: ignore[reportPrivateUsage]
                        "reply_chunk",
                        {
                            "id": self._told["id"],
                            "seq": seq,
                            "data": base64.b64encode(data).decode("ascii"),
                        },
                        _CHUNK_TIMEOUT,
                    )
                    seq += 1
                    self._to_upload.set()
                    continue
                if self._read_all:
                    await self._guardrail._call(  # pyright: ignore[reportPrivateUsage]
                        "end_reply", {"id": self._told["id"]}
                    )
                    self._time_left = self._guardrail._timeout.total  # pyright: ignore[reportPrivateUsage]
                    if self._waiting_since is not None:
                        self._waiting_since = asyncio.get_running_loop().time()
                        self._start_timer()
                    return
        except SidecarError as ex:
            self._stop(ex)

    def _start_timer(self) -> None:
        if self._time_left is not None:
            self._timer = asyncio.get_running_loop().call_later(
                self._time_left, self._out_of_time
            )

    def _stop_timer(self) -> None:
        # the time spent waiting for the sidecar is counted; the time LiteLLM
        # takes to ask for the next chunk is its caller's
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._time_left is not None and self._waiting_since is not None:
            waited = asyncio.get_running_loop().time() - self._waiting_since
            self._time_left = max(0.0, self._time_left - waited)
        self._waiting_since = None

    def _out_of_time(self) -> None:
        if self._ended_at is None:
            self._stop(_failed("no answer within the timeout"))

    def _stop(self, why: SidecarError) -> None:
        # handing over can't go on, which ends the relay
        if self._stopped is None:
            self._stopped = why
        self._pending = bytearray()
        self._failed.set()
        self._room.set()

    async def _wait_for_room(self, limit: int) -> None:
        # What is kept of a reply that may be let through is bounded by the
        # limit, past which the reply is no longer handed over, so a reply let
        # through is read no faster than the caller takes it.
        while True:
            self._room.clear()
            uploading = self._stopped is None and len(self._pending) >= _PENDING_BYTES
            # past the limit, as a reply exactly at it is still judged
            keeping = self._keeping and self._unsent_bytes > limit
            if not (uploading or keeping):
                return
            await self._room.wait()

    async def _unjudged(self) -> AsyncIterator[Any]:
        # every chunk LiteLLM yields, as the reader keeps them, each let go of
        # once yielded
        while True:
            self._to_yield.clear()
            while self._unsent:
                chunk, size = self._unsent.popleft()
                self._unsent_bytes -= size
                self._room.set()
                yield chunk
            if self._read_all:
                if self._raised is not None:
                    raise self._raised
                return
            await self._to_yield.wait()

    def _note(self, chunk: Any) -> None:
        # what released events and a failed stream are made from
        if isinstance(chunk, BaseModel):
            self._kinds.setdefault(getattr(chunk, "type", None), chunk)
        if len(self._context) < 2:
            self._context.append(chunk)
        else:
            self._context[1] = chunk

    def _samples(self) -> list[Any]:
        return list(self._kinds.values())

    def _keep_nothing(self) -> None:
        # once something has gone out, nothing can be let through unjudged
        self._keeping = False
        self._unsent.clear()
        self._unsent_bytes = 0
        self._room.set()


def _positive(value: object, kind: type) -> bool:
    # a number LiteLLM's config gives as it is, `true` not among them
    if isinstance(value, bool):
        return False
    if kind is int:
        return isinstance(value, int) and value > 0
    return isinstance(value, (int, float)) and value > 0 and value != float("inf")


def _names(listed: object, key: str) -> list[str]:
    # LiteLLM hands over a setting as its config's YAML reads. Only a string
    # or a list of strings is read as names. A mapping's keys would name what
    # an operator wrote `false` beside, and a truthy value would name nothing
    # the operator meant.
    if listed is None:
        return []
    held: object = listed.split(",") if isinstance(listed, str) else listed
    names = (
        list(cast("Iterable[Any]", held)) if isinstance(held, (list, tuple)) else None
    )
    if names is None or not all(isinstance(name, str) for name in names):
        raise SettingsError(
            f"{key} takes a list of names, or one comma-separated string, not {listed!r}."
        )
    return [name.strip() for name in names if name.strip()]


def _call_types(listed: object) -> frozenset[str]:
    names = frozenset(_names(listed, "pass_unjudged"))
    for name in sorted(names):
        # Every call type LiteLLM has is written this way. A prefix is not
        # read, so that each type let through unjudged is one the operator
        # named.
        if not re.fullmatch(r"[a-z0-9_]+", name):
            raise SettingsError(
                f"pass_unjudged takes LiteLLM call types, such as 'aembedding', not {name!r}."
            )
    return names


def _listed(headers: object, key: str) -> tuple[str, ...]:
    patterns = tuple(name.lower() for name in _names(headers, key))
    for pattern in patterns:
        if not re.fullmatch(r"[a-z0-9_-]+\*?", pattern):
            raise SettingsError(
                f"{key} takes header names, or prefixes ending in '*', not {pattern!r}."
            )
        if any(_covers(pattern, name) for name in _CREDENTIALS):
            raise SettingsError(
                f"{key} may not list {pattern!r}, which would show the sentinel server a credential."
            )
    return patterns


def _covers(pattern: str, name: str) -> bool:
    return name.startswith(pattern[:-1]) if pattern.endswith("*") else name == pattern


class _SidecarStreamResponse(StreamingResponse):
    """An event stream that the sidecar answers an eval with, passed on to the caller as it arrives.

    The guardrail closes the sidecar's answer when the caller has received all of it, and also when the caller disconnects first, so that the sidecar isn't left writing a stream nobody reads. The session that the answer arrived on stays open for the guardrail's other calls.
    """

    def __init__(self, answer: aiohttp.ClientResponse) -> None:
        super().__init__(_answer_chunks(answer), status_code=answer.status)
        self._answer = answer

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # If the answer was read to its end, its connection is already
            # back in the session's pool, and this does nothing.
            self._answer.close()


async def _answer_chunks(answer: aiohttp.ClientResponse) -> AsyncIterator[bytes]:
    try:
        async for chunk in answer.content.iter_any():
            yield chunk
    except (aiohttp.ClientError, asyncio.TimeoutError) as ex:
        # The status has already been sent to the caller, so the guardrail
        # cuts the stream short instead of ending it. A client reads that as a
        # failed connection.
        logger.warning(
            "The sentinel server's stream ended before its end (%s).",
            type(ex).__name__,
        )
        raise


def _with_answer_headers(
    response: Response, answer: aiohttp.ClientResponse
) -> Response:
    # The caller gets the sidecar's answer with its headers. A judged reply's
    # headers are the provider's own, and a provider's SDK reads them. The
    # guardrail drops the single-hop headers, and any header that the answer's
    # `connection` header names, because LiteLLM's server writes its own. That
    # includes `content-length`, which LiteLLM's server writes for the body it
    # sends.
    one_hop = _SINGLE_HOP_HEADERS | {
        name.strip().lower()
        for value in answer.headers.getall("connection", [])
        for name in value.split(",")
    }
    for name, value in answer.headers.items():
        if name.lower() not in one_hop:
            response.headers.append(name, value)
    return response


def _exchanges(data: dict[str, Any], *, make: bool = False) -> _Exchanges | None:
    # The exchanges kept for the request, in LiteLLM's record of it, made
    # there if `make` and there are none yet. None where LiteLLM kept no record,
    # or where something other than a guardrail's `_Exchanges` is in their
    # place, which no request can make.
    record = data.get("proxy_server_request")
    if not isinstance(record, dict):
        return None
    record = cast("dict[str, Any]", record)
    kept = record.get(_KEPT)
    if isinstance(kept, _Exchanges):
        return kept
    # a value of any other kind there, null among them, is none of ours
    if _KEPT in record or not make:
        return None
    kept = record[_KEPT] = _Exchanges()
    return kept


def _warn_of_differing_copies(name: str, settings: dict[str, Any]) -> None:
    # LiteLLM treats guardrails of one name as copies of one, which may differ
    # only in where their sidecars are, and may run a request's pre-call hook
    # on one and its reply hooks on another, or run every copy. Each still runs
    # as it is set.
    first = _SETTINGS_BY_NAME.setdefault(name, settings)
    if first is settings:
        return
    differ = sorted(
        key
        for key in first.keys() | settings.keys()
        if not _same(first.get(key), settings.get(key))
    )
    if differ:
        logger.warning(
            "Guardrails named %r differ in %s. LiteLLM treats guardrails of one name as copies of one and may run a request's hooks on any of them, so copies should differ only in api_base. Each runs as it is set.",
            name,
            ", ".join(differ),
        )


def _same(a: object, b: object) -> bool:
    try:
        return bool(a == b)
    except Exception:
        return a is b


def _record(data: dict[str, Any]) -> dict[str, Any]:
    # LiteLLM's own record of the request as the caller sent it
    record = data.get("proxy_server_request")
    if not isinstance(record, dict):
        raise _failed("a request LiteLLM kept no record of")
    return cast("dict[str, Any]", record)


def _body(data: dict[str, Any], record: dict[str, Any], format: str) -> dict[str, Any]:
    # `data` holds the request's own fields among LiteLLM's working state, some
    # of which is not JSON. The fields that are the request's are those in
    # LiteLLM's record of what the caller sent. Their values are taken from
    # `data`, which is what goes to the provider and which an earlier guardrail
    # may have changed.
    sent = record.get("body")
    if not isinstance(sent, dict):
        raise _failed("a request LiteLLM kept no record of")
    # LiteLLM writes what it knows of the caller, the key's hash and every
    # header among it, into `litellm_metadata`, or into `metadata` on a route
    # that has no such field of its own. A caller may also send LiteLLM a
    # provider's key, or where to call, among the request's fields.
    own = {"litellm_metadata"} if "litellm_metadata" in data else {"metadata"}
    hidden = own | _NOT_SHOWN | set(all_litellm_params)
    asked = cast("dict[str, Any]", sent)
    if format in _GEMINI_FORMATS:
        asked = {
            name: value
            for name, value in asked.items()
            if name not in _GEMINI_ROUTE_FIELDS and not name.startswith(_LITELLM_FLAG)
        }
    # `stream` alone is the caller's own value: the caller reads its reply in
    # the mode it asked for, whatever an earlier guardrail made of the field.
    return {
        name: asked[name] if name == "stream" else data[name]
        for name in asked
        if (name in data or name == "stream") and name not in hidden
    }


def _note_in_spend_logs(data: dict[str, Any], id: str | None) -> None:
    # The guardrail's id for the exchange, in LiteLLM's `spend_logs_metadata`,
    # which LiteLLM's logging callbacks and its spend logs carry, so that the
    # sidecar's record log can be matched to them. It goes where LiteLLM keeps
    # its notes on the caller, as `_body` finds them, beside whatever else the
    # caller put there, and in place of a value the caller set under its name.
    # A call with no exchange has no id, and the caller's value is taken out of
    # both fields: on a pass-through route the body is the caller's, and
    # LiteLLM logs the call with both fields merged.
    if id is None:
        for field in ("litellm_metadata", "metadata"):
            notes = data.get(field)
            if isinstance(notes, dict):
                _set_spend_logs_id(cast("dict[str, Any]", notes), None)
        return
    own = "litellm_metadata" if "litellm_metadata" in data else "metadata"
    notes = data.get(own)
    if not isinstance(notes, dict):
        notes = data[own] = {}
    _set_spend_logs_id(cast("dict[str, Any]", notes), id)


def _set_spend_logs_id(notes: dict[str, Any], id: str | None) -> None:
    spend = notes.get("spend_logs_metadata")
    kept = dict(cast("dict[str, Any]", spend)) if isinstance(spend, dict) else {}
    if id is not None:
        kept[_SPEND_LOGS_ID] = id
    elif _SPEND_LOGS_ID in kept:
        del kept[_SPEND_LOGS_ID]
    else:
        return
    notes["spend_logs_metadata"] = kept


def _withhold_inspect_headers(data: dict[str, Any]) -> None:
    # LiteLLM sends a caller's `x-` headers on to the provider only when its
    # operator says to, in `headers`. Inspect's own are never sent on.
    for field in ("headers", "extra_headers"):
        headers: Any = data.get(field)
        if isinstance(headers, dict):
            held = cast("dict[Any, Any]", headers)
            for name in [n for n in held if str(n).lower() in _INSPECT_HEADERS]:
                del held[name]


def _headers(record: dict[str, Any]) -> dict[str, str]:
    headers = record.get("headers")
    if not isinstance(headers, Mapping):
        return {}
    return {
        str(name).lower(): str(value)
        for name, value in cast("Mapping[Any, Any]", headers).items()
    }


def _reply_headers(headers: object) -> dict[str, str]:
    # a reply's headers as the guardrail shows them to the sidecar: lowercase
    # names, no credentials, and none of LiteLLM's own `x-litellm-` headers,
    # which no provider sent
    if not isinstance(headers, Mapping):
        return {}
    shown: dict[str, str] = {}
    for name, value in cast("Mapping[Any, Any]", headers).items():
        lowered = str(name).lower()
        if lowered in _REPLY_HEADERS_NOT_SHOWN or lowered.startswith("x-litellm-"):
            continue
        shown[lowered] = str(value)
    return shown


def _provider_headers(response: Any, data: dict[str, Any]) -> dict[str, str]:
    # The headers a provider sent with a reply, where LiteLLM kept them. On
    # most routes LiteLLM keeps them in the `_hidden_params` of the reply or
    # the stream, each under its name prefixed with `llm_provider-`. On the
    # Messages route LiteLLM keeps the provider's response itself in its log
    # of the call, and `_hidden_params` has the headers only for a stream, and
    # only in later versions. A reply with neither has no headers to show. One
    # example is a stream that another callback has wrapped on an OpenAI route.
    hidden_params: Any = (
        cast("dict[str, Any]", response).get("_hidden_params")
        if isinstance(response, dict)
        else getattr(response, "_hidden_params", None)
    )
    additional_headers: Any = (
        cast("Mapping[Any, Any]", hidden_params).get("additional_headers")
        if isinstance(hidden_params, Mapping)
        else None
    )
    headers = _reply_headers(
        {
            str(name)[len(_PROVIDER_HEADER_PREFIX) :]: value
            for name, value in cast("Mapping[Any, Any]", additional_headers).items()
            if str(name).startswith(_PROVIDER_HEADER_PREFIX)
        }
        if isinstance(additional_headers, Mapping)
        else None
    )
    if headers:
        return headers
    call_details: Any = getattr(
        data.get("litellm_logging_obj"), "model_call_details", None
    )
    if not isinstance(call_details, Mapping):
        return {}
    provider_response: Any = cast("Mapping[Any, Any]", call_details).get(
        "httpx_response"
    )
    return _reply_headers(getattr(provider_response, "headers", None))


def _route_carries_keepalive(format: str) -> bool:
    # Whether a keepalive, which is an SSE comment, reaches the caller when the
    # guardrail yields it on this format's route. LiteLLM passes on the bytes a
    # guardrail yields on its Messages route in every version, and on its Chat
    # and Responses routes only from 1.105.
    return format not in (_CHAT, _RESPONSES) or _PASSES_BYTES_ON


def _caller_disconnected(ex: BaseException) -> bool:
    # Whether the error is LiteLLM's own for a call it cancelled because its
    # caller disconnected. LiteLLM raises that one as an `HTTPException`. A
    # provider's error reaches the failure hook as one of LiteLLM's own error
    # classes, so a provider's 499 is not mistaken for it.
    return (
        isinstance(ex, HTTPException) and ex.status_code == _CALLER_DISCONNECTED_STATUS
    )


def _error_status(ex: BaseException) -> int:
    # the status LiteLLM answers its caller with: the error's own, or 500 for
    # an error that has none, as for a provider it could not reach
    try:
        status = int(getattr(ex, "status_code", 500))
    except (TypeError, ValueError):
        return 500
    # A status outside 400 to 599 becomes 500, because the sidecar would read
    # it as a reply to judge.
    return status if 400 <= status <= 599 else 500


def _error_headers(ex: BaseException) -> dict[str, str]:
    # The headers a provider sent with an error. The guardrail looks where
    # LiteLLM itself looks when it decides whether to retry: on the error, on
    # the response the error holds, and where LiteLLM copied them when it
    # wrapped the error in its own class. An error with no provider's reply
    # behind it has none.
    for candidate in (
        getattr(ex, "headers", None),
        getattr(getattr(ex, "response", None), "headers", None),
        getattr(ex, "litellm_response_headers", None),
    ):
        headers = _reply_headers(candidate)
        if headers:
            return headers
    return {}


def _error_body(ex: BaseException) -> bytes:
    # What LiteLLM kept of a provider's error. In order of preference: the
    # provider's own bytes, where the error holds the response; the body
    # LiteLLM read from it, where the error holds that; otherwise the error's
    # message. The message is LiteLLM's own text, with the provider's inside
    # it. That is so on the Messages route too: LiteLLM 1.105 writes its own
    # text there for a model it reaches through its router. The guardrail
    # doesn't extract the provider's body from that text, because it would
    # have to guess what LiteLLM wrote around it.
    try:
        content: Any = getattr(getattr(ex, "response", None), "content", None)
    except Exception:
        # a response whose body was never read raises when asked for it
        content = None
    if isinstance(content, bytes) and content:
        return content
    body: Any = getattr(ex, "body", None)
    if isinstance(body, (dict, list)):
        try:
            return json.dumps(body).encode()
        except (TypeError, ValueError):
            pass
    if isinstance(body, str) and body:
        return body.encode()
    return _error_message(ex).encode()


def _error_message(ex: BaseException) -> str:
    # the error's message as LiteLLM wrote it, which includes the provider's
    # message
    message: Any = getattr(ex, "message", None)
    return message if isinstance(message, str) and message else str(ex)


def _is_json_object(body: bytes) -> bool:
    try:
        # decoded as UTF-8 first: json.loads guesses the encoding of bytes
        return isinstance(json.loads(body.decode("utf-8")), dict)
    except ValueError:
        return False


def _replace_request(data: dict[str, Any], sent: dict[str, Any], body: object) -> None:
    if not isinstance(body, dict):
        raise _failed("a replaced request that is not a JSON object")
    replaced = cast("dict[str, Any]", body)
    # only a field of the request may be set, and never LiteLLM's own state
    if any(name in data and name not in sent for name in replaced):
        raise _failed("a replaced request that sets a field LiteLLM keeps")
    for name in sent.keys() - replaced.keys():
        del data[name]
    for name, value in replaced.items():
        if name not in sent or sent[name] != value:
            data[name] = value


def _whole(response: Any) -> bytes:
    # as LiteLLM is about to write it for the caller
    if isinstance(response, BaseModel):
        return response.model_dump_json().encode()
    if isinstance(response, dict):
        reply = cast("dict[str, Any]", response)
        # LiteLLM's own notes on the call, which it removes before it answers
        return json.dumps(
            {name: value for name, value in reply.items() if name != "_hidden_params"}
        ).encode()
    raise _failed("a reply of a kind this can't write")


def _event(chunk: Any) -> bytes:
    # as LiteLLM is about to write it for the caller. On the Messages route a
    # chunk is already the bytes of one or more events.
    if isinstance(chunk, bytes):
        return chunk
    if isinstance(chunk, str):
        return chunk.encode()
    if isinstance(chunk, BaseModel):
        written = chunk.model_dump_json(exclude_none=True, exclude_unset=True)
        return f"data: {written}\n\n".encode()
    if isinstance(chunk, dict):
        return f"data: {json.dumps(chunk)}\n\n".encode()
    raise _failed("a reply stream of a kind this can't write")


def _readable(item: Any) -> Any:
    # LiteLLM writes a Claude model's thinking, when it was asked for through
    # the Responses API, as a `reasoning` item that OpenAI's own types reject:
    # it has no `summary`, and its parts are typed `output_text` where the API
    # has `reasoning_text`. The sidecar reads such an item in a reply, but
    # inspect_ai reads a request's items strictly, so a request from a client
    # that sends the item back as it got it can't be read. So the item is put
    # right in what the sidecar is sent. LiteLLM keeps it as the client sent it.
    if not isinstance(item, dict):
        return item
    entry = cast("dict[str, Any]", item)
    if entry.get("type") != "reasoning":
        return entry
    content: Any = entry.get("content")
    parts: Any = content
    if isinstance(content, list):
        parts = [
            {**cast("dict[str, Any]", part), "type": "reasoning_text"}
            if isinstance(part, dict)
            and cast("dict[str, Any]", part).get("type") == "output_text"
            else part
            for part in cast("list[Any]", content)
        ]
    if entry.get("summary") is not None and parts == content:
        return entry
    readable: dict[str, Any] = {**entry, "summary": entry.get("summary") or []}
    if "content" in entry:
        readable["content"] = parts
    return readable


def _readable_request(
    format: str, sent: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A request as the sidecar is shown it, and what to put back in a request the sidecar hands on.

    A client that sends LiteLLM's `reasoning` item back as it got it sends one the sidecar can't read (`_readable`). The second value gives the item as the client sent it for each one that was put right, by how the item is written once put right.
    """
    entries: Any = sent.get("input")
    if format not in (_RESPONSES, _COMPACT) or not isinstance(entries, list):
        return sent, {}
    given = cast("list[Any]", entries)
    readable = [_readable(entry) for entry in given]
    as_sent = {
        json.dumps(new, sort_keys=True): old
        for new, old in zip(readable, given, strict=True)
        if new is not old
    }
    return ({**sent, "input": readable} if as_sent else sent), as_sent


def _restored(body: object, as_sent: dict[str, Any]) -> object:
    # LiteLLM is sent each item as the client sent it, and not as it was put
    # right for the sidecar to read
    if not as_sent or not isinstance(body, dict):
        return body
    replaced = cast("dict[str, Any]", body)
    entries: Any = replaced.get("input")
    if not isinstance(entries, list):
        return replaced
    return {
        **replaced,
        "input": [
            as_sent.get(json.dumps(entry, sort_keys=True), entry)
            for entry in cast("list[Any]", entries)
        ],
    }


def _replacement(answer: dict[str, Any]) -> bytes:
    body = answer.get("body")
    try:
        if not isinstance(body, str):
            raise ValueError
        return base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        raise _failed("a replaced reply that is not base64") from None


def _replaced_whole(response: Any, body: bytes) -> Any:
    # LiteLLM goes on to read its own notes on the call from the reply it is
    # handed back, so the replacement is the same class and carries them
    try:
        # decoded as UTF-8 first: json.loads guesses the encoding of bytes
        parsed: Any = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError
        reply = cast("dict[str, Any]", parsed)
        if isinstance(response, dict):
            notes = cast("dict[str, Any]", response).get("_hidden_params")
            return reply if notes is None else reply | {"_hidden_params": notes}
        replaced = type(response)(**reply)
        if hasattr(response, "_hidden_params"):
            replaced._hidden_params = response._hidden_params
        return replaced
    except Exception:
        raise _failed("a replaced reply LiteLLM can't take") from None


def _written_or_none(chunk: Any) -> bytes | None:
    # as the caller is sent it, or None for a chunk of a kind this can't write
    try:
        return _event(chunk)
    except SidecarError:
        return None


def _decoded(output: dict[str, Any]) -> bytes:
    data = output.get("data")
    try:
        if not isinstance(data, str):
            raise ValueError
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise _failed("a release that is not base64") from None


def _released(data: bytes, format: str, held: list[Any]) -> list[Any]:
    # what the sidecar released, as chunks LiteLLM writes as they were sent
    classes = {
        getattr(chunk, "type", None): type(chunk)
        for chunk in held
        if isinstance(chunk, BaseModel)
    }
    if not classes:
        # the Messages route streams bytes
        return [data]
    try:
        events = _events(data)
        released = [
            # LiteLLM writes a chunk of its own class without a field the
            # class doesn't have, so an error the sidecar wrote is one that
            # keeps every field
            _Written(**event)
            if "error" in event or event.get("type") not in classes
            else classes[event.get("type")](**event)
            for event in events
        ]
    except Exception:
        raise _failed("a release LiteLLM can't take") from None
    if data.strip() and not released and b"[DONE]" not in data:
        # the sidecar releases whole events, so bytes that hold none are not
        # a release
        raise _failed("a release that holds no event")
    return released


def _refused_mid_stream(held: list[Any], refused: HTTPException, format: str) -> Any:
    # A refusal once some of the stream has gone out: an error event the
    # provider's SDK raises on, in the provider's own form.
    if format == _RESPONSES:
        return _response_failed(held, refused)
    if format == _CHAT or format in _GEMINI_FORMATS:
        return _refused_stream(held, refused, format)
    error = {
        "type": "error",
        "error": {"type": "api_error", "message": str(refused.detail)},
    }
    return f"event: error\ndata: {json.dumps(error)}\n\n".encode()


def _only_keepalive(data: bytes) -> bool:
    # a keepalive: SSE comments and blank lines, and nothing else. Gemini's is
    # a blank line, since google-genai reads a comment as JSON.
    lines = _LINE_END.split(data.decode())
    return bool(data) and all(line.startswith(":") for line in lines if line)


def _whole_event(keepalive: bytes) -> bytes:
    # LiteLLM's Google routes send the caller a stream only in whole events,
    # and hold back what doesn't end one until more comes. Gemini's keepalive,
    # one blank line, ends none, so it goes out as two, which google-genai
    # skips as it skips one.
    if keepalive.endswith((b"\n\n", b"\r\n\r\n", b"\r\r")):
        return keepalive
    return keepalive + b"\n"


def _passes_bytes_on() -> bool:
    # LiteLLM passes on the bytes a guardrail yields on its Chat and Responses
    # routes from 1.105, the earliest version tested that does, and before
    # writes them as JSON, which breaks the stream
    try:
        given = importlib.metadata.version("litellm")
    except importlib.metadata.PackageNotFoundError:
        return False
    numbers = re.findall(r"\d+", given)[:2]
    return tuple(int(number) for number in numbers) >= (1, 105)


_PASSES_BYTES_ON = _passes_bytes_on()


def _events(body: bytes) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    # the line endings an event stream may use. str.splitlines breaks at more,
    # some of which JSON allows unescaped inside a string
    for line in _LINE_END.split(body.decode()):
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        # OpenAI's chat stream ends with an event that is not JSON, which
        # LiteLLM writes itself
        if data and data != "[DONE]":
            events.append(json.loads(data))
    return events


def _refusal(answer: dict[str, Any]) -> HTTPException:
    status = answer.get("status", 400)
    message = answer.get("message")
    if (
        not isinstance(status, int)
        or not 400 <= status <= 599
        or not isinstance(message, str)
    ):
        # a refusal that can't be carried out as asked still refuses,
        # whatever `unreachable_fallback` says of a failure
        logger.warning("The sentinel server's refusal could not be read.")
        return HTTPException(503, "The sentinel server's refusal could not be read.")
    retry_after = answer.get("retry_after")
    if isinstance(retry_after, int) and not isinstance(retry_after, bool):
        # the sidecar is judging as many calls as it takes at once, and says
        # when the caller's SDK should send the request again
        return HTTPException(
            status, message, headers={"retry-after": str(max(0, retry_after))}
        )
    return HTTPException(status, message)


def _refused_stream(held: list[Any], refused: HTTPException, format: str) -> Any:
    # A refusal raised here reaches the caller as LiteLLM writes an error in a
    # stream: a 500 in some versions, and in others
    # an error whose body the provider's SDK keeps only as text. Every version
    # instead answers a stream whose first event is an error with that error
    # alone, as JSON, under the status the event names. LiteLLM then logs the
    # call as one that succeeded.
    if format == _RESPONSES:
        # a Responses client is told of a failed response by its own event
        return _response_failed(held, refused)
    if format in _GEMINI_FORMATS:
        # Gemini's own error, which LiteLLM sends whole under its code and
        # google-genai raises on in a stream too
        status = refused.status_code
        named = _GOOGLE_STATUSES.get(
            status, "INTERNAL" if status >= 500 else "FAILED_PRECONDITION"
        )
        gemini = {"code": status, "message": str(refused.detail), "status": named}
        return f"data: {json.dumps({'error': gemini})}\n\n"
    error: dict[str, Any] = {
        "message": str(refused.detail),
        "type": _error_code(refused.status_code),
        "param": None,
        "code": refused.status_code,
    }
    # written, since LiteLLM finds an error in a stream's first event only in
    # what is written
    return f"data: {json.dumps({'error': error})}\n\n"


def _response_failed(held: list[Any], refused: HTTPException) -> _Written:
    # the event that ends a Responses stream that failed, built on the
    # response the stream began, with the refusal
    events = [
        chunk.model_dump(exclude_none=True)
        for chunk in held
        if isinstance(chunk, BaseModel)
    ]
    begun: dict[str, Any] = {}
    for event in events:
        if event.get("type") == "response.created":
            begun = cast("dict[str, Any]", event["response"])
            break
    response: dict[str, Any] = {
        **begun,
        "status": "failed",
        "error": {
            "code": _error_code(refused.status_code),
            "message": str(refused.detail),
        },
    }
    sequence = max((event.get("sequence_number", 0) for event in events), default=0)
    # The OpenAI SDK raises on an event with an error at its top, keeping
    # only that error; a client that reads the events sees the response fail
    # with the same error.
    error: dict[str, Any] = {
        **response["error"],
        "type": response["error"]["code"],
        "param": None,
    }
    event: dict[str, Any] = {
        "type": "response.failed",
        "sequence_number": sequence + 1,
        "response": response,
        "error": error,
    }
    return _Written(**event)


def _error_code(status: int) -> str:
    if 400 <= status < 500:
        return _ERROR_CODES.get(status, "invalid_request_error")
    return "server_error"


def _failed(reason: str) -> SidecarError:
    # the reason is one of this module's own short strings, never anything a
    # request, a reply or the sidecar's answer held
    logger.warning("The sentinel server gave no usable answer (%s).", reason)
    return SidecarError(reason)
