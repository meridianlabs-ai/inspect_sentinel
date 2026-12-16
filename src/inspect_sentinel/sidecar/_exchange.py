from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TypeAlias

from ._wire import Format

MAX_BODY_BYTES = 64 * 1024 * 1024
"""The largest request or reply a proxy may hand over, unless set otherwise. A proxy's hook holds a reply of up to 32 MiB by default and sends it as base64, which is a third larger."""


@dataclass(frozen=True, kw_only=True)
class Request:
    """A model request a proxy is about to send, as the proxy handed it over."""

    id: str
    """Joins the request to its reply. Chosen by the proxy."""

    provider: str
    """Whose API the body is written for, e.g. `anthropic`."""

    model: str
    """The model the request is for, as the proxy names it."""

    user: str | None
    """Who the proxy says is calling, if it knows."""

    body: bytes
    """The request body, in the provider's own format."""

    headers: Mapping[str, str] = field(default_factory=dict[str, str])
    """The request's headers the proxy passed on, by lowercase name. The caller set them, so they are claims."""

    format: Format | None = None
    """Which API the body is written in, if the proxy said. Without it, the API is worked out from `provider` and the body."""

    proxy_call_id: str | None = None
    """The proxy's own id for the call, where it isn't `id`, such as LiteLLM's call id or Envoy's `x-request-id`, for the record log. The caller may be able to set it, so nothing is told apart by it."""
    sdk_headers: Mapping[str, str] = field(default_factory=dict[str, str])
    """The headers of the caller's SDK that say how long it waits and how often it has tried, by lowercase name, where the caller sent them: `x-stainless-timeout`, `x-stainless-read-timeout` and `x-stainless-retry-count`. A proxy passes them on whatever its operator lists in `headers`. The sidecar reads the caller's timeout from them, and the sentinel is not shown them. The caller set them, so they are claims."""


@dataclass(frozen=True, kw_only=True)
class Reply:
    """A provider's reply to a `Request`, before the proxy passes any of it on."""

    id: str
    """The `id` of the request this answers."""

    provider: str
    """Whose API the body is written in."""

    model: str
    """The model the request was for, as the proxy names it."""

    user: str | None
    """Who the proxy says is calling, if it knows."""

    status: int
    """The provider's HTTP status."""

    content_type: str
    """The provider's `content-type`, which says whether the body is a stream."""

    body: bytes
    """The whole reply body, in the provider's own format."""

    format: Format | None = None
    """Which API the body is written in, if the proxy said. Without it, the API is worked out from `provider` and the body."""

    body_follows: bool = False
    """Whether the body is still arriving and passing to the client, so it isn't in `body`. A proxy that passes a provider's error on as it arrives hands the error over this way. Whoever handed the reply over then calls `Handler.error_body` with the body once all of it has arrived from the provider, or `Handler.reply_not_judged` if the body was cut off."""

    headers: Mapping[str, str] = field(default_factory=dict[str, str])
    """The reply's headers as the provider sent them, by lowercase name, if the proxy hands them over. The sidecar keeps them with the reply it holds for a paused model call, because the eval reads that reply as if the provider had sent it."""


def succeeded(status: int) -> bool:
    """Whether a provider's reply in this status is the model's, to judge, rather than an error, which goes on unjudged.

    Any 2xx is the model's, as a provider's SDK takes it, so that a reply can't go on unjudged for a status such as 201 that the client still reads as the model's.
    """
    return 200 <= status < 300


def is_event_stream(content_type: str) -> bool:
    """Whether a `content-type` says the body is an event stream: its media type, the part before any parameter, is `text/event-stream`, in any case."""
    return content_type.partition(";")[0].strip().lower() == "text/event-stream"


@dataclass(frozen=True)
class Pass:
    """Send it on as it is."""


@dataclass(frozen=True)
class Replace:
    """Send this body on in its place."""

    body: bytes
    """The replacement, in the provider's own format."""


@dataclass(frozen=True)
class Refuse:
    """Don't send it on. Answer the client with an error."""

    status: int
    """The HTTP status for the client."""

    message: str
    """What the client is told. A client that carries on hands this to the model."""

    retry_after: int | None = None
    """How many seconds the client is asked to wait before it sends the request again, as the `Retry-After` header of the error, or None for a refusal that asks for no retry."""


Answer: TypeAlias = Pass | Replace | Refuse
"""What a proxy does with a request or a reply: what was decided, never how to do it."""
