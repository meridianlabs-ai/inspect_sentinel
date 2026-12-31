import json as json_module
import logging
import re
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from http.cookiejar import CookieJar, DefaultCookiePolicy
from os import environ as os_environ
from typing import Any, TypeAlias, cast
from urllib.parse import urlsplit

import anyio
import httpx
from anyio.lowlevel import RunVar
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ._config import parse_config_file
from ._host import FetchError, FetchErrorKind, HostResponse


class SentinelEndpoint(BaseModel):
    """An address a monitor may send HTTP requests to with `Host.fetch`, by name.

    `url` and each value in `headers` may refer to an environment variable as `${NAME}`, which the host replaces from its own environment when it starts. Write every key that way: a URL is shown and recorded as written, before `${NAME}` is replaced, and a header's value is never shown or recorded.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str
    """The address every call to this name goes to."""

    headers: dict[str, str] = Field(default_factory=dict)
    """Headers the host adds to every call."""

    methods: list[str] = Field(default_factory=lambda: ["POST"])
    """The methods a monitor may use."""

    timeout: float = Field(default=30, gt=0, allow_inf_nan=False)
    """The longest a call may take, in seconds, with every retry and wait included."""

    max_retries: int = Field(default=2, ge=0)
    """How many times a failed call is sent again."""

    idempotent: bool = False
    """Whether a call to this endpoint is safe to send twice, whatever its method."""


Endpoints: TypeAlias = str | Mapping[str, str | SentinelEndpoint | Mapping[str, Any]]

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_HOST_OWNED_HEADERS = ("content-length", "transfer-encoding")
_HOST_OWNED_CALL_HEADERS = (
    "host",
    "content-length",
    "content-type",
    "transfer-encoding",
    "connection",
)
_HEADER_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")

_BACKOFF = 0.5
_BACKOFF_LIMIT = 8.0
_CONNECT_LIMIT = 10.0
_RESPONSE_LIMIT = 10 * 1024 * 1024
_IDLE_LIMIT = 5.0
_RETRY_ALWAYS = (429, 503)
_RETRY_IF_SAFE = (502, 504)
_RETRY_AFTER_SECONDS = re.compile(r"[0-9]+")

_WORDS: dict[FetchErrorKind, str] = {
    "connection": "the request could not be sent, or its connection broke",
    "too_large": "the response's body is larger than 10 MiB",
}


def _has_control(text: str) -> bool:
    return any(ord(char) < 32 or ord(char) == 127 for char in text)


def _header_problem(key: str, value: str) -> str | None:
    if not _HEADER_NAME.fullmatch(key):
        return f"the header name {key!r} can't be sent."
    if _has_control(value) or not value.isascii():
        return f"the value of the header {key} contains a line break or other character that can't be sent."
    return None


def _endpoint(name: str, value: object) -> SentinelEndpoint:
    if isinstance(value, SentinelEndpoint):
        return value
    try:
        if isinstance(value, str):
            return SentinelEndpoint(url=value)
        if isinstance(value, Mapping):
            return SentinelEndpoint.model_validate(dict(cast(Mapping[str, Any], value)))
    except ValidationError as ex:
        # the errors' input would show a header's value, so only where and why
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'endpoint'}: {error['msg']}"
            for error in ex.errors(include_input=False, include_url=False)
        )
        raise ValueError(f"endpoint '{name}': {problems}") from None
    raise ValueError(
        f"endpoint '{name}': an endpoint is a URL or a mapping of its fields."
    )


def read_endpoints(path: str) -> dict[str, SentinelEndpoint]:
    """Read the endpoints a YAML or JSON file holds, a mapping of names to endpoints.

    Args:
        path: The file.

    Raises:
        ValueError: If the file can't be read as a mapping of names to endpoints.
    """
    content = parse_config_file(path)
    if not isinstance(content, dict) or not all(
        isinstance(name, str) for name in cast(dict[object, object], content)
    ):
        raise ValueError(f"{path}: endpoints are a mapping of names to endpoints.")
    try:
        return {
            name: _endpoint(name, value)
            for name, value in cast(dict[str, object], content).items()
        }
    except ValueError as ex:
        raise ValueError(f"{path}: {ex}") from None


@dataclass(frozen=True)
class _Resolved:
    written: SentinelEndpoint
    # after `${NAME}` is replaced, so they may hold a credential
    url: str = field(repr=False)
    headers: dict[str, str] = field(repr=False)
    methods: list[str]


@dataclass(frozen=True)
class _Response:
    status: int
    headers: Mapping[str, str]
    text: str
    attempts: int
    content: bytes

    def json(self) -> Any:
        return json_module.loads(self.content)


# httpx logs each request's full URL at INFO, and httpcore its traffic at
# DEBUG, and either can hold a credential. A record logged while this
# context variable is set comes from a request a `HostEndpoints` makes: it is
# set around all of a call's work with httpx, in the task that does it, and
# httpx and httpcore log from that task, so the filter drops those records
# and leaves every other request's. A logger's filter applies only to what is
# logged on that logger, so it is added to each logger they log on.
_OWN_REQUEST: ContextVar[bool] = ContextVar("inspect_sentinel_fetch", default=False)
_HTTP_LOGGERS = (
    "httpx",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)


class _OwnRequests(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _OWN_REQUEST.get()


_own_requests = _OwnRequests()


def _add_log_filter() -> None:
    for name in _HTTP_LOGGERS:
        logger = logging.getLogger(name)
        if _own_requests not in logger.filters:
            logger.addFilter(_own_requests)


@contextmanager
def _own_request() -> Generator[None]:
    token = _OWN_REQUEST.set(True)
    try:
        yield
    finally:
        _OWN_REQUEST.reset(token)


# One object per run of an event loop. A pool's connections belong to the
# event loop that opened them, so a pool is used only in the run that made it.
_RUN: RunVar[object] = RunVar("inspect_sentinel_endpoints_run")


def _this_run() -> object:
    run = _RUN.get(None)
    if run is None:
        run = object()
        _RUN.set(run)
    return run


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after", "").strip()
    return float(value) if _RETRY_AFTER_SECONDS.fullmatch(value) else None


class HostEndpoints:
    """A host's named endpoints, which makes every `Host.fetch` call to them.

    Each endpoint is checked when it is made, after `${NAME}` is replaced from the environment, and a `ValueError` names the endpoint and shows only what the operator wrote. One pool of connections, made at the first call, serves every endpoint until `aclose`. A pool's connections belong to the event loop that made it, so a call in another event loop, as each `anyio.run` is, makes a new pool and drops the old one.
    """

    def __init__(
        self,
        endpoints: Endpoints | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
    ) -> None:
        """Check the endpoints and replace each `${NAME}` in them.

        Args:
            endpoints: The path of a YAML or JSON file that holds a mapping of names to endpoints, or the mapping itself, whose values are a URL, a `SentinelEndpoint` or a dictionary of an endpoint's fields.
            environ: Where `${NAME}` is read from; the process's environment by default.
            sleep: Waits before a retry, for the given number of seconds.

        Raises:
            ValueError: If an endpoint can't be called, for example because an environment variable it names is not set.
        """
        self._environ = os_environ if environ is None else environ
        self._sleep = sleep
        self._client: httpx.AsyncClient | None = None
        self._client_run: object | None = None
        if endpoints is None:
            endpoints = {}
        elif isinstance(endpoints, str):
            endpoints = read_endpoints(endpoints)
        self._endpoints: dict[str, _Resolved] = {}
        for name, value in endpoints.items():
            self._endpoints[name] = self._resolve(name, _endpoint(name, value))

    def described(self) -> dict[str, dict[str, Any]]:
        """The endpoints as they may be shown and recorded: each URL as written, before `${NAME}` is replaced, and the names of its headers but not their values."""
        return {
            name: {
                "url": resolved.written.url,
                "methods": list(resolved.methods),
                "timeout": resolved.written.timeout,
                "max_retries": resolved.written.max_retries,
                "idempotent": resolved.written.idempotent,
                "headers": sorted(resolved.written.headers),
            }
            for name, resolved in self._endpoints.items()
        }

    def _replace(self, name: str, text: str) -> str:
        def variable(found: re.Match[str]) -> str:
            variable_name = found.group(1)
            if variable_name not in self._environ:
                raise ValueError(
                    f"endpoint '{name}': the environment variable {variable_name} is not set."
                )
            return self._environ[variable_name]

        return _VARIABLE.sub(variable, text)

    def _resolve(self, name: str, endpoint: SentinelEndpoint) -> _Resolved:
        if not endpoint.methods:
            raise ValueError(f"endpoint '{name}': methods must not be empty.")
        url = self._replace(name, endpoint.url)
        headers = {
            key: self._replace(name, value) for key, value in endpoint.headers.items()
        }
        if _has_control(url):
            raise ValueError(
                f"endpoint '{name}': url contains a line break or other control character."
            )
        try:
            parts = urlsplit(url)
            hostname = parts.hostname
            _ = parts.port
            httpx.URL(url)
        except (ValueError, httpx.InvalidURL):
            raise ValueError(
                f"endpoint '{name}': url is not a valid http URL."
            ) from None
        if parts.scheme not in ("http", "https") or not hostname:
            raise ValueError(
                f"endpoint '{name}': url must be http or https and name a host."
            )
        if "@" in parts.netloc:
            raise ValueError(
                f"endpoint '{name}': url must not contain a user and password; send a key in a header."
            )
        for key, value in headers.items():
            if key.lower() in _HOST_OWNED_HEADERS:
                raise ValueError(
                    f"endpoint '{name}': the header {key} belongs to the host and can't be set."
                )
            problem = _header_problem(key, value)
            if problem:
                raise ValueError(f"endpoint '{name}': {problem}")
        methods = [method.upper() for method in endpoint.methods]
        return _Resolved(endpoint, url, headers, methods)

    async def fetch(
        self,
        endpoint: str,
        *,
        method: str = "POST",
        json: Any = None,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HostResponse:
        """Send an HTTP request to a named endpoint, as `Host.fetch` describes.

        Args:
            endpoint: The endpoint's name.
            method: The HTTP method, which the endpoint must allow.
            json: Sent as the request's body, as JSON. `None` sends no body.
            params: Added to the endpoint's URL as query parameters.
            headers: Added to the request; where a name clashes with one the operator set, the operator's wins.
            timeout: A time limit for this call, in seconds, which can shorten the endpoint's limit and cannot extend it.

        Returns:
            The last response, whatever its status.

        Raises:
            FetchError: If the call returns no HTTP status.
            ValueError: If the call is wrong however the endpoint is configured.
        """
        resolved = self._endpoints.get(endpoint)
        if resolved is None:
            names = ", ".join(sorted(self._endpoints)) or "none"
            raise FetchError(
                f"fetch: there is no endpoint named '{endpoint}'. The endpoints are: {names}.",
                kind="unknown_endpoint",
            ) from None
        written_url = resolved.written.url
        method = method.upper()
        if method not in resolved.methods:
            raise FetchError(
                f"fetch '{endpoint}' ({written_url}): the endpoint does not allow {method}; it allows {', '.join(resolved.methods)}.",
                kind="method_not_allowed",
            ) from None
        if timeout is not None and not timeout > 0:
            raise ValueError(f"fetch '{endpoint}': timeout must be a positive number.")
        limit = (
            resolved.written.timeout
            if timeout is None
            else min(timeout, resolved.written.timeout)
        )

        url = httpx.URL(resolved.url)
        if params:
            for key in params:
                if key in url.params:
                    raise ValueError(
                        f"fetch '{endpoint}': the parameter {key} is in the endpoint's URL already."
                    )
            url = url.copy_merge_params(dict(params))

        sent: dict[str, tuple[str, str]] = {}
        for key, value in (headers or {}).items():
            if key.lower() in _HOST_OWNED_CALL_HEADERS:
                raise ValueError(
                    f"fetch '{endpoint}': the header {key} belongs to the host and can't be set."
                )
            problem = _header_problem(key, value)
            if problem:
                raise ValueError(f"fetch '{endpoint}': {problem}")
            sent[key.lower()] = (key, value)
        for key, value in resolved.headers.items():
            sent[key.lower()] = (key, value)

        safe = method == "GET" or resolved.written.idempotent
        attempts = 0

        def failed(kind: FetchErrorKind, words: str) -> FetchError:
            return FetchError(
                f"fetch '{endpoint}' ({written_url}): {words}.",
                kind=kind,
                attempts=attempts,
            )

        try:
            with _own_request(), anyio.fail_after(limit) as scope:
                client = self._pool()
                while True:
                    attempts += 1
                    remaining = scope.deadline - anyio.current_time()
                    request = client.build_request(
                        method,
                        url,
                        json=json,
                        headers=list(sent.values()),
                        timeout=httpx.Timeout(
                            None, connect=max(0.0, min(_CONNECT_LIMIT, remaining))
                        ),
                    )
                    wait: float | None = None
                    response: _Response | None = None
                    try:
                        streamed = await client.send(
                            request, follow_redirects=False, stream=True
                        )
                        try:
                            response = await self._read(streamed, attempts)
                        finally:
                            await streamed.aclose()
                    except (httpx.ConnectError, httpx.ConnectTimeout):
                        retry = True
                    except httpx.TransportError:
                        retry = safe
                    except httpx.DecodingError:
                        retry = False
                    else:
                        if response is None:
                            raise failed("too_large", _WORDS["too_large"]) from None
                        retry = response.status in _RETRY_ALWAYS or (
                            safe and response.status in _RETRY_IF_SAFE
                        )
                        wait = _retry_after(streamed)
                    if retry and attempts <= resolved.written.max_retries:
                        backoff = min(_BACKOFF * 2.0 ** (attempts - 1), _BACKOFF_LIMIT)
                        delay = backoff if wait is None else wait
                        if delay <= scope.deadline - anyio.current_time():
                            await self._sleep(delay)
                            continue
                    if response is None:
                        raise failed("connection", _WORDS["connection"]) from None
                    return response
        except TimeoutError:
            # raised below, outside the handler, so no exception is attached
            pass
        # the attempts only end by returning or raising, so the limit passed
        raise failed("timeout", f"the time limit of {limit:g} seconds passed") from None

    async def aclose(self) -> None:
        """Close the pool of connections, if a call made one. A pool made in another event loop is dropped, as its connections cannot be closed from this one. A later call makes another."""
        if self._client is not None:
            client, self._client = self._client, None
            if self._client_run is _this_run():
                with _own_request():
                    await client.aclose()

    def _pool(self) -> httpx.AsyncClient:
        run = _this_run()
        if self._client is None or self._client_run is not run:
            # a pool from another event loop is dropped, not closed, as
            # closing its connections needs the loop that opened them
            _add_log_filter()
            self._client = httpx.AsyncClient(
                follow_redirects=False,
                limits=httpx.Limits(keepalive_expiry=_IDLE_LIMIT),
                cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=[])),
            )
            self._client_run = run
        return self._client

    async def _read(self, streamed: httpx.Response, attempts: int) -> _Response | None:
        content = bytearray()
        async for chunk in streamed.aiter_bytes():
            content.extend(chunk)
            if len(content) > _RESPONSE_LIMIT:
                return None
        # httpx gives the charset only when Python knows it, else UTF-8
        text = content.decode(streamed.encoding or "utf-8", errors="replace")
        return _Response(
            status=streamed.status_code,
            headers=streamed.headers,
            text=text,
            attempts=attempts,
            content=bytes(content),
        )
