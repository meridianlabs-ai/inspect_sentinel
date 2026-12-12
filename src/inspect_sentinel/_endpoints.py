import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from os import environ as os_environ
from typing import Any, TypeAlias, cast
from urllib.parse import urlsplit

import anyio
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ._config import parse_config_file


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
    url: str
    headers: dict[str, str]


class HostEndpoints:
    def __init__(
        self,
        endpoints: Endpoints | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
    ) -> None:
        self._environ = os_environ if environ is None else environ
        self._sleep = sleep
        if endpoints is None:
            endpoints = {}
        elif isinstance(endpoints, str):
            endpoints = read_endpoints(endpoints)
        self._endpoints: dict[str, _Resolved] = {}
        for name, value in endpoints.items():
            self._endpoints[name] = self._resolve(name, _endpoint(name, value))

    def described(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "url": resolved.written.url,
                "methods": list(resolved.written.methods),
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
        try:
            parts = urlsplit(url)
            hostname = parts.hostname
            _ = parts.port
        except ValueError:
            raise ValueError(
                f"endpoint '{name}': url is not a valid http URL."
            ) from None
        if parts.scheme not in ("http", "https") or not hostname:
            raise ValueError(
                f"endpoint '{name}': url must be http or https and name a host."
            )
        if "@" in parts.netloc:
            raise ValueError(
                f"endpoint '{name}': url must not hold a user and password; send a key in a header."
            )
        for key, value in headers.items():
            if key.lower() in _HOST_OWNED_HEADERS:
                raise ValueError(
                    f"endpoint '{name}': the header {key} belongs to the host and can't be set."
                )
            if any(ord(char) < 32 or ord(char) == 127 for char in value):
                raise ValueError(
                    f"endpoint '{name}': the value of the header {key} holds a line break or other control character."
                )
        return _Resolved(endpoint, url, headers)
