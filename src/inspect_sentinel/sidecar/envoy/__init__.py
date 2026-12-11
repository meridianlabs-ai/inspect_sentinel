"""The sidecar behind Envoy: Envoy's external processor, and Envoy's configuration for it.

Envoy runs no code of ours. Its `ext_proc` filter sends each model request and reply, over gRPC, to the Envoy shim in the sidecar's process, which puts them to the same handler as the endpoint for proxies. `python -m inspect_sentinel.sidecar --envoy-port PORT` serves the shim beside the sidecar's endpoints, and `python -m inspect_sentinel.sidecar.envoy` writes Envoy's configuration for it. Install the `envoy` extra to serve the shim; writing the configuration doesn't need it.
"""

from typing import TYPE_CHECKING, Any

from ._config import ENVOY_VERSION, envoy_config, envoy_yaml

if TYPE_CHECKING:
    from ._shim import EnvoyShim, envoy_server

__all__ = ["ENVOY_VERSION", "EnvoyShim", "envoy_config", "envoy_server", "envoy_yaml"]


def __getattr__(name: str) -> Any:
    # The shim needs grpcio and protobuf, at least as new as its generated
    # code, and fails to load without them. Writing Envoy's configuration needs
    # neither, so the shim is loaded when it is first asked for.
    if name in ("EnvoyShim", "envoy_server"):
        from . import _shim

        return getattr(_shim, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    # the shim's names too, which `__getattr__` gives and the module never
    # holds itself. Listing them doesn't load the shim.
    return sorted({*globals(), *__all__})
