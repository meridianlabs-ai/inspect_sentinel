from __future__ import annotations

from .._inspect_client import INSPECT_CONTEXT, REQUEST_ID

FORMAT_METADATA = "sentinel-format"
"""The gRPC metadata in which Envoy's route tells the shim which API a request is written in, such as `anthropic-messages`."""

PROVIDER_METADATA = "sentinel-provider"
"""The gRPC metadata in which Envoy's route names the provider, such as `anthropic`."""

INSPECT_HEADERS = (INSPECT_CONTEXT, REQUEST_ID)
"""Inspect's own request headers, which the shim hands the sidecar and which never reach the provider."""

METADATA_NAMESPACE = "inspect_sentinel"
"""The namespace of the dynamic metadata the shim gives Envoy for a request, the one Envoy's configuration lets it set."""

EXCHANGE_METADATA = "exchange"
"""The dynamic metadata in which the shim gives Envoy its id for the exchange, the `exchange` every record log entry about it names, so that Envoy's access log can write it as `%DYNAMIC_METADATA(inspect_sentinel:exchange)%`."""
