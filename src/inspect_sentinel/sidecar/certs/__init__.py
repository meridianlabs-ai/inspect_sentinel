"""Make a CA, the sidecar's certificate and Envoy's client certificate: `python -m inspect_sentinel.sidecar.certs FOLDER`."""

CA_FILE = "ca.crt"
"""The CA, which both the sidecar and Envoy trust the other's certificate to be signed by."""

SIDECAR_CERT = "sentinel-server.crt"
"""The sidecar's certificate, its `--tls-cert`."""

SIDECAR_KEY = "sentinel-server.key"
"""The sidecar's private key, its `--tls-key`."""

ENVOY_CERT = "envoy.crt"
"""Envoy's client certificate, which it presents to the sidecar."""

ENVOY_KEY = "envoy.key"
"""Envoy's private key."""
