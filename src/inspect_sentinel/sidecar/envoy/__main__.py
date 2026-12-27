"""Write Envoy's configuration for the sidecar's Envoy shim."""

from ._cli import envoy_config_command

envoy_config_command.main(prog_name="python -m inspect_sentinel.sidecar.envoy")
