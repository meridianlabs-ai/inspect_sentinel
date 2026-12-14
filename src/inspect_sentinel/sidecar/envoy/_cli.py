import sys
from pathlib import PurePosixPath
from typing import Literal

import click

from ..._cli.util import refuse_swallowed_options
from .. import certs
from .._exchange import MAX_BODY_BYTES
from ._config import CA_FILE, ENVOY_VERSION, MESSAGE_TIMEOUT, envoy_yaml


@click.command(
    "config",
    context_settings={"show_default": True},
    short_help="Write Envoy's configuration for the sentinel server.",
    help=f"Write Envoy's configuration, for Envoy {ENVOY_VERSION}, to put the sentinel server in front of model providers.",
)
@click.option("--port", type=int, default=8080, help="The port Envoy listens on.")
@click.option(
    "--listener-cert",
    metavar="PATH",
    help="Serve TLS on Envoy's own port with this certificate. Needs --listener-key.",
)
@click.option(
    "--listener-key", metavar="PATH", help="The private key of --listener-cert."
)
@click.option(
    "--listener-client-ca",
    metavar="PATH",
    help="Require a client certificate signed by a CA in this file of every agent. Needs --listener-cert.",
)
@click.option(
    "--sidecar-host", default="127.0.0.1", help="Where Envoy reaches the sidecar."
)
@click.option(
    "--sidecar-port",
    type=int,
    default=8900,
    help="Where Envoy sends /sentinel/: the sidecar's --port, or its --eval-port.",
)
@click.option(
    "--shim-port", type=int, default=8902, help="The sentinel server's --envoy-port."
)
@click.option(
    "--no-eval-endpoint",
    is_flag=True,
    help="Route nothing under /sentinel/ to the sentinel server, for a server whose endpoint for evals has a port of its own.",
)
@click.option(
    "--sidecar-tls",
    metavar="FOLDER",
    help="Reach the sidecar over TLS, with the files `sentinel envoy certs` makes in FOLDER.",
)
@click.option(
    "--sidecar-ca",
    metavar="PATH",
    help="Reach the sidecar over TLS, checking its certificate against the CAs in this file.",
)
@click.option(
    "--sidecar-client-cert",
    metavar="PATH",
    help="The client certificate Envoy presents to the sidecar, for its --tls-client-ca.",
)
@click.option(
    "--sidecar-client-key",
    metavar="PATH",
    help="The private key of --sidecar-client-cert.",
)
@click.option(
    "--sidecar-name",
    metavar="NAME",
    help="The host name or IP address the sidecar's certificate must carry, if not --sidecar-host.",
)
@click.option(
    "--anthropic",
    default="https://api.anthropic.com",
    metavar="URL",
    help="Anthropic's API. An http URL is reached without TLS.",
)
@click.option("--no-anthropic", is_flag=True, help="Leave Anthropic's routes out.")
@click.option(
    "--openai",
    default="https://api.openai.com",
    metavar="URL",
    help="OpenAI's API. An http URL is reached without TLS.",
)
@click.option("--no-openai", is_flag=True, help="Leave OpenAI's routes out.")
@click.option(
    "--ca-file",
    default=CA_FILE,
    metavar="PATH",
    help="The certificates Envoy trusts a provider's to be signed by.",
)
@click.option(
    "--max-body-bytes",
    type=int,
    default=MAX_BODY_BYTES,
    metavar="BYTES",
    help="The largest request Envoy holds while it is judged: the sentinel server's --max-body-bytes.",
)
@click.option(
    "--message-timeout",
    type=float,
    default=MESSAGE_TIMEOUT,
    metavar="SECONDS",
    help="How long Envoy waits for a request to be judged, at most an hour.",
)
@click.option(
    "--post-quantum",
    type=click.Choice(["preferred", "required"]),
    default="preferred",
    help="Whether post-quantum TLS key exchange is preferred or required, wherever TLS is used.",
)
@click.pass_context
def envoy_config_command(
    ctx: click.Context,
    port: int,
    listener_cert: str | None,
    listener_key: str | None,
    listener_client_ca: str | None,
    sidecar_host: str,
    sidecar_port: int,
    shim_port: int,
    no_eval_endpoint: bool,
    sidecar_tls: str | None,
    sidecar_ca: str | None,
    sidecar_client_cert: str | None,
    sidecar_client_key: str | None,
    sidecar_name: str | None,
    anthropic: str,
    no_anthropic: bool,
    openai: str,
    no_openai: bool,
    ca_file: str,
    max_body_bytes: int,
    message_timeout: float,
    post_quantum: Literal["preferred", "required"],
) -> None:
    refuse_swallowed_options(ctx)
    for option, value in {
        "--sidecar-tls": sidecar_tls,
        "--sidecar-ca": sidecar_ca,
        "--sidecar-client-cert": sidecar_client_cert,
        "--sidecar-client-key": sidecar_client_key,
        "--sidecar-name": sidecar_name,
        "--listener-cert": listener_cert,
        "--listener-key": listener_key,
        "--listener-client-ca": listener_client_ca,
    }.items():
        # an empty value, as from an unset variable, would turn TLS off
        if value == "":
            raise click.UsageError(f"{option} is empty.", ctx)
    folder = PurePosixPath(sidecar_tls) if sidecar_tls is not None else None
    try:
        sys.stdout.write(
            envoy_yaml(
                port=port,
                sidecar_host=sidecar_host,
                sidecar_port=sidecar_port,
                shim_port=shim_port,
                anthropic=None if no_anthropic else anthropic,
                openai=None if no_openai else openai,
                max_body_bytes=max_body_bytes,
                message_timeout=message_timeout,
                ca_file=ca_file,
                eval_endpoint=not no_eval_endpoint,
                sidecar_ca=sidecar_ca or _in(folder, certs.CA_FILE),
                sidecar_client_cert=sidecar_client_cert
                or _in(folder, certs.ENVOY_CERT),
                sidecar_client_key=sidecar_client_key or _in(folder, certs.ENVOY_KEY),
                sidecar_name=sidecar_name,
                listener_cert=listener_cert,
                listener_key=listener_key,
                listener_client_ca=listener_client_ca,
                post_quantum=post_quantum,
            )
        )
    except ValueError as ex:
        raise click.UsageError(str(ex), ctx) from None


def _in(folder: PurePosixPath | None, name: str) -> str | None:
    return str(folder / name) if folder is not None else None
