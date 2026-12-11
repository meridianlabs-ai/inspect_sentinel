import sys
from pathlib import PurePosixPath
from typing import Literal

import click

from ..._cli.util import StrictValuesCommand
from .. import certs
from .._exchange import MAX_BODY_BYTES
from ._config import CA_FILE, ENVOY_VERSION, MESSAGE_TIMEOUT, envoy_yaml


@click.command(
    "config",
    cls=StrictValuesCommand,
    short_help="Write Envoy's configuration for the sidecar.",
    help=f"Write Envoy's configuration, for Envoy {ENVOY_VERSION}, to put the sidecar in front of model providers.",
)
@click.option("--port", type=int, default=8080, help="The port Envoy listens on.")
@click.option(
    "--sidecar-host", default="127.0.0.1", help="Where Envoy reaches the sidecar."
)
@click.option(
    "--sidecar-port",
    type=int,
    default=8900,
    help="Where Envoy sends /sentinel/: the sidecar's --port, or its --eval-port where it has one, unless --no-eval-endpoint.",
)
@click.option("--shim-port", type=int, default=8902, help="The sidecar's --envoy-port.")
@click.option(
    "--anthropic",
    default="https://api.anthropic.com",
    metavar="URL",
    help="Anthropic's API. An http URL is reached without TLS.",
)
@click.option(
    "--openai",
    default="https://api.openai.com",
    metavar="URL",
    help="OpenAI's API. An http URL is reached without TLS.",
)
@click.option("--no-anthropic", is_flag=True, help="Leave Anthropic's routes out.")
@click.option("--no-openai", is_flag=True, help="Leave OpenAI's routes out.")
@click.option(
    "--max-body-bytes",
    type=int,
    default=MAX_BODY_BYTES,
    metavar="BYTES",
    help="The largest request Envoy holds while it is judged: the sidecar's --max-body-bytes.",
)
@click.option(
    "--message-timeout",
    type=float,
    default=MESSAGE_TIMEOUT,
    metavar="SECONDS",
    help="How long Envoy waits for a request to be judged, at most an hour, the default.",
)
@click.option(
    "--ca-file",
    default=CA_FILE,
    metavar="PATH",
    help="The certificates Envoy trusts a provider's to be signed by, in Envoy's file system.",
)
@click.option(
    "--no-eval-endpoint",
    is_flag=True,
    help="Route no /sentinel/ to the sidecar, whose endpoint for evals has a port of its own (its --eval-port), which an eval reaches directly.",
)
@click.option(
    "--sidecar-tls",
    metavar="FOLDER",
    help=f"Reach the sidecar over TLS, with the files `python -m inspect_sentinel.sidecar.certs` makes in FOLDER, in Envoy's file system: {certs.CA_FILE}, the CA the sidecar's certificate is checked against, and {certs.ENVOY_CERT} and {certs.ENVOY_KEY}, Envoy's client certificate and key. The options below name each file instead.",
)
@click.option(
    "--sidecar-ca",
    metavar="PATH",
    help="Reach the sidecar over TLS, checking its certificate against the CAs in this file, in Envoy's file system.",
)
@click.option(
    "--sidecar-client-cert",
    metavar="PATH",
    help="The client certificate Envoy presents to the sidecar, for its --tls-client-ca, in Envoy's file system.",
)
@click.option(
    "--sidecar-client-key",
    metavar="PATH",
    help="The private key of --sidecar-client-cert, in Envoy's file system.",
)
@click.option(
    "--sidecar-name",
    metavar="NAME",
    help="The host name or IP address the sidecar's certificate must carry, if not --sidecar-host.",
)
@click.option(
    "--listener-cert",
    metavar="PATH",
    help="Serve TLS 1.2 or later on Envoy's own port, with this certificate, in Envoy's file system. Needs --listener-key.",
)
@click.option(
    "--listener-key",
    metavar="PATH",
    help="The private key of --listener-cert, in Envoy's file system.",
)
@click.option(
    "--listener-client-ca",
    metavar="PATH",
    help="Require a client certificate signed by one of the CAs in this file of every agent that calls Envoy. Needs --listener-cert.",
)
@click.option(
    "--post-quantum",
    type=click.Choice(["preferred", "required"]),
    default="preferred",
    help="Whether TLS key exchange with a post-quantum component is preferred or required, to the sidecar, to a provider and on the listener, wherever TLS is used; a plain one, such as an http provider, stays plain. A provider with an https URL is reached over TLS 1.3 under either. preferred, the default, offers the hybrid X25519MLKEM768 first and also takes X25519 and P-256. required takes TLS 1.3 alone, with X25519MLKEM768 or MLKEM1024, and refuses traditional key exchange. Where Envoy reaches the sidecar over TLS (--sidecar-tls or --sidecar-ca), give the sidecar --tls-post-quantum required and --tls-client-ca to match.",
)
@click.pass_context
def envoy_config_command(
    ctx: click.Context,
    port: int,
    sidecar_host: str,
    sidecar_port: int,
    shim_port: int,
    anthropic: str,
    openai: str,
    no_anthropic: bool,
    no_openai: bool,
    max_body_bytes: int,
    message_timeout: float,
    ca_file: str,
    no_eval_endpoint: bool,
    sidecar_tls: str | None,
    sidecar_ca: str | None,
    sidecar_client_cert: str | None,
    sidecar_client_key: str | None,
    sidecar_name: str | None,
    listener_cert: str | None,
    listener_key: str | None,
    listener_client_ca: str | None,
    post_quantum: Literal["preferred", "required"],
) -> None:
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
