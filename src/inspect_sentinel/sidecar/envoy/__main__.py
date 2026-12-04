"""Write Envoy's configuration for the sidecar's Envoy shim."""

import argparse
import sys
from pathlib import PurePosixPath

from .. import certs
from .._exchange import MAX_BODY_BYTES
from ._config import CA_FILE, ENVOY_VERSION, MESSAGE_TIMEOUT, envoy_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m inspect_sentinel.sidecar.envoy",
        description=f"Write Envoy's configuration, for Envoy {ENVOY_VERSION}, to put the sidecar in front of model providers.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="The port Envoy listens on."
    )
    parser.add_argument(
        "--sidecar-host", default="127.0.0.1", help="Where Envoy reaches the sidecar."
    )
    parser.add_argument(
        "--sidecar-port",
        type=int,
        default=8900,
        help="Where Envoy sends /sentinel/: the sidecar's --port, or its --eval-port where it has one, unless --no-eval-endpoint.",
    )
    parser.add_argument(
        "--shim-port", type=int, default=8902, help="The sidecar's --envoy-port."
    )
    parser.add_argument(
        "--anthropic",
        default="https://api.anthropic.com",
        metavar="URL",
        help="Anthropic's API. An http URL is reached without TLS.",
    )
    parser.add_argument(
        "--openai",
        default="https://api.openai.com",
        metavar="URL",
        help="OpenAI's API. An http URL is reached without TLS.",
    )
    parser.add_argument(
        "--no-anthropic", action="store_true", help="Leave Anthropic's routes out."
    )
    parser.add_argument(
        "--no-openai", action="store_true", help="Leave OpenAI's routes out."
    )
    parser.add_argument(
        "--max-body-bytes",
        type=int,
        default=MAX_BODY_BYTES,
        metavar="BYTES",
        help="The largest request Envoy holds while it is judged: the sidecar's --max-body-bytes.",
    )
    parser.add_argument(
        "--message-timeout",
        type=float,
        default=MESSAGE_TIMEOUT,
        metavar="SECONDS",
        help="How long Envoy waits for a request to be judged, at most an hour, the default.",
    )
    parser.add_argument(
        "--ca-file",
        default=CA_FILE,
        metavar="PATH",
        help="The certificates Envoy trusts a provider's to be signed by, in Envoy's file system.",
    )
    parser.add_argument(
        "--no-eval-endpoint",
        action="store_true",
        help="Route no /sentinel/ to the sidecar, whose endpoint for evals has a port of its own (its --eval-port), which an eval reaches directly.",
    )
    parser.add_argument(
        "--sidecar-tls",
        metavar="FOLDER",
        help=f"Reach the sidecar over TLS, with the files `python -m inspect_sentinel.sidecar.certs` makes in FOLDER, in Envoy's file system: {certs.CA_FILE}, the CA the sidecar's certificate is checked against, and {certs.ENVOY_CERT} and {certs.ENVOY_KEY}, Envoy's client certificate and key. The options below name each file instead.",
    )
    parser.add_argument(
        "--sidecar-ca",
        metavar="PATH",
        help="Reach the sidecar over TLS, checking its certificate against the CAs in this file, in Envoy's file system.",
    )
    parser.add_argument(
        "--sidecar-client-cert",
        metavar="PATH",
        help="The client certificate Envoy presents to the sidecar, for its --tls-client-ca, in Envoy's file system.",
    )
    parser.add_argument(
        "--sidecar-client-key",
        metavar="PATH",
        help="The private key of --sidecar-client-cert, in Envoy's file system.",
    )
    parser.add_argument(
        "--sidecar-name",
        metavar="NAME",
        help="The host name or IP address the sidecar's certificate must carry, if not --sidecar-host.",
    )
    parser.add_argument(
        "--listener-cert",
        metavar="PATH",
        help="Serve TLS 1.2 or later on Envoy's own port, with this certificate, in Envoy's file system. Needs --listener-key.",
    )
    parser.add_argument(
        "--listener-key",
        metavar="PATH",
        help="The private key of --listener-cert, in Envoy's file system.",
    )
    parser.add_argument(
        "--listener-client-ca",
        metavar="PATH",
        help="Require a client certificate signed by one of the CAs in this file of every agent that calls Envoy. Needs --listener-cert.",
    )
    parser.add_argument(
        "--post-quantum",
        choices=["preferred", "required"],
        default="preferred",
        help="Whether TLS key exchange with a post-quantum component is preferred or required, to the sidecar, to a provider and on the listener, wherever TLS is used; a plain one, such as an http provider, stays plain. A provider with an https URL is reached over TLS 1.3 under either. preferred, the default, offers the hybrid X25519MLKEM768 first and also takes X25519 and P-256. required takes TLS 1.3 alone, with X25519MLKEM768 or MLKEM1024, and refuses traditional key exchange. Where Envoy reaches the sidecar over TLS (--sidecar-tls or --sidecar-ca), give the sidecar --tls-post-quantum required and --tls-client-ca to match.",
    )
    arguments = parser.parse_args()
    for option in (
        "sidecar_tls",
        "sidecar_ca",
        "sidecar_client_cert",
        "sidecar_client_key",
        "sidecar_name",
        "listener_cert",
        "listener_key",
        "listener_client_ca",
    ):
        # an empty value, as from an unset variable, would turn TLS off
        if getattr(arguments, option) == "":
            parser.error(f"--{option.replace('_', '-')} is empty.")
    folder = (
        PurePosixPath(arguments.sidecar_tls)
        if arguments.sidecar_tls is not None
        else None
    )
    try:
        sys.stdout.write(
            envoy_yaml(
                port=arguments.port,
                sidecar_host=arguments.sidecar_host,
                sidecar_port=arguments.sidecar_port,
                shim_port=arguments.shim_port,
                anthropic=None if arguments.no_anthropic else arguments.anthropic,
                openai=None if arguments.no_openai else arguments.openai,
                max_body_bytes=arguments.max_body_bytes,
                message_timeout=arguments.message_timeout,
                ca_file=arguments.ca_file,
                eval_endpoint=not arguments.no_eval_endpoint,
                sidecar_ca=arguments.sidecar_ca or _in(folder, certs.CA_FILE),
                sidecar_client_cert=arguments.sidecar_client_cert
                or _in(folder, certs.ENVOY_CERT),
                sidecar_client_key=arguments.sidecar_client_key
                or _in(folder, certs.ENVOY_KEY),
                sidecar_name=arguments.sidecar_name,
                listener_cert=arguments.listener_cert,
                listener_key=arguments.listener_key,
                listener_client_ca=arguments.listener_client_ca,
                post_quantum=arguments.post_quantum,
            )
        )
    except ValueError as ex:
        parser.error(str(ex))


def _in(folder: PurePosixPath | None, name: str) -> str | None:
    return str(folder / name) if folder is not None else None


main()
