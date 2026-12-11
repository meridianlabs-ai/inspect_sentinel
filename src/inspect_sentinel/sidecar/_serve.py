from __future__ import annotations

import copy
import io
import json
import logging
import os
import ssl
import sys
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TextIO, cast

import anyio
import click
import uvicorn
import yaml
from click.core import ParameterSource
from inspect_ai.model import ModelConfig
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.applications import Starlette
from uvicorn.config import LOGGING_CONFIG

from .._cli.util import StrictValuesCommand
from .._config import parse_config_file
from .._decorators import eval_only_names
from ..config import sentinel_from_config
from ._eval_endpoint import TOKEN_VARIABLE, eval_routes
from ._exchange import MAX_BODY_BYTES
from ._handler import Handler
from ._host import SidecarHost, judge_model_settings
from ._http import HEALTH_PATH, health_route
from ._load import JUDGING_TIMEOUT, MAX_AGENT_CALLS, RETRY_AFTER
from ._proxy_endpoint import proxy_app
from ._record_log import StdoutRecordLog
from ._registration import MAX_TASK_EXPIRY, MAX_TASK_REGISTRATIONS, read_tasks_folder
from ._reply_stream import KEEPALIVE_SECONDS
from ._sign import TIMESTAMP_WINDOW
from ._state import RUN_EXPIRY, MemoryState
from ._tls import ServerTls, read_tls


@click.command("serve", cls=StrictValuesCommand)
@click.option(
    "--sentinel",
    required=True,
    help="A YAML or JSON configuration file, or the registered name of a monitor or protocol. Beside `sentinel`, the file may hold a `server` stanza with the server's own settings, which the options given here override, and a `tasks_folder`.",
)
@click.option(
    "--model-role",
    multiple=True,
    metavar="ROLE=MODEL",
    help="The model a role generates with, e.g. monitor=anthropic/claude-haiku-4-5. With settings of its own for the role's calls, a mapping with them beside the model, as Inspect takes it: 'monitor={model: anthropic/claude-haiku-4-5, adaptive_connections: 50}'. The settings are those --generate-config takes. May be repeated.",
)
@click.option(
    "--generate-config",
    default=None,
    metavar="FILE",
    help="A YAML or JSON file of settings for every model the sentinel's monitors call, written as Inspect's GenerateConfig: adaptive_connections, max_connections, max_retries, timeout, attempt_timeout, stream_idle_timeout and extra_headers. Any other field stops the sidecar before it listens: one that changes what a judge model generates belongs in the monitor's code. A role's own settings win over these. Without connection settings, a judge model's connections adapt to its provider, up to 300 at once.",
)
@click.option(
    "--host",
    default="127.0.0.1",
    help="The address to listen on.",
)
@click.option(
    "--port",
    type=int,
    default=8900,
    help="The port to listen on.",
)
@click.option(
    "--eval-port",
    type=int,
    default=None,
    metavar="PORT",
    help=f"Serve the endpoint for evals on a port of its own, with a token of its own read from {TOKEN_VARIABLE}, for a deployment where something other than the eval can make model calls through the proxy. By default it shares --port, and the proxy's access control.",
)
@click.option(
    "--health-port",
    type=int,
    default=None,
    metavar="PORT",
    help="Answer health checks on a port of their own as well, over plain HTTP whatever the other ports serve, for a probe that can't present a client certificate. It serves only /health, which every HTTP port answers too.",
)
@click.option(
    "--tls-cert",
    default=None,
    metavar="FILE",
    help="Serve TLS on every port but --health-port, with this certificate, in PEM, followed by any intermediate certificates. Needs --tls-key. Certificates are read at startup, so a new one needs a restart.",
)
@click.option(
    "--tls-key",
    default=None,
    metavar="FILE",
    help="The private key of --tls-cert, in PEM, unencrypted.",
)
@click.option(
    "--tls-client-ca",
    default=None,
    metavar="FILE",
    help="Require a client certificate signed by one of the CAs in this PEM file on the ports proxies call: --port and --envoy-port. --eval-port asks for none, as an eval presents its token instead. A file of several CAs lets certificates from a new CA in while the old one's are still in use.",
)
@click.option(
    "--tls-post-quantum",
    type=click.Choice(["preferred", "required"]),
    default="preferred",
    help="Whether TLS key exchange with a post-quantum component is preferred or required. preferred, the default, takes OpenSSL's own choice, which puts the hybrid X25519MLKEM768 first from OpenSSL 3.5 and accepts traditional key exchange from a client without it. required takes TLS 1.3 alone, with X25519MLKEM768 or MLKEM1024, and refuses traditional key exchange: it needs Python 3.15 or later and OpenSSL 3.5 or later, and, with --envoy-port, --tls-client-ca, as gRPC can't restrict the shim's key exchange and only Envoy, configured with --post-quantum required, may reach it.",
)
@click.option(
    "--envoy-port",
    type=int,
    default=None,
    metavar="PORT",
    help="Serve the Envoy shim, which Envoy's ext_proc filter calls over gRPC, on this port, for a sidecar behind Envoy. Needs the `envoy` extra. `python -m inspect_sentinel.sidecar.envoy` writes Envoy's configuration for it.",
)
@click.option(
    "--envoy-header",
    multiple=True,
    metavar="NAME",
    help="A request header the Envoy shim shows the sentinel, besides Inspect's own. May be repeated. A credential is never shown.",
)
@click.option(
    "--release",
    type=click.Choice(["whole", "early"]),
    default="whole",
    help="How a streamed reply is passed on. whole, the default, holds every reply until the sentinel has judged it. early passes on the text and reasoning before the turn's first tool call as they arrive, and holds the rest of the turn until it has ended and is judged. The sentinel is given the whole turn either way.",
)
@click.option(
    "--keepalive",
    type=float,
    default=KEEPALIVE_SECONDS,
    metavar="SECONDS",
    help=f"Under --release early, how long a client may be sent nothing while a streamed reply is held, after which it is sent a keepalive that every provider SDK skips, so that something between them doesn't close a quiet connection. {KEEPALIVE_SECONDS:g} by default, and 0 for none. A keepalive sends the status, so a turn refused after one is refused with an error event in the stream.",
)
@click.option(
    "--reject-status",
    type=int,
    default=400,
    metavar="STATUS",
    help="The HTTP status a rejected turn is refused with. 400, the default, is final to a client. One a client retries by itself, such as 503, brings it back, and the model is then told of the rejection.",
)
@click.option(
    "--judging-timeout",
    type=float,
    default=JUDGING_TIMEOUT,
    metavar="SECONDS",
    help=f"How much clock time the sidecar may spend judging one HTTP try of an agent's model call: judging its request, and then its reply. The wait for the provider doesn't count, nor does the time a sentinel waits for a person. When it runs out the sentinel is cancelled, and the proxy applies its policy for calls that weren't judged. {JUDGING_TIMEOUT:g} by default, and inf for no limit. Separately, the timeout the client's SDK sends with the request is the deadline of the whole try, the provider's time included, whatever this setting: the sidecar never lengthens it, and when it runs out before the try is judged, the call is refused with a 504, or an error event if the stream has started. Under --release early it stops applying once the client has been sent anything. An approved resend whose client's timeout runs out before dispatch receives a 504 and keeps its approval for the next try.",
)
@click.option(
    "--max-agent-calls",
    type=int,
    default=MAX_AGENT_CALLS,
    metavar="COUNT",
    help=f"How many agent model calls the sidecar judges at once. A request that arrives while that many are being judged is refused at once with a 429 and a Retry-After of {RETRY_AFTER[0]} to {RETRY_AFTER[1]} seconds, which a client's SDK waits before it tries again. A reply is always judged, and a call waiting for a person doesn't count. {MAX_AGENT_CALLS} by default: lower it for a sentinel of many monitors that call a model, and raise it for one of plain rules.",
)
@click.option(
    "--no-eval-results",
    is_flag=True,
    help="Send an Inspect eval only what it acts on: each step's stage, call and decision, and what the turn came to, without the explanations, references, metadata, records or the sentinel's store. A monitor's explanation tells an agent what the monitor looks for, so use this where the eval can't be trusted. The eval is still told how long the judging took and what the judge models' calls cost, by model and role, so it learns which models judge it.",
)
@click.option(
    "--tasks-folder",
    metavar="FOLDER",
    help="A folder of YAML or JSON tasks files, each with a `tasks` list: the tasks registered beforehand, which an eval can't replace: its registration of one is answered as already registered. A request for a sample of one of them that its file doesn't hold is refused.",
)
@click.option(
    "--no-runtime-task-registration",
    is_flag=True,
    help="Take no tasks registered by an eval at task init. Where an eval can't be trusted, tasks are registered beforehand with --tasks-folder instead.",
)
@click.option(
    "--strictness",
    type=click.Choice(["open", "known_tasks", "registered_only"]),
    default="open",
    help="How strict the sidecar is about a request it can't place. Under every setting, a request with an x-inspect-context header must first pass the check of that header: it is refused, and not judged, if the sidecar holds no token for the eval it names, as after a restart or for an eval that never registered, if its timestamp or mac fails the check, or if it names a run another eval started. The setting says what happens to a request that passes, and to one without the header. open, the default, judges each of those, without the task's facts where it holds none. known_tasks refuses a request whose x-inspect-context names a task the sidecar doesn't hold, and judges one without the header. registered_only refuses any request that doesn't name a sample the sidecar holds, including one without the header, such as a grader's or a client's other than an eval's.",
)
@click.option(
    "--task-expiry",
    type=float,
    default=MAX_TASK_EXPIRY,
    metavar="SECONDS",
    help="The longest a task an eval registered is kept once no request has named it, whatever the eval asks. 30 days by default.",
)
@click.option(
    "--max-task-registrations",
    type=int,
    default=MAX_TASK_REGISTRATIONS,
    metavar="COUNT",
    help=f"How many tasks registered by evals are kept at once, and how many evals' tokens. A token is kept until no request has named its eval for --run-expiry, so an eval that has finished holds a place until then, even with runtime registration off. Anything that can reach the endpoint for evals can register, so a registration past this is refused, rather than one still in use dropped. {MAX_TASK_REGISTRATIONS} by default.",
)
@click.option(
    "--max-body-bytes",
    type=int,
    default=MAX_BODY_BYTES,
    metavar="BYTES",
    help="The largest request or reply the proxy may hand over. A larger one is answered with a 413, which a proxy takes as one that couldn't be judged. It has to cover the largest reply the proxy holds, which is sent as base64.",
)
@click.option(
    "--run-expiry",
    type=float,
    default=RUN_EXPIRY,
    metavar="SECONDS",
    help="How long a run's state is kept once no request has named it. A day by default.",
)
@click.option(
    "--run-header",
    default=None,
    metavar="NAME",
    help="A request header whose value names the run of a request no Inspect eval names, such as x-claude-code-session-id, which Claude Code sends with its session's id. Conversations that send the same value are one run: a sentinel's tally counts them together, and a sentinel that ends the run ends them all, a subagent's conversation and one compacted to a new opening included. The proxy must pass the header on (--envoy-header, or the LiteLLM guardrail's sidecar_headers). The caller sets the header, so its value is trusted as the caller is. By default such a run is named by how its conversation opens.",
)
@click.option(
    "--timestamp-window",
    type=float,
    default=TIMESTAMP_WINDOW,
    metavar="SECONDS",
    help=f"How far the timestamp of an Inspect eval's model request, or of its call to the endpoint for evals, may be from the sidecar's clock. One further is refused, so a signature copied from a log is of no use once the window has passed. {TIMESTAMP_WINDOW:g} by default.",
)
@click.option(
    "--review-timeout",
    type=float,
    default=None,
    metavar="SECONDS",
    help="How long a question waits for a person's answer before it expires, when the sentinel asks one during an Inspect eval, which shows the question in its approval UI. A question that expires is answered with caution: rejected if that was offered, otherwise the run is ended. The eval then stops waiting for the person, and its approval panel withdraws the prompt. A console prompt stays open until someone answers, and an ACP client may still show its card: an answer to either is not used. By default a question has no expiry, as a person may take days. The model request is answered at once and doesn't wait meanwhile: the eval keeps a separate request open at the sidecar to learn when the question closes. The wait is not counted against --judging-timeout.",
)
@click.option(
    "--record-log",
    type=click.Choice(["stdout"]),
    default=None,
    help="Write the record log: an entry for each record a monitor or protocol makes, each stage's outcome for a call, and each question for a person, as each happens, for every call, an agent's with no eval included. stdout writes each entry as a line of JSON on standard output, and the sidecar's own logging, its access log included, goes to standard error. The operator's log system keeps the lines, and keeps them from being rewritten. Off by default.",
)
@click.option(
    "--record-log-fallback",
    type=click.Choice(["fail_open", "fail_closed"]),
    default="fail_open",
    help="What the sidecar does once an entry can't be written to the record log, as when standard output is closed. fail_open, the default, carries on and warns on standard error: an agent doesn't stop because its log broke, and the entries' numbers show the gap. fail_closed puts the sidecar out of service until it restarts: each answer waits for the entries made before it, and once one is lost the sidecar hands on only refusals, answers its proxy that the call wasn't judged (unlogged), answers an eval nothing, and fails its health check. It needs --release whole.",
)
@click.pass_context
def serve_command(ctx: click.Context, **_: Any) -> None:
    """Run a sentinel in a sidecar, beside a model proxy."""
    arguments = _arguments(ctx)
    # before the sentinel, and any code of its, is loaded
    entries = reserve_standard_output() if arguments.record_log == "stdout" else None
    serve(handler_from_arguments(arguments, record_log_stream=entries), arguments)


class EnvoySettings(BaseModel):
    """The `envoy` stanza inside `server`: the Envoy shim's settings, which the options that start `--envoy-` set too."""

    model_config = ConfigDict(extra="forbid")

    port: int | None = None
    """The port the Envoy shim serves on, `--envoy-port`."""

    headers: list[str] | None = None
    """The request headers the shim shows the sentinel besides Inspect's own, `--envoy-header`."""


class TlsSettings(BaseModel):
    """The `tls` stanza inside `server`: the certificates the sidecar serves TLS with, which the options that start `--tls-` set too. A relative path is found beside the configuration file."""

    model_config = ConfigDict(extra="forbid")

    cert: str | None = None
    """The certificate served on every port but the health port, `--tls-cert`."""

    key: str | None = None
    """The certificate's private key, `--tls-key`."""

    client_ca: str | None = None
    """The CAs a proxy's client certificate must be signed by, `--tls-client-ca`."""

    post_quantum: Literal["preferred", "required"] | None = None
    """Whether key exchange with a post-quantum component is preferred or required, `--tls-post-quantum`."""


class RoleSettings(BaseModel):
    """A model role with settings of its own, in the `server` stanza's `model_roles`, written as Inspect's run config file writes a role."""

    model_config = ConfigDict(extra="forbid")

    model: str
    """The model the role generates with."""

    config: dict[str, Any] | None = None
    """The operator's settings for the role's calls, as `generate_config` takes them."""


class ServerSettings(BaseModel):
    """The `server` stanza of a configuration file: the server's own settings, beside the sentinel.

    Each key is one of the command-line options, with underscores, and a `--no-` option is the setting turned off. Model roles are `model_roles`, as inspect_ai names them, each a model's name or a model with a `config`. `generate_config` holds the settings for every judge model themselves, where `--generate-config` names a file of them. The Envoy shim's settings are in a stanza of their own, `envoy`, and the certificates in another, `tls`.
    """

    model_config = ConfigDict(extra="forbid")

    model_roles: dict[str, str | RoleSettings] | None = None
    generate_config: dict[str, Any] | None = None
    host: str | None = None
    port: int | None = None
    eval_port: int | None = None
    health_port: int | None = None
    envoy: EnvoySettings | None = None
    tls: TlsSettings | None = None
    reject_status: int | None = None
    judging_timeout: float | None = None
    max_agent_calls: int | None = None
    eval_results: bool | None = None
    runtime_task_registration: bool | None = None
    strictness: Literal["open", "known_tasks", "registered_only"] | None = None
    task_expiry: float | None = None
    max_task_registrations: int | None = None
    max_body_bytes: int | None = None
    run_expiry: float | None = None
    timestamp_window: float | None = None
    review_timeout: float | None = None
    run_header: str | None = None
    release: Literal["whole", "early"] | None = None
    keepalive: float | None = None
    record_log: Literal["stdout"] | None = None
    record_log_fallback: Literal["fail_open", "fail_closed"] | None = None


# each setting of the stanza, with the option that overrides it, by the name
# its value has in `ServeArguments`, and what it sets the option to
_OPTIONS: dict[str, tuple[str, Callable[[Any, Path], Any]]] = {
    "model_roles": (
        "model_role",
        lambda roles, _: [_role_option(role, model) for role, model in roles.items()],
    ),
    # the stanza holds the settings themselves, and the option a file of them
    "generate_config": ("generate_config", lambda settings, _: dict(settings)),
    "envoy_headers": ("envoy_header", lambda names, _: list(names)),
    # a file the stanza names is found beside the configuration file
    **{
        f"tls_{name}": (f"tls_{name}", lambda path, base: str(base / path))
        for name in ("cert", "key", "client_ca")
    },
    "tls_post_quantum": ("tls_post_quantum", lambda value, _: value),
    "eval_results": ("no_eval_results", lambda on, _: not on),
    "runtime_task_registration": (
        "no_runtime_task_registration",
        lambda on, _: not on,
    ),
    **{
        name: (name, lambda value, _: value)
        for name in (
            "host",
            "port",
            "eval_port",
            "health_port",
            "envoy_port",
            "reject_status",
            "judging_timeout",
            "max_agent_calls",
            "strictness",
            "task_expiry",
            "max_task_registrations",
            "max_body_bytes",
            "run_expiry",
            "timestamp_window",
            "review_timeout",
            "run_header",
            "release",
            "keepalive",
            "record_log",
            "record_log_fallback",
        )
    },
}


@dataclass
class ServeArguments:
    """The command line's options, with the configuration file's `server` stanza and `tasks_folder` under them: each option by its name with underscores, as `parse_arguments` gives them."""

    sentinel: str
    sentinel_config: Any
    """What to build the sentinel from: `sentinel` itself, or the `sentinel` of a configuration file that holds more than a sentinel."""

    model_role: list[str]
    generate_config: str | dict[str, Any] | None
    """A file of settings, as the option names one, or the settings themselves, as the stanza holds them."""

    host: str
    port: int
    eval_port: int | None
    health_port: int | None
    tls_cert: str | None
    tls_key: str | None
    tls_client_ca: str | None
    tls_post_quantum: Literal["preferred", "required"]
    envoy_port: int | None
    envoy_header: list[str]
    release: Literal["whole", "early"]
    keepalive: float
    reject_status: int
    judging_timeout: float
    max_agent_calls: int
    no_eval_results: bool
    tasks_folder: str | None
    no_runtime_task_registration: bool
    strictness: Literal["open", "known_tasks", "registered_only"]
    task_expiry: float
    max_task_registrations: int
    max_body_bytes: int
    run_expiry: float
    run_header: str | None
    timestamp_window: float
    review_timeout: float | None
    record_log: Literal["stdout"] | None
    record_log_fallback: Literal["fail_open", "fail_closed"]


def parse_arguments(argv: Sequence[str]) -> ServeArguments:
    """Parse the command line, with the configuration file's `server` stanza and `tasks_folder` under it.

    An option given on the command line wins over the file, and the file wins over the option's default. The tasks folder is found beside the file.

    Args:
        argv: The arguments, without the program's name.

    Raises:
        click.UsageError: If the command line isn't one the options allow.
        ValueError: If the configuration file can't be read, or its stanza holds a setting the sidecar doesn't have.
    """
    with serve_command.make_context("sentinel serve", list(argv)) as ctx:
        return _arguments(ctx)


def _arguments(ctx: click.Context) -> ServeArguments:
    given = dict(ctx.params)
    sentinel, settings, tasks_folder = read_configuration(given["sentinel"])

    def overridden(name: str) -> bool:
        return ctx.get_parameter_source(name) == ParameterSource.COMMANDLINE

    base = Path(given["sentinel"]).resolve().parent
    if tasks_folder is not None and not overridden("tasks_folder"):
        given["tasks_folder"] = str(base / tasks_folder)
    if settings is not None:
        for name, value in _flat(settings.model_dump(exclude_none=True)):
            option, convert = _OPTIONS[name]
            if not overridden(option):
                given[option] = convert(value, base)
    # an option that may be repeated is given as a tuple
    for repeated in ("model_role", "envoy_header"):
        given[repeated] = list(given[repeated])
    arguments = ServeArguments(sentinel_config=sentinel, **given)
    if (
        arguments.record_log is not None
        and arguments.record_log_fallback == "fail_closed"
        and arguments.release == "early"
    ):
        # as the handler would refuse, said before anything is loaded
        raise click.UsageError(
            "--record-log-fallback fail_closed needs --release whole: text released early has gone out before its entries are written.",
            ctx,
        )
    return arguments


def _role_option(role: str, model: str | dict[str, Any]) -> str:
    # a role of the stanza as `--model-role` takes it: its model's name, or a
    # mapping with the role's settings beside the model
    if isinstance(model, str):
        return f"{role}={model}"
    # checked here, where a stray `model` among them can still be told from
    # the role's own
    settings = dict(model.get("config") or {})
    judge_model_settings(settings, f"The model role {role!r}")
    return f"{role}={json.dumps(settings | {'model': model['model']})}"


def _flat(settings: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    # each setting by the name of its option, a stanza's inside it by the
    # stanza's name and its own: `envoy`'s `port` is `envoy_port`
    for name, value in settings.items():
        if name in ("envoy", "tls"):
            for inner, set_to in cast("dict[str, Any]", value).items():
                yield f"{name}_{inner}", set_to
        else:
            yield name, value


def read_configuration(config: str) -> tuple[Any, ServerSettings | None, str | None]:
    """Read a configuration file: the sentinel, the `server` stanza and the `tasks_folder`.

    Args:
        config: A YAML or JSON configuration file, or the registered name of a monitor or protocol.

    Returns:
        What to build the sentinel from, which is `config` itself unless the file holds more than a sentinel; the `server` stanza's settings, or None; and the tasks folder as the file names it, or None.

    Raises:
        ValueError: If the file has keys other than `sentinel`, `server` and `tasks_folder`, or its stanza holds a setting the server doesn't have.
    """
    path = Path(config)
    if not path.is_file():
        # a registered name, which the core loader finds
        return config, None, None
    # read as the core loader reads a sentinel file, so that a key given
    # twice is an error here too, rather than the last one silently winning
    content = parse_config_file(str(path))
    if not isinstance(content, dict) or set(cast("dict[str, Any]", content)) == {
        "sentinel"
    }:
        # the core loader reads a file of only a sentinel, as an eval does
        return config, None, None
    content = cast("dict[str, Any]", content)
    if "sentinel" not in content or not set(content) <= _KEYS:
        raise ValueError(
            f"{config}: a configuration file holds `sentinel`, and may hold `server` and `tasks_folder`, and nothing else."
        )
    try:
        settings = ServerSettings.model_validate(content.get("server") or {})
    except ValidationError as ex:
        raise ValueError(f"{config}: the server stanza doesn't fit: {ex}") from None
    folder = content.get("tasks_folder")
    if folder is not None and not isinstance(folder, str):
        raise ValueError(f"{config}: `tasks_folder` is a folder's path.")
    return content["sentinel"], settings, folder


_KEYS = frozenset({"sentinel", "server", "tasks_folder"})


def handler_from_arguments(
    arguments: ServeArguments, *, record_log_stream: TextIO | None = None
) -> Handler:
    """Build the handler the arguments describe.

    Args:
        arguments: The command line's options, as `parse_arguments` gives them.
        record_log_stream: Where a record log on standard output is written, as `reserve_standard_output` gives it. The process's standard output, as it is at each write, if None.

    Raises:
        ValueError: If a `--model-role` is not `ROLE=MODEL` or `ROLE={model: MODEL, ...}`, a setting for a judge model is not one the sidecar takes, two roles give one connection pool different settings, the sentinel configuration or a tasks file is invalid, or the sentinel holds a monitor or protocol declared `portable=False`.
    """
    roles: dict[str, str | ModelConfig] = {}
    for role in arguments.model_role:
        name, model = _model_role(str(role))
        roles[name] = model
    generate_config = arguments.generate_config
    if isinstance(generate_config, str):
        # the option names a file, where the stanza holds the settings
        read = parse_config_file(generate_config)
        if not isinstance(read, dict):
            raise ValueError(
                f"{generate_config}: a generate config file holds a mapping of settings."
            )
        generate_config = cast("dict[str, Any]", read)
    sentinel = sentinel_from_config(arguments.sentinel_config)
    eval_only = sorted(eval_only_names(sentinel))
    if eval_only:
        raise ValueError(
            f"The sentinel holds {', '.join(eval_only)}, declared `portable=False`, which runs only in an eval's process. "
            "No sample runs in a sidecar, so what it reaches for there, such as `sandbox()`, `store()` or `transcript()`, isn't the eval's. "
            "Take it out of this sidecar's sentinel, or make it portable."
        )
    return Handler(
        sentinel,
        host=SidecarHost(
            roles,
            generate_config=judge_model_settings(generate_config, "generate_config")
            if generate_config is not None
            else None,
        ),
        state=MemoryState(expiry=arguments.run_expiry),
        reject_status=arguments.reject_status,
        judging_timeout=arguments.judging_timeout,
        max_agent_calls=arguments.max_agent_calls,
        eval_results=not arguments.no_eval_results,
        tasks=read_tasks_folder(arguments.tasks_folder)
        if arguments.tasks_folder
        else None,
        runtime_task_registration=not arguments.no_runtime_task_registration,
        strictness=arguments.strictness,
        task_expiry=arguments.task_expiry,
        max_task_registrations=arguments.max_task_registrations,
        max_registration_bytes=arguments.max_body_bytes,
        release=arguments.release,
        keepalive=arguments.keepalive or None,
        timestamp_window=arguments.timestamp_window,
        review_timeout=arguments.review_timeout,
        run_header=arguments.run_header,
        record_log=StdoutRecordLog(record_log_stream)
        if arguments.record_log == "stdout"
        else None,
        record_log_fallback=arguments.record_log_fallback,
    )


def _model_role(role: str) -> tuple[str, str | ModelConfig]:
    # `ROLE=MODEL`, or `ROLE={model: MODEL, ...}` with the role's settings
    # beside the model, in YAML or JSON, as `inspect eval --model-role` takes it
    name, sep, model = role.partition("=")
    model = model.strip()
    if not sep or not name or not model:
        raise ValueError(
            f"--model-role takes ROLE=MODEL or ROLE={{model: MODEL, ...}}, not {role!r}."
        )
    if not model.startswith("{"):
        return name, model
    try:
        given = yaml.safe_load(model)
    except yaml.YAMLError as ex:
        raise ValueError(
            f"--model-role {name}: the mapping can't be read: {ex}"
        ) from None
    settings = dict(cast("dict[str, Any]", given)) if isinstance(given, dict) else {}
    named = settings.pop("model", None)
    if not isinstance(named, str) or not named:
        raise ValueError(
            f"--model-role {name}: a mapping names the role's model, as in {{model: MODEL}}."
        )
    return name, ModelConfig(
        model=named,
        config=judge_model_settings(settings, f"The model role {name!r}"),
    )


@dataclass(frozen=True)
class Listener:
    """An app the sidecar serves, the port it serves it on, and how."""

    app: Starlette
    port: int

    tls: bool = True
    """Whether it is served over TLS, when the sidecar has a certificate. The health port is plain whatever the others are."""

    client_certificate: bool = False
    """Whether a client certificate is required, when the sidecar has CAs to check one against: on the ports proxies call."""


def apps(
    handler: Handler, arguments: ServeArguments, tls: ServerTls | None = None
) -> list[Listener]:
    """The apps to serve, each on its port: the endpoints for proxies and for evals together, or each on a port of its own, and the health port if it has one.

    Args:
        handler: The handler a proxy's requests and replies are put to.
        arguments: The command line's options, as `parse_arguments` gives them.
        tls: The certificates the sidecar serves with, whose expiry a health check reports as it nears, or None.

    Raises:
        ValueError: If the endpoint for evals has a port of its own, and no token is set for it.
    """
    notice = tls.notice if tls is not None else None
    proxy = proxy_app(
        handler, max_body_bytes=arguments.max_body_bytes, health_notice=notice
    )

    def out_of_service() -> bool:
        return handler.record_log_failed

    results = not arguments.no_eval_results
    health = (
        [
            Listener(
                Starlette(routes=[health_route(notice, out_of_service)]),
                arguments.health_port,
                tls=False,
            )
        ]
        if arguments.health_port is not None
        else []
    )
    if arguments.eval_port is None:
        evals = eval_routes(
            handler, max_body_bytes=arguments.max_body_bytes, results=results
        )
        # with the proxy app's lifespan, in which its reply streams run
        return [
            Listener(
                Starlette(
                    routes=[*proxy.routes, *evals],
                    lifespan=proxy.router.lifespan_context,
                ),
                arguments.port,
                client_certificate=True,
            ),
            *health,
        ]
    token = os.environ.get(TOKEN_VARIABLE, "")
    if not token:
        raise ValueError(
            f"The endpoint for evals has a port of its own, and needs a token of its own in {TOKEN_VARIABLE}."
        )
    evals = eval_routes(
        handler,
        max_body_bytes=arguments.max_body_bytes,
        token=token,
        results=results,
    )
    return [
        Listener(proxy, arguments.port, client_certificate=True),
        # an eval presents its token, and no client certificate
        Listener(
            Starlette(routes=[*evals, health_route(notice, out_of_service)]),
            arguments.eval_port,
        ),
        *health,
    ]


def serve(handler: Handler, arguments: ServeArguments) -> None:
    """Serve the endpoints for proxies and for evals, the Envoy shim if it has a port, and the health port if it has one.

    Args:
        handler: The handler a proxy's requests and replies are put to.
        arguments: The command line's options, as `parse_arguments` gives them.

    Raises:
        ValueError: If the Envoy shim has a port, and the `envoy` extra isn't installed; the endpoint for evals has a port of its own, and no token is set for it; or the TLS options are incomplete, name files that don't hold a certificate, its key and CAs, or ask for what this Python or the shim can't enforce.
    """
    _quiet_health_checks()
    log_config = (
        _logging_on_stderr() if arguments.record_log == "stdout" else LOGGING_CONFIG
    )
    try:
        # built here, so that a sidecar that can't serve still writes the
        # entries it made, its record log's start among them
        tls = read_tls(
            arguments.tls_cert,
            arguments.tls_key,
            arguments.tls_client_ca,
            arguments.tls_post_quantum,
        )
        servers = [
            uvicorn.Server(_config(listener, arguments.host, tls, log_config))
            for listener in apps(handler, arguments, tls)
        ]
        shim = _envoy_shim(handler, arguments, tls)
        anyio.run(_serve_all, servers, shim, handler, tls)
    except KeyboardInterrupt:
        # a server that stops for Ctrl-C raises it again once it has stopped,
        # and stopping is what was asked, as `uvicorn.run` takes it
        pass
    finally:
        # the record log's last entries, for as long as a destination that
        # stopped taking them is worth waiting for, and what was lost said
        handler.close_record_log(_FLUSH_WAIT)


_FLUSH_WAIT = 10.0
"""How long a sidecar that stops waits for its record log's last entries to be written, in seconds."""


def reserve_standard_output() -> TextIO:
    """Keep the process's standard output for the record log alone, from now on.

    The returned stream writes to what standard output was. Standard output itself is then standard error, so that anything else written there, as by `print()` in a sentinel's own code or by a library, at load or while judging, never comes between the record log's entries. Where standard error wasn't open, it is a discard, and so is standard output where standard error can't take its place. Call it before the sentinel is loaded.

    Where standard output wasn't open, as when the sidecar was started with it closed, the returned stream fails every write, so the record log finds it can't write each entry and each call is as `record_log_fallback` says, and standard output is standard error, so that the sidecar still starts.
    """
    if sys.stderr is None:
        # Standard error wasn't open: it is a discard, from its own descriptor
        # on, which nothing reserved below can then be given.
        nothing = os.open(os.devnull, os.O_WRONLY)
        if nothing != _STDERR:
            os.dup2(nothing, _STDERR)
            os.close(nothing)
        sys.stderr = os.fdopen(_STDERR, "w", encoding="utf-8")
    stdout = sys.stdout
    if stdout is None:
        sys.stdout = sys.stderr
        return cast(TextIO, _Unavailable())
    try:
        stdout.flush()
        out = stdout.fileno()
        kept = os.fdopen(os.dup(out), "w", encoding="utf-8")
    except (OSError, ValueError):
        sys.stdout = sys.stderr
        return cast(TextIO, _Unavailable())
    try:
        os.dup2(sys.stderr.fileno(), out)
    except (OSError, ValueError):
        # nothing else may reach the record log's stream, so what else is
        # written to standard output is discarded
        nothing = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nothing, out)
        os.close(nothing)
    return kept


_STDERR = 2


class _Unavailable(io.TextIOBase):
    # standard output that wasn't open when the sidecar started
    def write(self, s: str) -> int:
        raise OSError("Standard output wasn't open when the sidecar started.")


def _config(
    listener: Listener,
    host: str,
    tls: ServerTls | None,
    log_config: dict[str, Any],
) -> uvicorn.Config:
    if tls is None or not listener.tls:
        return uvicorn.Config(
            listener.app, host=host, port=listener.port, log_config=log_config
        )
    cas = tls.client_ca_certs if listener.client_certificate else None
    config = uvicorn.Config(
        listener.app,
        host=host,
        port=listener.port,
        log_config=log_config,
        ssl_certfile=tls.cert,
        ssl_keyfile=tls.key,
        ssl_cert_reqs=ssl.CERT_REQUIRED if cas is not None else ssl.CERT_NONE,
        # None keeps the TLS 1.2 suites Python's ssl starts with, its own or
        # the system's policy, which `restrict` narrows, where older uvicorn
        # releases set "TLSv1"
        ssl_ciphers=None,
    )
    # uvicorn makes the context when it loads, and loads only once, so the
    # context it serves with is given the CAs as they were checked, rather
    # than reading their file again, and held to `post_quantum`
    config.load()
    assert config.ssl is not None
    if cas is not None:
        config.ssl.load_verify_locations(cadata=cas.decode("ascii"))
    tls.restrict(config.ssl)
    return config


class _GrpcServer(Protocol):
    async def start(self) -> None: ...

    async def stop(self, grace: float | None) -> None: ...


def _envoy_shim(
    handler: Handler, arguments: ServeArguments, tls: ServerTls | None
) -> Callable[[], Awaitable[_GrpcServer]] | None:
    # starts the shim's server, in the event loop it serves in
    port = arguments.envoy_port
    if port is None:
        return None
    if tls is not None and tls.post_quantum == "required" and tls.client_ca is None:
        raise ValueError(
            "--tls-post-quantum required with --envoy-port needs --tls-client-ca: gRPC can't restrict the shim's key exchange, so only Envoy may reach it, whose configuration, written with --post-quantum required, offers post-quantum key exchange alone."
        )
    try:
        from .envoy._shim import bind_envoy_server
    except ImportError as ex:
        raise ValueError(
            f"--envoy-port needs the `envoy` extra: pip install 'inspect_sentinel[envoy]' ({ex})."
        ) from None

    async def start_shim() -> _GrpcServer:
        shim = bind_envoy_server(
            handler,
            host=arguments.host,
            port=port,
            max_body_bytes=arguments.max_body_bytes,
            headers=arguments.envoy_header,
            tls=tls,
        )
        await shim.server.start()
        # beside uvicorn's line for each endpoint, which says where it listens,
        # and so the port the system chose for port 0
        log = logging.getLogger("uvicorn.error")
        log.info("Envoy shim running on %s", shim.address)
        if tls is not None and tls.post_quantum == "required":
            log.warning(
                "The Envoy shim can't refuse traditional key exchange itself, as gRPC can't restrict it: "
                "it takes what a client with a certificate from --tls-client-ca offers, so give one only to Envoy, "
                "and write Envoy's configuration with --post-quantum required."
            )
        return shim.server

    return start_shim


_SHIM_GRACE = 5.0
"""How long the Envoy shim's open streams are given to finish when the sidecar stops, in seconds."""


async def _serve_all(
    servers: list[uvicorn.Server],
    shim: Callable[[], Awaitable[_GrpcServer]] | None = None,
    handler: Handler | None = None,
    tls: ServerTls | None = None,
) -> None:
    if handler is not None:
        # The judging of a model call paused for a person runs in the handler's
        # own tasks, which are open for as long as this block is, whichever
        # server the call's exchange came through.
        async with handler.serving():
            await _serve_all(servers, shim, tls=tls)
        return

    async def until_one_stops(server: uvicorn.Server) -> None:
        await server.serve()
        # one signal stops only the server that caught it
        for other in servers:
            other.should_exit = True

    envoy = await shim() if shim is not None else None
    try:
        async with anyio.create_task_group() as warnings:
            if tls is not None:
                warnings.start_soon(_warn_of_expiry, tls)
            async with anyio.create_task_group() as group:
                for server in servers:
                    group.start_soon(until_one_stops, server)
            warnings.cancel_scope.cancel()
    finally:
        if envoy is not None:
            # the HTTP servers have stopped, on a signal, and the shim with them
            with anyio.CancelScope(shield=True):
                await envoy.stop(_SHIM_GRACE)


def _logging_on_stderr() -> dict[str, Any]:
    # uvicorn writes its access log to standard output, where the record log's
    # entries go, which are then alone there
    config = copy.deepcopy(LOGGING_CONFIG)
    for handler in config["handlers"].values():
        if handler.get("stream") == "ext://sys.stdout":
            handler["stream"] = "ext://sys.stderr"
    return config


# how often the sidecar checks whether its certificates are about to expire,
# in seconds
_EXPIRY_CHECK = 24 * 60 * 60.0


async def _warn_of_expiry(tls: ServerTls) -> None:
    # at startup, and then each day for as long as the sidecar runs
    while True:
        warning = tls.warning()
        if warning is not None:
            logging.getLogger("uvicorn.error").warning(warning)
        await anyio.sleep(_EXPIRY_CHECK)


class _HealthCheckFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn's access record holds the client, the method, the path with
        # its query, the HTTP version and the status
        args = record.args
        if not isinstance(args, tuple) or len(args) != 5:
            return True
        return str(args[2]).partition("?")[0] != HEALTH_PATH


def _quiet_health_checks() -> None:
    # a probe arrives every few seconds for as long as the sidecar runs, and
    # its line in the access log would bury the proxy's requests
    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(kept, _HealthCheckFilter) for kept in access.filters):
        access.addFilter(_HealthCheckFilter())
