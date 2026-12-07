from __future__ import annotations

import argparse
import copy
import io
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, TextIO, cast

import anyio
import uvicorn
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.applications import Starlette
from uvicorn.config import LOGGING_CONFIG

from .._config import parse_config_file
from .._decorators import eval_only_names
from ..config import sentinel_from_config
from ._eval_endpoint import TOKEN_VARIABLE, eval_routes
from ._exchange import MAX_BODY_BYTES
from ._handler import Handler
from ._host import SidecarHost
from ._http import HEALTH_PATH, health_route
from ._proxy_endpoint import proxy_app
from ._record_log import StdoutRecordLog
from ._registration import MAX_TASK_EXPIRY, MAX_TASK_REGISTRATIONS, read_tasks_folder
from ._reply_stream import KEEPALIVE_SECONDS
from ._sign import TIMESTAMP_WINDOW
from ._state import RUN_EXPIRY, MemoryState


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of the sidecar's command line.

    Args:
        parser: The parser to add them to.
    """
    parser.add_argument(
        "--sentinel",
        required=True,
        help="A YAML or JSON configuration file, or the registered name of a monitor or protocol. Beside `sentinel`, the file may hold a `server` stanza with the server's own settings, which the options given here override, and a `tasks_folder`.",
    )
    parser.add_argument(
        "--model-role",
        action="append",
        default=[],
        metavar="ROLE=MODEL",
        help="The model a role generates with, e.g. monitor=anthropic/claude-haiku-4-5. May be repeated.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="The address to listen on.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8900,
        help="The port to listen on.",
    )
    parser.add_argument(
        "--eval-port",
        type=int,
        default=None,
        metavar="PORT",
        help=f"Serve the endpoint for evals on a port of its own, with a token of its own read from {TOKEN_VARIABLE}, for a deployment where something other than the eval can make model calls through the proxy. By default it shares --port, and the proxy's access control.",
    )
    parser.add_argument(
        "--envoy-port",
        type=int,
        default=None,
        metavar="PORT",
        help="Serve the Envoy shim, which Envoy's ext_proc filter calls over gRPC, on this port, for a sidecar behind Envoy. Needs the `envoy` extra. `python -m inspect_sentinel.sidecar.envoy` writes Envoy's configuration for it.",
    )
    parser.add_argument(
        "--envoy-header",
        action="append",
        default=[],
        metavar="NAME",
        help="A request header the Envoy shim shows the sentinel, besides Inspect's own. May be repeated. A credential is never shown.",
    )
    parser.add_argument(
        "--release",
        choices=["whole", "early"],
        default="whole",
        help="How a streamed reply is passed on. whole, the default, holds every reply until the sentinel has judged it. early passes on the text and reasoning before the turn's first tool call as they arrive, and holds the rest of the turn until it has ended and is judged. The sentinel is given the whole turn either way.",
    )
    parser.add_argument(
        "--keepalive",
        type=float,
        default=KEEPALIVE_SECONDS,
        metavar="SECONDS",
        help=f"Under --release early, how long a client may be sent nothing while a streamed reply is held, after which it is sent a keepalive that every provider SDK skips, so that something between them doesn't close a quiet connection. {KEEPALIVE_SECONDS:g} by default, and 0 for none. A keepalive sends the status, so a turn refused after one is refused with an error event in the stream.",
    )
    parser.add_argument(
        "--reject-status",
        type=int,
        default=400,
        metavar="STATUS",
        help="The HTTP status a rejected turn is refused with. 400, the default, is final to a client. One a client retries by itself, such as 503, brings it back, and the model is then told of the rejection.",
    )
    parser.add_argument(
        "--judging-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="The longest the sentinel may take to judge one request or one reply, after which it is cancelled and the proxy is told it couldn't be judged. There is no limit by default: the sentinel finishes however long it takes.",
    )
    parser.add_argument(
        "--no-eval-results",
        action="store_true",
        help="Send an Inspect eval only what it acts on: each step's stage, call and decision, and what the turn came to, without the explanations, references, metadata, records or the sentinel's store. A monitor's explanation tells an agent what the monitor looks for, so use this where the eval can't be trusted. The eval is still told how long the judging took and what the judge models' calls cost, by model and role, so it learns which models judge it.",
    )
    parser.add_argument(
        "--tasks-folder",
        metavar="FOLDER",
        help="A folder of YAML or JSON tasks files, each with a `tasks` list: the tasks registered beforehand, which an eval can't replace: its registration of one is answered as already registered. A request for a sample of one of them that its file doesn't hold is refused.",
    )
    parser.add_argument(
        "--no-runtime-task-registration",
        action="store_true",
        help="Take no tasks registered by an eval at task init. Where an eval can't be trusted, tasks are registered beforehand with --tasks-folder instead.",
    )
    parser.add_argument(
        "--strictness",
        choices=["open", "known_tasks", "registered_only"],
        default="open",
        help="How strict the sidecar is about a request it can't place. Under every setting, a request with an x-inspect-context header must first pass the check of that header: it is refused, and not judged, if the sidecar holds no token for the eval it names, as after a restart or for an eval that never registered, if its timestamp or mac fails the check, or if it names a run another eval started. The setting says what happens to a request that passes, and to one without the header. open, the default, judges each of those, without the task's facts where it holds none. known_tasks refuses a request whose x-inspect-context names a task the sidecar doesn't hold, and judges one without the header. registered_only refuses any request that doesn't name a sample the sidecar holds, including one without the header, such as a grader's or a client's other than an eval's.",
    )
    parser.add_argument(
        "--task-expiry",
        type=float,
        default=MAX_TASK_EXPIRY,
        metavar="SECONDS",
        help="The longest a task an eval registered is kept once no request has named it, whatever the eval asks. 30 days by default.",
    )
    parser.add_argument(
        "--max-task-registrations",
        type=int,
        default=MAX_TASK_REGISTRATIONS,
        metavar="COUNT",
        help=f"How many tasks registered by evals are kept at once, and how many evals' tokens. A token is kept until no request has named its eval for --run-expiry, so an eval that has finished holds a place until then, even with runtime registration off. Anything that can reach the endpoint for evals can register, so a registration past this is refused, rather than one still in use dropped. {MAX_TASK_REGISTRATIONS} by default.",
    )
    parser.add_argument(
        "--max-body-bytes",
        type=int,
        default=MAX_BODY_BYTES,
        metavar="BYTES",
        help="The largest request or reply the proxy may hand over. A larger one is answered with a 413, which a proxy takes as one that couldn't be judged. It has to cover the largest reply the proxy holds, which is sent as base64.",
    )
    parser.add_argument(
        "--run-expiry",
        type=float,
        default=RUN_EXPIRY,
        metavar="SECONDS",
        help="How long a run's state is kept once no request has named it. A day by default.",
    )
    parser.add_argument(
        "--run-header",
        default=None,
        metavar="NAME",
        help="A request header whose value names the run of a request no Inspect eval names, such as x-claude-code-session-id, which Claude Code sends with its session's id. Conversations that send the same value are one run: a sentinel's tally counts them together, and a sentinel that ends the run ends them all, a subagent's conversation and one compacted to a new opening included. The proxy must pass the header on (--envoy-header, or the LiteLLM guardrail's sidecar_headers). The caller sets the header, so its value is trusted as the caller is. By default such a run is named by how its conversation opens.",
    )
    parser.add_argument(
        "--timestamp-window",
        type=float,
        default=TIMESTAMP_WINDOW,
        metavar="SECONDS",
        help=f"How far the timestamp of an Inspect eval's model request, or of its call to the endpoint for evals, may be from the sidecar's clock. One further is refused, so a signature copied from a log is of no use once the window has passed. {TIMESTAMP_WINDOW:g} by default.",
    )
    parser.add_argument(
        "--review-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="How long a question waits for a person's answer before it expires, when the sentinel asks one during an Inspect eval, which shows the question in its approval UI. A question that expires is answered with caution: rejected if that was offered, otherwise the run is ended. The eval then stops waiting for the person, and its approval panel withdraws the prompt. A console prompt stays open until someone answers, and an ACP client may still show its card: an answer to either is not used. By default a question has no expiry, as a person may take days. The model request is answered at once and doesn't wait meanwhile: the eval keeps a separate request open at the sidecar to learn when the question closes. The wait is not counted against --judging-timeout.",
    )
    parser.add_argument(
        "--record-log",
        choices=["stdout"],
        default=None,
        help="Write the record log: an entry for each record a monitor or protocol makes, each stage's outcome for a call, and each question for a person, as each happens, for every call, an agent's with no eval included. stdout writes each entry as a line of JSON on standard output, and the sidecar's own logging, its access log included, goes to standard error. The operator's log system keeps the lines, and keeps them from being rewritten. Off by default.",
    )
    parser.add_argument(
        "--record-log-fallback",
        choices=["fail_open", "fail_closed"],
        default="fail_open",
        help="What the sidecar does once an entry can't be written to the record log, as when standard output is closed. fail_open, the default, carries on and warns on standard error: an agent doesn't stop because its log broke, and the entries' numbers show the gap. fail_closed puts the sidecar out of service until it restarts: each answer waits for the entries made before it, and once one is lost the sidecar hands on only refusals, answers its proxy that the call wasn't judged (unlogged), answers an eval nothing, and fails its health check. It needs --release whole.",
    )


class EnvoySettings(BaseModel):
    """The `envoy` stanza inside `server`: the Envoy shim's settings, which the options that start `--envoy-` set too."""

    model_config = ConfigDict(extra="forbid")

    port: int | None = None
    """The port the Envoy shim serves on, `--envoy-port`."""

    headers: list[str] | None = None
    """The request headers the shim shows the sentinel besides Inspect's own, `--envoy-header`."""


class ServerSettings(BaseModel):
    """The `server` stanza of a configuration file: the server's own settings, beside the sentinel.

    Each key is one of the command-line options, with underscores, and a `--no-` option is the setting turned off. Model roles are `model_roles`, as inspect_ai names them. The Envoy shim's settings are in a stanza of their own, `envoy`.
    """

    model_config = ConfigDict(extra="forbid")

    model_roles: dict[str, str] | None = None
    host: str | None = None
    port: int | None = None
    eval_port: int | None = None
    envoy: EnvoySettings | None = None
    reject_status: int | None = None
    judging_timeout: float | None = None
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


# each setting of the stanza, with the option that overrides it, and what it
# sets the option to
_OPTIONS: dict[str, tuple[str, str, Callable[[Any, Path], Any]]] = {
    "model_roles": (
        "--model-role",
        "model_role",
        lambda roles, _: [f"{role}={model}" for role, model in roles.items()],
    ),
    "envoy_headers": ("--envoy-header", "envoy_header", lambda names, _: list(names)),
    "eval_results": ("--no-eval-results", "no_eval_results", lambda on, _: not on),
    "runtime_task_registration": (
        "--no-runtime-task-registration",
        "no_runtime_task_registration",
        lambda on, _: not on,
    ),
    **{
        name: (f"--{name.replace('_', '-')}", name, lambda value, _: value)
        for name in (
            "host",
            "port",
            "eval_port",
            "envoy_port",
            "reject_status",
            "judging_timeout",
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


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line, with the configuration file's `server` stanza and `tasks_folder` under it.

    An option given on the command line wins over the file, and the file wins over the option's default. The tasks folder is found beside the file.

    Args:
        argv: The arguments, without the program's name. The process's own if not given.

    Raises:
        ValueError: If the configuration file can't be read, or its stanza holds a setting the sidecar doesn't have.
    """
    given = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m inspect_sentinel.sidecar",
        description="Run a sentinel in a sidecar, beside a model proxy.",
        # an abbreviated option would go unnoticed as overriding the stanza
        allow_abbrev=False,
    )
    add_arguments(parser)
    arguments = parser.parse_args(given)
    sentinel, settings, tasks_folder = read_configuration(arguments.sentinel)
    arguments.sentinel_config = sentinel

    def overridden(option: str) -> bool:
        return any(arg == option or arg.startswith(f"{option}=") for arg in given)

    base = Path(arguments.sentinel).resolve().parent
    if tasks_folder is not None and not overridden("--tasks-folder"):
        arguments.tasks_folder = str(base / tasks_folder)
    if settings is not None:
        for name, value in _flat(settings.model_dump(exclude_none=True)):
            option, dest, convert = _OPTIONS[name]
            if not overridden(option):
                setattr(arguments, dest, convert(value, base))
    if (
        arguments.record_log is not None
        and arguments.record_log_fallback == "fail_closed"
        and arguments.release == "early"
    ):
        # as the handler would refuse, said before anything is loaded
        parser.error(
            "--record-log-fallback fail_closed needs --release whole: text released early has gone out before its entries are written."
        )
    return arguments


def _flat(settings: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    # each setting by the name of its option, a stanza's inside it by the
    # stanza's name and its own: `envoy`'s `port` is `envoy_port`
    for name, value in settings.items():
        if name == "envoy":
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
    arguments: argparse.Namespace, *, record_log_stream: TextIO | None = None
) -> Handler:
    """Build the handler the arguments describe.

    Args:
        arguments: Parsed arguments that `add_arguments` defined.
        record_log_stream: Where a record log on standard output is written, as `reserve_standard_output` gives it. The process's standard output, as it is at each write, if None.

    Raises:
        ValueError: If a `--model-role` is not `ROLE=MODEL`, the sentinel configuration or a tasks file is invalid, or the sentinel holds a monitor or protocol declared `portable=False`.
    """
    roles: dict[str, str] = {}
    for role in arguments.model_role:
        name, sep, model = str(role).partition("=")
        if not sep or not name or not model:
            raise ValueError(f"--model-role takes ROLE=MODEL, not {role!r}.")
        roles[name] = model
    sentinel = sentinel_from_config(
        getattr(arguments, "sentinel_config", arguments.sentinel)
    )
    eval_only = sorted(eval_only_names(sentinel))
    if eval_only:
        raise ValueError(
            f"The sentinel holds {', '.join(eval_only)}, declared `portable=False`, which runs only in an eval's process. "
            "No sample runs in a sidecar, so what it reaches for there, such as `sandbox()`, `store()` or `transcript()`, isn't the eval's. "
            "Take it out of this sidecar's sentinel, or make it portable."
        )
    return Handler(
        sentinel,
        host=SidecarHost(roles),
        state=MemoryState(expiry=arguments.run_expiry),
        reject_status=arguments.reject_status,
        judging_timeout=arguments.judging_timeout,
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


def apps(
    handler: Handler, arguments: argparse.Namespace
) -> list[tuple[Starlette, int]]:
    """The apps to serve, each with its port: the endpoints for proxies and for evals together, or each on a port of its own.

    Args:
        handler: The handler a proxy's requests and replies are put to.
        arguments: Parsed arguments that `add_arguments` defined.

    Raises:
        ValueError: If the endpoint for evals has a port of its own, and no token is set for it.
    """
    proxy = proxy_app(handler, max_body_bytes=arguments.max_body_bytes)
    results = not arguments.no_eval_results
    if arguments.eval_port is None:
        evals = eval_routes(
            handler, max_body_bytes=arguments.max_body_bytes, results=results
        )
        # with the proxy app's lifespan, in which its reply streams run
        return [
            (
                Starlette(
                    routes=[*proxy.routes, *evals],
                    lifespan=proxy.router.lifespan_context,
                ),
                arguments.port,
            )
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
        (proxy, arguments.port),
        (
            Starlette(routes=[*evals, health_route(lambda: handler.record_log_failed)]),
            arguments.eval_port,
        ),
    ]


def serve(handler: Handler, arguments: argparse.Namespace) -> None:
    """Serve the endpoints for proxies and for evals, and the Envoy shim if it has a port.

    Args:
        handler: The handler a proxy's requests and replies are put to.
        arguments: Parsed arguments that `add_arguments` defined.

    Raises:
        ValueError: If the Envoy shim has a port, and the `envoy` extra isn't installed.
    """
    _quiet_health_checks()
    log_config = (
        _logging_on_stderr() if arguments.record_log == "stdout" else LOGGING_CONFIG
    )
    try:
        # built here, so that a sidecar that can't serve still writes the
        # entries it made, its record log's start among them
        servers = [
            uvicorn.Server(
                uvicorn.Config(
                    app, host=arguments.host, port=port, log_config=log_config
                )
            )
            for app, port in apps(handler, arguments)
        ]
        shim = _envoy_shim(handler, arguments)
        anyio.run(_serve_all, servers, shim, handler)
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


class _GrpcServer(Protocol):
    async def start(self) -> None: ...

    async def stop(self, grace: float | None) -> None: ...


def _envoy_shim(
    handler: Handler, arguments: argparse.Namespace
) -> Callable[[], Awaitable[_GrpcServer]] | None:
    # starts the shim's server, in the event loop it serves in
    if arguments.envoy_port is None:
        return None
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
            port=arguments.envoy_port,
            max_body_bytes=arguments.max_body_bytes,
            headers=arguments.envoy_header,
        )
        await shim.server.start()
        # beside uvicorn's line for each endpoint, which says where it listens,
        # and so the port the system chose for port 0
        logging.getLogger("uvicorn.error").info(
            "Envoy shim running on %s", shim.address
        )
        return shim.server

    return start_shim


_SHIM_GRACE = 5.0
"""How long the Envoy shim's open streams are given to finish when the sidecar stops, in seconds."""


async def _serve_all(
    servers: list[uvicorn.Server],
    shim: Callable[[], Awaitable[_GrpcServer]] | None = None,
    handler: Handler | None = None,
) -> None:
    if handler is not None:
        # The judging of a model call paused for a person runs in the handler's
        # own tasks, which are open for as long as this block is, whichever
        # server the call's exchange came through.
        async with handler.serving():
            await _serve_all(servers, shim)
        return

    async def until_one_stops(server: uvicorn.Server) -> None:
        await server.serve()
        # one signal stops only the server that caught it
        for other in servers:
            other.should_exit = True

    envoy = await shim() if shim is not None else None
    try:
        async with anyio.create_task_group() as group:
            for server in servers:
                group.start_soon(until_one_stops, server)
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
