"""A real Envoy in front of the sidecar's Envoy shim, for tests.

Envoy runs in Docker, with the configuration `envoy_config()` writes. The shim, the sidecar's endpoints and a stand-in provider run in this process, on an event loop of their own in a thread, reached from the container at `host.docker.internal`. The stand-in provider speaks HTTP/1.1 by hand, so that a test controls how a reply is split, when each part is sent, and its trailers.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Generator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import httpx
import uvicorn
from starlette.applications import Starlette

from inspect_sentinel.sidecar import Answer, Handler, Reply, Request
from inspect_sentinel.sidecar._eval_endpoint import eval_routes
from inspect_sentinel.sidecar._serve import apps
from inspect_sentinel.sidecar._tls import read_tls
from inspect_sentinel.sidecar.certs import (
    CA_FILE,
    ENVOY_CERT,
    ENVOY_KEY,
    SIDECAR_CERT,
    SIDECAR_KEY,
)
from inspect_sentinel.sidecar.envoy import ENVOY_VERSION, envoy_config
from inspect_sentinel.sidecar.envoy._shim import bind_envoy_server
from tests.sidecar._traffic import weather_rule

IMAGE = os.environ.get("SENTINEL_ENVOY_IMAGE", f"envoyproxy/envoy:v{ENVOY_VERSION}")
"""The Envoy the tests run, which `SENTINEL_ENVOY_IMAGE` changes, to test another release."""

ACCESS_LOG: dict[str, Any] = {
    "name": "envoy.access_loggers.stdout",
    "typed_config": {
        "@type": "type.googleapis.com/envoy.extensions.access_loggers.stream.v3.StdoutAccessLog",
        "log_format": {
            "json_format": {
                "exchange": "%DYNAMIC_METADATA(inspect_sentinel:exchange)%",
                "request_id": "%REQ(X-REQUEST-ID)%",
                "method": "%REQ(:METHOD)%",
                "path": "%REQ(:PATH)%",
                "user_agent": "%REQ(USER-AGENT)%",
                "status": "%RESPONSE_CODE%",
                "bytes_received": "%BYTES_RECEIVED%",
                "bytes_sent": "%BYTES_SENT%",
                "duration": "%DURATION%",
            }
        },
    },
}
"""An access log as docs/proxies.qmd has an operator add one, a line of JSON for each request on Envoy's standard output, which the tests' Envoy writes."""

T = TypeVar("T")


def docker_missing() -> str | None:
    """Why Envoy can't be run here, or None if it can."""
    if shutil.which("docker") is None:
        return "docker is not installed"
    found = subprocess.run(
        ["docker", "info", "--format", "{{.ServerVersion}}"],
        capture_output=True,
        text=True,
    )
    if found.returncode != 0:
        return "docker is not running"
    return None


@dataclass
class Scripted:
    """What the stand-in provider answers a request with."""

    body: Sequence[bytes] = (b"{}",)
    """The reply's body, in the parts it is sent in."""

    status: int = 200
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict[str, str])
    """More headers, by name."""

    trailers: dict[str, str] | None = None
    """Trailers, which make the reply chunked."""

    chunked: bool = False
    """Whether the reply is chunked rather than of a declared length, as a stream is."""

    pause: float = 0.0
    """Seconds between one part and the next."""


@dataclass(frozen=True)
class Received:
    """A request as the stand-in provider received it."""

    method: str
    path: str
    headers: dict[str, str]
    """By lowercase name."""

    body: bytes


class _Provider:
    """A model provider that answers each request as a test scripted it."""

    def __init__(self) -> None:
        self.script: Callable[[Received], Scripted] = lambda _: Scripted()
        self.received: list[Received] = []

    async def serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                received = await _read_request(reader)
                if received is None:
                    return
                self.received.append(received)
                await _write_reply(writer, self.script(received))
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()


async def _read_request(reader: asyncio.StreamReader) -> Received | None:
    head = await reader.readuntil(b"\r\n\r\n") if not reader.at_eof() else b""
    if not head:
        return None
    lines = head.decode("latin-1").split("\r\n")
    method, path, _ = lines[0].split(" ", 2)
    headers = {
        name.strip().lower(): value.strip()
        for name, _, value in (line.partition(":") for line in lines[1:] if line)
    }
    if "content-length" in headers:
        body = await reader.readexactly(int(headers["content-length"]))
    elif headers.get("transfer-encoding", "").lower() == "chunked":
        body = b""
        while True:
            size = int((await reader.readuntil(b"\r\n")).strip().split(b";")[0], 16)
            body += await reader.readexactly(size + 2)
            body = body[:-2]
            if size == 0:
                # the trailers, if any, end with an empty line
                while (await reader.readuntil(b"\r\n")) != b"\r\n":
                    pass
                break
    else:
        body = b""
    return Received(method, path, headers, body)


async def _write_reply(writer: asyncio.StreamWriter, reply: Scripted) -> None:
    chunked = reply.chunked or reply.trailers is not None
    head = [
        f"HTTP/1.1 {reply.status} Status",
        *([f"content-type: {reply.content_type}"] if reply.content_type else []),
        *(f"{name}: {value}" for name, value in reply.headers.items()),
    ]
    if chunked:
        head.append("transfer-encoding: chunked")
        if reply.trailers:
            head.append(f"trailer: {', '.join(reply.trailers)}")
    else:
        head.append(f"content-length: {sum(len(part) for part in reply.body)}")
    writer.write(("\r\n".join(head) + "\r\n\r\n").encode())
    await writer.drain()
    for part in reply.body:
        if reply.pause:
            await asyncio.sleep(reply.pause)
        if chunked:
            if part:
                writer.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
        else:
            writer.write(part)
        await writer.drain()
    if chunked:
        trailers = "".join(
            f"{name}: {value}\r\n" for name, value in (reply.trailers or {}).items()
        )
        writer.write(f"0\r\n{trailers}\r\n".encode())
        await writer.drain()


class Switched:
    """A handler whose judgments go to whichever handler a test has set."""

    def __init__(self) -> None:
        self.handler: Handler | None = None

    def request(self, request: Request) -> Awaitable[Answer]:
        # handed on as it is called, so that a handler that raises before it
        # gives anything to await does so here too
        assert self.handler is not None
        return self.handler.request(request)

    async def reply(self, reply: Reply) -> Answer:
        assert self.handler is not None
        return await self.handler.reply(reply)

    def __getattr__(self, name: str) -> Any:
        if name in _READ_BY_THE_UI:
            # the health UI reads them once, as it is built, before a test
            # sets its handler: a handler's defaults; the calls, decisions and monitors it then
            # counts are a throwaway handler's, as no test here reads them
            return getattr(self.handler or Handler(weather_rule()), name)
        # the endpoint for evals asks the handler more than this
        assert self.handler is not None
        return getattr(self.handler, name)


_READ_BY_THE_UI = frozenset(
    {
        "settings",
        "start_entry",
        "sentinel",
        "host",
        "record_log_id",
        "count_calls",
        "count_decisions",
        "count_monitors",
        "keep_runs",
        "keep_ended",
        "held_tasks",
        "calls_awaiting_reply",
        "watched_stages",
    }
)


@dataclass
class Stack:
    """Envoy, with the sidecar behind it and a stand-in provider behind that."""

    url: str
    """Envoy's listener, as the test process reaches it."""

    verify: ssl.SSLContext | None
    """Under TLS, what a client reaching Envoy's listener trusts and presents."""

    provider: _Provider
    switched: Switched
    loop: asyncio.AbstractEventLoop
    container: str

    ui_url: str | None = None
    """The health UI's own listener, as the test process reaches it, where the stack serves one."""

    def run(self, coroutine: Awaitable[T]) -> T:
        """Run a coroutine on the stack's event loop, where the handler runs, and wait for it."""
        future: Future[T] = asyncio.run_coroutine_threadsafe(
            _awaited(coroutine), self.loop
        )
        return future.result(timeout=60)

    def use(self, handler: Handler) -> None:
        """Judge with `handler` from now on, and forget what the provider received."""
        self.switched.handler = handler
        self.provider.received.clear()
        self.provider.script = lambda _: Scripted()

    def logs(self) -> str:
        """What Envoy has logged."""
        return subprocess.run(
            ["docker", "logs", self.container], capture_output=True, text=True
        ).stderr

    def access_log(self) -> list[dict[str, Any]]:
        """Each line of Envoy's access log so far, which it writes to its standard output within a tenth of a second."""
        written = subprocess.run(
            ["docker", "logs", self.container], capture_output=True, text=True
        ).stdout
        return [json.loads(line) for line in written.splitlines() if line.strip()]


async def _close(_: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    writer.close()


async def _awaited(awaitable: Awaitable[T]) -> T:
    return await awaitable


@contextmanager
def envoy_stack(
    *,
    max_body_bytes: int = 64 * 1024 * 1024,
    message_timeout: float = 60.0,
    shim: bool = True,
    tls: Path | None = None,
    post_quantum: Literal["preferred", "required"] = "preferred",
    ui: bool = False,
) -> Generator[Stack]:
    """Start Envoy, the shim, the sidecar's endpoints and a stand-in provider, and stop them after.

    Args:
        max_body_bytes: What the shim holds, and Envoy holds of a request.
        message_timeout: How long Envoy waits for a request to be judged.
        shim: Whether to start the shim, or put in its place a listener that closes each connection Envoy makes.
        tls: A folder `python -m inspect_sentinel.sidecar.certs` made, with `host.docker.internal` and `127.0.0.1` among the sidecar's names, to put mutual TLS between Envoy and the sidecar, and on Envoy's listener, which takes the sidecar's certificate and requires Envoy's of a client.
        post_quantum: Whether the sidecar and Envoy, under `tls`, prefer or require key exchange with a post-quantum component. `required` needs Python 3.15.
        ui: Whether the sidecar serves the health UI, as `--ui-port` and `--ui-host 0.0.0.0` have it: its apps are then those `sentinel serve` makes, the UI's on a port of its own, which Envoy is not told of. The caller sets the UI's token and built app, as `sentinel serve` reads them. Not with `tls`.
    """
    assert not (ui and tls is not None), "the stack serves the health UI without TLS"

    served = (
        read_tls(
            str(tls / SIDECAR_CERT),
            str(tls / SIDECAR_KEY),
            str(tls / CA_FILE),
            post_quantum,
        )
        if tls is not None
        else None
    )
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    stop: asyncio.Event | None = None
    provider = _Provider()
    switched = Switched()
    # judges as a Handler does
    judged = cast("Handler", switched)
    ports: dict[str, int] = {}
    failed: list[BaseException] = []

    async def serve() -> None:
        nonlocal stop
        stop = asyncio.Event()
        # the container reaches these through the host's gateway, so they
        # listen on every address
        provider_server = await asyncio.start_server(provider.serve, "0.0.0.0", 0)
        ports["provider"] = provider_server.sockets[0].getsockname()[1]
        # Each server listens on port 0, so the system gives it a port no other
        # test can take first, and Envoy's configuration is written after.
        stop_shim: Callable[[], Awaitable[None]]
        if shim:
            server, _, ports["shim"] = bind_envoy_server(
                judged,
                host="0.0.0.0",
                port=0,
                max_body_bytes=max_body_bytes,
                tls=served,
            )
            await server.start()
            stop_shim = lambda: server.stop(0)  # noqa: E731
        else:
            # what Envoy reaches in place of the shim takes each connection
            # and closes it, so that Envoy fails at once, where a port
            # nothing listens on is held open by Docker Desktop
            refusing = await asyncio.start_server(_close, "0.0.0.0", 0)
            ports["shim"] = refusing.sockets[0].getsockname()[1]

            async def stop_refusing() -> None:
                refusing.close()
                await refusing.wait_closed()

            stop_shim = stop_refusing
        sidecar_app = Starlette(
            routes=eval_routes(judged, max_body_bytes=max_body_bytes)
        )
        stop_ui: Callable[[], Awaitable[None]] | None = None
        if ui:
            # as `sentinel serve --host 0.0.0.0 --ui-host 0.0.0.0 --ui-port`,
            # so that the UI listens where the container could reach it, had
            # Envoy a route
            listeners = apps(
                judged,
                port=0,
                ui_port=0,
                host="0.0.0.0",
                ui_host="0.0.0.0",
                max_body_bytes=max_body_bytes,
            )
            # the UI's listener is the last, and the proxies' the first
            sidecar_app, ui_listener = listeners[0].app, listeners[-1]
            assert ui_listener.host is not None
            ui_server = uvicorn.Server(
                uvicorn.Config(
                    ui_listener.app,
                    host=ui_listener.host,
                    port=0,
                    log_level="warning",
                )
            )
            ui_serving = asyncio.ensure_future(ui_server.serve())
            while not ui_server.started:
                await asyncio.sleep(0.01)
            ports["ui"] = ui_server.servers[0].sockets[0].getsockname()[1]

            async def stop_ui_server() -> None:
                ui_server.should_exit = True
                await ui_serving

            stop_ui = stop_ui_server
        try:
            config = uvicorn.Config(
                sidecar_app,
                host="0.0.0.0",
                port=0,
                log_level="warning",
                ssl_certfile=served.cert if served else None,
                ssl_keyfile=served.key if served else None,
                ssl_cert_reqs=ssl.CERT_REQUIRED
                if served and served.client_ca_certs is not None
                else ssl.CERT_NONE,
                ssl_ciphers=None,
            )
            if served is not None:
                # as the sidecar holds its context to `post_quantum`
                config.load()
                assert config.ssl is not None
                if served.client_ca_certs is not None:
                    config.ssl.load_verify_locations(
                        cadata=served.client_ca_certs.decode("ascii")
                    )
                served.restrict(config.ssl)
            sidecar = uvicorn.Server(config)
            serving = asyncio.ensure_future(sidecar.serve())
            while not sidecar.started:
                await asyncio.sleep(0.01)
            ports["sidecar"] = sidecar.servers[0].sockets[0].getsockname()[1]
            ready.set()
            await stop.wait()
            sidecar.should_exit = True
            await serving
        finally:
            # the UI's server stops too if the sidecar's failed to start
            if stop_ui is not None:
                await stop_ui()
        await stop_shim()
        provider_server.close()

    def run() -> None:
        try:
            loop.run_until_complete(serve())
        except BaseException as ex:  # noqa: BLE001 reported to the test
            failed.append(ex)
            ready.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    ready.wait(30)
    if failed:
        raise failed[0]
    folder = Path(tempfile.mkdtemp())
    container = ""
    verify: ssl.SSLContext | None = None
    try:
        settings: dict[str, Any] = {}
        if tls is not None:
            # Envoy runs as a user of its own, which must read the keys too
            shutil.copytree(tls, folder / "tls")
            (folder / "tls").chmod(0o755)
            for copied in (folder / "tls").iterdir():
                copied.chmod(0o644)
            settings = {
                "sidecar_ca": f"/etc/sentinel/tls/{CA_FILE}",
                "sidecar_client_cert": f"/etc/sentinel/tls/{ENVOY_CERT}",
                "sidecar_client_key": f"/etc/sentinel/tls/{ENVOY_KEY}",
                "listener_cert": f"/etc/sentinel/tls/{SIDECAR_CERT}",
                "listener_key": f"/etc/sentinel/tls/{SIDECAR_KEY}",
                "listener_client_ca": f"/etc/sentinel/tls/{CA_FILE}",
            }
            verify = ssl.create_default_context(cafile=tls / CA_FILE)
            verify.load_cert_chain(tls / ENVOY_CERT, tls / ENVOY_KEY)
        config = folder / "envoy.yaml"
        written = envoy_config(
            port=8080,
            sidecar_host="host.docker.internal",
            sidecar_port=ports["sidecar"],
            shim_port=ports["shim"],
            anthropic=f"http://host.docker.internal:{ports['provider']}",
            openai=f"http://host.docker.internal:{ports['provider']}",
            chatgpt=f"http://host.docker.internal:{ports['provider']}",
            gemini=f"http://host.docker.internal:{ports['provider']}",
            vertex=f"http://host.docker.internal:{ports['provider']}",
            max_body_bytes=max_body_bytes,
            message_timeout=message_timeout,
            post_quantum=post_quantum,
            **settings,
        )
        listener = written["static_resources"]["listeners"][0]
        listener["filter_chains"][0]["filters"][0]["typed_config"]["access_log"] = [
            ACCESS_LOG
        ]
        # JSON, which Envoy reads as YAML
        config.write_text(json.dumps(written))
        # Envoy runs as a user of its own, which Docker Desktop hides
        folder.chmod(0o755)
        config.chmod(0o644)
        started = subprocess.run(
            [
                "docker",
                "run",
                "--detach",
                "--rm",
                "--add-host=host.docker.internal:host-gateway",
                "--publish=127.0.0.1::8080",
                f"--volume={folder}:/etc/sentinel:ro",
                IMAGE,
                "--config-path",
                "/etc/sentinel/envoy.yaml",
                "--log-level",
                "warning",
                # the access log is written within a tenth of a second, where
                # Envoy waits up to ten by default
                "--file-flush-interval-msec",
                "100",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        container = started.stdout.strip()
        published = subprocess.run(
            ["docker", "port", container, "8080/tcp"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[0]
        url = f"{'https' if tls is not None else 'http'}://{published}"
        _wait_for(url, container, verify)
        ui_url = f"http://127.0.0.1:{ports['ui']}" if ui else None
        yield Stack(url, verify, provider, switched, loop, container, ui_url)
    finally:
        if container:
            subprocess.run(["docker", "rm", "--force", container], capture_output=True)
        shutil.rmtree(folder, ignore_errors=True)
        if stop is not None:
            loop.call_soon_threadsafe(stop.set)
        thread.join(30)
        loop.close()


def _wait_for(url: str, container: str, verify: ssl.SSLContext | None) -> None:
    # Envoy answers a path it has no route for with a 404 once it listens
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            answered = httpx.get(f"{url}/ready", timeout=1, verify=verify or True)
            if answered.status_code == 404:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    logs = subprocess.run(
        ["docker", "logs", container], capture_output=True, text=True
    ).stderr
    raise TimeoutError(f"Envoy didn't start:\n{logs}")


def headers_of(stack: Stack) -> list[dict[str, Any]]:
    """The headers of each request the provider received."""
    return [received.headers for received in stack.provider.received]
