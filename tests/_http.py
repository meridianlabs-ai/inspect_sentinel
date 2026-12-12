import socket
import threading
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import MappingProxyType
from typing import Any, NamedTuple

import pytest


class Answer(NamedTuple):
    status: int = 200
    headers: Mapping[str, str] = MappingProxyType({})
    body: bytes = b"{}"
    delay: float = 0.0
    """Seconds to wait before answering."""
    drop: bool = False
    """Close the connection without answering, after reading the request."""


class Seen(NamedTuple):
    method: str
    path: str
    """With its query."""
    headers: dict[str, str]
    """Names lower-cased."""
    body: bytes


class Server:
    """A local HTTP server that answers from `answers` and keeps what it was sent in `seen`."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.answers: list[Answer] = [Answer()]
        self.seen: list[Seen] = []
        self.closed = 0
        """How many connections have closed, at either end."""
        self._closing = threading.Condition()

    def wait_closed(self, count: int, timeout: float = 5.0) -> bool:
        """Wait until `count` connections have closed; False if they don't within `timeout` seconds."""
        with self._closing:
            return self._closing.wait_for(lambda: self.closed >= count, timeout)

    def _close(self) -> None:
        with self._closing:
            self.closed += 1
            self._closing.notify_all()


def _serve(keep_alive: bool = False) -> Iterator[Server]:
    stopping = threading.Event()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        # HTTP/1.1 keeps a connection open for the next request
        protocol_version = "HTTP/1.1" if keep_alive else "HTTP/1.0"

        def handle(self) -> None:
            try:
                super().handle()
            finally:
                server._close()

        def _answer(self) -> None:
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length) if length else b""
            with lock:
                server.seen.append(
                    Seen(
                        method=self.command,
                        path=self.path,
                        headers={
                            key.lower(): value for key, value in self.headers.items()
                        },
                        body=body,
                    )
                )
                answer = (
                    server.answers.pop(0)
                    if len(server.answers) > 1
                    else server.answers[0]
                )
            if answer.delay:
                stopping.wait(answer.delay)
            if answer.drop:
                self.close_connection = True
                return
            try:
                self.send_response(answer.status)
                for key, value in answer.headers.items():
                    self.send_header(key, value)
                self.send_header("content-length", str(len(answer.body)))
                self.end_headers()
                self.wfile.write(answer.body)
            except OSError:
                # the client gave up, as a test that times out or stops reading does
                pass

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _answer

        def log_message(self, format: str, *args: Any) -> None:
            pass

    class Quiet(ThreadingHTTPServer):
        # a connection kept alive must not hold up the server's close
        daemon_threads = keep_alive
        block_on_close = not keep_alive

        def handle_error(self, request: Any, client_address: Any) -> None:
            pass

    http = Quiet(("127.0.0.1", 0), Handler)
    server = Server(f"http://127.0.0.1:{http.server_address[1]}")
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        stopping.set()
        http.shutdown()
        http.server_close()
        thread.join()


@pytest.fixture
def http_server() -> Iterator[Server]:
    yield from _serve()


@pytest.fixture
def other_server() -> Iterator[Server]:
    yield from _serve()


@pytest.fixture
def keep_alive_server() -> Iterator[Server]:
    """A server that keeps each connection open for the next request, as HTTP/1.1 does."""
    yield from _serve(keep_alive=True)


def closed_port() -> int:
    """A port on 127.0.0.1 that nothing listens on."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])
