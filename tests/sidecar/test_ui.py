import json
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote

import anyio
import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.types import Message
from uvicorn.config import LOGGING_CONFIG

from inspect_sentinel import run_monitors
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._protocols import observe_only
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._step import BeforeGenerate
from inspect_sentinel._types import Monitor, Protocol
from inspect_sentinel.sidecar import (
    Handler,
    Pass,
    Reply,
    Request,
    SidecarHost,
    _serve,
    _state,
    _ui,
)
from inspect_sentinel.sidecar._eval_endpoint import TOKEN_VARIABLE
from inspect_sentinel.sidecar._host import RunHost
from inspect_sentinel.sidecar._registration import SampleFacts, TaskRegistration
from inspect_sentinel.sidecar._serve import _serve_all, _servers, apps
from inspect_sentinel.sidecar._state import MemoryState
from inspect_sentinel.sidecar._ui import built_app, ui_app
from inspect_sentinel.sidecar._ui_auth import (
    COOKIE,
    LOGIN_PATH,
    UI_TOKEN_VARIABLE,
    session_value,
)
from inspect_sentinel.sidecar._ui_models import (
    ConfigurationResponse,
    ProcessInfo,
    StatusResponse,
    VersionsInfo,
)
from tests._fakes import FakeHost
from tests._http import Server
from tests.sidecar._traffic import (
    asks_judge,
    holding,
    inspect_headers,
    message,
    reply,
    request,
    weather,
    weather_rule,
)

TOKEN = "a-long-enough-token-for-the-health-ui"
STARTED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
INDEX = "<!DOCTYPE html><html><head><title>Sentinel UI</title></head></html>\n"
ASSET = "console.log('app');\n"
SECRET = "secret beside the dist"
DIRECTIVES = {
    "default-src": ["'none'"],
    "script-src": ["'self'", "'sha256-abc='"],
    "connect-src": ["'self'"],
    "form-action": ["'none'"],
    "upgrade-insecure-requests": [],
}
SIGNED_IN = {"cookie": f"{COOKIE}={session_value(TOKEN)}"}
LOCAL = "http://localhost:8910"
NOT_SERVED = b"This address is not served."
CONFIGURATION = ConfigurationResponse(
    groups=[],
    tasks_loaded=None,
    certificate_expires=None,
    process=ProcessInfo(
        started=STARTED,
        host="sidecar-host",
        versions=VersionsInfo(
            inspect_sentinel="1.0.0", inspect_ai="0.3.1", python="3.13.1"
        ),
        record_log_id=None,
        command_line=None,
    ),
    sentinel=[],
    model_roles=None,
    generate_config=None,
    endpoints=[],
)
API = [
    "/api/status",
    "/api/configuration",
    "/api/in-flight",
    "/api/calls",
    "/api/decisions",
    "/api/sessions",
    "/api/session?number=1",
    "/api/calls/recent",
    "/api/sample?number=1",
    "/api/call?number=1",
    "/api/monitors",
    "/api/model-roles",
    "/api/endpoints",
    "/api/tasks",
    "/api/task?number=1",
    "/api/task/sample?task=1&number=1",
    "/api/eval-task?number=1",
    "/api/eval-task/sample?task=1&number=1",
]


def _dist(root: Path) -> Path:
    dist = root / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(INDEX)
    (dist / "assets" / "app-abc123.js").write_text(ASSET)
    (dist / "content-security-policy.json").write_text(
        json.dumps({"version": 1, "directives": DIRECTIVES}, indent=2) + "\n"
    )
    (root / "secret.txt").write_text(SECRET)
    return dist


def _app(
    dist: Path,
    *,
    token: str | None = TOKEN,
    notice: Callable[[], str | None] | None = None,
    out_of_service: Callable[[], bool] | None = None,
) -> Starlette:
    return ui_app(
        Handler(weather_rule()),
        token=token,
        listen=lambda: "127.0.0.1:8901",
        secure=False,
        configuration=CONFIGURATION,
        notice=notice,
        out_of_service=out_of_service,
        dist=dist,
    )


@pytest.fixture
def app(tmp_path: Path) -> Starlette:
    return _app(_dist(tmp_path))


@pytest.fixture
def open_app(tmp_path: Path) -> Starlette:
    # with no token, as on loopback: no one signs in
    return _app(_dist(tmp_path), token=None)


def _client(
    app: Starlette,
    *,
    raise_app_exceptions: bool = True,
    base_url: str = "http://sidecar",
) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=app, raise_app_exceptions=raise_app_exceptions
        ),
        base_url=base_url,
    )


async def _raw(
    app: Starlette,
    raw_path: bytes,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    hosts: Sequence[bytes] = (b"sidecar",),
) -> tuple[int, dict[str, str], bytes]:
    # as a server sends it: `path` percent-decoded but not normalised, `raw_path`
    # as received, and what follows a `?` apart from both
    raw_path, _, query = raw_path.partition(b"?")
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": unquote(raw_path.decode("ascii")),
        "raw_path": raw_path,
        "query_string": query,
        "root_path": "",
        "headers": [(b"host", host) for host in hosts]
        + [(k.encode(), v.encode()) for k, v in (headers or {}).items()],
        "client": ("127.0.0.1", 50000),
        "server": ("sidecar", 80),
    }
    sent: list[Message] = []

    requested = False

    async def receive() -> Message:
        # the request once, then nothing: the client stays connected
        nonlocal requested
        if requested:
            await anyio.sleep_forever()
        requested = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        sent.append(message)

    await app(scope, receive, send)
    start = sent[0]
    assert start["type"] == "http.response.start"
    answer_headers = {k.decode(): v.decode() for k, v in start["headers"]}
    body = b"".join(m.get("body", b"") for m in sent[1:])
    return start["status"], answer_headers, body


@pytest.mark.anyio
@pytest.mark.parametrize("path", ["/", "/index.html", "/assets/app-abc123.js", "/nope"])
async def test_a_page_not_signed_in_goes_to_the_sign_in(
    app: Starlette, path: str
) -> None:
    async with _client(app) as client:
        answered = await client.get(path)

    assert answered.status_code == 303
    assert answered.headers["location"] == LOGIN_PATH
    assert "Sentinel UI" not in answered.text
    assert "app" not in answered.text


@pytest.mark.anyio
@pytest.mark.parametrize("path", API)
async def test_the_api_not_signed_in_is_refused(app: Starlette, path: str) -> None:
    async with _client(app) as client:
        answered = await client.get(path)

    assert answered.status_code == 401
    assert "location" not in answered.headers
    assert answered.headers["content-type"] == "application/json"
    assert answered.json() == {"error": "Sign in at /login."}


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
@pytest.mark.parametrize("path", ["/", "/api/status", "/nope"])
async def test_a_write_not_signed_in_is_refused(
    app: Starlette, method: str, path: str
) -> None:
    async with _client(app) as client:
        answered = await client.request(method, path)

    assert answered.status_code == 401
    assert "location" not in answered.headers
    assert answered.json() == {"error": "Sign in at /login."}


@pytest.mark.anyio
@pytest.mark.parametrize(
    "raw_path",
    [
        b"/login/../index.html",
        b"/health/../index.html",
        b"/login/",
        b"/health/",
        b"/login%2f..%2findex.html",
        b"/api/../index.html",
        b"//index.html",
    ],
)
async def test_a_path_dressed_as_an_open_one_still_needs_a_session(
    app: Starlette, raw_path: bytes
) -> None:
    status, headers, body = await _raw(app, raw_path)

    assert status in (303, 401)
    assert b"Sentinel UI" not in body
    assert headers["x-content-type-options"] == "nosniff"


@pytest.mark.anyio
async def test_a_wrong_cookie_or_bearer_is_not_a_session(app: Starlette) -> None:
    wrong = [
        {"cookie": f"{COOKIE}={session_value('another-token')}"},
        {"cookie": f"{COOKIE}={TOKEN}"},
        {"authorization": "Bearer wrong"},
    ]
    async with _client(app) as client:
        for headers in wrong:
            page = await client.get("/", headers=headers)
            api = await client.get("/api/status", headers=headers)

            assert page.status_code == 303
            assert api.status_code == 401


@pytest.mark.anyio
async def test_signed_in_the_app_and_its_api_are_served(app: Starlette) -> None:
    async with _client(app) as client:
        signed = await client.post(LOGIN_PATH, data={"token": TOKEN})
        assert signed.status_code == 303
        page = await client.get("/")
        status = await client.get("/api/status")

    assert page.status_code == 200
    assert page.text == INDEX
    assert status.status_code == 200
    read = StatusResponse.model_validate(status.json())
    assert read.serving is True
    assert read.started == STARTED
    assert read.host == "sidecar-host"
    assert read.listen == "127.0.0.1:8901"


@pytest.mark.anyio
async def test_a_bearer_token_is_a_session(app: Starlette) -> None:
    async with _client(app) as client:
        answered = await client.get(
            "/assets/app-abc123.js", headers={"authorization": f"Bearer {TOKEN}"}
        )

    assert answered.status_code == 200
    assert answered.text == ASSET


@pytest.mark.anyio
async def test_the_status_carries_the_notice(tmp_path: Path) -> None:
    app = _app(_dist(tmp_path), notice=lambda: "The certificate expires soon.")
    async with _client(app) as client:
        answered = await client.get("/api/status", headers=SIGNED_IN)

    assert StatusResponse.model_validate(answered.json()).notice == (
        "The certificate expires soon."
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "raw_path",
    [
        b"/nope",
        b"/assets/../../secret.txt",
        b"/%2e%2e/secret.txt",
        b"/..%2fsecret.txt",
        b"/assets/",
        b"/assets",
        b"/api/nope",
        b"/assets/%2e%2e/%2e%2e/secret.txt",
        b"/%2e%2e%2fdist%2f..%2fsecret.txt",
    ],
)
async def test_a_path_that_is_not_a_file_of_the_app_is_not_found(
    app: Starlette, raw_path: bytes
) -> None:
    status, _, body = await _raw(app, raw_path, headers=SIGNED_IN)

    assert status == 404
    assert b"secret" not in body


@pytest.mark.anyio
async def test_a_link_out_of_the_dist_is_not_followed(tmp_path: Path) -> None:
    dist = _dist(tmp_path)
    (dist / "assets" / "linked.js").symlink_to(tmp_path / "secret.txt")
    app = _app(dist)

    async with _client(app) as client:
        answered = await client.get("/assets/linked.js", headers=SIGNED_IN)

    assert answered.status_code == 404
    assert "secret" not in answered.text


@pytest.mark.anyio
async def test_health_needs_no_sign_in(app: Starlette) -> None:
    async with _client(app) as client:
        answered = await client.get("/health")

    assert answered.status_code == 200
    assert answered.text == "ok"
    assert answered.headers["x-content-type-options"] == "nosniff"
    assert answered.headers["referrer-policy"] == "no-referrer"


@pytest.mark.anyio
async def test_health_answers_as_on_every_port(tmp_path: Path) -> None:
    app = _app(_dist(tmp_path), notice=lambda: "Heads up.", out_of_service=lambda: True)
    async with _client(app) as client:
        out = await client.get("/health")

    assert out.status_code == 503

    app = _app(
        _dist(tmp_path / "again"),
        notice=lambda: "Heads up.",
        out_of_service=lambda: False,
    )
    async with _client(app) as client:
        told = await client.get("/health")

    assert told.status_code == 200
    assert told.text == "ok\nHeads up.\n"


@pytest.mark.anyio
async def test_the_app_is_served_with_its_policy_and_headers(app: Starlette) -> None:
    async with _client(app) as client:
        index = await client.get("/", headers=SIGNED_IN)
        named = await client.get("/index.html", headers=SIGNED_IN)
        asset = await client.get("/assets/app-abc123.js", headers=SIGNED_IN)

    for answered in (index, named, asset):
        assert answered.status_code == 200
        policy = answered.headers["content-security-policy"]
        assert "script-src 'self' 'sha256-abc='" in policy
        assert policy == (
            "default-src 'none'; script-src 'self' 'sha256-abc='; "
            "connect-src 'self'; form-action 'none'; upgrade-insecure-requests; "
            "frame-ancestors 'none'"
        )
        assert answered.headers["x-content-type-options"] == "nosniff"
        assert answered.headers["referrer-policy"] == "no-referrer"
    assert index.headers["cache-control"] == "no-cache"
    assert named.headers["cache-control"] == "no-cache"
    assert asset.headers["cache-control"] == "private, max-age=31536000, immutable"


@pytest.mark.anyio
async def test_a_revalidated_file_keeps_its_policy(app: Starlette) -> None:
    async with _client(app) as client:
        first = await client.get("/", headers=SIGNED_IN)
        again = await client.get(
            "/", headers={**SIGNED_IN, "if-none-match": first.headers["etag"]}
        )

    assert again.status_code == 304
    assert "frame-ancestors 'none'" in again.headers["content-security-policy"]
    assert again.headers["cache-control"] == "no-cache"


@pytest.mark.anyio
async def test_an_index_reached_through_assets_is_not_cached_forever(
    app: Starlette,
) -> None:
    status, headers, body = await _raw(app, b"/assets/../index.html", headers=SIGNED_IN)

    assert status == 200
    assert body.decode() == INDEX
    assert headers["cache-control"] == "no-cache"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "signed_in", "status"),
    [
        ("/login", False, 200),
        ("/api/status", False, 401),
        ("/", False, 303),
        ("/nope", True, 404),
        ("/api/nope", True, 404),
    ],
)
async def test_every_answer_carries_the_headers(
    app: Starlette, path: str, signed_in: bool, status: int
) -> None:
    async with _client(app) as client:
        answered = await client.get(path, headers=SIGNED_IN if signed_in else None)

    assert answered.status_code == status
    assert answered.headers["x-content-type-options"] == "nosniff"
    assert answered.headers["referrer-policy"] == "no-referrer"


@pytest.mark.anyio
async def test_a_failure_carries_the_headers_too(tmp_path: Path) -> None:
    def notice() -> str | None:
        raise RuntimeError("The notice failed.")

    app = _app(_dist(tmp_path), notice=notice)
    async with _client(app, raise_app_exceptions=False) as client:
        answered = await client.get("/api/status", headers=SIGNED_IN)

    assert answered.status_code == 500
    assert "The notice failed." not in answered.text
    assert answered.headers["x-content-type-options"] == "nosniff"
    assert answered.headers["referrer-policy"] == "no-referrer"
    assert answered.headers["x-frame-options"] == "DENY"
    assert answered.headers["cross-origin-resource-policy"] == "same-origin"
    assert answered.headers["content-security-policy"] == "frame-ancestors 'none'"


@pytest.mark.anyio
async def test_a_head_not_signed_in_goes_to_the_sign_in(app: Starlette) -> None:
    async with _client(app) as client:
        answered = await client.head("/")

    assert answered.status_code == 303
    assert answered.headers["location"] == LOGIN_PATH
    assert answered.content == b""


@pytest.mark.anyio
async def test_the_api_never_looks_up_a_file(tmp_path: Path) -> None:
    dist = _dist(tmp_path)
    (dist / "api").mkdir()
    (dist / "api" / "x.json").write_text('{"secret": true}')
    # a filesystem that ignores case finds `api/x.json` for `API/x.json`, which
    # this stands in for where case counts
    (dist / "API").mkdir(exist_ok=True)
    (dist / "API" / "x.json").write_text('{"secret": true}')
    app = _app(dist)

    async with _client(app) as client:
        found = [
            await client.get(path, headers=SIGNED_IN)
            for path in ["/api/x.json", "/API/x.json", "/Api/x.json"]
        ]
        written = await client.post("/api/status", headers=SIGNED_IN)

    for answered in found:
        assert answered.status_code == 404
        assert "secret" not in answered.text
    assert written.status_code == 405


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("method", "path", "headers", "status"),
    [
        ("GET", "/login", None, 200),
        ("POST", "/login", None, 401),
        ("GET", "/api/status", None, 401),
        ("GET", "/", None, 303),
        ("GET", "/nope", SIGNED_IN, 404),
    ],
)
async def test_no_answer_can_be_framed(
    app: Starlette,
    method: str,
    path: str,
    headers: dict[str, str] | None,
    status: int,
) -> None:
    async with _client(app) as client:
        answered = await client.request(
            method,
            path,
            headers=headers,
            data={"token": "wrong"} if method == "POST" else None,
        )

    assert answered.status_code == status
    assert answered.headers["x-frame-options"] == "DENY"
    assert answered.headers["content-security-policy"] == "frame-ancestors 'none'"


@pytest.mark.anyio
async def test_an_app_file_keeps_its_own_policy(app: Starlette) -> None:
    async with _client(app) as client:
        answered = await client.get("/", headers=SIGNED_IN)

    assert answered.headers["x-frame-options"] == "DENY"
    assert answered.headers.get_list("content-security-policy") == [
        "default-src 'none'; script-src 'self' 'sha256-abc='; "
        "connect-src 'self'; form-action 'none'; upgrade-insecure-requests; "
        "frame-ancestors 'none'"
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
async def test_nothing_but_the_sign_in_takes_a_write(
    app: Starlette, method: str
) -> None:
    async with _client(app) as client:
        api = await client.request(method, "/api/status", headers=SIGNED_IN)
        page = await client.request(method, "/", headers=SIGNED_IN)

    assert api.status_code == 405
    assert page.status_code == 405
    assert api.headers["x-content-type-options"] == "nosniff"
    assert page.headers["x-content-type-options"] == "nosniff"


@pytest.mark.anyio
@pytest.mark.parametrize("token", [TOKEN, None], ids=["token", "no-token"])
async def test_a_websocket_is_closed(tmp_path: Path, token: str | None) -> None:
    app = _app(_dist(tmp_path), token=token)
    sent: list[Message] = []

    async def receive() -> Message:
        return {"type": "websocket.connect"}

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "scheme": "ws",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"localhost"),
            *[(b"cookie", SIGNED_IN["cookie"].encode())],
        ],
        "subprotocols": [],
    }
    await app(scope, receive, send)

    assert sent == [{"type": "websocket.close", "code": 1008}]


@pytest.mark.anyio
async def test_with_no_token_the_app_and_its_api_need_no_sign_in(
    open_app: Starlette,
) -> None:
    async with _client(open_app, base_url=LOCAL) as client:
        page = await client.get("/")
        asset = await client.get("/assets/app-abc123.js")
        status = await client.get("/api/status")

    assert page.status_code == 200
    assert page.text == INDEX
    assert page.headers["content-security-policy"] == (
        "default-src 'none'; script-src 'self' 'sha256-abc='; "
        "connect-src 'self'; form-action 'none'; upgrade-insecure-requests; "
        "frame-ancestors 'none'"
    )
    assert page.headers["cache-control"] == "no-cache"
    assert asset.status_code == 200
    assert asset.text == ASSET
    assert asset.headers["cache-control"] == "private, max-age=31536000, immutable"
    assert status.status_code == 200
    assert StatusResponse.model_validate(status.json()).listen == "127.0.0.1:8901"


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["GET", "HEAD", "POST"])
async def test_with_no_token_the_sign_in_goes_to_the_app(
    open_app: Starlette, method: str
) -> None:
    async with _client(open_app, base_url=LOCAL) as client:
        answered = await client.request(
            method, LOGIN_PATH, data={"token": TOKEN} if method == "POST" else None
        )

    assert answered.status_code == 303
    assert answered.headers["location"] == "/"
    assert "set-cookie" not in answered.headers


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
@pytest.mark.parametrize("path", ["/", "/api/status", "/assets/app-abc123.js"])
async def test_with_no_token_nothing_takes_a_write(
    open_app: Starlette, method: str, path: str
) -> None:
    async with _client(open_app, base_url=LOCAL) as client:
        answered = await client.request(method, path)

    assert answered.status_code == 405
    assert answered.headers["x-content-type-options"] == "nosniff"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "raw_path",
    [
        b"/nope",
        b"/assets/../../secret.txt",
        b"/%2e%2e/secret.txt",
        b"/..%2fsecret.txt",
        b"/assets/",
        b"/api/nope",
        b"/assets/%2e%2e/%2e%2e/secret.txt",
        b"/%2e%2e%2fdist%2f..%2fsecret.txt",
    ],
)
async def test_with_no_token_a_path_that_is_not_a_file_of_the_app_is_not_found(
    open_app: Starlette, raw_path: bytes
) -> None:
    status, headers, body = await _raw(open_app, raw_path, hosts=[b"localhost"])

    assert status == 404
    assert b"secret" not in body
    assert headers["x-content-type-options"] == "nosniff"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "hosts", "status"),
    [
        ("/", [b"localhost"], 200),
        ("/api/status", [b"localhost"], 200),
        ("/login", [b"localhost"], 303),
        ("/nope", [b"localhost"], 404),
        ("/api/nope", [b"localhost"], 404),
        ("/", [b"example.com"], 403),
        ("/health", [b"example.com"], 200),
    ],
)
async def test_with_no_token_every_answer_carries_the_headers(
    open_app: Starlette, path: str, hosts: list[bytes], status: int
) -> None:
    answered, headers, _ = await _raw(open_app, path.encode(), hosts=hosts)

    assert answered == status
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in headers["content-security-policy"]


_PATHS = [
    ("GET", "/"),
    ("GET", "/api/status"),
    ("GET", "/api/configuration"),
    ("GET", "/api/in-flight"),
    ("GET", "/api/calls"),
    ("GET", "/api/decisions"),
    ("GET", "/api/sessions"),
    ("GET", "/api/session?number=1"),
    ("GET", "/api/sample?number=1"),
    ("GET", "/api/call?number=1"),
    ("GET", "/api/calls/recent"),
    ("GET", "/api/monitors"),
    ("GET", "/api/model-roles"),
    ("GET", "/api/endpoints"),
    ("GET", "/assets/app-abc123.js"),
    ("GET", LOGIN_PATH),
    ("POST", "/api/status"),
]


@pytest.mark.anyio
@pytest.mark.parametrize(("method", "path"), _PATHS)
@pytest.mark.parametrize(
    "hosts",
    [
        [b"localhost"],
        [b"LocalHost"],
        [b"localhost:8910"],
        [b"127.0.0.1:8910"],
        [b"127.0.0.2"],
        [b"[::1]:8910"],
        [b"[::1]"],
        # an empty port is allowed in a Host
        [b"localhost:"],
        [b"[::1]:"],
    ],
)
async def test_with_no_token_a_request_to_loopback_is_served(
    open_app: Starlette, method: str, path: str, hosts: list[bytes]
) -> None:
    status, _, body = await _raw(open_app, path.encode(), method=method, hosts=hosts)

    assert status in (200, 303, 405)
    assert body != NOT_SERVED


@pytest.mark.anyio
@pytest.mark.parametrize(("method", "path"), _PATHS)
@pytest.mark.parametrize(
    "hosts",
    [
        [b"example.com"],
        [b"evil.localhost.example.com"],
        [b"localhost.example.com"],
        [b"0.0.0.0:8910"],
        [b"10.0.0.5"],
        [b"sidecar"],
        [b""],
        [],
        # a fully qualified `localhost.` is a name DNS may answer for
        [b"localhost."],
        [b"[::1"],
        [b"::1"],
        [b"localhost:port"],
        [b"127.0.0.1:8910:1"],
        [b"[::1]x"],
        [b"[::1%evil.com]:80"],
        [b"[::1%lo]"],
        [b"localhost", b"example.com"],
        [b"localhost", b"localhost"],
    ],
)
async def test_with_no_token_a_request_to_another_host_is_refused(
    open_app: Starlette, method: str, path: str, hosts: list[bytes]
) -> None:
    status, headers, body = await _raw(
        open_app, path.encode(), method=method, hosts=hosts
    )

    assert status == 403
    assert body == NOT_SERVED
    assert headers["content-type"].startswith("text/plain")
    assert headers["x-frame-options"] == "DENY"


@pytest.mark.anyio
@pytest.mark.parametrize("hosts", [[b"example.com"], []])
async def test_with_no_token_health_answers_whatever_the_host(
    open_app: Starlette, hosts: list[bytes]
) -> None:
    status, _, body = await _raw(open_app, b"/health", hosts=hosts)

    assert status == 200
    assert body == b"ok"


@pytest.mark.anyio
async def test_with_a_token_any_host_is_served(app: Starlette) -> None:
    signed, _, body = await _raw(app, b"/", hosts=[b"example.com"], headers=SIGNED_IN)
    not_signed, headers, _ = await _raw(app, b"/", hosts=[b"example.com"])

    assert signed == 200
    assert body.decode() == INDEX
    # the session is what guards it
    assert not_signed == 303
    assert headers["location"] == LOGIN_PATH


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("token", "path", "hosts", "headers", "status"),
    [
        (None, "/assets/app-abc123.js", [b"localhost"], None, 200),
        (None, "/api/status", [b"localhost"], None, 200),
        (None, "/", [b"example.com"], None, 403),
        (TOKEN, "/api/status", [b"sidecar"], None, 401),
        (TOKEN, "/api/status", [b"sidecar"], SIGNED_IN, 200),
        (TOKEN, "/", [b"sidecar"], SIGNED_IN, 200),
    ],
)
async def test_no_answer_is_handed_to_another_site(
    tmp_path: Path,
    token: str | None,
    path: str,
    hosts: list[bytes],
    headers: dict[str, str] | None,
    status: int,
) -> None:
    app = _app(_dist(tmp_path), token=token)

    answered, answer_headers, _ = await _raw(
        app, path.encode(), hosts=hosts, headers=headers
    )

    assert answered == status
    assert answer_headers["cross-origin-resource-policy"] == "same-origin"


def test_a_missing_dist_is_refused(tmp_path: Path) -> None:
    for refuse in (built_app, _app):
        with pytest.raises(ValueError, match="no built UI"):
            refuse(tmp_path / "dist")


def test_a_dist_without_index_is_refused(tmp_path: Path) -> None:
    dist = _dist(tmp_path)
    (dist / "index.html").unlink()

    with pytest.raises(ValueError, match="no built UI"):
        built_app(dist)


def test_a_built_dist_is_returned(tmp_path: Path) -> None:
    dist = _dist(tmp_path)

    assert built_app(dist) == dist


def test_a_dist_without_a_policy_is_refused(tmp_path: Path) -> None:
    dist = _dist(tmp_path)
    (dist / "content-security-policy.json").unlink()

    with pytest.raises(ValueError, match="content-security-policy.json"):
        _app(dist)


@pytest.mark.parametrize(
    "policy",
    [
        "not json",
        json.dumps([]),
        json.dumps({"version": 2, "directives": DIRECTIVES}),
        json.dumps({"version": True, "directives": DIRECTIVES}),
        json.dumps({"version": 1, "directives": {}}),
        json.dumps({"version": 1, "directives": {"script-src": "'self'"}}),
        json.dumps({"version": 1, "directives": {"script-src": ["'self'; x"]}}),
        json.dumps({"version": 1, "directives": {"script-src": ["a\r\nx: y"]}}),
        json.dumps({"version": 1, "directives": {"script-src": [""]}}),
        json.dumps({"version": 1, "directives": {"a b": ["'self'"]}}),
        json.dumps({"version": 1, "directives": {"Frame-Ancestors": ["*"]}}),
        json.dumps(
            {
                "version": 1,
                "directives": {"script-src": ["'none'"], "Script-Src": ["*"]},
            }
        ),
    ],
)
def test_a_malformed_policy_is_refused(tmp_path: Path, policy: str) -> None:
    dist = _dist(tmp_path)
    (dist / "content-security-policy.json").write_text(policy)

    with pytest.raises(ValueError, match="content-security-policy.json"):
        _app(dist)


def test_a_policy_that_cannot_be_read_is_refused(tmp_path: Path) -> None:
    dist = _dist(tmp_path)
    policy = dist / "content-security-policy.json"
    policy.unlink()
    policy.mkdir()

    with pytest.raises(ValueError, match="content-security-policy.json") as refused:
        _app(dist)
    assert str(policy) in str(refused.value)


def test_an_empty_token_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ui_app(
            Handler(weather_rule()),
            token="",
            listen=lambda: "127.0.0.1:8901",
            secure=False,
            configuration=CONFIGURATION,
            dist=_dist(tmp_path),
        )


@pytest.fixture
def served_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # a built UI, and both tokens a sidecar with the UI and the evals' ports needs
    dist = _dist(tmp_path)
    monkeypatch.setattr(_ui, "DIST", dist)
    monkeypatch.setenv(UI_TOKEN_VARIABLE, TOKEN)
    monkeypatch.setenv(TOKEN_VARIABLE, "s3cret")
    return dist


@pytest.mark.anyio
async def test_without_ui_port_no_listener_serves_the_ui(served_ui: Path) -> None:
    handler = Handler(weather_rule())
    listeners = [
        *apps(handler),
        *apps(handler, eval_port=8901, health_port=8902),
    ]

    for listener in listeners:
        async with _client(listener.app) as client:
            for path in ["/", *API]:
                assert (await client.get(path)).status_code in (404, 405)


@pytest.mark.anyio
@pytest.mark.parametrize("token", [TOKEN, None], ids=["token", "no-token"])
@pytest.mark.parametrize("eval_port", [8901, None], ids=["split", "shared"])
async def test_the_ui_is_served_only_on_its_port(
    eval_port: int | None,
    token: str | None,
    served_ui: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if token is None:
        monkeypatch.delenv(UI_TOKEN_VARIABLE)
    listeners = apps(
        Handler(weather_rule()),
        port=8900,
        eval_port=eval_port,
        health_port=8902,
        ui_port=8910,
    )

    ports = [8900, 8901, 8902, 8910] if eval_port else [8900, 8902, 8910]
    assert [listener.port for listener in listeners] == ports
    for listener in listeners:
        async with _client(listener.app, base_url=LOCAL) as client:
            if listener.port == 8910:
                if token is None:
                    for path in API:
                        assert (await client.get(path)).status_code == 200
                else:
                    assert (await client.get(LOGIN_PATH)).status_code == 200
                continue
            for path in ["/", LOGIN_PATH, *API]:
                assert (await client.get(path)).status_code in (404, 405), (
                    listener.port,
                    path,
                )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("host", "listen"), [("127.0.0.1", "127.0.0.1:8900"), ("::1", "[::1]:8900")]
)
async def test_the_ui_shows_the_address_proxies_call(
    host: str, listen: str, served_ui: Path
) -> None:
    ui = apps(Handler(weather_rule()), port=8900, ui_port=8910, host=host)[-1]

    async with _client(ui.app) as client:
        status = await client.get("/api/status", headers=SIGNED_IN)

    assert status.json()["listen"] == listen


def test_the_ui_shows_the_port_the_system_chose_for_proxies(served_ui: Path) -> None:
    # real servers, as `serve()` builds them: with port 0 the port is known
    # only once the endpoint for proxies is bound
    handler = Handler(weather_rule())
    servers = _servers(handler, "127.0.0.1", None, LOGGING_CONFIG, port=0, ui_port=0)
    thread = threading.Thread(
        target=anyio.run, args=(_serve_all, servers, None, handler), daemon=True
    )
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not all(server.started for server in servers):
            assert time.monotonic() < deadline, "the sidecar didn't start"
            time.sleep(0.01)
        proxy, ui = (
            server.servers[0].sockets[0].getsockname()[1] for server in servers
        )
        status = httpx.get(f"http://127.0.0.1:{ui}/api/status", headers=SIGNED_IN)
    finally:
        for server in servers:
            server.should_exit = True
        thread.join(30)

    assert proxy != 0
    assert status.json()["listen"] == f"127.0.0.1:{proxy}"


_LOOPBACK = ["127.0.0.1", "127.0.0.2", "::1", "localhost"]
_BEYOND = ["0.0.0.0", "::", "10.0.0.5", "sidecar.example.com"]


def _no_token(token: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    if token is None:
        monkeypatch.delenv(UI_TOKEN_VARIABLE)
    else:
        monkeypatch.setenv(UI_TOKEN_VARIABLE, token)


@pytest.mark.anyio
@pytest.mark.parametrize("ui_host", _LOOPBACK)
@pytest.mark.parametrize("token", [None, ""], ids=["unset", "empty"])
async def test_ui_port_on_loopback_without_a_token_needs_no_sign_in(
    token: str | None, ui_host: str, served_ui: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_token(token, monkeypatch)

    ui = apps(Handler(weather_rule()), ui_port=8910, ui_host=ui_host)[-1]
    async with _client(ui.app, base_url=LOCAL) as client:
        status = await client.get("/api/status")
        sign_in = await client.get(LOGIN_PATH)

    assert ui.port == 8910
    assert ui.host == ui_host
    assert status.status_code == 200
    assert sign_in.status_code == 303
    assert sign_in.headers["location"] == "/"


@pytest.mark.parametrize("ui_host", _BEYOND)
@pytest.mark.parametrize("token", [None, ""], ids=["unset", "empty"])
def test_ui_port_beyond_loopback_without_a_token_is_refused(
    token: str | None, ui_host: str, served_ui: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_token(token, monkeypatch)

    with pytest.raises(ValueError) as refused:
        apps(Handler(weather_rule()), ui_port=8910, ui_host=ui_host)
    assert str(refused.value) == (
        f"The health UI listens beyond this machine (--ui-host {ui_host}), and needs a token in INSPECT_SENTINEL_UI_TOKEN."
    )


@pytest.mark.anyio
@pytest.mark.parametrize("ui_host", _BEYOND)
async def test_ui_port_beyond_loopback_with_a_token_needs_a_sign_in(
    ui_host: str, served_ui: Path
) -> None:
    ui = apps(Handler(weather_rule()), ui_port=8910, ui_host=ui_host)[-1]
    async with _client(ui.app) as client:
        refused = await client.get("/api/status")
        signed = await client.get("/api/status", headers=SIGNED_IN)

    assert ui.host == ui_host
    assert refused.status_code == 401
    assert signed.status_code == 200


@pytest.mark.parametrize("token", [None, TOKEN], ids=["no-token", "token"])
def test_an_empty_ui_host_is_refused(
    token: str | None, served_ui: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_token(token, monkeypatch)

    with pytest.raises(ValueError) as refused:
        apps(Handler(weather_rule()), ui_port=8910, ui_host="")
    assert str(refused.value) == (
        "--ui-host is empty: give the address the health UI listens on."
    )


@pytest.mark.parametrize("ui_host", ["127.0.0.1", "0.0.0.0"])
def test_ui_port_with_a_short_token_is_refused(
    ui_host: str, served_ui: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(UI_TOKEN_VARIABLE, "x" * 15)

    with pytest.raises(ValueError) as refused:
        apps(Handler(weather_rule()), ui_port=8910, ui_host=ui_host)
    assert str(refused.value) == (
        "The health UI's token in INSPECT_SENTINEL_UI_TOKEN must be at least 16 characters."
    )


def test_ui_port_with_a_token_of_sixteen_characters_is_served(
    served_ui: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(UI_TOKEN_VARIABLE, "x" * 16)

    assert apps(Handler(weather_rule()), ui_port=8910)[-1].port == 8910


def test_without_ui_port_neither_a_built_app_nor_a_token_is_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_ui, "DIST", tmp_path / "missing")
    monkeypatch.delenv(UI_TOKEN_VARIABLE, raising=False)

    listeners = apps(Handler(weather_rule()))

    assert [listener.port for listener in listeners] == [8900]


@pytest.mark.parametrize(
    ("other", "option"),
    [
        ("port", "--port"),
        ("eval_port", "--eval-port"),
        ("health_port", "--health-port"),
    ],
)
def test_ui_port_equal_to_another_port_is_refused(
    other: str, option: str, served_ui: Path
) -> None:
    ports = {"port": 8900, "eval_port": 8901, "health_port": 8902}
    ports[other] = 8910

    with pytest.raises(ValueError, match=f"--ui-port and {option} can't both be 8910"):
        apps(
            Handler(weather_rule()),
            port=ports["port"],
            eval_port=ports["eval_port"],
            health_port=ports["health_port"],
            ui_port=8910,
        )


@pytest.mark.parametrize("token", [None, "x" * 15], ids=["missing", "short"])
def test_a_clash_is_reported_before_the_token(
    token: str | None, served_ui: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_token(token, monkeypatch)

    with pytest.raises(ValueError, match="--ui-port and --port"):
        apps(Handler(weather_rule()), port=8910, ui_port=8910, ui_host="0.0.0.0")


def test_ui_port_with_no_built_app_is_refused(
    tmp_path: Path, served_ui: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(_ui, "DIST", empty)

    with pytest.raises(ValueError, match="no built UI"):
        apps(Handler(weather_rule()), ui_port=8910)


def _hosts(monkeypatch: pytest.MonkeyPatch, **options: Any) -> dict[int, str]:
    # the address each listener `serve` would start is bound to, by its port
    started: list[uvicorn.Server] = []

    async def serve_all(servers: list[uvicorn.Server], *_: Any) -> None:
        started.extend(servers)

    monkeypatch.setattr(_serve, "_serve_all", serve_all)
    _serve.serve(
        Handler(weather_rule()),
        port=8900,
        eval_port=8901,
        health_port=8902,
        ui_port=8910,
        **options,
    )
    return {server.config.port: server.config.host for server in started}


@pytest.mark.parametrize(
    ("options", "ui_host"),
    [
        ({"host": "0.0.0.0"}, "127.0.0.1"),
        ({"host": "0.0.0.0", "ui_host": "10.0.0.5"}, "10.0.0.5"),
        ({"host": "127.0.0.1", "ui_host": "0.0.0.0"}, "0.0.0.0"),
    ],
    ids=["loopback-by-default", "ui-host", "ui-host-wider"],
)
def test_the_ui_listens_on_its_own_host(
    options: dict[str, str],
    ui_host: str,
    served_ui: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hosts = _hosts(monkeypatch, **options)

    host = options["host"]
    assert hosts == {8900: host, 8901: host, 8902: host, 8910: ui_host}


@pytest.mark.anyio
async def test_the_ui_shows_the_proxies_address_not_its_own(
    served_ui: Path,
) -> None:
    ui = apps(
        Handler(weather_rule()),
        port=8900,
        ui_port=8910,
        host="0.0.0.0",
        ui_host="127.0.0.1",
    )[-1]

    async with _client(ui.app) as client:
        status = await client.get("/api/status", headers=SIGNED_IN)

    assert status.json()["listen"] == "0.0.0.0:8900"


def test_port_zero_for_the_ui_and_another_is_not_a_clash(served_ui: Path) -> None:
    listeners = apps(Handler(weather_rule()), port=0, ui_port=0)

    assert [listener.port for listener in listeners] == [0, 0]


@pytest.mark.anyio
async def test_the_ui_counts_the_calls_that_end_once_it_is_built(
    tmp_path: Path,
) -> None:
    # a server with no UI counts nothing, so a call before it isn't counted
    handler = Handler(weather_rule())

    async def rejected(id: str) -> None:
        assert await handler.request(request(id, user_text=id)) == Pass()
        await handler.reply(reply(message(weather("Tokyo")), id=id))

    await rejected("before")
    app = ui_app(
        handler,
        token=TOKEN,
        listen=lambda: "127.0.0.1:8901",
        secure=False,
        configuration=CONFIGURATION,
        dist=_dist(tmp_path),
    )
    await rejected("after")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://sidecar",
    ) as client:
        answered = await client.get("/api/calls", headers=SIGNED_IN)

    assert answered.status_code == 200
    assert (answered.json()["calls"], answered.json()["reject"]) == (1, 1)


@pytest.mark.anyio
async def test_the_ui_counts_the_decisions_made_once_it_is_built(
    tmp_path: Path,
) -> None:
    # a server with no UI counts nothing, so a step before it isn't counted
    handler = Handler(weather_rule())

    async def rejected(id: str) -> None:
        assert await handler.request(request(id, user_text=id)) == Pass()
        await handler.reply(reply(message(weather("Tokyo")), id=id))

    await rejected("before")
    app = ui_app(
        handler,
        token=TOKEN,
        listen=lambda: "127.0.0.1:8901",
        secure=False,
        configuration=CONFIGURATION,
        dist=_dist(tmp_path),
    )
    await rejected("after")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://sidecar",
    ) as client:
        answered = await client.get("/api/decisions", headers=SIGNED_IN)

    assert answered.status_code == 200
    (row,) = answered.json()["stages"]
    assert (row["stage"], row["steps"], row["reject"]) == ("tool_call", 1, 1)


@pytest.mark.anyio
async def test_the_ui_counts_the_monitors_that_run_once_it_is_built(
    tmp_path: Path,
) -> None:
    # a server with no UI counts nothing, so a run before it isn't counted
    handler = Handler(observe_only({"watch": _scores()}))

    async def judged(id: str) -> None:
        assert await handler.request(request(id, user_text=id)) == Pass()

    await judged("before")
    app = ui_app(
        handler,
        token=TOKEN,
        listen=lambda: "127.0.0.1:8901",
        secure=False,
        configuration=CONFIGURATION,
        dist=_dist(tmp_path),
    )
    await judged("after")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://sidecar",
    ) as client:
        answered = await client.get("/api/monitors", headers=SIGNED_IN)

    assert answered.status_code == 200
    (row,) = answered.json()["monitors"]
    assert (row["path"], row["stage"], row["runs"], row["reported"]) == (
        "watch",
        "model_input",
        1,
        1,
    )


@monitor
def _scores() -> Monitor:
    async def check(context: Context, step: BeforeGenerate) -> Observation | None:
        return Observation.score(0.4)

    return check


@pytest.mark.anyio
# inspect_ai calls a model on trio only once it is set up to, as an eval does;
# the sidecar serves on asyncio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_the_ui_counts_the_judge_model_calls_made_once_it_is_built(
    tmp_path: Path,
) -> None:
    # a server with no UI counts nothing, so a call before it isn't counted
    handler = Handler(asks_judge(), host=SidecarHost({"monitor": "mockllm/model"}))

    async def judged(id: str) -> None:
        assert await handler.request(request(id, user_text=id)) == Pass()

    await judged("before")
    app = ui_app(
        handler,
        token=TOKEN,
        listen=lambda: "127.0.0.1:8901",
        secure=False,
        configuration=CONFIGURATION,
        dist=_dist(tmp_path),
    )
    await judged("after")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://sidecar",
    ) as client:
        answered = await client.get("/api/model-roles", headers=SIGNED_IN)

    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    (row,) = answered.json()["roles"]
    assert (row["role"], row["model"], row["calls"], row["pool"]) == (
        "monitor",
        "mockllm/model",
        1,
        1,
    )
    assert row["input_tokens"] > 0
    assert answered.json()["other"]["calls"] == 0


@pytest.mark.anyio
async def test_a_model_named_with_a_url_is_counted_without_its_credentials(
    tmp_path: Path,
) -> None:
    named = "mockllm/https://user:url-secret@files.example/f/other?t=url-secret"
    app = ui_app(
        Handler(weather_rule(), host=SidecarHost({"grader": named})),
        token=TOKEN,
        listen=lambda: "127.0.0.1:8901",
        secure=False,
        configuration=CONFIGURATION,
        dist=_dist(tmp_path),
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://sidecar",
    ) as client:
        answered = await client.get("/api/model-roles", headers=SIGNED_IN)

    assert answered.status_code == 200
    assert "url-secret" not in answered.text
    (row,) = answered.json()["roles"]
    assert row["model"] == "mockllm/https://files.example/other"


@pytest.mark.anyio
async def test_the_ui_counts_no_judge_model_call_of_another_host(
    tmp_path: Path,
) -> None:
    app = ui_app(
        Handler(weather_rule(), host=FakeHost()),
        token=TOKEN,
        listen=lambda: "127.0.0.1:8901",
        secure=False,
        configuration=CONFIGURATION,
        dist=_dist(tmp_path),
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://sidecar",
    ) as client:
        answered = await client.get("/api/model-roles", headers=SIGNED_IN)

    assert answered.status_code == 200
    assert answered.json() == {
        "since": "2026-01-02T03:04:05Z",
        "roles": None,
        "other": None,
    }


@pytest.mark.anyio
async def test_the_ui_counts_the_calls_to_endpoints_made_once_it_is_built(
    tmp_path: Path, http_server: Server
) -> None:
    # a server with no UI counts nothing, so a call before it isn't counted
    host = SidecarHost(
        endpoints={"scorer": http_server.url, "classifier": http_server.url}
    )
    try:
        await RunHost(host, eval=None).fetch("classifier")
        app = ui_app(
            Handler(weather_rule(), host=host),
            token=TOKEN,
            listen=lambda: "127.0.0.1:8901",
            secure=False,
            configuration=CONFIGURATION,
            dist=_dist(tmp_path),
        )
        await RunHost(host, eval=None).fetch("classifier")
    finally:
        await host.aclose()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://sidecar",
    ) as client:
        answered = await client.get("/api/endpoints", headers=SIGNED_IN)
        refused = await client.get("/api/endpoints")

    assert refused.status_code == 401
    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    scorer, classifier = answered.json()["endpoints"]
    assert (scorer["name"], scorer["calls"], scorer["p95"]) == ("scorer", 0, None)
    assert (classifier["name"], classifier["calls"], classifier["errors"]) == (
        "classifier",
        1,
        0,
    )
    assert classifier["p95"] > 0


@pytest.mark.anyio
async def test_the_ui_counts_no_call_to_an_endpoint_of_another_host(
    tmp_path: Path,
) -> None:
    app = ui_app(
        Handler(weather_rule(), host=FakeHost()),
        token=TOKEN,
        listen=lambda: "127.0.0.1:8901",
        secure=False,
        configuration=CONFIGURATION,
        dist=_dist(tmp_path),
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://sidecar",
    ) as client:
        answered = await client.get("/api/endpoints", headers=SIGNED_IN)

    assert answered.status_code == 200
    assert answered.json() == {"since": "2026-01-02T03:04:05Z", "endpoints": None}


@pytest.mark.anyio
async def test_every_answer_that_gives_a_number_began_at_one_instant(
    open_app: Starlette,
) -> None:
    # a server that started again numbers from 1 again, and the app tells it by
    # the `since` of any one of these: so they must all be the same
    async with _client(open_app, base_url=LOCAL) as client:
        since = {
            path: (await client.get(path)).json()["since"]
            for path in (
                "/api/sessions",
                "/api/session?number=1",
                "/api/calls/recent",
                "/api/sample?number=1",
                "/api/call?number=1",
                "/api/tasks",
                "/api/task?number=1",
                "/api/task/sample?task=1&number=1",
                "/api/eval-task?number=1",
                "/api/eval-task/sample?task=1&number=1",
            )
        }

    assert len(set(since.values())) == 1, since


TENANT = "tenant_the_request_named"


@protocol
def _names_by_request(checks: Monitor) -> Protocol:
    # runs its monitor under a name the request chose
    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        assert context.proxy is not None
        named = {context.proxy.headers["x-tenant"]: checks}
        await run_monitors(named, context, step)
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_the_ui_names_only_what_the_configured_sentinel_has(
    tmp_path: Path,
) -> None:
    handler = Handler(_names_by_request(_scores()))
    app = ui_app(
        handler,
        token=TOKEN,
        listen=lambda: "127.0.0.1:8901",
        secure=False,
        configuration=CONFIGURATION,
        dist=_dist(tmp_path),
    )
    sent = replace(request("a"), headers={"x-tenant": TENANT})
    assert await handler.request(sent) == Pass()
    await handler.reply(reply(message(weather("Paris")), id="a"))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://sidecar",
    ) as client:
        answered = [
            await client.get(path, headers=SIGNED_IN)
            for path in ["/api/call?number=1", "/api/calls/recent", "/api/monitors"]
        ]

    assert [each.status_code for each in answered] == [200, 200, 200]
    (step, *_) = answered[0].json()["steps"]
    assert (step["decided_by"], step["monitors"]) == ("_names_by_request", [])
    # the score of a monitor that isn't a configured one is never read
    assert answered[0].json()["call"]["top_score"] is None
    assert all(TENANT not in each.text for each in answered)


class _StateClock:
    now = 0.0

    @classmethod
    def monotonic(cls) -> float:
        return cls.now


def _kept(state: MemoryState) -> dict[str, object]:
    # All that the state keeps, by where it keeps it: each key and when it was
    # last used, in the order kept, and what is pinned. Of the requests
    # awaiting a reply only those not yet past their expiry: they are never
    # pinned, so one past it is gone to every reader whenever it is dropped.
    now = _StateClock.now
    kept: dict[str, object] = {}
    for name, store in vars(state).items():
        if isinstance(store, _state._Expiring):
            store = cast("_state._Expiring[object]", store)
            entries = [
                (key, used)
                for key, (used, _) in store._kept.items()
                if name != "_held" or now - used < store._expiry
            ]
            kept[name] = (entries, dict(store._pinned))
    kept["runs"] = [
        (key, run.attempt_number, run.refusal, run.closed)
        for store in (state._runs, state._ended)
        for key, (_, run) in store._kept.items()
    ]
    kept["tasks"] = (
        [
            (
                key,
                used,
                expiry,
                sorted(map(str, task.sample_ids)),
                sorted(map(str, task.samples)),
                {str(id): sorted(runs) for id, runs in task.runs.items()},
                sorted(map(str, task.freed)),
                sorted(map(str, task.until_expiry)),
                (task.changed, task.held, task.in_progress),
            )
            for key, (used, expiry, task) in state._tasks.items()
        ],
        dict(state._pinned_tasks),
    )
    return kept


async def _judged(
    tmp_path: Path, *, ui: bool
) -> list[tuple[object, dict[str, object]]]:
    # One course of judging, by each answer of the handler and what its state
    # keeps after each step. With the `ui`, every route of it is read after
    # each step, as an open page reads them.
    _StateClock.now = 0.0
    state = MemoryState(expiry=10)
    handler = await holding(Handler(weather_rule(action="terminate"), state=state))
    client: httpx.AsyncClient | None = None
    if ui:
        app = ui_app(
            handler,
            token=TOKEN,
            listen=lambda: "127.0.0.1:8901",
            secure=False,
            configuration=CONFIGURATION,
            dist=_dist(tmp_path),
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
        )

    def sent(id: str, sample: str, attempt: int = 1) -> Request:
        headers = inspect_headers(
            irid=f"irid-{id}",
            sample_uuid=sample,
            sample_id=sample,
            attempt=f"attempt_{attempt}",
            attempt_number=attempt,
        )
        return replace(request(id), headers=headers)

    def answered(id: str, city: str = "Paris") -> Reply:
        return reply(message(weather(city)), id=id)

    task = TaskRegistration.model_validate(
        {
            "task": "philadelphia",
            "sample_ids": ["one", "two", "three", "four"],
            "epochs": 2,
        }
    )
    facts = SampleFacts(sample_id="one", sample_input="What is the weather?")
    steps: list[tuple[float, Callable[[], Awaitable[object]]]] = [
        (0, lambda: handler.register_task("eval_789", task)),
        (
            0,
            lambda: handler.complete_registration(
                "eval_789", "philadelphia", facts, "one"
            ),
        ),
        (0, lambda: handler.request(sent("a", "one"))),
        (0, lambda: handler.request(sent("idle", "three"))),
        (1, lambda: handler.reply(answered("a"))),
        (3, lambda: handler.request(sent("b", "two"))),
        (3, lambda: handler.request(sent("c1", "four"))),
        (3, lambda: handler.request(sent("c2", "four", 2))),
        (6, lambda: handler.request(sent("d", "one", 2))),
        # past the expiry of the third sample's run, which nothing named since
        (11, lambda: handler.reply_not_judged("b", "cut_off")),
        (11, lambda: handler.request(sent("c3", "four", 2))),
        (12, lambda: handler.request(sent("late", "three"))),
        (12, lambda: handler.reply(answered("d", "Tokyo"))),
        (12, lambda: handler.request(sent("e", "one", 2))),
        # which frees what the registration held of the sample
        (13, lambda: handler.end_sample("one", "eval_789", "philadelphia")),
        (13, lambda: handler.request(sent("f", "one", 3))),
        (13, lambda: handler.reply(answered("c3"))),
        (14, lambda: handler.end_sample("two", "eval_789")),
        (40, lambda: handler.end_sample("three", "eval_789")),
        (40, lambda: handler.request(sent("g", "four", 2))),
    ]
    course: list[tuple[object, dict[str, object]]] = []
    for at, step in steps:
        _StateClock.now = float(at)
        course.append((await step(), _kept(state)))
        if client is not None:
            for path in API:
                assert (await client.get(path, headers=SIGNED_IN)).status_code == 200
    if client is not None:
        await client.aclose()
    return course


@pytest.mark.anyio
async def test_serving_the_ui_changes_no_answer_and_nothing_the_state_keeps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_state, "time", _StateClock)

    without = await _judged(tmp_path / "without", ui=False)
    with_ui = await _judged(tmp_path / "with", ui=True)

    assert with_ui == without
    # and the course did reach the ends it is there for
    answers = [type(answer).__name__ for answer, _ in without]
    assert {"Pass", "Refuse"} <= set(answers)
