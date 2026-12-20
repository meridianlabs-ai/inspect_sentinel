from __future__ import annotations

import hashlib
import hmac
import ipaddress
from urllib.parse import parse_qs

from starlette.requests import Request as HttpRequest
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

from ._http import read_within

UI_TOKEN_VARIABLE = "INSPECT_SENTINEL_UI_TOKEN"
COOKIE = "sentinel_ui"
LOGIN_PATH = "/login"
MAX_LOGIN_BYTES = 4096
MIN_TOKEN_LENGTH = 16

_SESSION_MESSAGE = b"inspect_sentinel.ui.session"

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Sign in</title>
</head>
<body>
<h1>Sign in</h1>
{notice}<form method="post" action="{action}">
<label>Token <input type="password" name="token" autocomplete="off" autofocus></label>
<button type="submit">Sign in</button>
</form>
</body>
</html>
"""


def is_loopback(host: str) -> bool:
    # `localhost`, or an address on this machine's loopback: not a name that
    # only ends in `localhost`, nor `localhost.`, which DNS may answer for,
    # nor an address with a zone id, which may be any text
    if host.lower() == "localhost":
        return True
    if "%" in host:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def addressed_to_loopback(hosts: list[bytes]) -> bool:
    # one Host header, naming `localhost` or a loopback address, with or
    # without a port
    if len(hosts) != 1:
        return False
    try:
        host = hosts[0].decode("ascii")
    except UnicodeDecodeError:
        return False
    if host.startswith("["):
        name, bracket, port = host[1:].partition("]")
        if not bracket or (port and not port.startswith(":")):
            return False
        port = port[1:]
        # an IPv6 address, which no name is
        if not name or ":" not in name:
            return False
    else:
        name, _, port = host.partition(":")
        if ":" in port:
            return False
    if port and not (port.isascii() and port.isdigit()):
        return False
    return is_loopback(name)


def session_value(token: str) -> str:
    return hmac.new(
        token.encode("utf-8", "surrogatepass"), _SESSION_MESSAGE, hashlib.sha256
    ).hexdigest()


def _is_token(given: str, token: str) -> bool:
    return hmac.compare_digest(
        session_value(given).encode(), session_value(token).encode()
    )


def signed_in(http: HttpRequest, token: str) -> bool:
    if not token:
        return False
    cookie = http.cookies.get(COOKIE)
    if cookie is not None and hmac.compare_digest(
        cookie.encode("utf-8", "surrogatepass"), session_value(token).encode()
    ):
        return True
    presented = http.headers.get("authorization", "")
    return _is_token(presented, f"Bearer {token}")


def _form_token(body: bytes) -> str:
    try:
        fields = parse_qs(body.decode("utf-8"), keep_blank_values=True)
    except UnicodeDecodeError:
        return ""
    return fields.get("token", [""])[0]


def login_routes(token: str, *, secure: bool) -> list[Route]:
    if len(token) < MIN_TOKEN_LENGTH:
        raise ValueError(
            f"The health UI's token must be at least {MIN_TOKEN_LENGTH} characters."
        )

    def page(*, refused: bool) -> HTMLResponse:
        notice = "<p>That token was not accepted.</p>\n" if refused else ""
        return HTMLResponse(
            _PAGE.format(notice=notice, action=LOGIN_PATH),
            status_code=401 if refused else 200,
        )

    async def show(http: HttpRequest) -> Response:
        return page(refused=False)

    async def sign_in(http: HttpRequest) -> Response:
        body = await read_within(http, MAX_LOGIN_BYTES)
        if body is None:
            return Response("The sign-in is too large.", status_code=413)
        if not _is_token(_form_token(body), token):
            return page(refused=True)
        answer = RedirectResponse("/", status_code=303)
        answer.set_cookie(
            COOKIE,
            session_value(token),
            httponly=True,
            samesite="strict",
            path="/",
            secure=secure,
        )
        return answer

    return [
        Route(LOGIN_PATH, show, methods=["GET"]),
        Route(LOGIN_PATH, sign_in, methods=["POST"]),
    ]


def no_login_routes() -> list[Route]:
    # with no token there is nothing to sign in to: the sign-in is the app
    async def to_the_app(http: HttpRequest) -> Response:
        return RedirectResponse("/", status_code=303)

    return [Route(LOGIN_PATH, to_the_app, methods=["GET", "POST"])]
