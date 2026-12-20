from __future__ import annotations

import hashlib
import hmac
from urllib.parse import parse_qs

from starlette.requests import Request as HttpRequest
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

from ._http import read_within

UI_TOKEN_VARIABLE = "INSPECT_SENTINEL_UI_TOKEN"
COOKIE = "sentinel_ui"
LOGIN_PATH = "/login"
MAX_LOGIN_BYTES = 4096

_SESSION_MESSAGE = b"inspect_sentinel.ui.session"

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Sign in</title>
</head>
<body>
<h1>Sign in</h1>
{notice}<form method="post" action="/login">
<label>Token <input type="password" name="token" autocomplete="off" autofocus></label>
<button type="submit">Sign in</button>
</form>
</body>
</html>
"""


def session_value(token: str) -> str:
    return hmac.new(token.encode("utf-8"), _SESSION_MESSAGE, hashlib.sha256).hexdigest()


def _equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def signed_in(http: HttpRequest, token: str) -> bool:
    cookie = http.cookies.get(COOKIE)
    if cookie is not None and _equal(cookie, session_value(token)):
        return True
    presented = http.headers.get("authorization", "")
    return _equal(presented, f"Bearer {token}")


def _form_token(body: bytes) -> str:
    try:
        fields = parse_qs(body.decode("utf-8"), keep_blank_values=True)
    except UnicodeDecodeError:
        return ""
    return fields.get("token", [""])[0]


def login_routes(token: str, *, secure: bool) -> list[Route]:
    def page(*, refused: bool) -> HTMLResponse:
        notice = "<p>That token was not accepted.</p>\n" if refused else ""
        return HTMLResponse(
            _PAGE.format(notice=notice), status_code=401 if refused else 200
        )

    async def show(http: HttpRequest) -> Response:
        return page(refused=False)

    async def sign_in(http: HttpRequest) -> Response:
        body = await read_within(http, MAX_LOGIN_BYTES)
        if body is None:
            return Response("The sign-in is too large.", status_code=413)
        if not _equal(_form_token(body), token):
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
