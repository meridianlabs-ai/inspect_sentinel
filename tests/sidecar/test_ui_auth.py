import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request as HttpRequest

from inspect_sentinel.sidecar._ui_auth import (
    COOKIE,
    LOGIN_PATH,
    MAX_LOGIN_BYTES,
    login_routes,
    session_value,
    signed_in,
)

TOKEN = "a-long-enough-token-for-the-health-ui"


def _client(*, secure: bool = False) -> httpx.AsyncClient:
    app = Starlette(routes=login_routes(TOKEN, secure=secure))
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    )


@pytest.mark.anyio
async def test_the_right_token_sets_the_cookie_and_goes_to_the_app() -> None:
    async with _client() as client:
        answered = await client.post(LOGIN_PATH, data={"token": TOKEN})

    assert answered.status_code == 303
    assert answered.headers["location"] == "/"
    cookie = answered.headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE}={session_value(TOKEN)};")
    attributes = [part.strip().lower() for part in cookie.split(";")[1:]]
    assert "httponly" in attributes
    assert "samesite=strict" in attributes
    assert "path=/" in attributes
    assert not any(a.startswith(("max-age", "expires")) for a in attributes)
    assert TOKEN not in cookie


@pytest.mark.anyio
@pytest.mark.parametrize("secure", [True, False])
async def test_the_cookie_is_secure_only_over_tls(secure: bool) -> None:
    async with _client(secure=secure) as client:
        answered = await client.post(LOGIN_PATH, data={"token": TOKEN})

    attributes = [
        part.strip().lower() for part in answered.headers["set-cookie"].split(";")
    ]
    assert ("secure" in attributes) is secure


@pytest.mark.anyio
@pytest.mark.parametrize(
    "given", ["", "wrong", TOKEN + "x", TOKEN[:-1], "tøken", " " + TOKEN]
)
async def test_a_wrong_token_is_refused_with_the_page_again(given: str) -> None:
    async with _client() as client:
        answered = await client.post(LOGIN_PATH, data={"token": given})

    assert answered.status_code == 401
    assert "set-cookie" not in answered.headers
    assert "That token was not accepted." in answered.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    "content",
    [b"", b"other=1", b"token=%ff%fe", b"\xff\xfe\x00"],
)
async def test_an_unreadable_sign_in_is_a_wrong_token(content: bytes) -> None:
    async with _client() as client:
        answered = await client.post(
            LOGIN_PATH,
            content=content,
            headers={"content-type": "application/x-www-form-urlencoded"},
        )

    assert answered.status_code == 401
    assert "set-cookie" not in answered.headers


@pytest.mark.anyio
async def test_a_sign_in_larger_than_the_limit_is_not_read() -> None:
    async with _client() as client:
        answered = await client.post(
            LOGIN_PATH,
            content=b"token=" + b"x" * MAX_LOGIN_BYTES,
            headers={"content-type": "application/x-www-form-urlencoded"},
        )

    assert answered.status_code == 413
    assert "set-cookie" not in answered.headers


@pytest.mark.anyio
async def test_the_sign_in_page_is_served_to_a_get() -> None:
    async with _client() as client:
        answered = await client.get(LOGIN_PATH)

    assert answered.status_code == 200
    assert 'name="token"' in answered.text
    assert "not accepted" not in answered.text


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"cookie": f"sentinel_ui={session_value(TOKEN)}"}, True),
        ({"authorization": f"Bearer {TOKEN}"}, True),
        ({"cookie": f"sentinel_ui={session_value('an earlier token')}"}, False),
        ({"cookie": f"sentinel_ui={TOKEN}"}, False),
        ({"authorization": f"Bearer {TOKEN}x"}, False),
        ({"authorization": "Bearer tøken"}, False),
        ({}, False),
    ],
)
def test_signed_in(headers: dict[str, str], expected: bool) -> None:
    http = HttpRequest(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [(k.encode(), v.encode("utf-8")) for k, v in headers.items()],
        }
    )

    assert signed_in(http, TOKEN) is expected


@pytest.mark.anyio
async def test_the_sign_in_page_has_no_script_and_no_inline_style() -> None:
    async with _client() as client:
        page = (await client.get(LOGIN_PATH)).text.lower()

    assert "<script" not in page
    assert "style" not in page
    assert 'type="password"' in page
    assert 'name="token"' in page
