import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request as HttpRequest

from inspect_sentinel.sidecar._ui_auth import (
    COOKIE,
    LOGIN_PATH,
    MAX_LOGIN_BYTES,
    is_loopback,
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
@pytest.mark.parametrize(
    ("size", "status"), [(MAX_LOGIN_BYTES + 1, 413), (MAX_LOGIN_BYTES, 401)]
)
async def test_a_sign_in_larger_than_the_limit_is_not_read(
    size: int, status: int
) -> None:
    body = b"token=" + b"x" * (size - len(b"token="))
    assert len(body) == size
    async with _client() as client:
        answered = await client.post(
            LOGIN_PATH,
            content=body,
            headers={"content-type": "application/x-www-form-urlencoded"},
        )

    assert answered.status_code == status
    assert "set-cookie" not in answered.headers


@pytest.mark.anyio
async def test_a_token_in_the_url_is_not_accepted() -> None:
    async with _client() as client:
        answered = await client.post(f"{LOGIN_PATH}?token={TOKEN}")

    assert answered.status_code == 401
    assert "set-cookie" not in answered.headers


@pytest.mark.parametrize("token", ["", "x" * 15])
def test_a_short_token_cannot_be_served(token: str) -> None:
    with pytest.raises(ValueError, match="at least 16 characters"):
        login_routes(token, secure=False)


def test_a_token_of_sixteen_characters_can_be_served() -> None:
    assert login_routes("x" * 16, secure=False)


@pytest.mark.parametrize(
    "headers",
    [{"authorization": "Bearer "}, {"cookie": f"sentinel_ui={session_value('')}"}],
)
def test_an_empty_token_signs_no_one_in(headers: dict[str, str]) -> None:
    http = HttpRequest(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
        }
    )

    assert signed_in(http, "") is False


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
        pages = [
            await client.get(LOGIN_PATH),
            await client.post(LOGIN_PATH, data={"token": "wrong"}),
        ]

    assert [page.status_code for page in pages] == [200, 401]
    for page in pages:
        text = page.text.lower()
        assert "<script" not in text
        assert "style" not in text
        assert 'type="password"' in text
        assert 'name="token"' in text
        assert f'action="{LOGIN_PATH}"' in text
    assert "not accepted" not in pages[0].text


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("localhost", True),
        ("LocalHost", True),
        ("127.0.0.1", True),
        ("127.0.0.2", True),
        ("127.255.255.254", True),
        ("::1", True),
        ("0:0:0:0:0:0:0:1", True),
        ("0.0.0.0", False),
        ("::", False),
        ("10.0.0.5", False),
        ("192.168.1.10", False),
        ("fe80::1", False),
        ("sidecar.example.com", False),
        ("localhost.", False),
        ("localhost.example.com", False),
        ("evil.localhost", False),
        ("[::1]", False),
        ("127.1", False),
        ("", False),
        # a zone id is any text, so none is taken
        ("::1%lo", False),
        ("::1%evil.com", False),
    ],
)
def test_is_loopback(host: str, expected: bool) -> None:
    assert is_loopback(host) is expected
