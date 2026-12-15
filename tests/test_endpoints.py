import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import pytest

from inspect_sentinel import FetchError, SentinelEndpoint
from inspect_sentinel._endpoints import Endpoints, HostEndpoints, read_endpoints
from tests._http import Answer, Server, closed_port

LIMIT = 10 * 1024 * 1024


@asynccontextmanager
async def opened(
    endpoints: Endpoints,
    waits: list[float] | None = None,
    environ: dict[str, str] | None = None,
) -> AsyncGenerator[HostEndpoints]:
    async def record_wait(seconds: float) -> None:
        if waits is not None:
            waits.append(seconds)

    host = HostEndpoints(endpoints, environ=environ or {}, sleep=record_wait)
    try:
        yield host
    finally:
        await host.aclose()


@pytest.mark.parametrize(
    ("endpoint", "environ", "refused"),
    [
        ("https://x/?k=${MISSING}", {}, "MISSING"),
        (
            {
                "url": "https://x/",
                "headers": {"authorization": "Bearer ${MISSING}"},
            },
            {},
            "MISSING",
        ),
        ("https://user:pass@x/", {}, "user"),
        ("https://${WHO}@x/", {"WHO": "u:p"}, "user"),
        ("ftp://x/", {}, "http"),
        ("/just/a/path", {}, "http"),
        ({"url": "https://x/", "methods": []}, {}, "methods"),
        (
            {"url": "https://x/", "headers": {"authorization": "${KEY}"}},
            {"KEY": "s3cret\n"},
            "authorization",
        ),
        (
            {"url": "https://x/", "headers": {"content-length": "3"}},
            {},
            "content-length",
        ),
        (
            {"url": "https://x/", "headers": {"Transfer-Encoding": "chunked"}},
            {},
            "Transfer-Encoding",
        ),
        (
            {"url": "https://x/", "headers": {"x-key": "${KEY}"}},
            {"KEY": "s3cret\u00e9"},
            "x-key",
        ),
        ({"url": "https://x/", "headers": {"bad name": "v"}}, {}, "bad name"),
        ("https://x:99999/", {}, "url"),
        ("https://x:port/", {}, "url"),
        ("https://x/?k=${KEY}", {"KEY": "s3cret\n"}, "url"),
        ({"url": "https://x/", "retries": 3}, {}, "retries"),
        ({"url": "https://x/", "timeout": 0}, {}, "timeout"),
    ],
)
def test_an_endpoint_that_cannot_be_called_fails_the_start(
    endpoint: Any, environ: dict[str, str], refused: str
) -> None:
    with pytest.raises(ValueError, match=refused) as raised:
        HostEndpoints({"classifier": endpoint}, environ=environ)
    assert "classifier" in str(raised.value)
    assert "s3cret" not in str(raised.value) and "u:p" not in str(raised.value)


def test_endpoints_are_a_files_path_or_a_mapping(tmp_path: Path) -> None:
    path = tmp_path / "endpoints.yaml"
    path.write_text("a: https://x/check\n")
    assert (
        HostEndpoints(str(path)).described()
        == HostEndpoints({"a": {"url": "https://x/check"}}).described()
    )


def test_described_gives_what_may_be_recorded() -> None:
    endpoints = HostEndpoints(
        {
            "a": SentinelEndpoint(
                url="https://x/?k=${KEY}",
                headers={"authorization": "Bearer ${KEY}"},
                timeout=5,
                idempotent=True,
            )
        },
        environ={"KEY": "s3cret"},
    )
    assert endpoints.described() == {
        "a": {
            "url": "https://x/?k=${KEY}",
            "methods": ["POST"],
            "timeout": 5,
            "max_retries": 2,
            "idempotent": True,
            "headers": ["authorization"],
        }
    }
    assert "s3cret" not in repr(endpoints._endpoints)


def test_read_endpoints_reads_the_block_a_sidecar_takes(tmp_path: Path) -> None:
    path = tmp_path / "endpoints.json"
    path.write_text(
        '{"a": {"url": "https://x/a", "methods": ["GET"]}, "b": "https://x/b"}'
    )
    assert read_endpoints(str(path)) == {
        "a": SentinelEndpoint(url="https://x/a", methods=["GET"]),
        "b": SentinelEndpoint(url="https://x/b"),
    }
    listed = tmp_path / "list.yaml"
    listed.write_text("- https://x/a\n")
    with pytest.raises(ValueError, match="list.yaml"):
        read_endpoints(str(listed))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("asyncio", "asyncio"),
        ("asyncio", "trio"),
        ("trio", "asyncio"),
        ("trio", "trio"),
    ],
)
def test_one_hosts_endpoints_serve_one_event_loop_after_another(
    keep_alive_server: Server, first: str, second: str
) -> None:
    # as a scanner's are, scan after scan, while a connection is kept alive
    endpoints = HostEndpoints({"a": keep_alive_server.url})

    async def call() -> int:
        return (await endpoints.fetch("a")).status

    assert anyio.run(call, backend=first) == 200
    assert anyio.run(call, backend=second) == 200
    anyio.run(endpoints.aclose, backend=first)
    assert len(keep_alive_server.seen) == 2


@pytest.mark.anyio
async def test_only_a_named_variable_is_replaced(http_server: Server) -> None:
    async with opened(
        {"a": {"url": f"{http_server.url}/?cost=$5&v=${{V}}", "methods": ["get"]}},
        environ={"V": "2"},
    ) as endpoints:
        assert endpoints.described()["a"]["url"].endswith("/?cost=$5&v=${V}")
        await endpoints.fetch("a", method="GET")
    assert http_server.seen[0].path == "/?cost=$5&v=2"


@pytest.mark.parametrize(
    ("method", "idempotent", "first", "attempts"),
    [
        ("POST", False, Answer(429), 2),
        ("POST", False, Answer(503), 2),
        ("POST", False, Answer(502), 1),
        ("POST", False, Answer(504), 1),
        ("POST", True, Answer(502), 2),
        ("POST", True, Answer(504), 2),
        ("GET", False, Answer(502), 2),
        ("GET", False, Answer(504), 2),
        ("POST", False, Answer(500), 1),
        ("POST", False, Answer(404), 1),
    ],
)
@pytest.mark.anyio
async def test_a_call_is_sent_again_only_where_that_is_safe(
    http_server: Server, method: str, idempotent: bool, first: Answer, attempts: int
) -> None:
    http_server.answers = [first, Answer(200)]
    async with opened(
        {
            "e": SentinelEndpoint(
                url=http_server.url, methods=["GET", "POST"], idempotent=idempotent
            )
        },
        [],
    ) as endpoints:
        response = await endpoints.fetch("e", method=method)
    assert len(http_server.seen) == attempts == response.attempts
    assert response.status == (200 if attempts == 2 else first.status)


@pytest.mark.anyio
async def test_the_operators_headers_reach_the_server_and_win(
    http_server: Server,
) -> None:
    async with opened(
        {
            "e": SentinelEndpoint(
                url=http_server.url, headers={"authorization": "Bearer ${KEY}"}
            )
        },
        environ={"KEY": "s3cret"},
    ) as endpoints:
        await endpoints.fetch("e", headers={"Authorization": "mine", "x-trace": "t"})
    seen = http_server.seen[0].headers
    assert seen["authorization"] == "Bearer s3cret"
    assert seen["x-trace"] == "t"


@pytest.mark.anyio
async def test_json_is_the_body_and_none_sends_no_body(http_server: Server) -> None:
    async with opened({"e": http_server.url}) as endpoints:
        await endpoints.fetch("e", json={"text": "hi"})
        await endpoints.fetch("e")
    sent, empty = http_server.seen
    assert sent.body == b'{"text":"hi"}'
    assert sent.headers["content-type"] == "application/json"
    assert empty.body == b"" and "content-type" not in empty.headers


@pytest.mark.anyio
async def test_params_join_the_urls_own_query(http_server: Server) -> None:
    async with opened({"e": f"{http_server.url}/check?v=2"}) as endpoints:
        await endpoints.fetch("e", params={"q": "a"})
    path = http_server.seen[0].path
    assert path.startswith("/check?") and "v=2" in path and "q=a" in path


@pytest.mark.anyio
async def test_a_param_the_url_already_has_is_refused(http_server: Server) -> None:
    async with opened({"e": f"{http_server.url}/?tenant=prod"}) as endpoints:
        with pytest.raises(ValueError, match="tenant"):
            await endpoints.fetch("e", params={"tenant": "other"})
    assert http_server.seen == []


@pytest.mark.anyio
async def test_an_unknown_endpoint_and_a_method_not_allowed_raise(
    http_server: Server,
) -> None:
    async with opened({"e": http_server.url, "f": http_server.url}) as endpoints:
        with pytest.raises(FetchError) as unknown:
            await endpoints.fetch("g")
        with pytest.raises(FetchError) as not_allowed:
            await endpoints.fetch("e", method="GET")
    assert unknown.value.kind == "unknown_endpoint" and unknown.value.attempts == 0
    assert "e, f" in str(unknown.value)
    assert not_allowed.value.kind == "method_not_allowed"
    assert not_allowed.value.attempts == 0
    assert http_server.seen == []


@pytest.mark.anyio
async def test_methods_are_compared_without_regard_to_case(
    http_server: Server,
) -> None:
    async with opened(
        {"e": {"url": http_server.url, "methods": ["post"]}}
    ) as endpoints:
        assert endpoints.described()["e"]["methods"] == ["POST"]
        response = await endpoints.fetch("e", method="post")
    assert response.status == 200 and http_server.seen[0].method == "POST"


@pytest.mark.parametrize(
    "header",
    ["host", "content-length", "content-type", "transfer-encoding", "connection"],
)
@pytest.mark.anyio
async def test_a_call_cannot_set_the_hosts_own_headers(
    http_server: Server, header: str
) -> None:
    async with opened({"e": http_server.url}) as endpoints:
        with pytest.raises(ValueError, match=f"(?i){header}"):
            await endpoints.fetch("e", headers={header.title(): "x"})
    assert http_server.seen == []


@pytest.mark.parametrize(
    "headers", [{"x-key": "s3cret\n"}, {"x-key": "s3creté"}, {"x key": "v"}]
)
@pytest.mark.anyio
async def test_a_header_that_cannot_be_sent_is_refused_without_its_value(
    http_server: Server, headers: dict[str, str]
) -> None:
    async with opened({"e": http_server.url}) as endpoints:
        with pytest.raises(ValueError) as raised:
            await endpoints.fetch("e", headers=headers)
    assert "s3cret" not in str(raised.value)
    assert next(iter(headers)) in str(raised.value)
    assert http_server.seen == []


@pytest.mark.parametrize("timeout", [0, -1, float("nan")])
@pytest.mark.anyio
async def test_a_timeout_that_is_not_positive_is_refused(
    http_server: Server, timeout: float
) -> None:
    async with opened({"e": http_server.url}) as endpoints:
        with pytest.raises(ValueError, match="timeout"):
            await endpoints.fetch("e", timeout=timeout)
    assert http_server.seen == []


@pytest.mark.anyio
async def test_retries_stop_at_max_retries_and_return_the_last_response(
    http_server: Server,
) -> None:
    http_server.answers = [Answer(503)]
    waits: list[float] = []
    async with opened(
        {"e": SentinelEndpoint(url=http_server.url, max_retries=2)}, waits
    ) as endpoints:
        response = await endpoints.fetch("e")
    assert len(http_server.seen) == 3
    assert response.status == 503 and response.attempts == 3
    assert waits == [0.5, 1.0]


@pytest.mark.anyio
async def test_the_wait_doubles_up_to_eight_seconds(http_server: Server) -> None:
    http_server.answers = [Answer(503)]
    waits: list[float] = []
    async with opened(
        {"e": SentinelEndpoint(url=http_server.url, max_retries=6, timeout=60)},
        waits,
    ) as endpoints:
        await endpoints.fetch("e")
    assert waits == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]


@pytest.mark.anyio
async def test_retry_after_sets_the_wait(http_server: Server) -> None:
    http_server.answers = [Answer(429, {"retry-after": "3"}), Answer(200)]
    waits: list[float] = []
    async with opened({"e": http_server.url}, waits) as endpoints:
        response = await endpoints.fetch("e")
    assert response.status == 200
    assert waits == [3.0]


@pytest.mark.anyio
async def test_a_retry_whose_wait_would_pass_the_time_limit_is_not_made(
    http_server: Server,
) -> None:
    http_server.answers = [Answer(429, {"retry-after": "100"}), Answer(200)]
    waits: list[float] = []
    async with opened(
        {"e": SentinelEndpoint(url=http_server.url, timeout=5)}, waits
    ) as endpoints:
        response = await endpoints.fetch("e")
    assert len(http_server.seen) == 1
    assert response.status == 429
    assert waits == []


@pytest.mark.parametrize(
    ("method", "idempotent", "attempts"),
    [("POST", False, 1), ("GET", False, 3), ("POST", True, 3)],
)
@pytest.mark.anyio
async def test_a_connection_that_breaks_after_the_request_is_sent_again_only_where_safe(
    http_server: Server, method: str, idempotent: bool, attempts: int
) -> None:
    http_server.answers = [Answer(drop=True)]
    async with opened(
        {
            "e": SentinelEndpoint(
                url=http_server.url,
                methods=["GET", "POST"],
                idempotent=idempotent,
                max_retries=2,
            )
        },
        [],
    ) as endpoints:
        with pytest.raises(FetchError) as raised:
            await endpoints.fetch("e", method=method)
    assert raised.value.kind == "connection"
    assert len(http_server.seen) == attempts == raised.value.attempts


@pytest.mark.anyio
async def test_a_connection_that_cannot_be_made_is_tried_again_then_raises() -> None:
    waits: list[float] = []
    async with opened(
        {"e": SentinelEndpoint(url=f"http://127.0.0.1:{closed_port()}", max_retries=2)},
        waits,
    ) as endpoints:
        with pytest.raises(FetchError) as raised:
            await endpoints.fetch("e")
    assert raised.value.kind == "connection" and raised.value.attempts == 3
    assert len(waits) == 2


@pytest.mark.anyio
async def test_an_attempt_that_hangs_raises_at_the_time_limit(
    http_server: Server,
) -> None:
    http_server.answers = [Answer(delay=2.0)]
    async with opened(
        {"e": SentinelEndpoint(url=http_server.url, timeout=0.2, idempotent=True)},
        [],
    ) as endpoints:
        with pytest.raises(FetchError) as raised:
            await endpoints.fetch("e")
    assert raised.value.kind == "timeout" and raised.value.attempts == 1
    assert len(http_server.seen) == 1


@pytest.mark.parametrize(("endpoint", "call"), [(30, 0.2), (0.2, 30)])
@pytest.mark.anyio
async def test_a_calls_timeout_shortens_the_limit_and_cannot_extend_it(
    http_server: Server, endpoint: float, call: float
) -> None:
    http_server.answers = [Answer(delay=2.0)]
    async with opened(
        {"e": SentinelEndpoint(url=http_server.url, timeout=endpoint)}
    ) as endpoints:
        with pytest.raises(FetchError) as raised:
            await endpoints.fetch("e", timeout=call)
    assert raised.value.kind == "timeout"


@pytest.mark.anyio
async def test_a_redirect_is_returned_and_not_followed(
    http_server: Server, other_server: Server
) -> None:
    http_server.answers = [Answer(302, {"location": other_server.url})]
    async with opened({"e": http_server.url}) as endpoints:
        response = await endpoints.fetch("e")
    assert response.status == 302
    assert other_server.seen == []


@pytest.mark.anyio
async def test_cookies_are_not_kept_between_calls(http_server: Server) -> None:
    http_server.answers = [Answer(200, {"set-cookie": "session=1; Path=/"})]
    async with opened({"e": http_server.url}) as endpoints:
        await endpoints.fetch("e")
        await endpoints.fetch("e")
    assert "cookie" not in http_server.seen[1].headers


@pytest.mark.anyio
async def test_a_body_over_the_limit_raises(http_server: Server) -> None:
    http_server.answers = [Answer(200, body=b"x" * (LIMIT + 1))]
    async with opened({"e": http_server.url}) as endpoints:
        with pytest.raises(FetchError) as raised:
            await endpoints.fetch("e")
    assert raised.value.kind == "too_large" and raised.value.attempts == 1


@pytest.mark.anyio
async def test_a_body_at_the_limit_is_read(http_server: Server) -> None:
    http_server.answers = [Answer(200, body=b"x" * LIMIT)]
    async with opened({"e": http_server.url}) as endpoints:
        response = await endpoints.fetch("e")
    assert len(response.text) == LIMIT


@pytest.mark.anyio
async def test_a_body_that_is_not_json_has_text_and_a_json_that_raises(
    http_server: Server,
) -> None:
    http_server.answers = [
        Answer(502, {"content-type": "text/html"}, b"<html>bad</html>")
    ]
    async with opened({"e": http_server.url}) as endpoints:
        response = await endpoints.fetch("e")
    assert response.status == 502
    assert response.headers["content-type"] == "text/html"
    assert response.text == "<html>bad</html>"
    with pytest.raises(ValueError):
        response.json()


@pytest.mark.anyio
async def test_an_error_and_the_logs_never_show_a_secret(
    http_server: Server, other_server: Server, caplog: pytest.LogCaptureFixture
) -> None:
    other_server.answers = [Answer(delay=2.0)]
    with caplog.at_level(logging.DEBUG):
        async with opened(
            {
                "down": SentinelEndpoint(
                    url=f"http://127.0.0.1:{closed_port()}/?key=${{KEY}}",
                    max_retries=0,
                ),
                "slow": SentinelEndpoint(
                    url=f"{other_server.url}/?key=${{KEY}}", timeout=0.2
                ),
                "up": f"{http_server.url}/?key=${{KEY}}",
            },
            [],
            environ={"KEY": "s3cret"},
        ) as endpoints:
            with pytest.raises(FetchError) as down:
                await endpoints.fetch("down")
            with pytest.raises(FetchError) as slow:
                await endpoints.fetch("slow")
            response = await endpoints.fetch("up")
    assert (down.value.kind, slow.value.kind) == ("connection", "timeout")
    for error in (down.value, slow.value):
        assert "${KEY}" in str(error) and "s3cret" not in str(error)
        assert error.__cause__ is None and error.__context__ is None
        assert error.__suppress_context__
    assert response.status == 200 and http_server.seen[0].path == "/?key=s3cret"
    assert "s3cret" not in caplog.text
