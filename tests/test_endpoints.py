from pathlib import Path
from typing import Any

import pytest

from inspect_sentinel import SentinelEndpoint
from inspect_sentinel._endpoints import HostEndpoints, read_endpoints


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


def test_only_a_named_variable_is_replaced() -> None:
    endpoints = HostEndpoints({"a": "https://x/?cost=$5&v=${V}"}, environ={"V": "2"})
    assert endpoints.described()["a"]["url"] == "https://x/?cost=$5&v=${V}"
    assert endpoints._endpoints["a"].url == "https://x/?cost=$5&v=2"  # pyright: ignore[reportPrivateUsage]
