"""TLS on the sidecar's ports, client certificates from the proxies that call it, and the certificates `python -m inspect_sentinel.sidecar.certs` makes.

The sidecar's servers run in this process, with certificates the command makes for each test module. The tests through a real Envoy need Docker, and are skipped without it.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import anyio
import grpc
import httpx
import pytest
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed448
from cryptography.x509.oid import NameOID
from uvicorn.config import LOGGING_CONFIG

from inspect_sentinel.sidecar import Handler, _ui
from inspect_sentinel.sidecar._eval_endpoint import INFO_PATH, PATH, TOKEN_VARIABLE
from inspect_sentinel.sidecar._serve import (
    _config,
    _envoy_shim,
    _serve_all,
    apps,
    serve,
)
from inspect_sentinel.sidecar._tls import ServerTls, read_tls
from inspect_sentinel.sidecar._ui_auth import UI_TOKEN_VARIABLE
from inspect_sentinel.sidecar.certs import (
    CA_FILE,
    ENVOY_CERT,
    ENVOY_KEY,
    SIDECAR_CERT,
    SIDECAR_KEY,
)
from inspect_sentinel.sidecar.certs._certs import envoy_certs_command
from inspect_sentinel.sidecar.envoy import envoy_config
from inspect_sentinel.sidecar.envoy._shim import bind_envoy_server
from tests.sidecar._cli import exit_status, serve_options
from tests.sidecar._envoy import Stack, docker_missing, envoy_stack
from tests.sidecar._traffic import weather_rule
from tests.sidecar.test_envoy import _answer_with, _body, _path
from tests.sidecar.test_serve import _RULE

# what the sidecar's certificates carry: where this process reaches it, and
# where Envoy in Docker does
_NAMES = ["localhost", "127.0.0.1", "host.docker.internal"]

_TOKEN = "a-token-of-the-endpoint-for-evals"
_UI_TOKEN = "a-token-of-the-health-ui"


@dataclass(frozen=True)
class _Issued:
    first: Path
    """The CA the sidecar's certificate is from, with a client certificate of its own."""

    second: Path
    """Another CA the sidecar trusts, as while moving to a new one."""

    other: Path
    """A CA the sidecar doesn't trust."""

    trusted: Path
    """`first`'s and `second`'s CAs, in one file."""


@pytest.fixture(scope="module")
def issued(tmp_path_factory: pytest.TempPathFactory) -> _Issued:
    base = tmp_path_factory.mktemp("certificates")
    for name in ("first", "second", "other"):
        _make(base / name)
    trusted = base / "trusted.crt"
    trusted.write_bytes(
        (base / "first" / CA_FILE).read_bytes()
        + (base / "second" / CA_FILE).read_bytes()
    )
    return _Issued(base / "first", base / "second", base / "other", trusted)


def _make(folder: Path, days: int | None = None) -> Path:
    assert make_certificates(_given(folder, days)) == 0
    return folder


def _given(folder: Path, days: int | None = None) -> list[str]:
    names = [option for name in _NAMES for option in ("--name", name)]
    return [str(folder), *names, *(["--days", str(days)] if days is not None else [])]


def make_certificates(given: list[str]) -> int:
    return exit_status(envoy_certs_command, given)


def _tls(
    folder: Path,
    client_ca: Path | None,
    post_quantum: Literal["preferred", "required"] = "preferred",
) -> ServerTls:
    served = read_tls(
        str(folder / SIDECAR_CERT),
        str(folder / SIDECAR_KEY),
        str(client_ca) if client_ca is not None else None,
        post_quantum,
    )
    assert served is not None
    return served


@dataclass(frozen=True)
class _Ports:
    proxy: int
    eval: int
    health: int
    shim: int


@contextmanager
def _sidecar(
    tls: ServerTls | None,
    monkeypatch: pytest.MonkeyPatch,
    log: logging.Handler | None = None,
) -> Generator[_Ports]:
    # the sidecar as `serve()` serves it, with the endpoint for evals and the
    # health check on ports of their own, and the Envoy shim, with `log`
    # taking what the sidecar logs
    monkeypatch.setenv(TOKEN_VARIABLE, _TOKEN)
    handler = Handler(weather_rule())
    listeners = apps(handler, port=0, eval_port=0, health_port=0, tls=tls)
    servers = [
        uvicorn.Server(_config(listener, "127.0.0.1", tls, LOGGING_CONFIG))
        for listener in listeners
    ]
    shim_port: list[int] = []
    # added once uvicorn has configured its logging, which drops a handler
    # added before
    logger = logging.getLogger("uvicorn.error")
    if log is not None:
        logger.addHandler(log)

    async def serve() -> None:
        shim = bind_envoy_server(
            handler, host="127.0.0.1", port=0, max_body_bytes=1024 * 1024, tls=tls
        )
        await shim.server.start()
        shim_port.append(shim.port)
        try:
            await _serve_all(servers, handler=handler, tls=tls)
        finally:
            await shim.server.stop(0)

    thread = threading.Thread(target=anyio.run, args=(serve,), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not (all(server.started for server in servers) and shim_port):
            assert time.monotonic() < deadline, "the sidecar didn't start"
            time.sleep(0.01)
        proxy, evals, health = (
            server.servers[0].sockets[0].getsockname()[1] for server in servers
        )
        yield _Ports(proxy, evals, health, shim_port[0])
    finally:
        for server in servers:
            server.should_exit = True
        thread.join(30)
        if log is not None:
            logger.removeHandler(log)


def _client(
    ca: Path, certificate: Path | None = None, *, base_url: str
) -> httpx.Client:
    context = ssl.create_default_context(cafile=ca)
    if certificate is not None:
        context.load_cert_chain(certificate / ENVOY_CERT, certificate / ENVOY_KEY)
    return httpx.Client(base_url=base_url, verify=context, timeout=10)


@pytest.fixture
def mutual(issued: _Issued, monkeypatch: pytest.MonkeyPatch) -> Generator[_Ports]:
    """A sidecar serving `first`'s certificate, requiring a client certificate from either `first`'s CA or `second`'s."""
    with _sidecar(_tls(issued.first, issued.trusted), monkeypatch) as ports:
        yield ports


@pytest.mark.parametrize("ca", ["first", "second"])
def test_a_proxy_with_a_certificate_from_a_trusted_ca_is_served(
    issued: _Issued, mutual: _Ports, ca: str
) -> None:
    with _client(
        issued.first / CA_FILE,
        getattr(issued, ca),
        base_url=f"https://localhost:{mutual.proxy}",
    ) as client:
        answered = client.post("/proxy/v1", content=b"{}")

    # the call is read, and answered as JSON-RPC
    assert answered.status_code == 200
    assert answered.json()["jsonrpc"] == "2.0"


@pytest.mark.parametrize("ca", [None, "other"], ids=["no certificate", "another CA"])
def test_a_client_without_a_certificate_from_a_trusted_ca_is_refused(
    issued: _Issued, mutual: _Ports, ca: str | None
) -> None:
    certificate = getattr(issued, ca) if ca is not None else None
    with (
        _client(
            issued.first / CA_FILE,
            certificate,
            base_url=f"https://localhost:{mutual.proxy}",
        ) as client,
        pytest.raises(httpx.TransportError),
    ):
        client.get("/health")


def test_a_plain_client_is_refused(mutual: _Ports) -> None:
    with pytest.raises(httpx.TransportError):
        httpx.get(f"http://127.0.0.1:{mutual.proxy}/health", timeout=10)


def test_the_cas_as_read_are_trusted_even_if_their_file_is_replaced(
    issued: _Issued, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cas = tmp_path / "cas.crt"
    cas.write_bytes((issued.first / CA_FILE).read_bytes())
    served = _tls(issued.first, cas)
    # replaced after it was read and checked, as before the ports start
    cas.write_bytes((issued.other / CA_FILE).read_bytes())

    with _sidecar(served, monkeypatch) as ports:
        with _client(
            issued.first / CA_FILE,
            issued.first,
            base_url=f"https://localhost:{ports.proxy}",
        ) as client:
            trusted = client.get("/health")
        with (
            _client(
                issued.first / CA_FILE,
                issued.other,
                base_url=f"https://localhost:{ports.proxy}",
            ) as client,
            pytest.raises(httpx.TransportError),
        ):
            client.get("/health")
        shim = {
            name: _shim_connects(ports.shim, issued.first, getattr(issued, name))
            for name in ("first", "other")
        }

    assert trusted.text == "ok"
    assert shim == {"first": True, "other": False}


def _shim_connects(port: int, ca: Path, certificate: Path) -> bool:
    credentials = grpc.ssl_channel_credentials(
        root_certificates=(ca / CA_FILE).read_bytes(),
        private_key=(certificate / ENVOY_KEY).read_bytes(),
        certificate_chain=(certificate / ENVOY_CERT).read_bytes(),
    )
    with grpc.secure_channel(f"localhost:{port}", credentials) as channel:
        try:
            grpc.channel_ready_future(channel).result(timeout=3)
            return True
        except grpc.FutureTimeoutError:
            return False


def test_the_endpoint_for_evals_asks_for_its_token_and_no_certificate(
    issued: _Issued, mutual: _Ports
) -> None:
    with _client(
        issued.first / CA_FILE, base_url=f"https://localhost:{mutual.eval}"
    ) as client:
        without = client.post(PATH, content=b"{}")
        presented = client.post(
            PATH, content=b"{}", headers={"authorization": f"Bearer {_TOKEN}"}
        )
        info = client.get(INFO_PATH)

    assert without.status_code == 401
    assert presented.status_code == 200
    assert presented.json()["jsonrpc"] == "2.0"
    assert info.status_code == 200


def test_the_health_port_answers_in_plain_http(mutual: _Ports) -> None:
    answered = httpx.get(f"http://127.0.0.1:{mutual.health}/health", timeout=10)

    assert answered.status_code == 200
    assert answered.text == "ok"


@pytest.mark.parametrize(
    "ca", ["first", "second", None, "other"], ids=["first", "second", "none", "other"]
)
def test_the_envoy_shim_requires_a_certificate_from_a_trusted_ca(
    issued: _Issued, mutual: _Ports, ca: str | None
) -> None:
    certificate = getattr(issued, ca) if ca is not None else None
    credentials = grpc.ssl_channel_credentials(
        root_certificates=(issued.first / CA_FILE).read_bytes(),
        private_key=(certificate / ENVOY_KEY).read_bytes() if certificate else None,
        certificate_chain=(certificate / ENVOY_CERT).read_bytes()
        if certificate
        else None,
    )
    with grpc.secure_channel(f"localhost:{mutual.shim}", credentials) as channel:
        ready = grpc.channel_ready_future(channel)
        try:
            ready.result(timeout=5 if ca in ("first", "second") else 2)
            connected = True
        except grpc.FutureTimeoutError:
            connected = False

    assert connected == (ca in ("first", "second"))


def test_without_a_client_ca_every_port_serves_tls_and_asks_for_no_certificate(
    issued: _Issued, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        _sidecar(_tls(issued.first, None), monkeypatch) as ports,
        _client(
            issued.first / CA_FILE, base_url=f"https://localhost:{ports.proxy}"
        ) as client,
    ):
        answered = client.get("/health")
        channel = grpc.secure_channel(
            f"localhost:{ports.shim}",
            grpc.ssl_channel_credentials((issued.first / CA_FILE).read_bytes()),
        )
        with channel:
            grpc.channel_ready_future(channel).result(timeout=5)

    assert answered.text == "ok"


class _Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def test_a_certificate_about_to_expire_is_warned_of_in_the_log_and_the_health_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    soon = _make(tmp_path / "soon", days=5)
    lines = _Lines()

    with _sidecar(_tls(soon, soon / CA_FILE), monkeypatch, lines) as ports:
        answered = httpx.get(f"http://127.0.0.1:{ports.health}/health", timeout=10)

    warned = [line for line in lines.lines if "expires at" in line]
    assert len(warned) == 1
    assert str(soon / SIDECAR_CERT) in warned[0]
    assert "in 4 days" in warned[0]
    # a probe still passes, since a restart wouldn't renew the certificate
    assert answered.status_code == 200
    assert answered.text.startswith(
        "ok\nA TLS certificate that the sentinel server serves or trusts expires at "
    )
    # anyone who reaches /health reads it, so it names no file
    assert str(soon) not in answered.text


def test_a_trusted_ca_about_to_expire_is_warned_of(
    issued: _Issued, tmp_path: Path
) -> None:
    soon = _make(tmp_path / "soon", days=5)
    served = _tls(issued.first, soon / CA_FILE)

    warning = served.warning()

    assert warning is not None
    assert f"The TLS certificate in {soon / CA_FILE} expires at" in warning
    # the CAs are read at startup: a new one needs a restart
    assert "Restart the sentinel server" in warning
    assert served.warning(datetime.now(timezone.utc) - timedelta(days=30)) is None
    expired = served.warning(datetime.now(timezone.utc) + timedelta(days=6)) or ""
    assert "expired at" in expired
    assert "now" in expired
    assert "before then" not in expired


def test_certificates_far_from_expiry_are_not_warned_of(issued: _Issued) -> None:
    assert _tls(issued.first, issued.trusted).warning() is None


@pytest.mark.skipif(
    shutil.which("openssl") is None, reason="makes the key with the openssl command"
)
def test_a_key_only_openssl_reads_is_taken_where_it_can_be_served(
    tmp_path: Path,
) -> None:
    # a three-prime RSA key, which OpenSSL serves and cryptography can't read
    key, cert = tmp_path / "three-prime.key", tmp_path / "three-prime.crt"
    subprocess.run(
        ["openssl", "genrsa", "-primes", "3", "-out", str(key), "2048"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            *("openssl", "req", "-x509", "-key", str(key), "-out", str(cert)),
            *("-days", "1", "-subj", "/CN=localhost"),
        ],
        check=True,
        capture_output=True,
    )

    served = read_tls(str(cert), str(key), None)
    assert served is not None
    # the HTTP ports serve it; the Envoy shim's gRPC can't, which it reports
    # naming the key, rather than only as a failure to bind
    with pytest.raises(ValueError, match="--tls-key .* gRPC can't serve"):
        _bind_shim(served)


def _ed448(tmp_path: Path) -> ServerTls:
    # an Ed448 key, which cryptography reads and OpenSSL serves, and gRPC's
    # BoringSSL doesn't
    key = ed448.Ed448PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=400))
        .sign(key, None)
    )
    cert, key_file = tmp_path / "ed448.crt", tmp_path / "ed448.key"
    cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    served = read_tls(str(cert), str(key_file), None)
    assert served is not None
    return served


def test_a_key_grpc_cant_serve_is_named_when_the_envoy_shim_cant_listen(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="--tls-key .* gRPC can't serve"):
        _bind_shim(_ed448(tmp_path))


def _bind_shim(served: ServerTls) -> None:
    # the shim's server, bound in an event loop, as the sidecar binds it
    async def bind() -> None:
        shim = bind_envoy_server(
            Handler(weather_rule()),
            host="127.0.0.1",
            port=0,
            max_body_bytes=1024,
            tls=served,
        )
        await shim.server.stop(0)

    anyio.run(bind)


@pytest.mark.parametrize("policy", ["DEFAULT", "ALL", "ECDHE+AESGCM"])
def test_tls_1_2_keeps_only_forward_secret_suites_without_sha_1(
    issued: _Issued, policy: str
) -> None:
    # as a Python that takes OpenSSL's own list, a looser one, and a stricter
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.set_ciphers(policy)
    before = {suite["name"] for suite in context.get_ciphers()}

    _tls(issued.first, None).restrict(context)

    after = [suite for suite in context.get_ciphers() if suite["protocol"] != "TLSv1.3"]
    assert after
    assert all(suite["kea"] in ("kx-ecdhe", "kx-dhe") for suite in after)
    assert all(suite["digest"] != "sha1" for suite in after)
    # only taken away from: a stricter policy stays as it was
    assert {suite["name"] for suite in after} <= before


def test_the_private_key_is_never_shown(issued: _Issued) -> None:
    served = _tls(issued.first, None)

    assert served.private_key.decode() not in repr(served)
    assert "PRIVATE KEY" not in repr(served)


def test_tls_1_2_suites_without_forward_secrecy_or_with_sha_1_are_refused(
    issued: _Issued, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handshake(ciphers: str | None) -> bool | None:
        context = ssl.create_default_context(cafile=issued.first / CA_FILE)
        context.load_cert_chain(issued.first / ENVOY_CERT, issued.first / ENVOY_KEY)
        context.maximum_version = ssl.TLSVersion.TLSv1_2
        if ciphers is not None:
            context.set_ciphers(ciphers)
        # connected outside the try, so that a port nothing listens on fails
        raw = socket.create_connection(("127.0.0.1", ports.proxy), timeout=5)
        try:
            with context.wrap_socket(raw, server_hostname="localhost"):
                return True
        except ssl.SSLError as ex:
            # the client's own OpenSSL may decline to offer them at all
            if ex.reason in ("NO_CIPHERS_AVAILABLE", "NO_PROTOCOLS_AVAILABLE"):
                return None
            return False
        # a refused handshake, however the server ends it, and nothing else
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            return False
        finally:
            raw.close()

    with _sidecar(_tls(issued.first, issued.trusted), monkeypatch) as ports:
        default = handshake(None)
        try:
            sha1 = handshake("ECDHE-ECDSA-AES128-SHA:ECDHE-ECDSA-AES256-SHA")
        except ssl.SSLError:
            # this client's OpenSSL won't take the suites at all
            sha1 = None

    assert default
    if sha1 is None:
        pytest.skip(
            "this OpenSSL won't offer SHA-1 suites, so their refusal is untested"
        )
    assert not sha1


def _trusted_form(pem: str, line_end: str = "\n") -> str:
    # OpenSSL's TRUSTED CERTIFICATE form of a certificate, which OpenSSL reads
    # as the certificate it holds, and cryptography doesn't read at all
    text = pem.replace("CERTIFICATE-----", "TRUSTED CERTIFICATE-----")
    return text.replace("\n", line_end)


@pytest.mark.parametrize(
    "chain",
    ["trusted", "trusted CR CR LF", "commented", "renewed", "masked"],
    ids=[
        "in OpenSSL's trusted form",
        "in the trusted form with CR CR LF",
        "with a line that looks like a boundary",
        "in the trusted form before a renewal with the same key",
        "in the trusted form, then a renewal and the same certificate in plain PEM",
    ],
)
def test_a_certificate_the_sidecar_cant_read_as_plain_pem_is_refused(
    issued: _Issued, tmp_path: Path, chain: str
) -> None:
    leaf = (issued.first / SIDECAR_CERT).read_text()
    ca = (issued.first / CA_FILE).read_text()
    text = {
        # OpenSSL would serve the leaf, which cryptography doesn't read
        "trusted": _trusted_form(leaf) + ca,
        "trusted CR CR LF": _trusted_form(leaf, "\r\r\n") + ca,
        "commented": leaf
        + "-----BEGIN TRUSTED CERTIFICATE----- was the original header\n"
        + ca,
        # the plain reading would serve the second, which OpenSSL wouldn't
        "renewed": _trusted_form(leaf) + _renewed(issued.first, tmp_path),
        # OpenSSL keeps one copy of the leaf, so the two readings count alike
        "masked": _trusted_form(leaf) + _renewed(issued.first, tmp_path) + leaf,
    }[chain]
    file = tmp_path / "chain.crt"
    file.write_text(text)

    with pytest.raises(ValueError, match="plain PEM"):
        read_tls(str(file), str(issued.first / SIDECAR_KEY), None)


def test_an_intermediate_about_to_expire_is_warned_of(
    issued: _Issued, tmp_path: Path
) -> None:
    soon = _make(tmp_path / "soon", days=5)
    chain = tmp_path / "chain.crt"
    chain.write_text(
        (issued.first / SIDECAR_CERT).read_text() + (soon / CA_FILE).read_text()
    )

    served = _tls_of(chain, issued.first / SIDECAR_KEY, None)

    assert served.warning() is not None
    assert f"The TLS certificate in {chain} expires at" in (served.warning() or "")
    # what is served is what was read: the certificate and its chain
    assert served.cert_chain.count(b"-----BEGIN CERTIFICATE-----") == 2


def test_a_ca_in_openssls_trusted_form_is_refused(
    issued: _Issued, tmp_path: Path
) -> None:
    # the form can limit what a CA is trusted for, which plain PEM can't say
    ca = (issued.first / CA_FILE).read_text()
    cas = tmp_path / "cas.crt"
    # then the same CA in plain PEM, of which OpenSSL keeps one copy
    cas.write_text((issued.second / CA_FILE).read_text() + _trusted_form(ca) + ca)
    # and with a byte-order mark, which OpenSSL skips, before the TRUSTED one
    marked = tmp_path / "marked.crt"
    marked.write_bytes(b"\xef\xbb\xbf" + (_trusted_form(ca) + ca).encode())

    with pytest.raises(ValueError, match="plain PEM"):
        _tls_of(issued.first / SIDECAR_CERT, issued.first / SIDECAR_KEY, marked)
    with pytest.raises(ValueError, match="plain PEM"):
        _tls_of(issued.first / SIDECAR_CERT, issued.first / SIDECAR_KEY, cas)


def _renewed(folder: Path, tmp_path: Path) -> str:
    # the sidecar's certificate issued again for the same key, by its own CA
    # made anew, as a renewal is
    original = x509.load_pem_x509_certificate((folder / SIDECAR_CERT).read_bytes())
    key = serialization.load_pem_private_key(
        (folder / SIDECAR_KEY).read_bytes(), password=None
    )
    assert isinstance(key, ec.EllipticCurvePrivateKey)
    now = datetime.now(timezone.utc)
    renewed = (
        x509.CertificateBuilder()
        .subject_name(original.subject)
        .issuer_name(original.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=400))
        .sign(key, hashes.SHA256())
    )
    return renewed.public_bytes(serialization.Encoding.PEM).decode()


def _tls_of(cert: Path, key: Path, client_ca: Path | None) -> ServerTls:
    served = read_tls(str(cert), str(key), str(client_ca) if client_ca else None)
    assert served is not None
    return served


@pytest.mark.parametrize(
    ("cert", "key", "client_ca", "error"),
    [
        ("first", None, None, "--tls-cert and --tls-key must be given together"),
        (None, "first", None, "--tls-cert and --tls-key must be given together"),
        (None, None, "first", "needs --tls-cert and --tls-key"),
        ("first", "second", None, "is not, in PEM, the private key"),
        ("first", "first", "missing", "can't be read"),
        ("first", "first", "key", "has no CA certificates"),
        ("first", "first", "leaf", "not a CA's"),
        ("first", "first", "unsigning", "not a CA's"),
        ("first", "encrypted", None, "is encrypted"),
    ],
    ids=[
        "a certificate alone",
        "a key alone",
        "CAs alone",
        "another certificate's key",
        "a file that isn't there",
        "a key for CAs",
        "a client certificate for CAs",
        "a CA that may not sign certificates",
        "an encrypted key",
    ],
)
def test_tls_settings_that_cant_be_served(
    issued: _Issued,
    tmp_path: Path,
    cert: str | None,
    key: str | None,
    client_ca: str | None,
    error: str,
) -> None:
    def file(folder: str | None, name: str) -> str | None:
        if folder is None:
            return None
        if folder == "leaf":
            return str(issued.first / ENVOY_CERT)
        if folder == "encrypted":
            return str(_encrypted(issued.first / SIDECAR_KEY, tmp_path))
        if folder == "unsigning":
            return str(_unsigning_ca(tmp_path))
        if folder == "missing":
            return str(issued.first / "missing.crt")
        if folder == "key":
            return str(issued.first / SIDECAR_KEY)
        return str(getattr(issued, folder) / name)

    with pytest.raises(ValueError, match=error):
        read_tls(
            file(cert, SIDECAR_CERT),
            file(key, SIDECAR_KEY),
            file(client_ca, CA_FILE),
        )


def _encrypted(key: Path, folder: Path) -> Path:
    loaded = serialization.load_pem_private_key(key.read_bytes(), password=None)
    encrypted = folder / "encrypted.key"
    encrypted.write_bytes(
        loaded.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.BestAvailableEncryption(b"secret"),
        )
    )
    return encrypted


def _unsigning_ca(folder: Path) -> Path:
    # a CA by its basic constraints, whose key usage forbids signing
    # certificates, so that OpenSSL never takes it as one
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "unsigning CA")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(key, hashes.SHA256())
    )
    written = folder / "unsigning.crt"
    written.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    return written


def test_the_tls_stanza_names_files_beside_the_configuration(tmp_path: Path) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: weather_rule\n"
        "server:\n  health_port: 9003\n"
        "  tls:\n    cert: tls/sidecar.crt\n    key: tls/sidecar.key\n"
        "    client_ca: /etc/ca.crt\n    post_quantum: required\n"
    )

    arguments = serve_options("--sentinel", str(config), "--tls-key", "given.key")

    folder = tmp_path.resolve()
    assert arguments["tls_cert"] == str(folder / "tls" / "sidecar.crt")
    # an option given wins over the stanza
    assert arguments["tls_key"] == "given.key"
    assert arguments["tls_client_ca"] == "/etc/ca.crt"
    assert arguments["health_port"] == 9003
    assert arguments["tls_post_quantum"] == "required"


def test_the_command_writes_keys_for_their_owner_alone_and_replaces_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = _make(tmp_path / "made")
    written = capsys.readouterr().out.splitlines()

    again = make_certificates(_given(folder))

    assert sorted(Path(path).name for path in written) == sorted(
        [CA_FILE, SIDECAR_CERT, SIDECAR_KEY, ENVOY_CERT, ENVOY_KEY]
    )
    # a key is its owner's alone, whatever the umask lets certificates be
    assert {
        path.name: path.stat().st_mode & 0o077
        for path in folder.iterdir()
        if path.name in (SIDECAR_KEY, ENVOY_KEY)
    } == {SIDECAR_KEY: 0, ENVOY_KEY: 0}
    assert again == 2
    assert "already has" in capsys.readouterr().err
    # P-384 keys and SHA-384 signatures, as CNSA 1.0 asks
    for name in (CA_FILE, SIDECAR_CERT, ENVOY_CERT):
        made = x509.load_pem_x509_certificate((folder / name).read_bytes())
        key = made.public_key()
        assert isinstance(key, ec.EllipticCurvePublicKey)
        assert key.curve.name == "secp384r1"
        assert made.signature_hash_algorithm is not None
        assert made.signature_hash_algorithm.name == "sha384"


@pytest.mark.parametrize(
    ("given", "error"),
    [
        (["--days", "100000000"], "--days must be from 1 to"),
        (["--days", "0"], "--days must be from 1 to"),
    ],
    ids=["too many days", "no days"],
)
def test_the_command_refuses_days_it_cant_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], given: list[str], error: str
) -> None:
    assert make_certificates([str(tmp_path / "made"), *given]) == 2
    assert error in capsys.readouterr().err


def test_the_command_reports_a_folder_it_cant_make(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a_file = tmp_path / "a-file"
    a_file.write_text("")

    assert make_certificates([str(a_file)]) == 2
    assert "File exists" in capsys.readouterr().err


def test_the_command_leaves_nothing_behind_when_a_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real_open = os.open

    def full_disk(path: Any, flags: int, mode: int = 0o777) -> int:
        if str(path).endswith(SIDECAR_KEY):
            raise OSError(28, "No space left on device")
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", full_disk)

    assert make_certificates([str(tmp_path / "made")]) == 2
    assert "No space left on device" in capsys.readouterr().err
    assert list((tmp_path / "made").iterdir()) == []


def test_the_command_leaves_nothing_behind_when_the_disk_fills_mid_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real_fdopen = os.fdopen
    opened: list[int] = []

    class _Full:
        def __init__(self, file: Any) -> None:
            self.file = file

        def __enter__(self) -> "_Full":
            return self

        def __exit__(self, *_: object) -> None:
            self.file.close()

        def write(self, _: bytes) -> int:
            raise OSError(28, "No space left on device")

    def third_fills(descriptor: int, mode: str) -> Any:
        opened.append(descriptor)
        file = real_fdopen(descriptor, mode)
        # the third file, the sidecar's key, is made and then can't be written
        return _Full(file) if len(opened) == 3 else file

    monkeypatch.setattr(os, "fdopen", third_fills)

    assert make_certificates([str(tmp_path / "made")]) == 2
    assert "No space left on device" in capsys.readouterr().err
    assert list((tmp_path / "made").iterdir()) == []


def test_the_sidecars_certificate_carries_a_name_longer_than_a_common_name(
    tmp_path: Path,
) -> None:
    long = f"{'a' * 60}.sidecar.example"
    assert make_certificates([str(tmp_path / "long"), "--name", long]) == 0

    issued = x509.load_pem_x509_certificate(
        (tmp_path / "long" / SIDECAR_CERT).read_bytes()
    )

    names = issued.extensions.get_extension_for_class(x509.SubjectAlternativeName)
    assert names.value.get_values_for_type(x509.DNSName) == [long]


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        (
            {"sidecar_ca": "ca.crt", "sidecar_client_cert": "envoy.crt"},
            "its key must be given together",
        ),
        (
            {"sidecar_client_cert": "envoy.crt", "sidecar_client_key": "envoy.key"},
            "needs the CA",
        ),
        ({"sidecar_name": "sidecar"}, "needs the CA"),
        ({"listener_cert": "envoy.crt"}, "its key must be given together"),
        ({"listener_client_ca": "ca.crt"}, "needs the listener's own certificate"),
        (
            {
                "post_quantum": "required",
                "anthropic": "http://provider",
                "openai": None,
                "chatgpt": None,
                "gemini": None,
            },
            "None of them uses it",
        ),
        ({"post_quantum": "require"}, "'preferred' or 'required'"),
    ],
    ids=[
        "a client certificate without its key",
        "a client certificate without the sidecar's CA",
        "the sidecar's name without its CA",
        "a listener's certificate without its key",
        "a listener's CA without its certificate",
        "post-quantum key exchange required without TLS",
        "a policy that isn't one",
    ],
)
def test_envoy_tls_settings_that_cant_be_written(
    settings: dict[str, str], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        envoy_config(**settings)  # type: ignore[arg-type] # each a file's path


@pytest.mark.parametrize(
    "option", ["--server-tls", "--server-ca", "--sidecar-tls", "--sidecar-ca"]
)
def test_envoys_generator_refuses_an_empty_tls_path(option: str) -> None:
    generated = subprocess.run(
        [sys.executable, "-m", "inspect_sentinel.sidecar.envoy", option, ""],
        capture_output=True,
        text=True,
    )

    assert generated.returncode == 2
    assert f"{option} is empty" in generated.stderr
    # an old name refused is still told its new one
    assert option.replace("--sidecar-", "--server-") in generated.stderr
    assert generated.stdout == ""


@pytest.mark.parametrize(
    ("host", "written"),
    [
        ("10.0.0.5", "10.0.0.5"),
        ("0:0:0:0:0:0:0:1", "::1"),
        ("fe80::1%eth0", "fe80::1"),
    ],
    ids=["IPv4", "IPv6 written out", "IPv6 with a zone"],
)
def test_envoy_checks_a_sidecar_reached_at_an_address_for_that_address(
    host: str, written: str
) -> None:
    config = envoy_config(sidecar_host=host, sidecar_ca="/tls/ca.crt")

    clusters = {
        cluster["name"]: cluster for cluster in config["static_resources"]["clusters"]
    }
    for name in ("sentinel_shim", "sentinel_sidecar"):
        context = clusters[name]["transport_socket"]["typed_config"]
        validation = context["common_tls_context"]["validation_context"]
        assert validation["match_typed_subject_alt_names"] == [
            {"san_type": "IP_ADDRESS", "matcher": {"exact": written}}
        ]
        # an address is never sent as SNI, and no client certificate was given
        assert "sni" not in context
        assert "tls_certificates" not in context["common_tls_context"]


def _has_post_quantum_groups() -> bool:
    # Python 3.15's ssl, which can restrict the groups, over an OpenSSL that
    # has ML-KEM: from 3.5, unless it was built without it
    set_groups: Any = getattr(
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT), "set_groups", None
    )
    if set_groups is None:
        return False
    try:
        set_groups("X25519MLKEM768:MLKEM1024")
    except ssl.SSLError:
        return False
    return True


_GROUPS = pytest.mark.skipif(
    not _has_post_quantum_groups(),
    reason="restricting key exchange to ML-KEM needs Python 3.15's ssl and an OpenSSL with ML-KEM",
)


def _negotiated(
    port: int, groups: str, folder: Path, *, tls12: bool = False
) -> str | None:
    # the key exchange group a client offering only `groups` gets from a
    # port, with `folder`'s CA and Envoy's client certificate, or None if it
    # is refused
    context = ssl.create_default_context(cafile=folder / CA_FILE)
    context.load_cert_chain(folder / ENVOY_CERT, folder / ENVOY_KEY)
    set_groups: Any = getattr(context, "set_groups")  # noqa: B009 Python 3.15's
    set_groups(groups)
    if tls12:
        context.maximum_version = ssl.TLSVersion.TLSv1_2
    try:
        with (
            socket.create_connection(("127.0.0.1", port), timeout=5) as raw,
            context.wrap_socket(raw, server_hostname="localhost") as tls,
        ):
            group: Any = getattr(tls, "group")  # noqa: B009 Python 3.15's
            return str(group())
    except (ssl.SSLError, ConnectionError):
        return None


@_GROUPS
def test_a_sidecar_that_requires_post_quantum_key_exchange_refuses_traditional(
    issued: _Issued, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _sidecar(_tls(issued.first, issued.trusted, "required"), monkeypatch) as ports:
        negotiated = {
            (port, groups, tls12): _negotiated(
                getattr(ports, port), groups, issued.first, tls12=tls12
            )
            for port in ("proxy", "eval")
            for groups, tls12 in [
                ("X25519MLKEM768", False),
                ("MLKEM1024", False),
                ("X25519", False),
                ("P-384", False),
                ("X25519MLKEM768:X25519:P-384", True),
            ]
        }
        probed = httpx.get(f"http://127.0.0.1:{ports.health}/health", timeout=10)

    assert negotiated == {
        (port, groups, tls12): expected
        for port in ("proxy", "eval")
        for groups, tls12, expected in [
            ("X25519MLKEM768", False, "X25519MLKEM768"),
            ("MLKEM1024", False, "MLKEM1024"),
            ("X25519", False, None),
            ("P-384", False, None),
            # TLS 1.2 has no post-quantum key exchange
            ("X25519MLKEM768:X25519:P-384", True, None),
        ]
    }
    # the health port stays plain HTTP
    assert probed.text == "ok"


@_GROUPS
def test_a_sidecar_that_prefers_post_quantum_key_exchange_takes_traditional_too(
    issued: _Issued, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _sidecar(_tls(issued.first, issued.trusted), monkeypatch) as ports:
        hybrid = _negotiated(ports.proxy, "X25519MLKEM768:X25519", issued.first)
        traditional = _negotiated(ports.proxy, "X25519", issued.first)

    assert hybrid == "X25519MLKEM768"
    assert traditional is not None


@pytest.mark.skipif(
    hasattr(ssl.SSLContext, "set_groups"),
    reason="Python 3.15's ssl can restrict key exchange groups",
)
def test_requiring_post_quantum_key_exchange_before_python_3_15_is_refused(
    issued: _Issued,
) -> None:
    with pytest.raises(ValueError, match="needs Python 3.15 or later"):
        _tls(issued.first, None, "required")


def test_requiring_post_quantum_key_exchange_without_tls_is_refused() -> None:
    with pytest.raises(ValueError, match="applies to TLS"):
        read_tls(None, None, None, "required")


@_GROUPS
def test_requiring_post_quantum_key_exchange_of_the_envoy_shim_needs_envoys_certificate(
    issued: _Issued,
) -> None:
    with pytest.raises(ValueError, match="needs --tls-client-ca"):
        _envoy_shim(
            Handler(weather_rule()),
            _tls(issued.first, None, "required"),
            host="127.0.0.1",
            port=0,
            max_body_bytes=64 * 1024 * 1024,
            headers=[],
        )


@pytest.mark.parametrize(
    ("post_quantum", "groups", "listener_versions", "sidecar_versions"),
    [
        (
            "preferred",
            ["X25519MLKEM768", "X25519", "P-256", "P-384"],
            ("TLSv1_2", "TLSv1_3"),
            ("TLSv1_2", "TLSv1_3"),
        ),
        (
            "required",
            ["X25519MLKEM768", "MLKEM1024"],
            ("TLSv1_3", "TLSv1_3"),
            ("TLSv1_3", "TLSv1_3"),
        ),
    ],
)
def test_envoy_offers_and_takes_the_key_exchange_post_quantum_says(
    post_quantum: Literal["preferred", "required"],
    groups: list[str],
    listener_versions: tuple[str, str],
    sidecar_versions: tuple[str, str],
) -> None:
    config = envoy_config(
        sidecar_ca="/tls/ca.crt",
        listener_cert="/tls/sidecar.crt",
        listener_key="/tls/sidecar.key",
        post_quantum=post_quantum,
    )

    def params(context: dict[str, Any]) -> tuple[list[str], tuple[str, str]]:
        found = context["typed_config"]["common_tls_context"]["tls_params"]
        return found["ecdh_curves"], (
            found["tls_minimum_protocol_version"],
            found["tls_maximum_protocol_version"],
        )

    resources = config["static_resources"]
    listener = resources["listeners"][0]["filter_chains"][0]["transport_socket"]
    clusters = {cluster["name"]: cluster for cluster in resources["clusters"]}
    assert params(listener) == (groups, listener_versions)
    for name in ("sentinel_shim", "sentinel_sidecar"):
        assert params(clusters[name]["transport_socket"]) == (groups, sidecar_versions)
    # a provider over TLS 1.3 alone, with the same key exchange
    for name in ("anthropic", "openai", "chatgpt", "gemini"):
        assert params(clusters[name]["transport_socket"]) == (
            groups,
            ("TLSv1_3", "TLSv1_3"),
        )


def test_envoy_requires_post_quantum_key_exchange_of_https_providers_alone() -> None:
    # the examples' layout: a plain listener and sidecar, and https providers
    config = envoy_config(
        anthropic="https://api.anthropic.com",
        openai="http://stand-in:8000",
        post_quantum="required",
    )

    clusters = {
        cluster["name"]: cluster for cluster in config["static_resources"]["clusters"]
    }
    anthropic = clusters["anthropic"]["transport_socket"]["typed_config"]
    assert anthropic["common_tls_context"]["tls_params"]["ecdh_curves"] == [
        "X25519MLKEM768",
        "MLKEM1024",
    ]
    # an http provider, the listener and the sidecar stay plain
    for name in ("openai", "sentinel_shim", "sentinel_sidecar"):
        assert "transport_socket" not in clusters[name]
    assert (
        "transport_socket"
        not in (config["static_resources"]["listeners"][0]["filter_chains"][0])
    )


_MISSING = docker_missing()

_envoy = pytest.mark.skipif(
    _MISSING is not None, reason=f"Envoy runs in Docker, and {_MISSING}"
)


def test_envoy_never_takes_an_ipv4_address_with_a_zone_for_the_address() -> None:
    config = envoy_config(sidecar_name="10.0.0.5%eth0", sidecar_ca="/tls/ca.crt")

    context = config["static_resources"]["clusters"][0]["transport_socket"][
        "typed_config"
    ]
    # IPv4 has no zones: the name is no address, and no certificate carries it
    assert context["common_tls_context"]["validation_context"][
        "match_typed_subject_alt_names"
    ] == [{"san_type": "DNS", "matcher": {"exact": "10.0.0.5%eth0"}}]


@pytest.fixture(scope="module")
def tls_stack(issued: _Issued) -> Iterator[Stack]:
    with envoy_stack(tls=issued.first) as started:
        yield started


@_envoy
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
def test_a_model_call_is_judged_through_envoy_over_mutual_tls(
    tls_stack: Stack, stream: bool
) -> None:
    # the reply calls get_weather for Paris, Tokyo and Lima, and the sentinel
    # rejects Tokyo, so the reply reaches the client only through the shim
    tls_stack.use(Handler(weather_rule()))
    sent = _answer_with(tls_stack, "anthropic", stream)

    answered = httpx.post(
        f"{tls_stack.url}{_path('anthropic')}",
        json=_body("anthropic", stream),
        verify=tls_stack.verify or True,
    )

    assert answered.status_code == 200
    assert all(city in sent for city in (b"Paris", b"Tokyo", b"Lima"))
    assert b"Tokyo" not in answered.content
    assert b"Paris" in answered.content
    assert b"Lima" in answered.content


@_envoy
def test_the_endpoint_for_evals_is_reached_through_envoy_over_mutual_tls(
    tls_stack: Stack,
) -> None:
    tls_stack.use(Handler(weather_rule()))

    answered = httpx.get(
        f"{tls_stack.url}/sentinel/info", verify=tls_stack.verify or True
    )

    assert answered.status_code == 200


@_envoy
def test_envoys_listener_requires_a_client_certificate_when_told_to(
    tls_stack: Stack, issued: _Issued
) -> None:
    tls_stack.use(Handler(weather_rule()))

    with pytest.raises(httpx.TransportError):
        httpx.get(
            f"{tls_stack.url}/sentinel/info",
            verify=ssl.create_default_context(cafile=issued.first / CA_FILE),
        )


def _port(stack: Stack) -> int:
    return int(stack.url.rsplit(":", 1)[1])


@_envoy
@_GROUPS
def test_envoys_listener_prefers_post_quantum_key_exchange_and_takes_traditional(
    tls_stack: Stack, issued: _Issued
) -> None:
    port = _port(tls_stack)

    assert _negotiated(port, "X25519MLKEM768:X25519", issued.first) == "X25519MLKEM768"
    assert _negotiated(port, "X25519", issued.first) is not None
    # the client that a listener requiring post-quantum key exchange refuses
    assert (
        _negotiated(port, "X25519MLKEM768:X25519:P-384", issued.first, tls12=True)
        is not None
    )


@pytest.fixture(scope="module")
def required_stack(issued: _Issued) -> Iterator[Stack]:
    with envoy_stack(tls=issued.first, post_quantum="required") as started:
        yield started


@_envoy
@_GROUPS
def test_a_model_call_is_judged_through_envoy_when_post_quantum_key_exchange_is_required(
    required_stack: Stack,
) -> None:
    # the sidecar takes no traditional key exchange, so Envoy reaches it only
    # by offering a post-quantum one
    required_stack.use(Handler(weather_rule()))
    sent = _answer_with(required_stack, "anthropic", False)

    answered = httpx.post(
        f"{required_stack.url}{_path('anthropic')}",
        json=_body("anthropic", False),
        verify=required_stack.verify or True,
    )

    assert answered.status_code == 200
    assert b"Tokyo" in sent
    assert b"Tokyo" not in answered.content
    assert (
        httpx.get(
            f"{required_stack.url}/sentinel/info",
            verify=required_stack.verify or True,
        ).status_code
        == 200
    )


@_envoy
@_GROUPS
def test_envoys_listener_refuses_traditional_key_exchange_when_post_quantum_is_required(
    required_stack: Stack, issued: _Issued
) -> None:
    port = _port(required_stack)

    assert _negotiated(port, "X25519MLKEM768", issued.first) == "X25519MLKEM768"
    assert _negotiated(port, "MLKEM1024", issued.first) == "MLKEM1024"
    assert _negotiated(port, "X25519:P-256:P-384", issued.first) is None
    # P-384 too, which a TLS 1.2 client needs to take the P-384 certificate
    assert (
        _negotiated(port, "X25519MLKEM768:X25519:P-384", issued.first, tls12=True)
        is None
    )


_RUNNING = re.compile(r"Uvicorn running on (https?)://\S*:(\d+)")


def test_the_sidecar_serves_tls_as_its_command_line_says(
    issued: _Issued, tmp_path: Path
) -> None:
    (tmp_path / "lets_all_through.py").write_text(_RULE)
    serving = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import lets_all_through\n"
            "from inspect_sentinel.sidecar.__main__ import main\n"
            "main()",
            *("--sentinel", "lets_all_through", "--port", "0", "--health-port", "0"),
            *("--tls-cert", str(issued.first / SIDECAR_CERT)),
            *("--tls-key", str(issued.first / SIDECAR_KEY)),
            *("--tls-client-ca", str(issued.trusted)),
        ],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    ports: dict[str, int] = {}
    log: list[str] = []
    try:
        assert serving.stderr is not None
        for line in serving.stderr:
            log.append(line)
            running = _RUNNING.search(line)
            if running is not None:
                ports[running[1]] = int(running[2])
            if len(ports) == 2:
                break
        assert set(ports) == {"http", "https"}, "".join(log)
        with _client(
            issued.first / CA_FILE,
            issued.second,
            base_url=f"https://localhost:{ports['https']}",
        ) as client:
            served = client.get("/health")
        probed = httpx.get(f"http://127.0.0.1:{ports['http']}/health", timeout=10)
        serving.send_signal(signal.SIGINT)
        serving.wait(timeout=30)
    finally:
        if serving.poll() is None:
            serving.kill()
            serving.wait()

    assert (served.text, probed.text) == ("ok", "ok")
    assert serving.returncode == 0


@pytest.fixture
def ui_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!DOCTYPE html><title>UI</title>\n")
    (dist / "content-security-policy.json").write_text(
        '{"version": 1, "directives": {"default-src": ["\'none\'"]}}\n'
    )
    monkeypatch.setattr(_ui, "DIST", dist)
    monkeypatch.setenv(UI_TOKEN_VARIABLE, _UI_TOKEN)


def test_the_ui_asks_for_no_client_certificate_where_the_proxy_requires_one(
    issued: _Issued, ui_environment: None
) -> None:
    tls = _tls(issued.first, issued.first / CA_FILE)

    proxy, ui = apps(Handler(weather_rule()), tls=tls, ui_port=8910)
    verify: dict[int, ssl.VerifyMode] = {}
    for listener in (proxy, ui):
        # the config is loaded, with the context it serves with
        context = _config(listener, "127.0.0.1", tls, LOGGING_CONFIG).ssl
        assert context is not None
        verify[listener.port] = context.verify_mode

    assert verify == {8900: ssl.CERT_REQUIRED, 8910: ssl.CERT_NONE}


@pytest.mark.anyio
@pytest.mark.parametrize("secure", [True, False], ids=["tls", "plain"])
async def test_the_ui_cookie_is_secure_only_under_tls(
    secure: bool, issued: _Issued, ui_environment: None
) -> None:
    tls = _tls(issued.first, None) if secure else None

    ui = apps(Handler(weather_rule()), tls=tls, ui_port=8910)[-1]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=ui.app), base_url="http://sidecar"
    ) as client:
        signed = await client.post("/login", data={"token": _UI_TOKEN})

    cookie = signed.headers["set-cookie"]
    assert ("Secure" in cookie.split("; ")) is secure


def test_the_ui_port_may_not_be_the_envoy_shims() -> None:
    with pytest.raises(
        ValueError, match="--ui-port and --envoy-port can't both be 8910"
    ):
        serve(Handler(weather_rule()), ui_port=8910, envoy_port=8910)


def test_port_zero_for_the_ui_and_the_envoy_shim_is_not_a_clash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # with no token and the UI beyond loopback, serving stops at the token,
    # after the check for a clash and before any port is bound
    monkeypatch.delenv(UI_TOKEN_VARIABLE, raising=False)

    with pytest.raises(ValueError, match=UI_TOKEN_VARIABLE):
        serve(Handler(weather_rule()), ui_port=0, ui_host="0.0.0.0", envoy_port=0)
