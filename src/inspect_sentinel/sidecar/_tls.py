from __future__ import annotations

import platform
import ssl
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from cryptography import x509
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.serialization import Encoding

PostQuantum = Literal["preferred", "required"]
"""Whether TLS key exchange with a post-quantum component is preferred, and traditional key exchange accepted, or required."""

POST_QUANTUM_GROUPS = ("X25519MLKEM768", "MLKEM1024")
"""The key exchange groups `required` takes: ML-KEM-768 with X25519, a post-quantum/traditional (PQ/T) hybrid, and ML-KEM-1024 alone."""

EXPIRY_WARNING = timedelta(days=30)
"""How long before a certificate expires the sidecar starts to warn of it."""


@dataclass(frozen=True)
class ServerTls:
    """The certificate the sidecar serves on its ports, and the CAs a proxy's client certificate is checked against, read at startup.

    A file is taken only if OpenSSL finds no certificate in it that the plain PEM reading here skipped. Every port that asks for a client certificate trusts the CAs as read, in `client_ca_certs`. The Envoy shim serves the certificate as read, in `cert_chain`; the HTTP ports read its file themselves at startup, which holds the same certificates unless the file is replaced while the sidecar starts.
    """

    cert: Path
    """The certificate, and any intermediate certificates after it."""

    key: Path
    client_ca: Path | None
    """The CAs a client certificate must be signed by, on the ports proxies call; None asks for no client certificate."""

    cert_chain: bytes
    private_key: bytes = field(repr=False)
    client_ca_certs: bytes | None

    expires: datetime
    """When the first of the certificates read expires: the one served, any in its chain, or a CA in `client_ca`."""

    expiring: Path
    """The file that holds the certificate that expires first."""

    cert_expires: datetime
    """When the first of the certificates in `cert` expires: the one served, or one in its chain."""

    post_quantum: PostQuantum
    """Whether key exchange with a post-quantum component is preferred or required."""

    def restrict(self, context: ssl.SSLContext) -> None:
        """Hold `context` to the TLS the sidecar serves.

        Its TLS 1.2 suites are those the runtime allows, its own or its system's policy, less any without forward secrecy or with a SHA-1 MAC; TLS 1.2 is off if none is left. Its key exchange is what `post_quantum` requires: under `required`, TLS 1.3 and `POST_QUANTUM_GROUPS` alone; under `preferred`, OpenSSL's own defaults, which put a PQ/T hybrid first from OpenSSL 3.5.

        Args:
            context: A server context the certificate is loaded into.
        """
        # only taken away from, so that a stricter policy stays as strict
        kept = [
            suite["name"]
            for suite in context.get_ciphers()
            if suite["protocol"] != "TLSv1.3"
            and suite["kea"] in ("kx-ecdhe", "kx-dhe")
            and suite["digest"] != "sha1"
        ]
        if kept:
            context.set_ciphers(":".join(kept))
        else:
            context.minimum_version = ssl.TLSVersion.TLSv1_3
        if self.post_quantum == "required":
            context.minimum_version = ssl.TLSVersion.TLSv1_3
            _set_groups(context, POST_QUANTUM_GROUPS)

    def warning(self, now: datetime | None = None) -> str | None:
        """What to tell an operator of the certificate that expires first, or None while it is further off than `EXPIRY_WARNING`."""
        now = now or datetime.now(timezone.utc)
        left = self.expires - now
        if left > EXPIRY_WARNING:
            return None
        at = self.expires.isoformat(timespec="seconds")
        if left <= timedelta(0):
            return (
                f"The TLS certificate in {self.expiring} expired at {at}. "
                "Restart the sentinel server with a new one now: "
                "it reads its certificates only at startup, and a restart drops the samples and agent sessions in progress."
            )
        return (
            f"The TLS certificate in {self.expiring} expires at {at}, in {_duration(left)}. "
            "Restart the sentinel server with a new one before then, while no eval is running: "
            "it reads its certificates only at startup, and a restart drops the samples and agent sessions in progress."
        )

    def notice(self, now: datetime | None = None) -> str | None:
        """`warning()` as the health check gives it, which anyone who reaches it reads: when, without which file, or None while the expiry is further off than `EXPIRY_WARNING`."""
        now = now or datetime.now(timezone.utc)
        left = self.expires - now
        if left > EXPIRY_WARNING:
            return None
        at = self.expires.isoformat(timespec="seconds")
        verb = "expired" if left <= timedelta(0) else "expires"
        return f"A TLS certificate that the sentinel server serves or trusts {verb} at {at}: its log says which, and what to do."


def read_tls(
    cert: str | None,
    key: str | None,
    client_ca: str | None,
    post_quantum: PostQuantum = "preferred",
) -> ServerTls | None:
    """Read the sidecar's certificate, its key and the CAs for client certificates, or None if none is given.

    Args:
        cert: A PEM file of the certificate to serve, and any intermediate certificates after it.
        key: A PEM file of the certificate's private key.
        client_ca: A PEM file of one or more CAs a proxy's client certificate must be signed by, or None to ask for none.
        post_quantum: Whether key exchange with a post-quantum component is preferred or required.

    Raises:
        ValueError: If only one of `cert` and `key` is given, `client_ca` or a `post_quantum` of `required` is given without them, a file can't be read or doesn't hold what it should, or post-quantum key exchange is required of a Python or OpenSSL that can't enforce it.
    """
    if cert is None and key is None:
        if post_quantum == "required":
            raise ValueError(
                "--tls-post-quantum required applies to TLS, and needs --tls-cert and --tls-key."
            )
        if client_ca is not None:
            raise ValueError(
                "--tls-client-ca asks proxies for a client certificate over TLS, and needs --tls-cert and --tls-key."
            )
        return None
    if cert is None or key is None:
        raise ValueError("--tls-cert and --tls-key are given together.")
    cert_path, key_path = Path(cert), Path(key)
    ca_path = Path(client_ca) if client_ca is not None else None
    pem = _read(cert_path, "--tls-cert")
    chain = _certificates(pem)
    if not chain or _skipped(cert_path, pem, chain, "--tls-cert") is not False:
        raise ValueError(
            f"--tls-cert {cert} holds certificates that the sentinel server can't read as plain PEM (BEGIN CERTIFICATE), such as one in OpenSSL's TRUSTED CERTIFICATE form: it takes the certificate first, then any intermediate certificates, each in plain PEM."
        )
    private_key = _read(key_path, "--tls-key")
    cert_chain = b"".join(
        certificate.public_bytes(Encoding.PEM) for certificate in chain
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        # an encrypted key would otherwise be asked for its password, now on
        # a console nobody watches, and later by uvicorn
        context.load_cert_chain(cert_path, key_path, password=_no_password)
    except _EncryptedKeyError:
        raise ValueError(
            f"--tls-key {key} is encrypted, and the sentinel server takes only an unencrypted key."
        ) from None
    except ssl.SSLError as ex:
        raise ValueError(
            f"--tls-key {key} is not, in PEM, the private key of the first certificate in --tls-cert {cert}: {ex}"
        ) from None
    if _pair(chain[0], private_key) is False:
        # the files were checked above; the shim is given the bytes read
        raise ValueError(
            f"--tls-key {key} is not the private key of the first certificate in --tls-cert {cert}, as they were read."
        )
    if post_quantum == "required":
        _set_groups(context, POST_QUANTUM_GROUPS)
    read = [(cert_path, certificate) for certificate in chain]
    ca_certs: bytes | None = None
    if ca_path is not None:
        ca_pem = _read(ca_path, "--tls-client-ca")
        cas = _certificates(ca_pem)
        skipped = _skipped(ca_path, ca_pem, cas, "--tls-client-ca")
        if skipped is None:
            raise ValueError(
                f"--tls-client-ca {client_ca} doesn't hold CA certificates in PEM."
            )
        if not cas or skipped:
            # OpenSSL's TRUSTED CERTIFICATE form can limit what a CA is
            # trusted for, which the shim's copy in plain PEM couldn't say
            raise ValueError(
                f"--tls-client-ca {client_ca} holds certificates that the sentinel server can't read as plain PEM (BEGIN CERTIFICATE), such as one in OpenSSL's TRUSTED CERTIFICATE form: it takes each CA in plain PEM."
            )
        if not all(_is_ca(certificate) for certificate in cas):
            raise ValueError(
                f"--tls-client-ca {client_ca} holds a certificate that is not a CA's: it holds the CAs a client certificate is signed by, not the client certificate."
            )
        ca_certs = b"".join(
            certificate.public_bytes(Encoding.PEM) for certificate in cas
        )
        read += [(ca_path, certificate) for certificate in cas]
    expiring, first = min(read, key=lambda each: each[1].not_valid_after_utc)
    return ServerTls(
        cert=cert_path,
        key=key_path,
        client_ca=ca_path,
        cert_chain=cert_chain,
        private_key=private_key,
        client_ca_certs=ca_certs,
        expires=first.not_valid_after_utc,
        expiring=expiring,
        cert_expires=min(certificate.not_valid_after_utc for certificate in chain),
        post_quantum=post_quantum,
    )


def _set_groups(context: ssl.SSLContext, groups: tuple[str, ...]) -> None:
    # SSLContext.set_groups is Python 3.15's, the first ssl that can restrict
    # a server's key exchange groups
    set_groups: Any = getattr(context, "set_groups", None)
    if set_groups is None:
        raise ValueError(
            f"--tls-post-quantum required needs Python 3.15 or later, whose ssl can restrict key exchange to {' and '.join(groups)}; this is Python {platform.python_version()}. Run the sentinel server on 3.15, or use --tls-post-quantum preferred."
        )
    try:
        set_groups(":".join(groups))
    except ssl.SSLError as ex:
        raise ValueError(
            f"--tls-post-quantum required needs OpenSSL 3.5 or later, which has {' and '.join(groups)}; this Python has {ssl.OPENSSL_VERSION}: {ex}"
        ) from None


def _pair(certificate: x509.Certificate, key_pem: bytes) -> bool | None:
    # whether the key read belongs to the certificate read, or None for a key
    # cryptography can't read that OpenSSL can, such as a three-prime RSA key,
    # which OpenSSL's check of the files covers alone
    try:
        key = serialization.load_pem_private_key(key_pem, password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        return None
    spki = serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    return key.public_key().public_bytes(
        *spki
    ) == certificate.public_key().public_bytes(*spki)


def _read(path: Path, option: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as ex:
        raise ValueError(f"{option} {path} can't be read: {ex}") from None


class _EncryptedKeyError(Exception):
    pass


def _no_password() -> str:
    raise _EncryptedKeyError()


def _skipped(
    path: Path, pem: bytes, read: list[x509.Certificate], option: str
) -> bool | None:
    # Whether OpenSSL finds certificates in the file that the plain PEM
    # reading of `pem` skipped, such as one in its TRUSTED CERTIFICATE form,
    # or None if OpenSSL finds none. OpenSSL keeps one copy of a certificate
    # given twice, so only distinct ones are counted. OpenSSL counts the file
    # again, since only its reading of a file takes the TRUSTED form, so a
    # file replaced while the sidecar starts is checked as it is then.
    store = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        store.load_verify_locations(path)
    except ssl.SSLError:
        return None
    except OSError as ex:
        raise ValueError(f"{option} {path} can't be read: {ex}") from None
    if _other_certificate_blocks(pem):
        # also where the same certificate follows in plain PEM, which the
        # count below can't see, as OpenSSL keeps one copy of it
        return True
    distinct = {certificate.fingerprint(hashes.SHA256()) for certificate in read}
    return store.cert_store_stats()["x509"] > len(distinct)


# the other labels OpenSSL reads a certificate under
_CERTIFICATE_LABELS = (b"TRUSTED CERTIFICATE", b"X509 CERTIFICATE")


def _other_certificate_blocks(pem: bytes) -> bool:
    # A boundary as OpenSSL finds one: a whole line, whatever whitespace or
    # carriage returns end it, so a comment that names a label is not one.
    # OpenSSL skips a UTF-8 byte-order mark at the file's start
    for line in pem.removeprefix(b"\xef\xbb\xbf").split(b"\n"):
        line = line.rstrip(b" \t\r\f\v")
        if line.startswith(b"-----BEGIN ") and line.endswith(b"-----"):
            if line[len(b"-----BEGIN ") : -len(b"-----")] in _CERTIFICATE_LABELS:
                return True
    return False


def _is_ca(certificate: x509.Certificate) -> bool:
    # as OpenSSL takes a CA: with the CA constraint, and allowed to sign
    # certificates
    store = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    store.load_verify_locations(
        cadata=certificate.public_bytes(Encoding.PEM).decode("ascii")
    )
    return len(store.get_ca_certs()) == 1


def _certificates(pem: bytes) -> list[x509.Certificate]:
    try:
        return x509.load_pem_x509_certificates(pem)
    except ValueError:
        return []


def _duration(left: timedelta) -> str:
    if left >= timedelta(days=2):
        return f"{left.days} days"
    hours = max(1, round(left.total_seconds() / 3600))
    return f"{hours} hour{'s' if hours != 1 else ''}"
