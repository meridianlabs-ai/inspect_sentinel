from __future__ import annotations

import ssl
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.serialization import Encoding

EXPIRY_WARNING = timedelta(days=30)
"""How long before a certificate expires the sidecar starts to warn of it."""


@dataclass(frozen=True)
class ServerTls:
    """The certificate the sidecar serves on its ports, and the CAs a proxy's client certificate is checked against, read once at startup.

    Each file is read once. What was read is written again as plain PEM, to `cert_file` and `client_ca_file` for uvicorn and to `cert_chain` and `client_ca_certs` for gRPC, so that every port serves and trusts exactly the certificates whose expiry is checked.
    """

    cert: Path
    """The certificate as the operator named it."""

    key: Path
    client_ca: Path | None
    """The CAs a client certificate must be signed by, on the ports proxies call, as the operator named them; None asks for no client certificate."""

    cert_file: Path
    """The certificate and its chain as read, in plain PEM."""

    client_ca_file: Path | None
    """The CAs as read, in plain PEM."""

    cert_chain: bytes
    private_key: bytes
    client_ca_certs: bytes | None

    expires: datetime
    """When the first of the certificates read expires: the one served, any in its chain, or a CA in `client_ca`."""

    expiring: Path
    """The file that holds the certificate that expires first."""

    folder: tempfile.TemporaryDirectory[str] = field(repr=False, compare=False)
    """Where `cert_file` and `client_ca_file` are, removed once this is."""

    def warning(self, now: datetime | None = None) -> str | None:
        """What to tell an operator of the certificate that expires first, or None while it is further off than `EXPIRY_WARNING`."""
        now = now or datetime.now(timezone.utc)
        left = self.expires - now
        if left > EXPIRY_WARNING:
            return None
        at = self.expires.isoformat(timespec="seconds")
        if left <= timedelta(0):
            when = f"expired at {at}"
        else:
            when = f"expires at {at}, in {_duration(left)}"
        return (
            f"The TLS certificate in {self.expiring} {when}. "
            "Restart the sidecar with a new one before then, while no eval is running: "
            "the sidecar reads its certificates only at startup, and a restart drops the runs it holds."
        )


def read_tls(
    cert: str | None, key: str | None, client_ca: str | None
) -> ServerTls | None:
    """Read the sidecar's certificate, its key and the CAs for client certificates, or None if none is given.

    Args:
        cert: A PEM file of the certificate to serve, and any intermediate certificates after it.
        key: A PEM file of the certificate's private key.
        client_ca: A PEM file of one or more CAs a proxy's client certificate must be signed by, or None to ask for none.

    Raises:
        ValueError: If only one of `cert` and `key` is given, `client_ca` is given without them, or a file can't be read or doesn't hold what it should.
    """
    if cert is None and key is None:
        if client_ca is not None:
            raise ValueError(
                "--tls-client-ca asks proxies for a client certificate over TLS, and needs --tls-cert and --tls-key."
            )
        return None
    if cert is None or key is None:
        raise ValueError("--tls-cert and --tls-key are given together.")
    cert_path, key_path = Path(cert), Path(key)
    ca_path = Path(client_ca) if client_ca is not None else None
    chain = _certificates(_read(cert_path, "--tls-cert"))
    if not chain or _skipped(cert_path, chain) is not False:
        raise ValueError(
            f"--tls-cert {cert} holds certificates the sidecar can't read as plain PEM (BEGIN CERTIFICATE), such as one in OpenSSL's TRUSTED CERTIFICATE form: it takes the certificate first, then any intermediate certificates, each in plain PEM."
        )
    private_key = _read(key_path, "--tls-key")
    folder = tempfile.TemporaryDirectory(prefix="inspect-sentinel-tls-")
    cert_chain = b"".join(
        certificate.public_bytes(Encoding.PEM) for certificate in chain
    )
    cert_file = Path(folder.name) / "cert.pem"
    cert_file.write_bytes(cert_chain)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        # an encrypted key would otherwise be asked for its password, now on
        # a console nobody watches, and later by uvicorn
        context.load_cert_chain(cert_file, key_path, password=_no_password)
    except _EncryptedKeyError:
        raise ValueError(
            f"--tls-key {key} is encrypted, and the sidecar takes an unencrypted key."
        ) from None
    except ssl.SSLError as ex:
        raise ValueError(
            f"--tls-key {key} is not, in PEM, the private key of the first certificate in --tls-cert {cert}, read as plain PEM (BEGIN CERTIFICATE): {ex}"
        ) from None
    read = [(cert_path, certificate) for certificate in chain]
    ca_file: Path | None = None
    ca_certs: bytes | None = None
    if ca_path is not None:
        cas = _certificates(_read(ca_path, "--tls-client-ca"))
        skipped = _skipped(ca_path, cas)
        if skipped is None:
            raise ValueError(
                f"--tls-client-ca {client_ca} doesn't hold CA certificates in PEM."
            )
        if not cas or skipped:
            # OpenSSL's TRUSTED CERTIFICATE form can limit what a CA is
            # trusted for, which plain PEM can't say, so it isn't taken
            raise ValueError(
                f"--tls-client-ca {client_ca} holds certificates the sidecar can't read as plain PEM (BEGIN CERTIFICATE), such as one in OpenSSL's TRUSTED CERTIFICATE form: it takes each CA in plain PEM."
            )
        if not all(_is_ca(certificate) for certificate in cas):
            raise ValueError(
                f"--tls-client-ca {client_ca} holds a certificate that is not a CA's: it holds the CAs a client certificate is signed by, not the client certificate."
            )
        ca_certs = b"".join(
            certificate.public_bytes(Encoding.PEM) for certificate in cas
        )
        ca_file = Path(folder.name) / "client_ca.pem"
        ca_file.write_bytes(ca_certs)
        read += [(ca_path, certificate) for certificate in cas]
    expiring, first = min(read, key=lambda each: each[1].not_valid_after_utc)
    return ServerTls(
        cert=cert_path,
        key=key_path,
        client_ca=ca_path,
        cert_file=cert_file,
        client_ca_file=ca_file,
        cert_chain=cert_chain,
        private_key=private_key,
        client_ca_certs=ca_certs,
        expires=first.not_valid_after_utc,
        expiring=expiring,
        folder=folder,
    )


def _read(path: Path, option: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as ex:
        raise ValueError(f"{option} {path} can't be read: {ex}") from None


class _EncryptedKeyError(Exception):
    pass


def _no_password() -> str:
    raise _EncryptedKeyError()


def _skipped(path: Path, read: list[x509.Certificate]) -> bool | None:
    # Whether OpenSSL finds certificates in the file that the plain PEM
    # reading skipped, such as one in its TRUSTED CERTIFICATE form, or None
    # if OpenSSL finds none. OpenSSL keeps one copy of a certificate given
    # twice, so only distinct ones are counted.
    store = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        store.load_verify_locations(path)
    except ssl.SSLError:
        return None
    if _other_certificate_blocks(path.read_bytes()):
        # also where the same certificate follows in plain PEM, which the
        # count below can't see, as OpenSSL keeps one copy of it
        return True
    distinct = {certificate.fingerprint(hashes.SHA256()) for certificate in read}
    return store.cert_store_stats()["x509"] > len(distinct)


_CERTIFICATE_LABELS = (b"TRUSTED CERTIFICATE", b"X509 CERTIFICATE")
"""The other labels OpenSSL reads a certificate under."""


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
