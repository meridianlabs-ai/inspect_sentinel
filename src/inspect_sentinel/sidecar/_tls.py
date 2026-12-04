from __future__ import annotations

import ssl
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509

EXPIRY_WARNING = timedelta(days=30)
"""How long before a certificate expires the sidecar starts to warn of it."""


@dataclass(frozen=True)
class ServerTls:
    """The certificate the sidecar serves on its ports, and the CAs a proxy's client certificate is checked against, read once at startup."""

    cert: Path
    key: Path
    client_ca: Path | None
    """The CAs a client certificate must be signed by, on the ports proxies call; None asks for no client certificate."""

    cert_chain: bytes
    private_key: bytes
    client_ca_certs: bytes | None

    expires: datetime
    """When the first of the certificates read expires: the one served, any in its chain, or a CA in `client_ca`."""

    expiring: Path
    """The file that holds the certificate that expires first."""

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
    cert_chain = _read(cert_path, "--tls-cert")
    private_key = _read(key_path, "--tls-key")
    ca_certs = _read(ca_path, "--tls-client-ca") if ca_path is not None else None
    # what Python's ssl and gRPC will make of them, checked before either listens
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        # an encrypted key would otherwise be asked for its password, now on
        # a console nobody watches, and later by uvicorn
        context.load_cert_chain(cert_path, key_path, password=_no_password)
    except _EncryptedKeyError:
        raise ValueError(
            f"--tls-key {key} is encrypted, and the sidecar takes an unencrypted key."
        ) from None
    except ssl.SSLError as ex:
        raise ValueError(
            f"--tls-cert {cert} and --tls-key {key} are not a certificate and its private key, in PEM: {ex}"
        ) from None
    # Expiry dates are read from what OpenSSL itself loaded, rather than from
    # a second reading of the files, which could see other certificates: the
    # served certificate from a handshake, and the CAs from the trust store.
    read = [(cert_path, _served(context))]
    # the chain after it, which OpenSSL reads as plain PEM alone, as cryptography does
    read += [(cert_path, certificate) for certificate in _certificates(cert_chain)]
    if ca_path is not None:
        cas = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        try:
            cas.load_verify_locations(ca_path)
        except ssl.SSLError as ex:
            raise ValueError(
                f"--tls-client-ca {client_ca} doesn't hold CA certificates in PEM: {ex}"
            ) from None
        loaded = cas.cert_store_stats()["x509"]
        # OpenSSL lists only the certificates it would take as CAs: one with
        # the CA constraint, and allowed to sign certificates
        trusted = cas.get_ca_certs(binary_form=True)
        if not trusted or len(trusted) != loaded:
            raise ValueError(
                f"--tls-client-ca {client_ca} holds a certificate that is not a CA's: it holds the CAs a client certificate is signed by, not the client certificate."
            )
        read += [(ca_path, x509.load_der_x509_certificate(der)) for der in trusted]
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


def _certificates(pem: bytes) -> list[x509.Certificate]:
    # every certificate in the file, which ssl has already found well formed
    try:
        return x509.load_pem_x509_certificates(pem)
    except ValueError:
        return []


def _served(context: ssl.SSLContext) -> x509.Certificate:
    # the certificate a client is shown, from a handshake held in memory
    client_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_context.check_hostname = False
    client_context.verify_mode = ssl.CERT_NONE
    to_server, to_client = ssl.MemoryBIO(), ssl.MemoryBIO()
    client = client_context.wrap_bio(to_client, to_server)
    server = context.wrap_bio(to_server, to_client, server_side=True)
    # a TLS 1.3 handshake takes two flights each way; a few more are spare
    for _ in range(8):
        try:
            client.do_handshake()
            break
        except ssl.SSLWantReadError:
            pass
        try:
            server.do_handshake()
        except ssl.SSLWantReadError:
            pass
    served = client.getpeercert(binary_form=True)
    assert served is not None
    return x509.load_der_x509_certificate(served)


def _duration(left: timedelta) -> str:
    if left >= timedelta(days=2):
        return f"{left.days} days"
    hours = max(1, round(left.total_seconds() / 3600))
    return f"{hours} hour{'s' if hours != 1 else ''}"
