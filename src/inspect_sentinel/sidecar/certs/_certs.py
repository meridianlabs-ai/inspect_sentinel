from __future__ import annotations

import argparse
import ipaddress
import os
import sys
from collections.abc import Sequence
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from . import CA_FILE, ENVOY_CERT, ENVOY_KEY, SIDECAR_CERT, SIDECAR_KEY

DAYS = 365
"""How many days the certificates are valid for, by default."""

# the names the sidecar's certificate carries when none is given: the sidecar
# run beside Envoy
_NAMES = ("localhost", "127.0.0.1")

# about a hundred years, past which a certificate's dates overflow
_MAX_DAYS = 36500

_ENVOY_NAME = "envoy"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m inspect_sentinel.sidecar.certs",
        description=f"Make a CA, the sidecar's certificate and Envoy's client certificate, for a deployment with no CA of its own. Writes {CA_FILE}, {SIDECAR_CERT}, {SIDECAR_KEY}, {ENVOY_CERT} and {ENVOY_KEY} to FOLDER, as the sidecar's `tls` settings and `python -m inspect_sentinel.sidecar.envoy --sidecar-tls` name them. The CA's own key is not kept: to rotate, make a new folder and trust both CAs until every certificate is from the new one.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "folder",
        metavar="FOLDER",
        help="Where to write the files. It is made if it doesn't exist, and none of the files may be in it already.",
    )
    parser.add_argument(
        "--name",
        action="append",
        default=[],
        metavar="NAME",
        help=f"A host name or IP address Envoy reaches the sidecar at, its --sidecar-host, which the sidecar's certificate carries. May be repeated. {' and '.join(_NAMES)} if none is given.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DAYS,
        metavar="DAYS",
        help=f"How many days the CA and the certificates are valid for, from 1 to {_MAX_DAYS}. {DAYS} by default. The sidecar warns of the expiry of its own certificate and the CAs it trusts 30 days before.",
    )
    arguments = parser.parse_args(argv)
    if not 1 <= arguments.days <= _MAX_DAYS:
        parser.error(f"--days is from 1 to {_MAX_DAYS}.")
    try:
        written = write_certificates(
            Path(arguments.folder),
            names=arguments.name or list(_NAMES),
            days=arguments.days,
        )
    except (ValueError, OSError) as ex:
        parser.error(str(ex))
    for path in written:
        sys.stdout.write(f"{path}\n")


def write_certificates(folder: Path, *, names: Sequence[str], days: int) -> list[Path]:
    """Write a new CA, the sidecar's certificate and key, and Envoy's client certificate and key, each signed by the CA, to `folder`.

    Args:
        folder: Where to write them, made if it doesn't exist.
        names: The host names and IP addresses the sidecar's certificate carries.
        days: How many days every certificate is valid for.

    Returns:
        The files written.

    Raises:
        ValueError: If one of the files is in `folder` already.
        OSError: If `folder` can't be made or a file can't be written. The files written before it are removed, so that the command can be run again.
    """
    files = [CA_FILE, SIDECAR_CERT, SIDECAR_KEY, ENVOY_CERT, ENVOY_KEY]
    there = [name for name in files if (folder / name).exists()]
    if there:
        raise ValueError(
            f"{folder} already holds {', '.join(there)}, which are not replaced."
        )
    # a minute's slack for a clock that runs a little behind
    start = datetime.now(timezone.utc) - timedelta(minutes=1)
    end = start + timedelta(days=days)
    ca_key = ec.generate_private_key(ec.SECP384R1())
    ca_name = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "inspect_sentinel sidecar CA")]
    )
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(start)
        .not_valid_after(end)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA384())
    )
    sidecar_key, sidecar = _issued(
        ca,
        ca_key,
        # a host name may be longer than a common name may be
        "inspect_sentinel sidecar",
        names,
        ExtendedKeyUsageOID.SERVER_AUTH,
        start,
        end,
    )
    envoy_key, envoy = _issued(
        ca,
        ca_key,
        _ENVOY_NAME,
        [_ENVOY_NAME],
        ExtendedKeyUsageOID.CLIENT_AUTH,
        start,
        end,
    )
    folder.mkdir(parents=True, exist_ok=True)
    contents = [
        (CA_FILE, _pem(ca), False),
        (SIDECAR_CERT, _pem(sidecar), False),
        (SIDECAR_KEY, _key_pem(sidecar_key), True),
        (ENVOY_CERT, _pem(envoy), False),
        (ENVOY_KEY, _key_pem(envoy_key), True),
    ]
    written: list[Path] = []
    try:
        for name, content, private in contents:
            _write(folder / name, content, private=private, made=written)
    except BaseException:
        # none half made, as when Ctrl-C stops it: a folder that holds some of
        # them is refused next time
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return written


def _issued(
    ca: x509.Certificate,
    ca_key: ec.EllipticCurvePrivateKey,
    common_name: str,
    names: Sequence[str],
    usage: x509.ObjectIdentifier,
    start: datetime,
    end: datetime,
) -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    key = ec.generate_private_key(ec.SECP384R1())
    certificate = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)]))
        .issuer_name(ca.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(start)
        .not_valid_after(end)
        .add_extension(
            x509.SubjectAlternativeName([_general_name(name) for name in names]),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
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
        .add_extension(x509.ExtendedKeyUsage([usage]), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA384())
    )
    return key, certificate


def _general_name(name: str) -> x509.GeneralName:
    try:
        return x509.IPAddress(ipaddress.ip_address(name))
    except ValueError:
        return x509.DNSName(name)


def _pem(certificate: x509.Certificate) -> bytes:
    return certificate.public_bytes(serialization.Encoding.PEM)


def _key_pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def _write(path: Path, content: bytes, *, private: bool, made: list[Path]) -> None:
    # a key is readable by its owner alone from the moment it exists; the
    # file is in `made` from then too, so whoever made it removes it on any
    # failure after, a full disk while writing included
    descriptor = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if private else 0o644
    )
    made.append(path)
    try:
        file = os.fdopen(descriptor, "wb")
    except BaseException:
        # fdopen may have closed it already
        with suppress(OSError):
            os.close(descriptor)
        raise
    with file:
        file.write(content)
