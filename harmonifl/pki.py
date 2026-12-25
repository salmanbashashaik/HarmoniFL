"""Certificates for mutual TLS between hospital nodes and the coordinator (`harmonifl pki init`).

A local certificate authority (CA) signs a server certificate for every hospital node and one client
certificate for the coordinator. A node started with `--tls-*` accepts only client certificates this CA
signed for client authentication, and only the coordinator's is; the coordinator accepts only node
certificates this CA signed for the host it dialled. So nobody without the coordinator's key can call a
node, not even another hospital with its own certificate, and nobody without a node key can pose as a node.
Each node certificate names its hospital (common name `hospital-<id>`), and the coordinator accepts a node
only as that hospital (`coordinator.load_nodes`), so one node's key can't pose as another hospital.

The CA's private key exists only while `init` runs: every certificate is issued in one go and the key is
never written, so nobody can issue another certificate later. Adding a hospital means a new `init` and new
certificates for everyone. Private keys are written unencrypted, readable only by their owner.

For the one-machine demo the CA makes every key itself. Each hospital, and the coordinator, can instead make its
own key with `request` and send only the signing request: `init` then signs that key and never sees the private
key. It checks the request's signature, name and key type, and takes nothing else from it: the certificate's use
and host names are the CA's choice, so a request can't ask for a client certificate or a CA of its own.
"""
from __future__ import annotations

import datetime
import hashlib
import ipaddress
import os
import pathlib

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

DAYS = 365
HOSTS = ("localhost", "127.0.0.1")


def _host(h: str) -> x509.GeneralName:
    try:
        return x509.IPAddress(ipaddress.ip_address(h))
    except ValueError:
        return x509.DNSName(h)


def _cert(cn: str, public_key, ca_key, ca: x509.Certificate | None = None, usage=None, hosts=()) -> x509.Certificate:
    """The CA's own certificate when `ca` is None, else a certificate signed by it for one `usage`."""
    now = datetime.datetime.now(datetime.timezone.utc)
    name = x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "HarmoniFL network"),
                      x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    is_ca = ca is None
    b = (x509.CertificateBuilder().subject_name(name).issuer_name(name if is_ca else ca.subject)
         .public_key(public_key).serial_number(x509.random_serial_number())
         .not_valid_before(now - datetime.timedelta(minutes=5)).not_valid_after(now + datetime.timedelta(days=DAYS))
         .add_extension(x509.BasicConstraints(ca=is_ca, path_length=0 if is_ca else None), critical=True)
         .add_extension(x509.KeyUsage(digital_signature=not is_ca, content_commitment=False, key_encipherment=False,
                                      data_encipherment=False, key_agreement=False, key_cert_sign=is_ca,
                                      crl_sign=is_ca, encipher_only=False, decipher_only=False), critical=True)
         .add_extension(x509.SubjectKeyIdentifier.from_public_key(public_key), critical=False))
    if not is_ca:
        b = (b.add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
             .add_extension(x509.ExtendedKeyUsage([usage]), critical=False))
    if hosts:
        b = b.add_extension(x509.SubjectAlternativeName([_host(h) for h in hosts]), critical=False)
    return b.sign(ca_key, hashes.SHA256())


def hospital_named(peercert: dict) -> int | None:
    """The hospital a node certificate from `init` is for, from `ssl`'s decoded peer certificate; None for any other."""
    names = dict(attr for rdn in peercert.get("subject", ()) for attr in rdn)
    kind, _, h = names.get("commonName", "").partition("-")
    return int(h) if kind == "hospital" and h.isdigit() else None


def _save_key(out: pathlib.Path, stem: str, key) -> None:
    fd = os.open(out / f"{stem}.key", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # owner only, never overwritten
    with os.fdopen(fd, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))


def fingerprint(public_key) -> str:
    """SHA-256 of the public key: the sender of a request and whoever runs `init` compare it before trusting it."""
    return hashlib.sha256(public_key.public_bytes(serialization.Encoding.DER,
                                                  serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()


def request(out: str | pathlib.Path, name: str) -> str:
    """Make `name`'s own key (`hospital-<id>` or `coordinator`): write OUT/<name>.key, which stays here, and the
    signing request OUT/<name>.csr for `init`. Returns the key's fingerprint."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    _save_key(out, name, key)
    csr = (x509.CertificateSigningRequestBuilder()
           .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])).sign(key, hashes.SHA256()))
    (out / f"{name}.csr").write_bytes(csr.public_bytes(serialization.Encoding.PEM))
    return fingerprint(key.public_key())


def _requested_key(path: pathlib.Path, name: str):
    """The public key of a signing request for `name`, after checking its signature, name and key type."""
    csr = x509.load_pem_x509_csr(path.read_bytes())
    key = csr.public_key()
    if not csr.is_signature_valid:
        raise SystemExit(f"{path}: the request's signature doesn't match its key")
    if [a.value for a in csr.subject.get_attributes_for_oid(NameOID.COMMON_NAME)] != [name]:
        raise SystemExit(f"{path}: the request is for {csr.subject.rfc4514_string()!r}, not {name}")
    if not (isinstance(key, ec.EllipticCurvePublicKey) and isinstance(key.curve, ec.SECP256R1)):
        raise SystemExit(f"{path}: the network uses P-256 keys; make the request with `harmonifl pki request`")
    return key


def init(out: str | pathlib.Path, hospital_ids: list[int], hosts: tuple[str, ...] = HOSTS,
         requests: str | pathlib.Path | None = None) -> dict[str, str]:
    """Write OUT/ca.pem, OUT/hospital-<id>.pem for every hospital and OUT/coordinator.pem.

    A hospital or the coordinator with a signing request REQUESTS/<name>.csr (from `request`) gets a certificate
    for its own key; for everyone else a key is made here and written as OUT/<name>.key. Every request is checked
    before anything is written. Returns the fingerprint of each key signed from a request, by name.
    """
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ca.pem").exists():
        raise SystemExit(f"{out} already holds a CA; use a new directory")
    names = [f"hospital-{h}" for h in hospital_ids] + ["coordinator"]
    paths = {n: pathlib.Path(requests) / f"{n}.csr" for n in names} if requests else {}
    keys = {n: _requested_key(p, n) for n, p in paths.items() if p.exists()}
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = _cert("HarmoniFL network CA", ca_key.public_key(), ca_key)
    for n in names:
        public = keys.get(n)
        if public is None:  # no request: the key is made here
            key = ec.generate_private_key(ec.SECP256R1())
            _save_key(out, n, key)
            public = key.public_key()
        usage, valid_for = ((ExtendedKeyUsageOID.CLIENT_AUTH, ()) if n == "coordinator"
                            else (ExtendedKeyUsageOID.SERVER_AUTH, hosts))
        (out / f"{n}.pem").write_bytes(_cert(n, public, ca_key, ca, usage, valid_for)
                                       .public_bytes(serialization.Encoding.PEM))
    (out / "ca.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    return {n: fingerprint(k) for n, k in keys.items()}
