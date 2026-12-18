"""Pairwise-masking secure aggregation (Bonawitz et al., CCS 2017), simplified.

Threat model: honest-but-curious aggregator, no client dropouts (no Shamir recovery in this
MVP). Every pair of clients derives a shared key with X25519; each client adds the masks it
shares with higher ids and subtracts those with lower ids, so masks cancel in the sum and
the aggregator learns only the total. Arithmetic is fixed-point modulo 2**64.

Per-tier use: run one `secure_sum` per region. The national tier then sums regional totals.
"""
from __future__ import annotations

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SCALE_BITS = 24
MAX_ABS = 2.0 ** 30  # keeps sums of up to 256 clients inside int64


class ThinGroupError(RuntimeError):
    """Raised when fewer than `min_k` clients would contribute to a sum."""


def encode(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if np.abs(x).max(initial=0) >= MAX_ABS:
        raise ValueError("value too large for fixed-point secure aggregation")
    return np.round(x * 2.0 ** SCALE_BITS).astype(np.int64).view(np.uint64)


def decode(u: np.ndarray) -> np.ndarray:
    return u.view(np.int64).astype(np.float64) / 2.0 ** SCALE_BITS


def prg(key: bytes, n: int) -> np.ndarray:
    stream = Cipher(algorithms.ChaCha20(key, b"\x00" * 16), mode=None).encryptor().update(b"\x00" * (8 * n))
    return np.frombuffer(stream, dtype=np.uint64).copy()


class Client:
    def __init__(self, client_id: str):
        self.id = client_id
        self._sk = X25519PrivateKey.generate()
        self.public_key = self._sk.public_key().public_bytes(serialization.Encoding.Raw,
                                                             serialization.PublicFormat.Raw)

    def masked_input(self, x: np.ndarray, peers: dict[str, bytes], context: bytes) -> np.ndarray:
        y = encode(x)
        for peer_id, pk in sorted(peers.items()):
            if peer_id == self.id:
                continue
            shared = self._sk.exchange(X25519PublicKey.from_public_bytes(pk))
            pair = "|".join(sorted([self.id, peer_id])).encode()
            key = HKDF(hashes.SHA256(), 32, salt=None, info=b"harmonifl-secagg|" + context + b"|" + pair).derive(shared)
            mask = prg(key, y.size)
            y = y + mask if self.id < peer_id else y - mask  # uint64 arithmetic wraps mod 2**64
        return y


def merge_thin_groups(groups: dict[str, list], min_k: int) -> dict[str, list]:
    """Repeatedly merge the thinnest group (< min_k members) into the smallest other group."""
    groups = dict(groups)
    while len(groups) > 1:
        thin = [g for g in groups if len(groups[g]) < min_k]
        if not thin:
            break
        g = min(thin, key=lambda name: len(groups[name]))
        target = min((h for h in groups if h != g), key=lambda name: len(groups[name]))
        groups[f"{target}+{g}"] = groups.pop(target) + groups.pop(g)
    return groups


def secure_sum(inputs: dict[str, np.ndarray], context: bytes, min_k: int = 2,
               return_masked: bool = False):
    """Simulate one SecAgg round. The 'aggregator' only ever touches masked vectors."""
    if len(inputs) < min_k:
        raise ThinGroupError(f"{len(inputs)} contributors < min_k={min_k}")
    clients = {cid: Client(cid) for cid in inputs}                 # 1. each client makes a key pair
    public = {cid: c.public_key for cid, c in clients.items()}      # 2. public keys are broadcast
    masked = {cid: clients[cid].masked_input(x, public, context) for cid, x in inputs.items()}  # 3. local masking
    total = np.zeros_like(next(iter(masked.values())))
    for m in masked.values():                                       # 4. aggregator sums masked vectors
        total = total + m
    result = decode(total)
    return (result, masked) if return_masked else result
