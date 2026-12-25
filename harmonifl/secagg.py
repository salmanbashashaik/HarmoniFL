"""Secure aggregation with double masking (Bonawitz et al., CCS 2017), simplified.

Threat model: honest-but-curious aggregator. Every pair of clients derives a shared key with
X25519; each client adds the masks it shares with higher ids and subtracts those with lower
ids, so masks cancel in the sum and the aggregator learns only the total. Arithmetic is
fixed-point modulo 2**64.

Dropouts: each client also adds a self-mask from a random seed, and Shamir-shares (t of n) both
its mask key and its seed with the group in the key round. If up to n - t clients vanish after
the key round, each survivor reveals its share of every survivor's seed and of every dropped
client's key, never both for one client; the aggregator rebuilds them, removes the survivors'
self-masks and the masks survivors shared with the dropped clients. A dropped client's late
vector stays hidden behind its self-mask.

Over a network (`node_service.py`) the shares travel through the aggregator encrypted to their
holder, under a second X25519 key pair per client: the aggregator rebuilds a dropped client's
mask key, so that key must not also open the shares the client sent.

Per-tier use: run one `secure_sum` per region. The national tier then sums regional totals.
"""
from __future__ import annotations

import json
import secrets
from collections.abc import Collection

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SCALE_BITS = 24
MAX_ABS = 2.0 ** 30  # keeps sums of up to 256 clients inside int64
PRIME = 2 ** 521 - 1  # Mersenne prime for Shamir shares; larger than any 32-byte secret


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


def pairwise_masks(sk: X25519PrivateKey, own_id: str, peers: dict[str, bytes], context: bytes, n: int) -> np.ndarray:
    """Sum of `own_id`'s masks with every peer: added for higher ids, subtracted for lower ids."""
    total = np.zeros(n, dtype=np.uint64)
    for peer_id, pk in sorted(peers.items()):
        if peer_id == own_id:
            continue
        shared = sk.exchange(X25519PublicKey.from_public_bytes(pk))
        pair = "|".join(sorted([own_id, peer_id])).encode()
        key = HKDF(hashes.SHA256(), 32, salt=None, info=b"harmonifl-secagg|" + context + b"|" + pair).derive(shared)
        mask = prg(key, n)
        total = total + mask if own_id < peer_id else total - mask  # uint64 arithmetic wraps mod 2**64
    return total


def self_mask(seed: bytes, context: bytes, n: int) -> np.ndarray:
    return prg(HKDF(hashes.SHA256(), 32, salt=None, info=b"harmonifl-selfmask|" + context).derive(seed), n)


def _share_box(enc_sk: X25519PrivateKey, peer_enc_pk: bytes, context: bytes, a: str, b: str) -> ChaCha20Poly1305:
    shared = enc_sk.exchange(X25519PublicKey.from_public_bytes(peer_enc_pk))
    pair = "|".join(sorted([a, b])).encode()
    return ChaCha20Poly1305(HKDF(hashes.SHA256(), 32, salt=None, info=b"harmonifl-shares|" + context + b"|" + pair)
                            .derive(shared))


def shamir_split(secret: bytes, t: int, n: int) -> list[int]:
    """Shares f(1), ..., f(n) of a random polynomial of degree t - 1 with f(0) = secret."""
    coeffs = [int.from_bytes(secret, "big")] + [secrets.randbelow(PRIME) for _ in range(t - 1)]
    return [sum(c * x ** k for k, c in enumerate(coeffs)) % PRIME for x in range(1, n + 1)]


def shamir_combine(shares: dict[int, int]) -> bytes:
    """Lagrange interpolation at 0 from at least t shares {x: f(x)}."""
    s = 0
    for xj, yj in shares.items():
        num = den = 1
        for xm in shares:
            if xm != xj:
                num, den = num * xm % PRIME, den * (xm - xj) % PRIME
        s = (s + yj * num * pow(den, -1, PRIME)) % PRIME
    return s.to_bytes(32, "big")


class Client:
    def __init__(self, client_id: str):
        self.id = client_id
        self._sk = X25519PrivateKey.generate()
        self.public_key = self._sk.public_key().public_bytes(serialization.Encoding.Raw,
                                                             serialization.PublicFormat.Raw)
        self._seed = secrets.token_bytes(32)                 # self-mask seed
        self._enc = X25519PrivateKey.generate()              # encrypts shares to peers; never shared
        self.enc_key = self._enc.public_key().public_bytes(serialization.Encoding.Raw,
                                                           serialization.PublicFormat.Raw)
        self.held: dict[str, tuple[int, int, int]] = {}      # owner -> (x, share of key, share of seed)
        self._revealed: dict[str, str] = {}                  # owner -> "seed" or "key", never both
        self._t = 0

    def shares(self, group: list[str], t: int) -> dict[str, tuple[int, int, int]]:
        """Key round: t-of-n Shamir shares of this client's mask key and seed, one per member."""
        self._t = t
        key = self._sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                     serialization.NoEncryption())
        members = sorted(group)
        k, s = shamir_split(key, t, len(members)), shamir_split(self._seed, t, len(members))
        return {m: (i + 1, k[i], s[i]) for i, m in enumerate(members)}

    def sealed_shares(self, enc_keys: dict[str, bytes], t: int, context: bytes) -> dict[str, str]:
        """Share round over a network: each member's share, encrypted to it (ChaCha20-Poly1305), for the
        aggregator to relay unread. `enc_keys` are the group's encryption keys; this client keeps its own share."""
        out = {}
        for holder, share in self.shares(list(enc_keys), t).items():
            if holder == self.id:
                self.held[holder] = share
                continue
            nonce = secrets.token_bytes(12)
            box = _share_box(self._enc, enc_keys[holder], context, self.id, holder)
            out[holder] = (nonce + box.encrypt(nonce, json.dumps(share).encode(), f"{self.id}>{holder}".encode())).hex()
        return out

    def receive(self, sender: str, sender_enc_key: bytes, sealed: str, context: bytes) -> None:
        """Open a share `sender` sealed for this client; fails (InvalidTag) for anyone else or another context."""
        raw = bytes.fromhex(sealed)
        box = _share_box(self._enc, sender_enc_key, context, sender, self.id)
        self.held[sender] = tuple(json.loads(box.decrypt(raw[:12], raw[12:], f"{sender}>{self.id}".encode())))

    def masked_input(self, x: np.ndarray, peers: dict[str, bytes], context: bytes) -> np.ndarray:
        y = encode(x)
        return y + pairwise_masks(self._sk, self.id, peers, context, y.size)

    def double_masked_input(self, x: np.ndarray, peers: dict[str, bytes], context: bytes) -> np.ndarray:
        y = self.masked_input(x, peers, context)
        return y + self_mask(self._seed, context, y.size)

    def reveal(self, survivors: list[str], dropped: list[str]) -> dict[str, tuple[int, int]]:
        """Unmasking round: this client's share of each survivor's seed and each dropped member's key.

        Never both for one member: with both, the aggregator could strip a late-arriving masked
        vector of every mask.
        """
        if len(set(survivors)) < self._t:
            raise ThinGroupError(f"{len(set(survivors))} survivors < threshold t={self._t}")
        out = {}
        for kind, owners in (("seed", survivors), ("key", dropped)):
            for owner in owners:
                if self._revealed.setdefault(owner, kind) != kind:
                    raise PermissionError(f"{self.id} already revealed a {self._revealed[owner]} share of {owner}")
                x, key_share, seed_share = self.held[owner]
                out[owner] = (x, seed_share if kind == "seed" else key_share)
        return out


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


def unmask(total: np.ndarray, revealed: list[dict[str, tuple[int, int]]], public: dict[str, bytes],
           survivors: list[str], dropped: list[str], context: bytes) -> np.ndarray:
    """Aggregator: rebuild survivors' seeds and dropped members' keys, then remove their masks."""
    for owner in survivors:
        total = total - self_mask(shamir_combine(dict(r[owner] for r in revealed)), context, total.size)
    alive = {u: public[u] for u in survivors}
    for owner in dropped:
        sk = X25519PrivateKey.from_private_bytes(shamir_combine(dict(r[owner] for r in revealed)))
        total = total + pairwise_masks(sk, owner, alive, context, total.size)  # cancels survivors' masks with it
    return total


def secure_sum(inputs: dict[str, np.ndarray], context: bytes, min_k: int = 2,
               return_masked: bool = False, dropouts: Collection[str] = ()):
    """Simulate one SecAgg round. The 'aggregator' only touches masked vectors and revealed shares.

    `dropouts` finish the key round, then vanish before sending their masked vector. The Shamir
    threshold t is a majority of the group and never below `min_k`, so at most n - t may drop.
    """
    if len(inputs) < min_k:
        raise ThinGroupError(f"{len(inputs)} contributors < min_k={min_k}")
    t = max(len(inputs) // 2 + 1, min_k)
    clients = {cid: Client(cid) for cid in inputs}                 # 1. key round: key pairs and seeds,
    public = {cid: c.public_key for cid, c in clients.items()}      #    public keys broadcast,
    for owner, c in clients.items():                                #    Shamir shares to every member
        for holder, share in c.shares(list(inputs), t).items():
            clients[holder].held[owner] = share
    survivors = [cid for cid in inputs if cid not in dropouts]
    dropped = [cid for cid in inputs if cid in dropouts]
    if len(survivors) < t:
        raise ThinGroupError(f"{len(survivors)} survivors < threshold t={t}")
    masked = {cid: clients[cid].double_masked_input(inputs[cid], public, context)  # 2. survivors mask;
              for cid in survivors}                                                #    dropouts never send
    total = np.zeros_like(next(iter(masked.values())))
    for m in masked.values():                                       # 3. aggregator sums masked vectors
        total = total + m
    revealed = [clients[cid].reveal(survivors, dropped) for cid in survivors]  # 4. survivors reveal shares
    result = decode(unmask(total, revealed, public, survivors, dropped, context))
    return (result, masked) if return_masked else result
