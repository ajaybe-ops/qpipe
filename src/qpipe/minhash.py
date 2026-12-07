"""MinHash signatures with seeded, reproducible permutations.

Design notes
------------
* Signatures are uint32-equivalent values stored in uint64 arrays (0..2**31-2).
* Permutations are h_i(x) = (a_i * x + b_i) mod (2**31 - 1) with a_i, b_i derived
  from blake2b(seed || i). a_i is non-zero, so each h_i is a bijection on the
  field and the minimum is an unbiased Jaccard estimator.
* num_perm is a hard memory/speed knob: 4 bytes * num_perm per document in the
  compact on-disk form, 8 bytes in RAM (see docs/memory.md).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .util import P31, mix64


def seeded_permutations(num_perm: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic (a, b) permutation coefficients, independent of NumPy RNG."""
    if num_perm <= 0:
        raise ValueError("num_perm must be positive")
    a = np.empty(num_perm, dtype=np.uint64)
    b = np.empty(num_perm, dtype=np.uint64)
    for i in range(num_perm):
        d = hashlib.blake2b(f"{seed}:{i}".encode(), digest_size=16, person=b"qpipe-minhash").digest()
        a[i] = (int.from_bytes(d[:8], "little") % (P31 - 1)) + 1
        b[i] = int.from_bytes(d[8:], "little") % P31
    return a, b


@dataclass(frozen=True)
class MinHashConfig:
    num_perm: int = 128
    seed: int = 20240501
    bands: int = 32
    rows: int = 4

    def __post_init__(self) -> None:
        if self.bands * self.rows != self.num_perm:
            raise ValueError(
                f"bands*rows ({self.bands}*{self.rows}) must equal num_perm ({self.num_perm})"
            )

    @property
    def threshold(self) -> float:
        """LSH S-curve inflection: the Jaccard value where P(candidate) ~= 0.5.

        Not a hard cut-off. The real cut is applied on the MinHash estimate after
        candidate generation, so this only shapes recall/precision of candidates.
        """
        return (1.0 / self.bands) ** (1.0 / self.rows)


class MinHasher:
    """Streaming MinHash: O(num_perm * shingles) per document, bounded memory.

    The signature of one document is the only state; documents are processed one
    at a time so a shard of N documents needs O(num_perm) not O(N * num_perm).
    """

    def __init__(self, cfg: MinHashConfig):
        self.cfg = cfg
        self.a, self.b = seeded_permutations(cfg.num_perm, cfg.seed)

    def signature(self, shingles: np.ndarray, chunk: int = 16) -> np.ndarray:
        if shingles.size == 0:
            return np.full(self.cfg.num_perm, P31, dtype=np.uint64)
        # uint64 arithmetic: a < 2**31, x < 2**31 -> a*x < 2**62, no overflow.
        x = shingles.astype(np.uint64, copy=False)
        out = np.empty(self.cfg.num_perm, dtype=np.uint64)
        for start in range(0, self.cfg.num_perm, chunk):
            stop = min(start + chunk, self.cfg.num_perm)
            vals = (self.a[start:stop, None] * x[None, :] + self.b[start:stop, None]) % np.uint64(P31)
            out[start:stop] = vals.min(axis=1)
        return out

    @staticmethod
    def estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        """Unbiased Jaccard estimate = fraction of matching permutation minima."""
        if sig_a.shape != sig_b.shape:
            raise ValueError("signature shapes differ")
        return float(np.mean(sig_a == sig_b))

    def jaccard_std(self, est: float) -> float:
        """Standard error of a MinHash estimate (binomial, n=num_perm)."""
        n = self.cfg.num_perm
        return float(np.sqrt(max(est * (1.0 - est), 1e-12) / n))


def banding_curve(similarity: np.ndarray, bands: int, rows: int) -> np.ndarray:
    """Theoretical candidate probability P(s) = 1 - (1 - s**rows)**bands."""
    s = np.clip(np.asarray(similarity, dtype=np.float64), 0.0, 1.0)
    return 1.0 - (1.0 - s**rows) ** bands


def curve_auc(bands: int, rows: int, lo: float = 0.0, hi: float = 1.0, n: int = 4001) -> float:
    """Area under the LSH S-curve on [lo, hi]. 1.0 = perfect step at lo."""
    s = np.linspace(lo, hi, n)
    y = banding_curve(s, bands, rows)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(y, s) / (hi - lo))


def config_grid(num_perm: int = 128) -> list[MinHashConfig]:
    """Divisor pairs of num_perm, ordered by increasing candidate threshold."""
    out: list[MinHashConfig] = []
    for rows in range(1, num_perm + 1):
        if num_perm % rows:
            continue
        bands = num_perm // rows
        out.append(MinHashConfig(num_perm=num_perm, bands=bands, rows=rows))
    return out


def signature_bytes(sig: np.ndarray) -> bytes:
    """Compact 4-byte-per-perm encoding used by the on-disk shard format."""
    return sig.astype("<u4").tobytes()
