"""Shared primitives: stable hashing, tokenisation, rolling shingles, IO, config, memory.

Every hash in this package is seeded via blake2b so that signatures, band keys and
cluster ids are bit-identical across runs, machines and Python versions. Python's
builtin ``hash`` is deliberately never used (PYTHONHASHSEED randomisation).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

P31 = (1 << 31) - 1
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
MIX1 = np.uint64(0xFF51AFD7ED558CCD)
MIX2 = np.uint64(0xC4CEB9FE1A85EC53)

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


# ----------------------------------------------------------------------------- hashing


def stable_hash(data: bytes, bits: int = 64) -> int:
    """Deterministic, domain-separated hash. bits must be 32 or 64."""
    if bits not in (32, 64):
        raise ValueError("bits must be 32 or 64")
    digest = hashlib.blake2b(data, digest_size=bits // 8, person=b"qpipe-v1").digest()
    return int.from_bytes(digest, "little")


def stable32(data: bytes) -> int:
    return stable_hash(data, 32)


def stable64(data: bytes) -> int:
    return stable_hash(data, 64)


def mix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finaliser, vectorised. Keeps band keys well distributed."""
    x = x.astype(np.uint64, copy=True)
    x ^= x >> np.uint64(33)
    x *= MIX1
    x ^= x >> np.uint64(33)
    x *= MIX2
    x ^= x >> np.uint64(33)
    return x


# ----------------------------------------------------------------------------- text


def normalize_text(text: str) -> str:
    """NFKC + newline/space canonicalisation. Preserves token order & numerics."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Word + punctuation tokens. CJK falls through as per-character tokens."""
    return TOKEN_RE.findall(normalize_text(text).lower())


class TokenEncoder:
    """Maps tokens to stable 31-bit ids.

    A dict cache is used (not Python hash) so ids are reproducible. Unknown tokens
    are hashed on the fly; the cache is bounded in practice by vocab size.
    """

    def __init__(self) -> None:
        self._cache: dict[str, int] = {}

    def encode(self, tokens: Sequence[str]) -> np.ndarray:
        cache = self._cache
        out = np.empty(len(tokens), dtype=np.uint64)
        for i, tok in enumerate(tokens):
            val = cache.get(tok)
            if val is None:
                val = stable32(tok.encode("utf-8")) % P31
                cache[tok] = val
            out[i] = val
        return out

    def __len__(self) -> int:
        return len(self._cache)


def char_ids(text: str) -> np.ndarray:
    """Code points as uint64 (NFKC normalised, newlines kept, other space folded)."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    if not text:
        return np.empty(0, dtype=np.uint64)
    return np.frombuffer(text.encode("utf-32-le"), dtype="<u4").astype(np.uint64)


def rolling_hashes(ids: np.ndarray, n: int, base: int) -> np.ndarray:
    """Polynomial n-gram hashes over an id array, mod 2**64.

    h[i] = sum_{k=0..n-1} (ids[i+k]+1) * base**(n-1-k)   (uint64 wraparound)
    Computed with n vectorised passes instead of an O(len) Python loop.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if ids.size < n:
        return np.empty(0, dtype=np.uint64)
    m = ids.size - n + 1
    t = ids + np.uint64(1)
    h = np.zeros(m, dtype=np.uint64)
    b = np.uint64(base)
    for k in range(n):
        h = h * b + t[k : k + m]
    # fold to 31 bits for the MinHash permutation arithmetic (a*h < 2**62)
    x = mix64(h)
    return x % np.uint64(P31)


def shingle_hashes(
    text: str,
    mode: str = "word",
    word_n: int = 5,
    char_n: int = 5,
    encoder: TokenEncoder | None = None,
    max_char_shingles: int = 400_000,
    rng_seed: int = 0,
) -> np.ndarray:
    """Unique shingle hashes for a document.

    mode:
      word   - word/punctuation n-grams (semantic + boilerplate sensitive)
      char   - character n-grams (robust to small edits, 10-50x more shingles)
      hybrid - union of both; char shingles deterministically subsampled to
               max_char_shingles to bound memory. Jaccard is over the union, so
               char features dominate; use only when edit-robustness matters more
               than byte-level throughput.
    """
    if mode not in ("word", "char", "hybrid"):
        raise ValueError(f"bad shingle mode {mode!r}")
    hashes: list[np.ndarray] = []
    if mode in ("word", "hybrid"):
        enc = encoder or TokenEncoder()
        ids = enc.encode(tokenize(text))
        hashes.append(rolling_hashes(ids, word_n, 0x9E3779B97F4A7C15))
    if mode in ("char", "hybrid"):
        cids = char_ids(text)
        ch = rolling_hashes(cids, char_n, 0xBF58476D1CE4E5B9)
        if ch.size > max_char_shingles:
            rng = np.random.default_rng(rng_seed)
            idx = rng.choice(ch.size, size=max_char_shingles, replace=False)
            ch = ch[idx]
        hashes.append(ch)
    if not hashes:
        return np.empty(0, dtype=np.uint64)
    out = hashes[0] if len(hashes) == 1 else np.concatenate(hashes)
    return np.unique(out)


def ngrams(tokens: Sequence[str], n: int) -> Iterator[tuple[str, ...]]:
    for i in range(len(tokens) - n + 1):
        yield tuple(tokens[i : i + n])


# ----------------------------------------------------------------------------- IO


def read_jsonl(path: str | os.PathLike[str], limit: int | None = None) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            fh.write("\n")
            n += 1
    return n


def write_json(path: str | os.PathLike[str], obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")


def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if abs(n) < 1000 or unit == "PB":
            return f"{n:.2f}{unit}" if unit != "B" else f"{n:.0f}B"
        n /= 1000
    return f"{n:.2f}PB"


# ----------------------------------------------------------------------------- config


def load_config(path: str | os.PathLike[str] | None, defaults: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge YAML over defaults. Unknown top-level keys are rejected."""
    cfg = json.loads(json.dumps(defaults))  # deep copy
    if path is None:
        return cfg
    import yaml  # local import keeps util importable without pyyaml

    with open(path, "r", encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    if not isinstance(user, dict):
        raise ValueError("config root must be a mapping")
    unknown = set(user) - set(defaults)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")

    def merge(dst: dict, src: dict, prefix: str = "") -> None:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                merge(dst[k], v, f"{prefix}{k}.")
            else:
                dst[k] = v

    merge(cfg, user)
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- runtime


@dataclass
class Stopwatch:
    t0: float = field(default_factory=time.perf_counter)

    def lap(self) -> float:
        now = time.perf_counter()
        dt = now - self.t0
        self.t0 = now
        return dt


def peak_rss_mb() -> float:
    """Peak resident set size of this process, in MiB (best effort, cross-platform)."""
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = PMC()
            counters.cb = ctypes.sizeof(PMC)
            if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return float("nan")
            return counters.PeakWorkingSetSize / (1024 * 1024)
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 1024 if sys.platform != "darwin" else kb / (1024 * 1024)
    except Exception:
        return float("nan")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def jaccard(a: set[Any] | np.ndarray, b: set[Any] | np.ndarray) -> float:
    if isinstance(a, np.ndarray):
        a = set(a.tolist())
    if isinstance(b, np.ndarray):
        b = set(b.tolist())
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def top_counter(items: Iterable[str], k: int = 20) -> list[tuple[str, int]]:
    return Counter(items).most_common(k)
