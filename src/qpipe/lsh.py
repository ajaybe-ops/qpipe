"""LSH banding, on-disk bucket index and candidate pair generation.

The production layout (see spark/stage1_spark.py) is:
    (band_key:u64, doc_id:u32) records -> external sort by band_key -> run-length
    group -> within-group pairs -> external sort/dedup by (min_id,max_id).

In-process we keep the same shape in NumPy arrays so the exact code path is
testable on a single shard. Memory is O(N * bands * 12 bytes) during the sort;
at 1B docs the Spark job spills this per partition instead.

Skew controls
-------------
* max_bucket_size: buckets above the cap are skipped (counted, not silently lost).
  Template/boilerplate-heavy sites produce million-doc buckets; they are handled
  by a second "hot bucket" pass that clusters only within a deterministic sample
  and flags the rest for manual review.
* max_pairs_per_doc: hard ceiling on emitted pairs per document (star nodes).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .util import MIX1, MIX2, mix64


def band_keys(signatures: np.ndarray, bands: int, rows: int, salt: int = 0) -> np.ndarray:
    """Hash each band of each signature to a 64-bit key.

    signatures: (N, bands*rows) uint64. Returns (N, bands) uint64.
    A polynomial fold over the r rows is used; with a random odd multiplier this
    is a universal-style hash of the band and costs r vectorised passes.
    """
    if signatures.ndim != 2 or signatures.shape[1] != bands * rows:
        raise ValueError("signature matrix has wrong shape for bands/rows")
    n = signatures.shape[0]
    sig = signatures.reshape(n, bands, rows)
    key = np.full((n, bands), np.uint64(salt), dtype=np.uint64)
    for j in range(rows):
        key = key * np.uint64(0x100000001B3) + sig[:, :, j]
    return mix64(key)


@dataclass
class PairStats:
    records: int = 0
    buckets: int = 0
    multi_buckets: int = 0
    skipped_buckets: int = 0
    skipped_docs: int = 0
    raw_pairs: int = 0
    unique_pairs: int = 0
    capped_docs: int = 0
    hot_bucket_keys: list[int] = field(default_factory=list)


def pairs_from_keys(
    keys_flat: np.ndarray,
    doc_ids: np.ndarray,
    n_docs: int,
    max_bucket_size: int = 256,
    max_pairs_per_doc: int = 4096,
    collect_hot: int = 32,
) -> tuple[np.ndarray, np.ndarray, PairStats]:
    """Group equal band keys and emit unique (i<j) candidate pairs.

    keys_flat: (N*bands,) uint64; doc_ids: (N*bands,) int32 (repeat per band).
    Deterministic: sorting is stable on (key, doc_id) and pairs are sorted by
    (min,max) before dedup, so output is independent of input ordering.
    """
    st = PairStats(records=int(keys_flat.size))
    if keys_flat.size == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32), st

    order = np.lexsort((doc_ids, keys_flat))
    k = keys_flat[order]
    d = doc_ids[order]
    st.buckets = int(np.count_nonzero(np.diff(k)) + 1)

    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    ends = np.r_[starts[1:], k.size]
    sizes = ends - starts
    st.multi_buckets = int(np.count_nonzero(sizes > 1))

    pi: list[np.ndarray] = []
    pj: list[np.ndarray] = []
    doc_pair_count = np.zeros(n_docs, dtype=np.int32)
    hoisted = 0

    for gi in np.flatnonzero(sizes > 1).tolist():
        s, e = int(starts[gi]), int(ends[gi])
        m = e - s
        if m < 2:
            continue
        if m > max_bucket_size:
            st.skipped_buckets += 1
            st.skipped_docs += m
            if hoisted < collect_hot:
                st.hot_bucket_keys.append(int(k[s]))
                hoisted += 1
            # Deterministic sample of the bucket: first max_bucket_size doc ids.
            # The rest are flagged by the caller for a targeted hot pass.
            sel = np.sort(d[s:e])[:max_bucket_size]
            m = sel.size
        else:
            sel = np.sort(d[s:e])
        if m < 2:
            continue
        ai, aj = np.triu_indices(m, k=1)
        a = sel[ai]
        b = sel[aj]
        # pair cap per doc (star protection)
        ok = (doc_pair_count[a] < max_pairs_per_doc) & (doc_pair_count[b] < max_pairs_per_doc)
        if not ok.all():
            st.capped_docs += int(np.count_nonzero(~ok))
        a, b = a[ok], b[ok]
        if a.size:
            lo = np.minimum(a, b)
            hi = np.maximum(a, b)
            pi.append(lo)
            pj.append(hi)
            np.add.at(doc_pair_count, lo, 1)
            np.add.at(doc_pair_count, hi, 1)

    if not pi:
        return np.empty(0, np.int32), np.empty(0, np.int32), st

    lo = np.concatenate(pi)
    hi = np.concatenate(pj)
    st.raw_pairs = int(lo.size)
    code = lo.astype(np.int64) * n_docs + hi.astype(np.int64)
    code = np.unique(code)
    st.unique_pairs = int(code.size)
    lo = (code // n_docs).astype(np.int32)
    hi = (code % n_docs).astype(np.int32)
    return lo, hi, st


def bucket_size_histogram(keys_flat: np.ndarray, max_bins: int = 12) -> dict[str, int]:
    """Powers-of-two histogram of bucket sizes for skew monitoring."""
    if keys_flat.size == 0:
        return {}
    k = np.sort(keys_flat)
    uniq, counts = np.unique(k, return_counts=True)
    hist: dict[str, int] = {}
    edges = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096, 1 << 30]
    for i in range(min(max_bins, len(edges) - 1)):
        lo, hi = edges[i], edges[i + 1]
        hist[f"[{lo},{hi})" if i < len(edges) - 2 else f">={lo}"] = int(
            np.count_nonzero((counts >= lo) & (counts < hi)) if i < len(edges) - 2 else (counts >= lo).sum()
        )
    return hist
