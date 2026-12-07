"""Contamination and benchmark-format audits.

Three independent checks, because they fail in different ways:
1. 13-gram containment  - literal leakage of eval text into training shards.
2. MinHash overlap      - paraphrase/boilerplate leakage below exact-match level.
3. Format-shift audit   - verifier pass-rate delta when only the answer surface
                          format changes. A large delta means the verifier learned
                          the benchmark's formatting, not the reasoning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .minhash import MinHashConfig, MinHasher
from .util import stable32, tokenize


def _hashes(text: str, n: int) -> set[int]:
    toks = tokenize(text)
    out = set()
    for i in range(len(toks) - n + 1):
        out.add(stable32((" ".join(toks[i : i + n])).encode()))
    return out


@dataclass
class ContaminationReport:
    n_eval_docs: int
    n_eval_tokens: int
    docs_with_overlap: int
    docs_overlap_10pct: int
    docs_overlap_50pct: int
    token_containment: float
    max_doc_containment: float
    threshold: int
    examples: list[str]

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__


def ngram_containment(
    train_texts: Sequence[str], eval_texts: Sequence[str], n: int = 13, max_examples: int = 5
) -> ContaminationReport:
    """Fraction of each eval doc's n-grams that appear anywhere in the training set.

    The per-document *max* matters more than the mean: a single leaked benchmark
    item is a scandal even if corpus-level containment is 0.001%.
    """
    train: set[int] = set()
    for t in train_texts:
        train |= _hashes(t, n)
    docs_hit = 0
    docs_10 = 0
    docs_50 = 0
    total_grams = 0
    hit_grams = 0
    max_c = 0.0
    examples: list[str] = []
    for t in eval_texts:
        h = _hashes(t, n)
        if not h:
            continue
        total_grams += len(h)
        inter = len(h & train)
        hit_grams += inter
        c = inter / len(h)
        if c > 0:
            docs_hit += 1
            if c > max_c:
                max_c = c
            if len(examples) < max_examples:
                examples.append(t[:160])
        docs_10 += int(c >= 0.10)
        docs_50 += int(c >= 0.50)
    return ContaminationReport(
        n_eval_docs=len(eval_texts),
        n_eval_tokens=total_grams,
        docs_with_overlap=docs_hit,
        docs_overlap_10pct=docs_10,
        docs_overlap_50pct=docs_50,
        token_containment=hit_grams / total_grams if total_grams else 0.0,
        max_doc_containment=max_c,
        threshold=n,
        examples=examples,
    )


def minhash_leakage(
    train_texts: Sequence[str], eval_texts: Sequence[str], threshold: float = 0.5, num_perm: int = 64
) -> dict[str, Any]:
    """Nearest-neighbour Jaccard for each eval doc against a training MinHash index."""
    cfg = MinHashConfig(num_perm=num_perm, bands=8, rows=8)
    mh = MinHasher(cfg)
    from .lsh import band_keys

    train_sigs = []
    buckets: dict[int, list[int]] = {}
    for i, t in enumerate(train_texts):
        from .util import shingle_hashes

        sig = mh.signature(shingle_hashes(t, mode="word", word_n=8))
        train_sigs.append(sig)
        for k in band_keys(sig.reshape(1, -1), cfg.bands, cfg.rows)[0].tolist():
            buckets.setdefault(k, []).append(i)
    leaked = 0
    best: list[float] = []
    for t in eval_texts:
        from .util import shingle_hashes

        sig = mh.signature(shingle_hashes(t, mode="word", word_n=8))
        cands: set[int] = set()
        for k in band_keys(sig.reshape(1, -1), cfg.bands, cfg.rows)[0].tolist():
            cands.update(buckets.get(k, ()))
        j = max((mh.estimate(sig, train_sigs[i]) for i in cands), default=0.0)
        best.append(j)
        leaked += int(j >= threshold)
    return {
        "eval_docs": len(eval_texts),
        "leaked": leaked,
        "leak_rate": leaked / len(eval_texts) if eval_texts else 0.0,
        "max_jaccard": float(max(best)) if best else 0.0,
        "p95_jaccard": float(np.percentile(best, 95)) if best else 0.0,
        "threshold": threshold,
    }


def format_shift_audit(
    verifier: Callable[[dict[str, Any]], Any],
    traces: Sequence[dict[str, Any]],
    surface_transform: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, float]:
    """Pass-rate delta under a surface-only (semantics-preserving) transform."""
    base = sum(1 for t in traces if verifier(t).passed)
    shifted_traces = [surface_transform(dict(t)) for t in traces]
    shifted = sum(1 for t in shifted_traces if verifier(t).passed)
    n = len(traces)
    return {
        "n": n,
        "pass_rate_base": base / n if n else 0.0,
        "pass_rate_shifted": shifted / n if n else 0.0,
        "delta": (shifted - base) / n if n else 0.0,
        "verdict": "OK" if n and abs(shifted - base) / n <= 0.05 else "FORMAT_SENSITIVE",
    }


__all__ = ["ContaminationReport", "format_shift_audit", "minhash_leakage", "ngram_containment"]
