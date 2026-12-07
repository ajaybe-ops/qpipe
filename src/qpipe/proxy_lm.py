"""A small, honest proxy language model for data-quality ablations.

Why not a transformer: this environment has no GPU and a 3M-token corpus. An
interpolated trigram LM is a *real* model with a real held-out cross-entropy, so
the direction and the scaling fit are measured rather than assumed. The magnitude
does not transfer to 7B transformers; the harness in experiments/run_ablation.py
is the same one a GPU run would use, with `--lm transformer` as the swap point.

Probabilities: P = 0.6*P3 + 0.3*P2 + 0.1*P1, add-0.1 smoothing on conditional
tables and add-0.5 on the unigram. Fixed weights keep all corpora comparable.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

UNK = "<unk>"
BOS = "<s>"


@dataclass
class LMFit:
    bits_per_token: float
    n_tokens: int
    vocab: int
    unk_rate: float
    per_token_bits: list[float] | None = None


class TrigramLM:
    def __init__(self, vocab_size: int = 3000):
        self.vocab_size = vocab_size
        self.vocab: dict[str, int] = {}
        self.uni: Counter[int] = Counter()
        self.bi: dict[int, int] = {}
        self.tri: dict[int, int] = {}
        self.bi_total: dict[int, int] = {}
        self.tri_total: dict[int, int] = {}
        self.n = 0

    def fit(self, tokens: list[str]) -> "TrigramLM":
        counts = Counter(tokens)
        self.vocab = {w: i for i, (w, _) in enumerate(counts.most_common(self.vocab_size))}
        v = len(self.vocab)
        ids = np.fromiter((self.vocab.get(w, v) for w in tokens), dtype=np.int32, count=len(tokens))
        unk = int(np.sum(ids == v))
        self.n = int(ids.size)
        for i in range(ids.size):
            w = int(ids[i])
            self.uni[w] += 1
            if i >= 1:
                w1 = int(ids[i - 1])
                k2 = w1 * (v + 1) + w
                self.bi[k2] = self.bi.get(k2, 0) + 1
                self.bi_total[w1] = self.bi_total.get(w1, 0) + 1
            if i >= 2:
                w0, w1 = int(ids[i - 2]), int(ids[i - 1])
                h = (w0 * 1000003 + w1) & 0x3FFFFF
                k3 = (h << 12) | w
                self.tri[k3] = self.tri.get(k3, 0) + 1
                self.tri_total[h] = self.tri_total.get(h, 0) + 1
        self.unk_rate = unk / max(1, self.n)
        return self

    def _p(self, w0: int, w1: int, w: int) -> float:
        v = len(self.vocab)
        vv = v + 1
        h = (w0 * 1000003 + w1) & 0x3FFFFF
        k3 = (h << 12) | w
        c3 = self.tri.get(k3, 0)
        t3 = self.tri_total.get(h, 0)
        p3 = (c3 + 0.1) / (t3 + 0.1 * vv) if t3 else 0.0
        k2 = w1 * vv + w
        c2 = self.bi.get(k2, 0)
        t2 = self.bi_total.get(w1, 0)
        p2 = (c2 + 0.1) / (t2 + 0.1 * vv) if t2 else 0.0
        p1 = (self.uni.get(w, 0) + 0.5) / (self.n + 0.5 * vv)
        return 0.6 * p3 + 0.3 * p2 + 0.1 * p1

    def evaluate(self, tokens: list[str], per_token: bool = False) -> LMFit:
        v = len(self.vocab)
        unk = 0
        bits: list[float] = []
        for i in range(2, len(tokens)):
            w = self.vocab.get(tokens[i], v)
            unk += int(w == v)
            w0 = self.vocab.get(tokens[i - 2], v)
            w1 = self.vocab.get(tokens[i - 1], v)
            p = max(self._p(w0, w1, w), 1e-12)
            bits.append(-math.log2(p))
        mean = float(np.mean(bits)) if bits else float("nan")
        return LMFit(
            bits_per_token=mean,
            n_tokens=len(bits),
            vocab=v,
            unk_rate=unk / max(1, len(bits)),
            per_token_bits=bits if per_token else None,
        )


__all__ = ["TrigramLM", "LMFit", "UNK", "BOS"]
