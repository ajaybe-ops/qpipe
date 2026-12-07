"""LLM-as-judge: rubric, position-swap, calibration (Cohen's kappa), bias audits.

The judge is a *measurement instrument*, not an oracle. It ships with:
  * a rubric that forbids style/length/confidence as evidence,
  * blind, order-swapped pairwise prompts on a calibration sample,
  * a threshold fitted on labelled data against an explicit FP:FN cost ratio,
  * kappa + bootstrap CI, position-bias and verbosity-bias diagnostics.

`MockJudge` reproduces the failure modes (position bias, verbosity bias, noise)
deterministically so the calibration code is exercised in CI without API spend.
The numbers it produces are a *simulation* and are labelled as such in results.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np

from .verifiers import features

RUBRIC_PROMPT = """You are a strict verifier for synthetic reasoning traces used to train a language model.
Score ONLY verifiable correctness and reasoning validity. Ignore length, confidence, politeness and style.
A long, confident, well-formatted answer that is wrong MUST score 0.
If an execution result or reference answer is supplied, it overrides your own reasoning.

Rubric (sum to 1.0):
- final_answer_correct (0.55): matches the reference / passes tests. If no reference, is it independently derivable?
- reasoning_valid (0.30): each step follows; no unjustified jumps; no circular reasoning.
- answer_consistent (0.15): the stated final answer follows from the reasoning shown.

Return JSON only: {"score": <0..1>, "verdict": "pass"|"fail", "issues": ["..."]}

PROBLEM:
{problem}

REFERENCE (may be empty):
{reference}

EXECUTION RESULT (may be empty):
{execution}

TRACE:
{cot}

FINAL ANSWER:
{answer}
"""


@dataclass
class JudgeVerdict:
    score: float
    verdict: bool
    issues: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    raw: str = ""


class Judge(Protocol):
    def score(self, trace: dict[str, Any], execution: str = "") -> JudgeVerdict: ...


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _log_len(trace: dict[str, Any]) -> float:
    n = len((trace.get("cot") or "") + (trace.get("answer") or ""))
    return math.log1p(max(n, 1))


class MockJudge:
    """Simulator of a rubric judge with controllable biases.

    Consumes the latent `quality` field that only exists in the synthetic corpus
    (in production, the judge's semantic understanding plays that role). Noise and
    biases are seeded so results are reproducible and the calibration code sees a
    realistic, imperfect signal.
    """

    def __init__(
        self,
        seed: int = 7,
        noise: float = 0.55,
        verbosity_bias: float = 0.45,
        position_bias: float = 0.35,
        base_rate: float = -0.2,
    ):
        self.seed = seed
        self.noise = noise
        self.verbosity_bias = verbosity_bias
        self.position_bias = position_bias
        self.base_rate = base_rate

    def _z(self, trace: dict[str, Any], order: int = 0, salt: int = 0) -> float:
        rng = random.Random(f"{self.seed}:{trace.get('trace_id')}:{salt}")
        f = features(trace)
        q = float(trace.get("quality", 0.5))
        length = _log_len(trace)
        z = (
            self.base_rate
            + 2.6 * (q - 0.5)
            + 0.55 * float(f.has_answer)
            + 0.35 * float(f.step_markers >= 2)
            - 0.9 * max(0.0, f.repetition - 0.2)
            + self.verbosity_bias * (length - 5.2)
            + self.position_bias * order
            + rng.gauss(0.0, self.noise)
        )
        return z

    def score(self, trace: dict[str, Any], execution: str = "") -> JudgeVerdict:
        z = self._z(trace, order=0, salt=0)
        # execution is authoritative when present (as the rubric says)
        if execution.startswith("FAIL"):
            z -= 2.5
        s = _sigmoid(z)
        tin = len((trace.get("cot") or "")) // 4 + 330
        tout = 40
        return JudgeVerdict(
            score=s,
            verdict=s >= 0.5,
            issues=[] if s >= 0.5 else ["low_verifier_score"],
            tokens_in=tin,
            tokens_out=tout,
            cost_usd=tin / 1e6 * 0.15 + tout / 1e6 * 0.60,
        )

    def compare(self, a: dict[str, Any], b: dict[str, Any], salt: int = 0) -> int:
        """Pairwise preference with first-position bias. +1 prefers a, -1 prefers b.

        The same pair is scored twice with order swapped during calibration; the
        consistent component is kept, the bias component measured.
        """
        sa = _sigmoid(self._z(a, order=+1, salt=salt))
        sb = _sigmoid(self._z(b, order=-1, salt=salt))
        return 1 if sa >= sb else -1


class OpenAIJudge:
    """Minimal OpenAI-compatible chat client. No SDK dependency, explicit costs."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        price_in_per_mtok: float = 0.15,
        price_out_per_mtok: float = 0.60,
        temperature: float = 0.0,
        max_retries: int = 3,
    ):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.price_in = price_in_per_mtok
        self.price_out = price_out_per_mtok
        self.temperature = temperature
        self.max_retries = max_retries

    def _prompt(self, trace: dict[str, Any], execution: str) -> str:
        return RUBRIC_PROMPT.format(
            problem=trace.get("problem", ""),
            reference=trace.get("expected", ""),
            execution=execution,
            cot=trace.get("cot", ""),
            answer=trace.get("answer", ""),
        )

    def score(self, trace: dict[str, Any], execution: str = "") -> JudgeVerdict:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set; use MockJudge for offline runs")
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": self._prompt(trace, execution)}],
        }
        data = json.dumps(body).encode()
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=data,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    payload = json.loads(resp.read().decode())
                text = payload["choices"][0]["message"]["content"]
                usage = payload.get("usage", {})
                tin = int(usage.get("prompt_tokens", len(self._prompt(trace, execution)) // 4))
                tout = int(usage.get("completion_tokens", max(1, len(text) // 4)))
                obj = json.loads(text)
                s = float(obj.get("score", 0.0))
                return JudgeVerdict(
                    score=max(0.0, min(1.0, s)),
                    verdict=str(obj.get("verdict", "pass" if s >= 0.5 else "fail")) == "pass",
                    issues=list(obj.get("issues") or []),
                    tokens_in=tin,
                    tokens_out=tout,
                    cost_usd=tin / 1e6 * self.price_in + tout / 1e6 * self.price_out,
                    raw=text,
                )
            except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError) as e:
                last = e
                time.sleep(min(2**attempt * 0.5, 8))
        raise RuntimeError(f"judge failed after {self.max_retries} attempts: {last}")


# ------------------------------------------------------------------ calibration


def cohen_kappa(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.size != yp.size or yt.size == 0:
        raise ValueError("label arrays must be non-empty and equal length")
    po = float(np.mean(yt == yp))
    p_t = float(np.mean(yt == 1))
    p_p = float(np.mean(yp == 1))
    pe = p_t * p_p + (1 - p_t) * (1 - p_p)
    return 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)


def bootstrap_kappa(
    y_true: Sequence[int], y_pred: Sequence[int], n_boot: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, yt.size, yt.size)
        try:
            vals.append(cohen_kappa(yt[idx], yp[idx]))
        except ValueError:
            continue
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(np.mean(vals)), float(lo), float(hi)


def choose_threshold(
    scores: Sequence[float], labels: Sequence[int], fp_cost: float = 5.0, fn_cost: float = 1.0
) -> tuple[float, dict[str, float]]:
    """Pick the threshold maximising utility = TP*v - FP*fp_cost - FN*fn_cost.

    v (value of a true positive) is normalised to fn_cost + fp_cost so that the
    default 5:1 ratio encodes "admitting a wrong trace costs 5x discarding a good
    one". This is the knob that connects verification to downstream training risk.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    best = (-1e18, 0.5, {})
    v = fp_cost + fn_cost
    for t in np.unique(np.r_[0.0, s, 1.0]):
        pred = (s >= t).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        u = tp * v - fp * fp_cost - fn * fn_cost
        if u > best[0]:
            prec = tp / (tp + fp) if tp + fp else 1.0
            rec = tp / (tp + fn) if tp + fn else 1.0
            best = (u, float(t), {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec})
    return best[1], best[2]


def position_bias(
    judge: MockJudge, pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]
) -> dict[str, float]:
    """Order-swap audit: agreement rate of the judge with itself under swap."""
    if not pairs:
        return {"n": 0, "consistency": float("nan"), "bias": float("nan")}
    consistent = 0
    diffs = []
    for a, b in pairs:
        p1 = judge.compare(a, b)
        p2 = judge.compare(b, a)
        consistent += int(p1 == -p2)
        diffs.append(abs(p1 + p2) / 2)
    return {
        "n": len(pairs),
        "consistency": consistent / len(pairs),
        "bias": float(np.mean(diffs)),
        "note": "consistency < 0.9 => blind order-swap + averaging required",
    }


def verbosity_bias(scores: Sequence[float], lengths: Sequence[int], labels: Sequence[int]) -> dict[str, float]:
    """Within-label correlation of score with log length: style leaking into score."""
    s = np.asarray(scores, dtype=np.float64)
    ln = np.log1p(np.asarray(lengths, dtype=np.float64))
    y = np.asarray(labels, dtype=np.float64)
    out: dict[str, float] = {}
    for lab in (0.0, 1.0):
        m = y == lab
        if m.sum() > 3 and np.std(s[m]) > 0 and np.std(ln[m]) > 0:
            out[f"pearson_len_score_label{int(lab)}"] = float(np.corrcoef(ln[m], s[m])[0, 1])
    # OLS score ~ 1 + log_len + label, report the log_len coefficient
    X = np.column_stack([np.ones_like(s), ln, y])
    beta, *_ = np.linalg.lstsq(X, s, rcond=None)
    out["ols_len_coef"] = float(beta[1])
    return out


def stratified_thresholds(
    scores: Sequence[float], lengths: Sequence[int], labels: Sequence[int], n_buckets: int = 3
) -> dict[str, Any]:
    """Length-stratified thresholds; used when the length mix shifts at serving time."""
    s = np.asarray(scores)
    ln = np.log1p(np.asarray(lengths, dtype=np.float64))
    y = np.asarray(labels)
    edges = np.quantile(ln, np.linspace(0, 1, n_buckets + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    out = []
    for i in range(n_buckets):
        m = (ln >= edges[i]) & (ln < edges[i + 1])
        if m.sum() < 10:
            continue
        t, stats = choose_threshold(s[m], y[m])
        out.append({"bucket": i, "n": int(m.sum()), "threshold": t, **stats})
    return {"buckets": out, "edges": [float(e) for e in edges[1:-1]]}


__all__ = [
    "Judge",
    "JudgeVerdict",
    "MockJudge",
    "OpenAIJudge",
    "RUBRIC_PROMPT",
    "bootstrap_kappa",
    "choose_threshold",
    "cohen_kappa",
    "position_bias",
    "stratified_thresholds",
    "verbosity_bias",
]
