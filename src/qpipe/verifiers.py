"""Stage 2 verifier stack (tiers 0-4). Each tier is independent and testable.

Contract for every verifier:
    check(trace) -> Check(passed: bool, score: float in [0,1], reasons: list[str],
                          cost_usd: float, detail: dict)

Tier order is a cost/recall optimisation, not a quality ranking: cheap checks that
can *prove* failure run first, and execution-based checks deliberately run before
the LLM judge so that confident-but-wrong traces cannot buy their way past a
rubric. See QPIPE design note "judge must never see what a unit test can decide".
"""
from __future__ import annotations

import ast
import hashlib
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .minhash import MinHashConfig, MinHasher
from .util import shingle_hashes, stable32, tokenize


@dataclass
class Check:
    passed: bool
    score: float
    reasons: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------- answers

_ANSWER_PATTERNS = [
    re.compile(r"\\boxed\{([^{}]+)\}"),
    re.compile(r"(?:final\s+answer|answer)\s*(?:is|:)\s*[:\s]*([^\n]+)", re.I),
    re.compile(r"####\s*([^\n]+)"),
]
_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")
_REFUSALS = (
    "as an ai language model",
    "i cannot help",
    "i can't help with that",
    "i'm sorry, but i can't",
)


def extract_answer(text: str) -> str | None:
    for pat in _ANSWER_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).strip().rstrip(".,;:")
    lines = [ln.strip() for ln in text.strip().split("\n") if ln.strip()]
    if lines:
        nums = _NUM_RE.findall(lines[-1])
        if len(nums) == 1:
            return nums[0].rstrip(".,;:")
    return None


def normalize_answer(s: str | None) -> str:
    if s is None:
        return ""
    s = s.strip().strip("$")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace(" ", "")
    s = s.replace("$", "").rstrip(".")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s.lower()


def _as_number(s: str) -> float | None:
    try:
        if "/" in s and s.count("/") == 1:
            a, b = s.split("/")
            return float(Fraction(int(a), int(b)))
        return float(s.replace(",", ""))
    except Exception:
        return None


def answers_match(a: str | None, b: str | None, tol: float = 1e-6) -> bool:
    na, nb = normalize_answer(a), normalize_answer(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    xa, xb = _as_number(na), _as_number(nb)
    if xa is not None and xb is not None:
        return math.isclose(xa, xb, rel_tol=tol, abs_tol=tol)
    # sets / tuples: order-insensitive comparison
    for open_c, close_c in (("{", "}"), ("(", ")")):
        if na.startswith(open_c) and nb.startswith(open_c):
            sa = {normalize_answer(x) for x in na.strip("{}() ").split(",")}
            sb = {normalize_answer(x) for x in nb.strip("{}() ").split(",")}
            return sa == sb
    return False


# ------------------------------------------------------------------ heuristics

@dataclass
class TraceFeatures:
    n_chars: int
    n_tokens: int
    has_answer: bool
    answer: str | None
    truncated: bool
    repetition: float
    refusal: bool
    balanced_latex: bool
    step_markers: int
    has_code: bool = False


def features(trace: dict[str, Any]) -> TraceFeatures:
    text = (trace.get("cot") or "") + "\n" + (trace.get("answer") or "")
    toks = tokenize(text)
    trigrams = [tuple(toks[i : i + 3]) for i in range(max(0, len(toks) - 2))]
    rep = 0.0
    if trigrams:
        rep = 1.0 - len(set(trigrams)) / len(trigrams)
    ans = trace.get("answer") or extract_answer(text)
    stripped = text.rstrip()
    # Only an explicit ellipsis marks truncation. A complete trace may end in a
    # number ("Answer: 42") or a code fence; the old punctuation test rejected
    # every such trace, which silently zeroed the whole cascade.
    truncated = stripped.endswith("...") or stripped.endswith("…")
    latex_ok = text.count("$") % 2 == 0 and text.count("{") == text.count("}")
    steps = len(re.findall(r"(?m)^\s*(?:step\s*\d+|\d+[.)])\s", text, re.I))
    return TraceFeatures(
        n_chars=len(text),
        n_tokens=len(toks),
        has_answer=bool(ans),
        answer=ans,
        truncated=truncated,
        repetition=rep,
        refusal=any(p in text.lower() for p in _REFUSALS),
        balanced_latex=latex_ok,
        step_markers=steps,
        has_code=bool(trace.get("code")),
    )


class HeuristicVerifier:
    """Tier 0: free structural checks. High recall for garbage, low precision."""

    def __init__(
        self,
        min_tokens: int = 20,
        max_tokens: int = 1200,
        max_repetition: float = 0.35,
        require_answer: bool = True,
        require_steps: bool = False,
        cost_usd: float = 2e-7,
    ):
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.max_repetition = max_repetition
        self.require_answer = require_answer
        self.require_steps = require_steps
        self.cost_usd = cost_usd

    def check(self, trace: dict[str, Any]) -> Check:
        f = features(trace)
        reasons: list[str] = []
        if f.n_tokens < self.min_tokens:
            reasons.append("too_short")
        if f.n_tokens > self.max_tokens:
            reasons.append("too_long")
        if self.require_answer and not (f.has_answer or f.has_code):
            reasons.append("no_extractable_answer")
        if f.truncated:
            reasons.append("truncated")
        if f.repetition > self.max_repetition:
            reasons.append("degenerate_repetition")
        if f.refusal:
            reasons.append("refusal")
        if not f.balanced_latex:
            reasons.append("unbalanced_latex")
        if self.require_steps and f.step_markers == 0:
            reasons.append("no_reasoning_steps")
        # confidence score is used for ranking/monitoring only, not the decision
        score = 1.0 - min(1.0, 0.18 * len(reasons))
        return Check(
            passed=not reasons,
            score=score,
            reasons=reasons,
            cost_usd=self.cost_usd,
            detail={"features": f.__dict__},
        )


class SelfConsistencyVerifier:
    """Tier 1: k-sample agreement. Uses samples already paid for by the teacher."""

    def __init__(self, k: int = 4, min_agreement: float = 0.5, cost_usd: float = 0.0):
        self.k = k
        self.min_agreement = min_agreement
        self.cost_usd = cost_usd

    def check(self, trace: dict[str, Any]) -> Check:
        samples = trace.get("samples") or []
        if not samples:
            return Check(True, 0.5, ["no_samples"], self.cost_usd)
        answers = [normalize_answer(extract_answer(s) or s) for s in samples[: self.k]]
        answers = [a for a in answers if a]
        if not answers:
            return Check(False, 0.0, ["samples_unparseable"], self.cost_usd)
        counts: dict[str, int] = {}
        for a in answers:
            counts[a] = counts.get(a, 0) + 1
        maj, n = max(counts.items(), key=lambda kv: kv[1])
        agree = n / len(answers)
        own = normalize_answer(trace.get("answer"))
        ok = agree >= self.min_agreement and own == maj
        reasons = [] if ok else ["answer_disagrees_with_majority" if own != maj else "low_sample_agreement"]
        return Check(ok, agree, reasons, self.cost_usd, {"majority": maj, "agreement": agree})


class MathVerifier:
    """Tier 2: symbolic/numeric answer check against an authoritative solution.

    In this demo the reference answer is produced by the problem generator, which
    stands in for a CAS/unit-test oracle. It is *not* the teacher's answer, so the
    check is independent of the model being filtered.
    """

    def __init__(self, tol: float = 1e-6, cost_usd: float = 1e-6):
        self.tol = tol
        self.cost_usd = cost_usd

    def check(self, trace: dict[str, Any]) -> Check:
        own = trace.get("answer") or extract_answer(trace.get("cot", ""))
        ref = trace.get("expected")
        if ref is None:
            return Check(True, 0.5, ["no_reference"], self.cost_usd)
        ok = answers_match(own, str(ref), tol=self.tol)
        return Check(
            ok,
            1.0 if ok else 0.0,
            [] if ok else ["answer_mismatch"],
            self.cost_usd,
            {"answer": own, "reference": ref},
        )


_BANNED_IMPORTS = {
    "os", "sys", "subprocess", "socket", "ctypes", "shutil", "pathlib",
    "multiprocessing", "threading", "signal", "importlib", "builtins",
}
_BANNED_NAMES = {"eval", "exec", "compile", "open", "__import__", "input", "globals", "locals"}


def ast_is_safe(code: str) -> tuple[bool, list[str]]:
    """Static screen. NOT a security boundary; the real sandbox is a VM/microVM."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, [f"syntax_error:{e.msg}"]
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [f"import:{a.name}" for a in node.names if a.name.split(".")[0] in _BANNED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _BANNED_IMPORTS:
                bad.append(f"import:{node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _BANNED_NAMES:
            bad.append(f"call:{node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            bad.append(f"dunder:{node.attr}")
    return not bad, bad


class CodeVerifier:
    """Tier 2b: execute candidate code against held-out unit tests.

    Local backend = subprocess with a timeout and isolated mode. This is adequate
    for trusted synthetic code and NOT for adversarial user code. Production uses
    a gVisor/Firecracker pool with no network, read-only FS and 2 vCPU / 512 MB.
    """

    def __init__(self, timeout_s: float = 2.0, cost_usd: float = 2.4e-5, max_tests: int = 8):
        self.timeout_s = timeout_s
        self.cost_usd = cost_usd
        self.max_tests = max_tests

    def check(self, trace: dict[str, Any]) -> Check:
        code = trace.get("code") or ""
        tests = list(trace.get("tests") or [])[: self.max_tests]
        if not code or not tests:
            return Check(True, 0.5, ["no_executable_payload"], 0.0)
        ok, why = ast_is_safe(code)
        if not ok:
            return Check(False, 0.0, ["unsafe_code", *why], 0.0)
        passed, detail = self._run(code, tests)
        return Check(passed, 1.0 if passed else 0.0, [] if passed else ["tests_failed"], self.cost_usd, detail)

    def _run(self, code: str, tests: Sequence[str]) -> tuple[bool, dict[str, Any]]:
        program = code + "\n\n" + "\n".join(tests) + "\nprint('__QPIPE_PASS__')\n"
        with tempfile.TemporaryDirectory(prefix="qpipe_exec_") as td:
            p = Path(td) / "candidate.py"
            p.write_text(program, encoding="utf-8")
            t0 = time.perf_counter()
            try:
                r = subprocess.run(
                    [sys.executable, "-I", "-S", str(p)],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    env={"PYTHONHASHSEED": "0", "PATH": ""},
                )
                dt = time.perf_counter() - t0
                ok = r.returncode == 0 and "__QPIPE_PASS__" in r.stdout
                return ok, {
                    "returncode": r.returncode,
                    "seconds": round(dt, 4),
                    "stderr_tail": (r.stderr or "")[-400:],
                }
            except subprocess.TimeoutExpired:
                return False, {"timeout": True, "seconds": self.timeout_s}


class RewardModelVerifier:
    """Tier 3: a learned scalar verifier (stand-in for a trained RM).

    The shipped model is a deterministic feature model: it is a *placeholder with
    the right interface and cost profile*. Swap in a real RM behind the same
    `check()` contract; calibration and thresholding do not change.
    """

    def __init__(self, threshold: float = 0.55, cost_usd: float = 1.5e-4):
        self.threshold = threshold
        self.cost_usd = cost_usd

    def score(self, trace: dict[str, Any]) -> float:
        f = features(trace)
        s = 0.0
        s += 0.35 * min(1.0, f.n_tokens / 220)
        s += 0.20 * float(f.has_answer)
        s += 0.15 * float(f.step_markers >= 2)
        s += 0.15 * (1.0 - min(1.0, f.repetition * 3))
        s += 0.15 * float(f.balanced_latex)
        return max(0.0, min(1.0, s))

    def check(self, trace: dict[str, Any]) -> Check:
        s = self.score(trace)
        return Check(s >= self.threshold, s, [] if s >= self.threshold else ["rm_low_score"], self.cost_usd)


class TraceDeduper:
    """Near-duplicate trace filter (MinHash, 64 perms, greedy against seen reps).

    Cheap enough to run before the judge: repeated traces are pure waste and also
    a reward-hacking vector (the same high-scoring trace submitted N times).
    """

    def __init__(
        self,
        threshold: float = 0.9,
        num_perm: int = 64,
        bands: int = 16,
        rows: int = 4,
        numeric_jaccard_min: float = 0.34,
        numeric_min_tokens: int = 2,
    ):
        self.threshold = threshold
        self.cfg = MinHashConfig(num_perm=num_perm, bands=bands, rows=rows)
        self.hasher = MinHasher(self.cfg)
        self.sigs: list[np.ndarray] = []
        self.nums: list[set[str]] = []
        self.answers: list[str] = []
        self.codes: list[str] = []
        self.buckets: dict[int, list[int]] = {}
        self.numeric_jaccard_min = numeric_jaccard_min
        self.numeric_min_tokens = numeric_min_tokens
        self.cost_usd = 4e-7

    @staticmethod
    def _numbers(text: str) -> set[str]:
        return set(re.findall(r"\d+(?:\.\d+)?", text))

    def _numeric_conflict(self, a: set[str], b: set[str]) -> bool:
        """Same wording with different numbers is a different problem.

        Math traces share almost all of their surface form; without this guard,
        8-gram dedup merges distinct word problems that differ only in operands.
        """
        if len(a) < self.numeric_min_tokens or len(b) < self.numeric_min_tokens:
            return False
        union = len(a | b)
        return bool(union) and len(a & b) / union < self.numeric_jaccard_min

    def check(self, trace: dict[str, Any]) -> Check:
        from .lsh import band_keys

        text = (trace.get("problem") or "") + "\n" + (trace.get("cot") or "")
        sh = shingle_hashes(text, mode="word", word_n=8, char_n=5)
        sig = self.hasher.signature(sh)
        nums = self._numbers(text)
        answer = normalize_answer(trace.get("answer"))
        code = trace.get("code") or ""
        keys = band_keys(sig.reshape(1, -1), self.cfg.bands, self.cfg.rows)[0]
        cands: set[int] = set()
        for k in keys.tolist():
            cands.update(self.buckets.get(k, ()))
        for j in cands:
            if self.hasher.estimate(sig, self.sigs[j]) < self.threshold:
                continue
            # Semantic guards. Surface similarity is not duplicate identity:
            # two math problems that differ only in operands are different data,
            # and a correct and a broken implementation of the same task are not
            # interchangeable. Keep the pair only if the answers/code agree too.
            if answer and self.answers[j] and answer != self.answers[j]:
                continue
            if code and self.codes[j] and code != self.codes[j]:
                continue
            if self._numeric_conflict(nums, self.nums[j]):
                continue
            return Check(False, 0.0, ["near_duplicate_trace"], self.cost_usd, {"dup_of": j})
        idx = len(self.sigs)
        self.sigs.append(sig)
        self.nums.append(nums)
        self.answers.append(answer)
        self.codes.append(code)
        for k in keys.tolist():
            self.buckets.setdefault(k, []).append(idx)
        return Check(True, 1.0, [], self.cost_usd)


__all__ = [
    "Check",
    "CodeVerifier",
    "HeuristicVerifier",
    "MathVerifier",
    "RewardModelVerifier",
    "SelfConsistencyVerifier",
    "TraceDeduper",
    "TraceFeatures",
    "answers_match",
    "ast_is_safe",
    "extract_answer",
    "features",
    "normalize_answer",
]
