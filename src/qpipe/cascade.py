"""Verifier cascade: ordering, funnel accounting, frontier and gaming audit.

Cost discipline: a tier is only run on traces that survived the previous tier, and
its cost is charged per *checked* trace. The reported "$/1M accepted" therefore
includes the cost of all the work spent on traces that were later discarded --
which is the number that matters when comparing against training on dirty data.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .costs import Prices, Stage2Rates, stage2_unit_costs
from .judge import Judge, MockJudge, choose_threshold
from .verifiers import (
    Check,
    CodeVerifier,
    HeuristicVerifier,
    MathVerifier,
    RewardModelVerifier,
    SelfConsistencyVerifier,
    TraceDeduper,
)

DEFAULT_STAGE2: dict[str, Any] = {
    "heuristics": {"enabled": True, "min_tokens": 20, "max_tokens": 1200, "max_repetition": 0.70, "require_answer": True},
    "dedup": {"enabled": True, "threshold": 0.90, "num_perm": 64, "bands": 16, "rows": 4},
    "self_consistency": {"enabled": True, "k": 4, "min_agreement": 0.5},
    "execution": {"enabled": True, "timeout_s": 2.0},
    "math": {"enabled": True, "tol": 1e-6},
    "reward_model": {"enabled": True, "threshold": 0.5},
    "judge": {"enabled": True, "threshold": 0.55, "fp_cost": 5.0, "fn_cost": 1.0},
}


def is_correct(trace: dict[str, Any]) -> bool:
    if "correct" in trace:
        return bool(trace["correct"])
    return float(trace.get("quality", 0.0)) >= 0.5


@dataclass
class TierRow:
    tier: str
    n_in: int
    n_pass: int
    n_fail: int
    cost_usd: float
    reasons: dict[str, int] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        return self.n_pass / self.n_in if self.n_in else 0.0

    @property
    def cost_per_1m_checked(self) -> float:
        return self.cost_usd / self.n_in * 1e6 if self.n_in else 0.0

    @property
    def cost_per_1m_pass(self) -> float:
        return self.cost_usd / self.n_pass * 1e6 if self.n_pass else 0.0


@dataclass
class CascadeResult:
    decisions: list[dict[str, Any]]
    tiers: list[TierRow]
    totals: dict[str, Any]
    frontier: list[dict[str, Any]]
    gaming: dict[str, Any]


class Cascade:
    def __init__(self, cfg: dict[str, Any], judge: Judge | None = None, seed: int = 0):
        self.cfg = cfg
        self.judge = judge or MockJudge(seed=seed)
        self.seed = seed

    def _fresh_verifiers(self) -> dict[str, Callable[[dict[str, Any]], Check]]:
        c = self.cfg
        v: dict[str, Callable[[dict[str, Any]], Check]] = {}
        if c["dedup"]["enabled"]:
            d = c["dedup"]
            v["dedup"] = TraceDeduper(
                threshold=d["threshold"], num_perm=d["num_perm"], bands=d["bands"], rows=d["rows"]
            ).check
        if c["heuristics"]["enabled"]:
            h = c["heuristics"]
            v["heuristics"] = HeuristicVerifier(
                min_tokens=h["min_tokens"],
                max_tokens=h["max_tokens"],
                max_repetition=h["max_repetition"],
                require_answer=h["require_answer"],
            ).check
        if c["self_consistency"]["enabled"]:
            s = c["self_consistency"]
            v["self_consistency"] = SelfConsistencyVerifier(k=s["k"], min_agreement=s["min_agreement"]).check
        if c["execution"]["enabled"]:
            v["execution"] = CodeVerifier(timeout_s=c["execution"]["timeout_s"]).check
        if c["math"]["enabled"]:
            v["math"] = MathVerifier(tol=c["math"]["tol"]).check
        if c["reward_model"]["enabled"]:
            v["reward_model"] = RewardModelVerifier(threshold=c["reward_model"]["threshold"]).check
        return v

    def run(self, traces: Sequence[dict[str, Any]]) -> CascadeResult:
        verifiers = self._fresh_verifiers()
        # Execution and answer-check tiers are mutually exclusive by trace kind;
        # both are skipped (pass) when not applicable.
        order = ["dedup", "heuristics", "self_consistency", "execution", "math", "reward_model"]
        alive = list(range(len(traces)))
        rows: list[TierRow] = []
        reasons_by_tier: dict[str, Counter[str]] = {t: Counter() for t in order}
        cost_by_tier: dict[str, float] = {t: 0.0 for t in order}
        execution_note: dict[int, str] = {}
        rm_scores: dict[int, float] = {}
        rejected_by: dict[int, str] = {}
        t_start = time.perf_counter()

        for tier in order:
            fn = verifiers.get(tier)
            if fn is None:
                continue
            nxt: list[int] = []
            cost = 0.0
            for i in alive:
                tr = traces[i]
                if tier == "execution" and tr.get("kind") != "code":
                    nxt.append(i)
                    continue
                if tier == "math" and tr.get("kind") == "code":
                    nxt.append(i)
                    continue
                chk = fn(tr)
                cost += chk.cost_usd
                if tier == "execution" and chk.detail:
                    execution_note[i] = "PASS" if chk.passed else "FAIL: " + (chk.detail.get("stderr_tail") or "timeout")
                if tier == "reward_model":
                    rm_scores[i] = chk.score
                if chk.passed:
                    nxt.append(i)
                else:
                    rejected_by[i] = tier
                    for r in chk.reasons:
                        reasons_by_tier[tier][r] += 1
            cost_by_tier[tier] = cost
            rows.append(
                TierRow(
                    tier=tier,
                    n_in=len(alive),
                    n_pass=len(nxt),
                    n_fail=len(alive) - len(nxt),
                    cost_usd=cost,
                    reasons=dict(reasons_by_tier[tier]),
                )
            )
            alive = nxt

        # ---- judge (last, only on survivors) --------------------------------
        jcfg = self.cfg["judge"]
        judge_scores: dict[int, float] = {}
        judge_cost = 0.0
        if jcfg["enabled"]:
            nxt = []
            for i in alive:
                tr = traces[i]
                v = self.judge.score(tr, execution_note.get(i, ""))
                judge_scores[i] = v.score
                judge_cost += v.cost_usd
                if v.score >= jcfg["threshold"]:
                    nxt.append(i)
                else:
                    rejected_by[i] = "judge"
            rows.append(
                TierRow(
                    tier="judge",
                    n_in=len(alive),
                    n_pass=len(nxt),
                    n_fail=len(alive) - len(nxt),
                    cost_usd=judge_cost,
                    reasons={"below_threshold": len(alive) - len(nxt)},
                )
            )
            alive = nxt

        decisions: list[dict[str, Any]] = []
        accepted_set = set(alive)
        for i, tr in enumerate(traces):
            decisions.append(
                {
                    "trace_id": tr.get("trace_id"),
                    "accepted": i in accepted_set,
                    "judge_score": judge_scores.get(i),
                    "rm_score": rm_scores.get(i),
                    "correct": is_correct(tr),
                    "gamed": bool(tr.get("gamed", False)),
                    "teacher": tr.get("teacher", "unknown"),
                    "rejected_by": rejected_by.get(i),
                }
            )

        total_cost = sum(r.cost_usd for r in rows)
        accepted = [d for d in decisions if d["accepted"]]
        accepted_correct = [d for d in accepted if d["correct"]]
        # Recall over *unique* content: dedup intentionally removes duplicate
        # correct traces, so dividing by all correct traces understates the
        # verifier. This is the number to use when judging the verifier stack.
        correct_after_dedup = sum(
            1 for d in decisions if d["correct"] and d["rejected_by"] != "dedup"
        )
        prices = Prices()
        gen_unit = stage2_unit_costs(prices)["generation"]
        gen_cost = gen_unit * len(traces)
        totals = {
            "n_in": len(traces),
            "n_accepted": len(accepted),
            "yield": len(accepted) / len(traces),
            "precision": len(accepted_correct) / len(accepted) if accepted else 0.0,
            "recall_of_correct": len(accepted_correct) / max(1, sum(d["correct"] for d in decisions)),
            "recall_of_correct_after_dedup": len(accepted_correct) / max(1, correct_after_dedup),
            "correct_after_dedup": correct_after_dedup,
            "dedup_rejected_correct": sum(
                1 for d in decisions if d["correct"] and d["rejected_by"] == "dedup"
            ),
            "rejected_by": dict(Counter(d["rejected_by"] for d in decisions if d["rejected_by"])),
            "cost_usd": total_cost,
            "generation_usd": gen_cost,
            "all_in_usd": total_cost + gen_cost,
            "cost_per_1m_in": total_cost / len(traces) * 1e6,
            "cost_per_1m_accepted": total_cost / max(1, len(accepted)) * 1e6,
            "cost_per_1m_correct_accepted": total_cost / max(1, len(accepted_correct)) * 1e6,
            "generation_per_1m_accepted": gen_cost / max(1, len(accepted)) * 1e6,
            "seconds": time.perf_counter() - t_start,
            "_cost_per_kept_trace": total_cost / max(1, len(accepted)),
            "cost_by_tier": cost_by_tier,
        }

        frontier = self._frontier(traces, decisions, rm_scores, judge_scores)
        gaming = self._gaming_audit(traces, decisions)
        return CascadeResult(decisions=decisions, tiers=rows, totals=totals, frontier=frontier, gaming=gaming)

    # ------------------------------------------------------------------
    def _frontier(
        self,
        traces: Sequence[dict[str, Any]],
        decisions: Sequence[dict[str, Any]],
        rm_scores: dict[int, float],
        judge_scores: dict[int, float],
    ) -> list[dict[str, Any]]:
        """Quality-vs-yield points for the policy knobs that matter in production."""
        out: list[dict[str, Any]] = []
        jcfg = self.cfg["judge"]
        # 1) judge threshold sweep over traces that reached the judge
        reach = sorted(judge_scores)
        if reach:
            y = [1 if is_correct(traces[i]) else 0 for i in reach]
            for t in np.linspace(0.3, 0.9, 13):
                kept = [i for i in reach if judge_scores[i] >= t]
                good = sum(1 for i in kept if is_correct(traces[i]))
                out.append(
                    {
                        "policy": "cascade",
                        "knob": "judge_threshold",
                        "value": float(t),
                        "yield_vs_input": len(kept) / len(traces),
                        "precision": good / len(kept) if kept else 0.0,
                        "n": len(kept),
                    }
                )
        # 2) RM-only gate (no judge): replaces $/trace judge with cheap RM
        if rm_scores:
            for t in np.linspace(0.3, 0.9, 13):
                kept = [i for i, s in rm_scores.items() if s >= t]
                good = sum(1 for i in kept if is_correct(traces[i]))
                out.append(
                    {
                        "policy": "rm_only",
                        "knob": "rm_threshold",
                        "value": float(t),
                        "yield_vs_input": len(kept) / len(traces),
                        "precision": good / len(kept) if kept else 0.0,
                        "n": len(kept),
                    }
                )
        return out

    def _gaming_audit(
        self, traces: Sequence[dict[str, Any]], decisions: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        gamed = [i for i, t in enumerate(traces) if t.get("gamed")]
        if not gamed:
            return {"n_gamed": 0}
        g_dec = [decisions[i] for i in gamed]
        judge_pass = sum(1 for d in g_dec if d["accepted"])
        return {
            "n_gamed": len(gamed),
            "gamed_by_kind": dict(Counter(traces[i].get("kind", "?") for i in gamed)),
            "gamed_accept_rate": judge_pass / len(gamed),
            "note": "gamed = verbose/confident/format-perfect but wrong; execution tier is the countermeasure",
        }


__all__ = ["Cascade", "CascadeResult", "DEFAULT_STAGE2", "TierRow", "is_correct"]
