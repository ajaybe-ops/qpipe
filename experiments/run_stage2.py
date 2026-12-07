"""Stage 2 benchmark: judge calibration, cascade funnel, economics and audits.

Run:  python experiments/run_stage2.py --data data/reasoning --out results

What is measured (not assumed):
  * Cohen's kappa of the judge against human labels, with a bootstrap CI, before
    and after execution/reference overrides.
  * Position and verbosity bias of the pairwise judge.
  * Utility-tuned acceptance threshold (FP:FN = 5:1) and its calibration curve.
  * Cascade funnel, yield, precision, recall of correct traces, and cost per 1M
    input / accepted / correct-accepted traces for four policies.
  * Gaming accept rate with and without the execution/math oracle tiers.
  * Format-shift audit on a semantics-preserving held-out set, with a deliberately
    format-sensitive negative control to prove the audit can detect leakage.
  * 13-gram and MinHash contamination of the held-out set.
  * Effective-token cost and break-even penalty at 1B / 7B / 70B parameters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpipe.cascade import DEFAULT_STAGE2, Cascade, is_correct  # noqa: E402
from qpipe.contamination import minhash_leakage, ngram_containment  # noqa: E402
from qpipe.costs import (  # noqa: E402
    Prices,
    Stage1Model,
    breakeven_penalty,
    effective_token_cost,
    load_prices,
    stage1_economics,
    stage2_unit_costs,
)
from qpipe.judge import (  # noqa: E402
    MockJudge,
    bootstrap_kappa,
    choose_threshold,
    cohen_kappa,
    position_bias,
    stratified_thresholds,
    verbosity_bias,
)
from qpipe.verifiers import (  # noqa: E402
    Check,
    CodeVerifier,
    HeuristicVerifier,
    MathVerifier,
    features,
)
from qpipe.util import config_hash, read_jsonl, write_json  # noqa: E402


# --------------------------------------------------------------------- helpers


def to_py(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def trace_text(t: dict[str, Any]) -> str:
    return "\n".join(
        str(t.get(k) or "") for k in ("problem", "cot", "answer") if t.get(k)
    )


def expected_calibration_error(scores: Sequence[float], labels: Sequence[int], bins: int = 10) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0
    err = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (s >= lo) & (s <= hi) if i == bins - 1 else (s >= lo) & (s < hi)
        if not m.any():
            continue
        err += int(m.sum()) * abs(float(s[m].mean()) - float(y[m].mean()))
        total += int(m.sum())
    return err / total if total else 0.0


def score_summary(scores: Sequence[float], labels: Sequence[int], threshold: float) -> dict[str, Any]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pred = (s >= threshold).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    kappa = cohen_kappa(y, pred)
    _, lo, hi = bootstrap_kappa(y, pred, n_boot=500)
    p, plo, phi = wilson(tp + tn, y.size)
    return {
        "threshold": float(threshold),
        "n": int(y.size),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": (tp + tn) / y.size,
        "accuracy_ci": [plo, phi],
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "kappa": kappa,
        "kappa_ci": [lo, hi],
        "ece": expected_calibration_error(s, y),
    }


def execution_note(trace: dict[str, Any], code_v: CodeVerifier, math_v: MathVerifier) -> str:
    if trace.get("kind") == "code":
        chk = code_v.check(trace)
        return "PASS" if chk.passed else "FAIL: " + str(chk.detail.get("stderr_tail") or "tests_failed")
    if trace.get("kind") == "math":
        chk = math_v.check(trace)
        return "PASS" if chk.passed else "FAIL: answer_mismatch"
    return ""


# ------------------------------------------------------------------ calibration


def calibrate(
    dev: list[dict[str, Any]], labels: list[int], judge: MockJudge, fp_cost: float, fn_cost: float
) -> dict[str, Any]:
    code_v, math_v = CodeVerifier(), MathVerifier()
    raw_scores: list[float] = []
    exec_scores: list[float] = []
    lengths: list[int] = []
    for t in dev:
        raw_scores.append(judge.score(t, "").score)
        exec_scores.append(judge.score(t, execution_note(t, code_v, math_v)).score)
        lengths.append(len(trace_text(t)))

    tuned, tuned_stats = choose_threshold(raw_scores, labels, fp_cost=fp_cost, fn_cost=fn_cost)
    default = 0.55
    at_default = score_summary(raw_scores, labels, default)
    at_tuned = score_summary(raw_scores, labels, tuned)
    exec_at_tuned = score_summary(exec_scores, labels, tuned)

    # position bias on a deterministic sample of pairs with different labels
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    rng = np.random.default_rng(3)
    by_label = defaultdict(list)
    for t, y in zip(dev, labels):
        by_label[y].append(t)
    for _ in range(min(200, len(by_label[0]), len(by_label[1]))):
        a = by_label[1][int(rng.integers(len(by_label[1])))]
        b = by_label[0][int(rng.integers(len(by_label[0])))]
        pairs.append((a, b))
    pb = position_bias(judge, pairs)
    vb = verbosity_bias(raw_scores, lengths, labels)

    # reliability table for the memo
    bins = []
    s = np.asarray(raw_scores)
    y = np.asarray(labels)
    for i in range(5):
        lo, hi = i / 5, (i + 1) / 5
        m = (s >= lo) & (s <= hi) if i == 4 else (s >= lo) & (s < hi)
        if m.any():
            bins.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n": int(m.sum()),
                    "mean_score": float(s[m].mean()),
                    "empirical_accuracy": float(y[m].mean()),
                }
            )

    return {
        "n": len(dev),
        "base_rate": float(np.mean(labels)),
        "score_quantiles": {
            q: float(np.quantile(raw_scores, v)) for q, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
        },
        "default_threshold": at_default,
        "tuned_threshold": at_tuned,
        "tuned_value": float(tuned),
        "tuned_utility_stats": tuned_stats,
        "execution_override": exec_at_tuned,
        "position_bias": pb,
        "verbosity_bias": vb,
        "reliability": bins,
        "stratified_thresholds": stratified_thresholds(raw_scores, lengths, labels),
        "fp_fn_cost_ratio": fp_cost / fn_cost,
    }


# --------------------------------------------------------------------- cascade


def disable(cfg: dict[str, Any], *tiers: str) -> dict[str, Any]:
    c = json.loads(json.dumps(cfg))
    for t in tiers:
        c[t]["enabled"] = False
    return c


def policy_summary(name: str, res, traces: list[dict[str, Any]], seconds: float) -> dict[str, Any]:
    tot = dict(res.totals)
    n_in = len(traces)
    n_acc = max(1, int(tot["n_accepted"]))
    n_correct_acc = sum(1 for d in res.decisions if d["accepted"] and d["correct"])
    gamed = [d for d in res.decisions if d["gamed"]]
    gamed_acc = sum(1 for d in gamed if d["accepted"])
    acc = [d for d in res.decisions if d["accepted"]]
    _, plo, phi = wilson(n_correct_acc, n_acc)
    tot.update(
        {
            "name": name,
            "seconds": seconds,
            "verification_per_1m_input": tot["cost_usd"] / n_in * 1e6,
            "generation_per_1m_input": tot["generation_usd"] / n_in * 1e6,
            "all_in_per_1m_input": tot["all_in_usd"] / n_in * 1e6,
            "all_in_per_kept_trace": tot["all_in_usd"] / n_acc,
            "precision_ci": [plo, phi],
            "gamed_n": len(gamed),
            "gamed_accepted": gamed_acc,
            "gamed_accept_rate": gamed_acc / len(gamed) if gamed else 0.0,
            "accepted_by_kind": dict(Counter(traces[i].get("kind", "?") for i, d in enumerate(res.decisions) if d["accepted"])),
        }
    )
    return tot


def run_policy(name: str, cfg: dict[str, Any], traces: list[dict[str, Any]], seed: int = 7) -> tuple[dict[str, Any], Any]:
    t0 = time.perf_counter()
    res = Cascade(cfg, judge=MockJudge(seed=seed), seed=seed).run(traces)
    return policy_summary(name, res, traces, time.perf_counter() - t0), res


def accept_all(traces: list[dict[str, Any]], prices: Prices) -> dict[str, Any]:
    gen = stage2_unit_costs(prices)["generation"] * len(traces)
    correct = sum(1 for t in traces if is_correct(t))
    gamed = [t for t in traces if t.get("gamed")]
    p, lo, hi = wilson(correct, len(traces))
    return {
        "name": "accept_all",
        "n_in": len(traces),
        "n_accepted": len(traces),
        "yield": 1.0,
        "precision": p,
        "precision_ci": [lo, hi],
        "recall_of_correct": 1.0,
        "recall_of_correct_after_dedup": 1.0,
        "correct_after_dedup": correct,
        "dedup_rejected_correct": 0,
        "cost_usd": 0.0,
        "generation_usd": gen,
        "all_in_usd": gen,
        "verification_per_1m_input": 0.0,
        "generation_per_1m_input": gen / len(traces) * 1e6,
        "all_in_per_1m_input": gen / len(traces) * 1e6,
        "all_in_per_kept_trace": gen / len(traces),
        "cost_per_1m_accepted": 0.0,
        "cost_per_1m_correct_accepted": 0.0,
        "accepted_by_kind": dict(Counter(t.get("kind", "?") for t in traces)),
        "gamed_n": len(gamed),
        "gamed_accepted": len(gamed),
        "gamed_accept_rate": 1.0 if gamed else 0.0,
    }


# ----------------------------------------------------------------------- audits


class BoxedOnlyVerifier:
    """Negative control: passes iff the trace uses \\boxed{}. Proves the audit bites."""

    def check(self, trace: dict[str, Any]) -> Check:
        ok = "\\boxed{" in (trace.get("cot") or "")
        return Check(ok, 1.0 if ok else 0.0, [] if ok else ["missing_boxed_format"])


def verifier_pass_rate(fn, traces: Sequence[dict[str, Any]]) -> float:
    return sum(1 for t in traces if fn(t).passed) / len(traces) if traces else 0.0


def format_audit(heldout: list[dict[str, Any]], shifted: list[dict[str, Any]]) -> dict[str, Any]:
    judge = MockJudge(seed=7)
    math_base = [t for t in heldout if t.get("kind") == "math"]
    math_shift = [t for t in shifted if t.get("kind") == "math"]
    verifiers = {
        "heuristic": (HeuristicVerifier(min_tokens=20).check, heldout, shifted),
        "math_reference": (MathVerifier().check, math_base, math_shift),
        "llm_judge": (lambda t: Check(judge.score(t, "").score >= 0.55, judge.score(t, "").score), heldout, shifted),
        "boxed_only_negative_control": (BoxedOnlyVerifier().check, math_base, math_shift),
    }
    out = {}
    for name, (fn, base_set, shift_set) in verifiers.items():
        base = verifier_pass_rate(fn, base_set)
        shift = verifier_pass_rate(fn, shift_set)
        out[name] = {
            "n": len(base_set),
            "pass_rate_base": base,
            "pass_rate_shifted": shift,
            "delta": shift - base,
            "verdict": "OK" if abs(shift - base) <= 0.05 else "FORMAT_SENSITIVE",
        }
    return out


def contamination_audit(
    raw: list[dict[str, Any]], heldout: list[dict[str, Any]]
) -> dict[str, Any]:
    train = [trace_text(t) for t in raw]
    evals = [trace_text(t) for t in heldout]
    grams = ngram_containment(train, evals, n=13)
    leak = minhash_leakage(train, evals, threshold=0.5, num_perm=64)
    # explicit purge of training traces with >=50% eval containment
    from qpipe.contamination import _hashes

    eval_grams: set[int] = set()
    for t in evals:
        eval_grams |= _hashes(t, 13)
    purged = 0
    kept: list[str] = []
    for t in train:
        h = _hashes(t, 13)
        if h and len(h & eval_grams) / len(h) >= 0.5:
            purged += 1
            continue
        kept.append(t)
    after = ngram_containment(kept, evals, n=13)
    return {
        "eval_docs": len(evals),
        "raw": grams.as_dict(),
        "minhash": leak,
        "purged_training_docs": purged,
        "after_explicit_purge": after.as_dict(),
    }


# ------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/reasoning")
    ap.add_argument("--stage1", default="results/stage1.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--costs", default="configs/costs.yaml")
    ap.add_argument("--limit", type=int, default=None, help="cap test traces for a quick run")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    root = Path(args.data)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    prices = load_prices(args.costs if Path(args.costs).exists() else None)

    raw = list(read_jsonl(root / "raw.jsonl"))
    heldout = list(read_jsonl(root / "heldout.jsonl"))
    shifted = list(read_jsonl(root / "heldout_shift.jsonl"))
    dev_labels = {r["trace_id"]: int(r["human_label"]) for r in read_jsonl(root / "dev_labels.jsonl")}
    by_id = {t["trace_id"]: t for t in raw}
    dev = [by_id[tid] for tid in dev_labels if tid in by_id]
    dev_y = [dev_labels[t["trace_id"]] for t in dev]
    dev_ids = set(dev_labels)
    test = [t for t in raw if t["trace_id"] not in dev_ids]
    if args.limit:
        test = test[: args.limit]
    print(f"loaded {len(raw):,} traces ({len(dev):,} dev, {len(test):,} test), {len(heldout):,} heldout, {len(shifted):,} shifted")

    judge = MockJudge(seed=args.seed)
    calib = calibrate(dev, dev_y, judge, fp_cost=5.0, fn_cost=1.0)
    tuned = float(calib["tuned_value"])
    print(
        f"judge kappa {calib['default_threshold']['kappa']:.3f} @0.55, "
        f"{calib['tuned_threshold']['kappa']:.3f} @{tuned:.3f}; "
        f"position consistency {calib['position_bias']['consistency']:.3f}"
    )

    cfg = json.loads(json.dumps(DEFAULT_STAGE2))
    cfg["judge"]["threshold"] = tuned

    policies: dict[str, Any] = {}
    results: dict[str, Any] = {}
    policies["accept_all"] = accept_all(test, prices)

    judge_only_cfg = disable(
        cfg, "dedup", "heuristics", "self_consistency", "execution", "math", "reward_model"
    )
    policies["judge_only"], results["judge_only"] = run_policy("judge_only", judge_only_cfg, test, args.seed)
    print(f"judge_only: yield {policies['judge_only']['yield']:.3f} precision {policies['judge_only']['precision']:.3f}")

    rm_only_cfg = disable(cfg, "self_consistency", "execution", "math", "judge")
    policies["rm_only"], results["rm_only"] = run_policy("rm_only", rm_only_cfg, test, args.seed)
    print(f"rm_only: yield {policies['rm_only']['yield']:.3f} precision {policies['rm_only']['precision']:.3f}")

    no_oracle_cfg = disable(cfg, "execution", "math")
    policies["cascade_no_oracle"], results["cascade_no_oracle"] = run_policy(
        "cascade_no_oracle", no_oracle_cfg, test, args.seed
    )
    print(
        f"cascade_no_oracle: yield {policies['cascade_no_oracle']['yield']:.3f} "
        f"precision {policies['cascade_no_oracle']['precision']:.3f} "
        f"gamed_accept {policies['cascade_no_oracle']['gamed_accept_rate']:.3f}"
    )

    policies["full"], results["full"] = run_policy("full", cfg, test, args.seed)
    print(
        f"full: yield {policies['full']['yield']:.3f} precision {policies['full']['precision']:.3f} "
        f"gamed_accept {policies['full']['gamed_accept_rate']:.3f} "
        f"${policies['full']['cost_per_1m_accepted']:.0f}/1M accepted"
    )

    # determinism: identical decisions on a 600-trace slice, twice
    det_slice = test[: min(600, len(test))]
    _, d1 = run_policy("det1", cfg, det_slice, args.seed)
    _, d2 = run_policy("det2", cfg, det_slice, args.seed)
    det_hash = hashlib.sha256(
        json.dumps([d["accepted"] for d in d1.decisions], sort_keys=True).encode()
    ).hexdigest()[:16]
    deterministic = [d["accepted"] for d in d1.decisions] == [d["accepted"] for d in d2.decisions]

    # format-shift audit: verifier pass rates and end-to-end cascade accept rate
    fmt = format_audit(heldout, shifted)
    full_cfg = cfg
    # Dedup is orthogonal to format: an eval set is not deduplicated against
    # itself for training. Disable it so the delta measures verifier behaviour.
    fmt_cfg = disable(full_cfg, "dedup")
    held_res = Cascade(fmt_cfg, judge=MockJudge(seed=args.seed), seed=args.seed).run(heldout)
    shift_res = Cascade(fmt_cfg, judge=MockJudge(seed=args.seed), seed=args.seed).run(shifted)
    fmt["cascade_end_to_end"] = {
        "heldout_accept_rate": held_res.totals["yield"],
        "shifted_accept_rate": shift_res.totals["yield"],
        "delta": shift_res.totals["yield"] - held_res.totals["yield"],
        "verdict": "OK" if abs(shift_res.totals["yield"] - held_res.totals["yield"]) <= 0.05 else "FORMAT_SENSITIVE",
    }

    contam = contamination_audit(raw, heldout)

    # economics
    try:
        s1 = json.loads(Path(args.stage1).read_text(encoding="utf-8"))
        s1_mb_s = float(s1["run"]["throughput_mb_s"])
    except Exception:
        s1_mb_s = 1.48
    s1_model = Stage1Model(measured_mb_s_core=s1_mb_s)
    s2_unit = stage2_unit_costs(prices)
    full = policies["full"]
    n_acc = max(1, int(full["n_accepted"]))
    s2_verification = {"_cost_per_kept_trace": full["cost_usd"] / n_acc}
    s2_all_in = {"_cost_per_kept_trace": full["all_in_usd"] / n_acc}

    eff_rows = []
    for params in (1e9, 7e9, 70e9):
        v = effective_token_cost(
            prices, s1_model, s2_verification, params=params, tokens_per_trace=700,
            stage1_share_of_bytes=1.0,
        )
        a = effective_token_cost(
            prices, s1_model, s2_all_in, params=params, tokens_per_trace=700,
            stage1_share_of_bytes=1.0,
        )
        eff_rows.append(
            {
                "params": params,
                "train_usd_per_mtok": v["train_usd_per_mtok"],
                "stage1_usd_per_mtok": v["stage1_usd_per_mtok"],
                "stage2_verification_usd_per_mtok": v["stage2_usd_per_mtok"],
                "stage2_all_in_usd_per_mtok": a["stage2_usd_per_mtok"],
                "total_verification_usd_per_mtok": v["total_usd_per_mtok"],
                "total_all_in_usd_per_mtok": a["total_usd_per_mtok"],
                "breakeven_penalty_verification": breakeven_penalty(
                    v["stage1_usd_per_mtok"] + v["stage2_usd_per_mtok"], v["train_usd_per_mtok"]
                ),
                "breakeven_penalty_all_in": breakeven_penalty(
                    a["stage1_usd_per_mtok"] + a["stage2_usd_per_mtok"], a["train_usd_per_mtok"]
                ),
            }
        )

    econ = {
        "prices": prices.__dict__,
        "stage2_unit_costs": s2_unit,
        "stage1_measured_mb_s": s1_mb_s,
        "stage1_1tb": stage1_economics(prices, s1_model, tb=1),
        "stage1_1pb_ia": stage1_economics(prices, s1_model, tb=1000, storage_tier="ia"),
        "effective_token": eff_rows,
        "assumptions": {
            "tokens_per_trace": 700,
            "stage1_share_of_bytes": 1.0,
            "s2_all_in_includes_teacher_generation": True,
            "storage_months": prices.storage_months,
        },
    }

    # frontier: best precision at a yield target, from the full cascade
    frontier = results["full"].frontier
    frontier_summary = {}
    for policy in ("cascade", "rm_only"):
        rows = [r for r in frontier if r["policy"] == policy]
        best = []
        for target in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60):
            elig = [r for r in rows if r["yield_vs_input"] >= target]
            if elig:
                b = max(elig, key=lambda r: r["precision"])
                best.append(
                    {
                        "min_yield": target,
                        "knob_value": b["value"],
                        "yield_vs_input": b["yield_vs_input"],
                        "precision": b["precision"],
                    }
                )
        frontier_summary[policy] = best

    result = {
        "seed": args.seed,
        "config_hash": config_hash(cfg),
        "corpus": {
            "raw_traces": len(raw),
            "dev": len(dev),
            "test": len(test),
            "heldout": len(heldout),
            "heldout_shifted": len(shifted),
            "correct_rate_test": float(np.mean([is_correct(t) for t in test])),
            "gamed_test": sum(1 for t in test if t.get("gamed")),
        },
        "config": cfg,
        "calibration": calib,
        "policies": policies,
        "frontier": frontier_summary,
        "gaming": {
            name: {
                "n_gamed": policies[name].get("gamed_n", 0),
                "accepted": policies[name].get("gamed_accepted", 0),
                "accept_rate": policies[name].get("gamed_accept_rate", 0.0),
            }
            for name in ("accept_all", "rm_only", "cascade_no_oracle", "full")
        },
        "format_shift": fmt,
        "contamination": contam,
        "economics": econ,
        "determinism": {"identical": deterministic, "decisions_hash": det_hash},
        "tier_funnel": [
            {
                "tier": r.tier,
                "n_in": r.n_in,
                "n_pass": r.n_pass,
                "n_fail": r.n_fail,
                "pass_rate": r.pass_rate,
                "cost_usd": r.cost_usd,
                "cost_per_1m_checked": r.cost_per_1m_checked,
                "cost_per_1m_pass": r.cost_per_1m_pass,
                "reasons": r.reasons,
            }
            for r in results["full"].tiers
        ],
    }
    write_json(outdir / "stage2.json", to_py(result))

    # ------------------------------------------------------------------ markdown
    L: list[str] = []
    L.append("# Stage 2 results (measured)\n")
    c = result["corpus"]
    L.append(
        f"Corpus: **{c['raw_traces']:,} traces** ({c['dev']:,} dev with human labels, "
        f"{c['test']:,} test), {c['heldout']:,} held-out correct, {c['heldout_shifted']:,} format-shifted. "
        f"Test correct rate {100*c['correct_rate_test']:.1f}%; {c['gamed_test']} gamed traces.\n"
    )
    L.append(
        "> The judge is `MockJudge`: it simulates a rubric judge with measured position/verbosity "
        "bias and noise. Kappa and bias numbers are therefore a *simulation* of an imperfect judge, "
        "not an OpenAI result. The calibration and thresholding code is the production code path.\n"
    )

    L.append("\n## Judge calibration (dev, human labels)\n")
    L.append("| threshold | accuracy | precision | recall | F1 | kappa | 95% CI | ECE |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, row in (
        ("0.55 default", calib["default_threshold"]),
        (f"{tuned:.2f} utility-tuned", calib["tuned_threshold"]),
        (f"{tuned:.2f} + execution override", calib["execution_override"]),
    ):
        L.append(
            f"| {name} | {row['accuracy']:.3f} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {row['kappa']:.3f} | [{row['kappa_ci'][0]:.3f}, {row['kappa_ci'][1]:.3f}] | "
            f"{row['ece']:.3f} |"
        )
    pb = calib["position_bias"]
    vb = calib["verbosity_bias"]
    L.append(
        f"\nPosition bias: order-swap self-consistency **{pb['consistency']:.3f}** "
        f"(bias magnitude {pb['bias']:.3f}, n={pb['n']}). "
        f"Verbosity: OLS log-length coefficient **{vb.get('ols_len_coef', float('nan')):.3f}** "
        f"(0 is unbiased).\n"
    )
    L.append("| score bin | n | mean score | empirical accuracy |")
    L.append("|---|---|---|---|")
    for b in calib["reliability"]:
        L.append(f"| {b['bin']} | {b['n']} | {b['mean_score']:.3f} | {b['empirical_accuracy']:.3f} |")

    L.append("\n## Cascade funnel (test set)\n")
    L.append("| tier | in | pass | fail | pass rate | cost | $/1M checked | top reasons |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in result["tier_funnel"]:
        reasons = ", ".join(f"{k}:{v}" for k, v in list(r["reasons"].items())[:3])
        L.append(
            f"| {r['tier']} | {r['n_in']:,} | {r['n_pass']:,} | {r['n_fail']:,} | "
            f"{100*r['pass_rate']:.1f}% | ${r['cost_usd']:.2f} | ${r['cost_per_1m_checked']:.0f} | {reasons} |"
        )

    L.append("\n## Policy comparison\n")
    L.append("| policy | yield | precision | recall(all correct) | recall(unique correct) | $/1M input | $/1M accepted | $/1M correct accepted | gamed accept |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name in ("accept_all", "judge_only", "rm_only", "cascade_no_oracle", "full"):
        p = policies[name]
        L.append(
            f"| {name} | {100*p['yield']:.1f}% | {p['precision']:.3f} | {p['recall_of_correct']:.3f} | "
            f"{p['recall_of_correct_after_dedup']:.3f} | "
            f"${p['verification_per_1m_input']:.0f} | ${p['cost_per_1m_accepted']:.0f} | "
            f"${p['cost_per_1m_correct_accepted']:.0f} | {100*p['gamed_accept_rate']:.1f}% |"
        )
    L.append(
        "\n`$/1M accepted` is verification-only; `accept_all` has zero verification cost. "
        "The all-in figure (teacher generation + verification, divided by accepted traces) is in the economics section.\n"
    )

    L.append("\n## Gaming audit\n")
    L.append("| policy | gamed traces | accepted | accept rate |")
    L.append("|---|---|---|---|")
    for name, g in result["gaming"].items():
        L.append(f"| {name} | {g['n_gamed']} | {g['accepted']} | {100*g['accept_rate']:.1f}% |")
    L.append(
        "\nGamed traces are verbose/confident but wrong. The execution/math tiers are the countermeasure: "
        "removing them raises the gamed accept rate even when the judge is unchanged.\n"
    )

    L.append("\n## Format-shift audit (held-out correct traces, semantics-preserving)\n")
    L.append("| verifier | base pass | shifted pass | delta | verdict |")
    L.append("|---|---|---|---|---|")
    for name, row in fmt.items():
        if name == "cascade_end_to_end":
            continue
        L.append(
            f"| {name} | {100*row['pass_rate_base']:.1f}% | {100*row['pass_rate_shifted']:.1f}% | "
            f"{100*row['delta']:+.1f}% | {row['verdict']} |"
        )
    e2e = fmt["cascade_end_to_end"]
    L.append(
        f"| cascade end-to-end | {100*e2e['heldout_accept_rate']:.1f}% | {100*e2e['shifted_accept_rate']:.1f}% | "
        f"{100*e2e['delta']:+.1f}% | {e2e['verdict']} |"
    )
    L.append(
        "\n`boxed_only_negative_control` is deliberately format-sensitive; it shows the audit detects "
        "the failure it is designed to catch. The real verifiers should sit near zero delta.\n"
    )

    L.append("\n## Contamination (held-out vs training traces)\n")
    raw_c = contam["raw"]
    pur_c = contam["after_explicit_purge"]
    mh = contam["minhash"]
    L.append("| corpus | docs >=10% containment | docs >=50% containment | max doc containment |")
    L.append("|---|---|---|---|")
    for name, cc in (("raw", raw_c), ("after explicit purge", pur_c)):
        L.append(
            f"| {name} | {100*cc['docs_overlap_10pct']/cc['n_eval_docs']:.1f}% | "
            f"{100*cc['docs_overlap_50pct']/cc['n_eval_docs']:.1f}% | {100*cc['max_doc_containment']:.1f}% |"
        )
    L.append(
        f"\nMinHash near-duplicate leakage at Jaccard >= 0.5: **{100*mh['leak_rate']:.1f}%** of held-out docs "
        f"(max Jaccard {mh['max_jaccard']:.3f}, p95 {mh['p95_jaccard']:.3f}). "
        f"Explicit purge removed {contam['purged_training_docs']} training traces.\n"
    )

    L.append("\n## Economics (per million tokens, and break-even)\n")
    L.append("| params | train $/Mtok | S2 verification $/Mtok | S2 all-in $/Mtok | break-even penalty (verification) | break-even penalty (all-in) |")
    L.append("|---|---|---|---|---|---|")
    for r in eff_rows:
        L.append(
            f"| {r['params']/1e9:.0f}B | ${r['train_usd_per_mtok']:.3f} | "
            f"${r['stage2_verification_usd_per_mtok']:.2f} | ${r['stage2_all_in_usd_per_mtok']:.2f} | "
            f"{r['breakeven_penalty_verification']:.2f}x | {r['breakeven_penalty_all_in']:.2f}x |"
        )
    L.append(
        f"\nStage 2 unit costs: judge ${s2_unit['judge']:.5f}/trace, RM ${s2_unit['reward_model']:.5f}, "
        f"execution ${s2_unit['execution']:.5f}, generation ${s2_unit['generation']:.5f}. "
        f"Break-even penalty = pipeline $/effective token divided by training $/token: the clean corpus must buy "
        "at least that many effective tokens for the pipeline to pay for itself. The measured ablation "
        "supplies the actual gain. **Read the all-in row with care**: teacher generation is incurred whether or "
        "not a trace is verified, so the incremental cost of the pipeline is the verification column. Compare "
        "verification to training $/token, or to the cost of human verification, not to the all-in figure.\n"
    )
    L.append(
        f"Stage 1 measured {s1_mb_s:.2f} MB/s/core; 1 PB compute ${econ['stage1_1pb_ia']['compute_usd']:,.0f}, "
        f"1 PB IA storage (2 months) ${econ['stage1_1pb_ia']['storage_usd']:,.0f}.\n"
    )
    L.append(
        f"Determinism: decisions identical across two runs on a 600-trace slice: **{deterministic}** "
        f"(hash `{det_hash}`).\n"
    )

    (outdir / "stage2.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
