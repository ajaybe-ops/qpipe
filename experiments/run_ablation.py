"""Four-way ablation: none / S1 / S2 / both, with a data-scaling fit.

Run:  python experiments/run_ablation.py --data data/reasoning --out results

Design:
  * corpus      = reasoning traces (the data Stage 2 exists to filter)
  * S1          = MinHash/LSH near-duplicate removal on trace text
  * S2          = verifier cascade (dedup tier disabled, so S2 is verification only)
  * both        = S1 then S2
  * eval        = deterministic in-distribution 10% split (the disjoint-template
                  held-out set is reserved for the contamination audit)

Each variant is trained as an interpolated trigram LM at four nested token budgets.
The clean ("both") curve is fitted with L(D) = E + B*D^-beta; the other variants'
losses are converted to effective tokens. This is a proxy model, not a 7B
transformer: the harness and the fit are real, the magnitude is not transferable.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qpipe.cascade import DEFAULT_STAGE2, Cascade, is_correct  # noqa: E402
from qpipe.judge import MockJudge  # noqa: E402
from qpipe.proxy_lm import TrigramLM  # noqa: E402
from qpipe.scaling import bootstrap_gain, effective_gain, fit_loss_curve  # noqa: E402
from qpipe.stage1 import DEFAULT_STAGE1, DedupPipeline, Doc  # noqa: E402
from qpipe.util import config_hash, read_jsonl, stable_hash, tokenize, write_json  # noqa: E402


def trace_text(t: dict[str, Any]) -> str:
    return "\n".join(str(t.get(k) or "") for k in ("problem", "cot", "answer") if t.get(k))


def token_stream(texts: Sequence[str], seed: int) -> list[str]:
    """Deterministic nested stream: shuffle documents, concatenate their tokens."""
    order = list(range(len(texts)))
    np.random.default_rng(seed).shuffle(order)
    out: list[str] = []
    for i in order:
        out.extend(tokenize(texts[i]))
    return out


def dedup_texts(texts: Sequence[str], cfg: dict[str, Any], tag: str) -> tuple[list[int], dict[str, Any]]:
    """Return the kept *indices* and the Stage 1 stats (indices keep meta intact)."""
    docs = [Doc(i, t, {"kind": tag}) for i, t in enumerate(texts)]
    res = DedupPipeline(json.loads(json.dumps(cfg))).run(docs)
    return list(res.kept), {
        "n_in": len(texts),
        "n_kept": len(res.kept),
        "dedup_rate": res.stats["dedup_rate"],
        "seconds": res.stats["seconds"]["total"],
        "throughput_mb_s": res.stats["throughput_mb_s"],
    }


def verify_traces(
    traces: Sequence[dict[str, Any]], cfg: dict[str, Any], seed: int = 7
) -> tuple[list[str], dict[str, Any]]:
    """Run the Stage 2 verifier stack with the dedup tier disabled (S1 owns dedup)."""
    c = json.loads(json.dumps(cfg))
    c["dedup"]["enabled"] = False
    t0 = time.perf_counter()
    res = Cascade(c, judge=MockJudge(seed=seed), seed=seed).run(list(traces))
    accepted = [traces[i] for i, d in enumerate(res.decisions) if d["accepted"]]
    return [trace_text(t) for t in accepted], {
        "n_in": len(traces),
        "n_kept": len(accepted),
        "yield": len(accepted) / len(traces),
        "precision": res.totals["precision"],
        "recall_of_correct": res.totals["recall_of_correct"],
        "recall_of_correct_after_dedup": res.totals["recall_of_correct_after_dedup"],
        "gamed_accept_rate": (
            sum(1 for d in res.decisions if d["gamed"] and d["accepted"])
            / max(1, sum(1 for d in res.decisions if d["gamed"]))
        ),
        "seconds": time.perf_counter() - t0,
        "cost_usd": res.totals["cost_usd"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/reasoning")
    ap.add_argument("--out", default="results")
    ap.add_argument("--sizes", default="100000,200000,400000,800000")
    ap.add_argument(
        "--kinds",
        default="math",
        help=(
            "comma-separated trace kinds to include. Default 'math': the synthetic "
            "code set has only ~14 unique implementations, so Stage 1 correctly "
            "dedups 99.7%% of it and the proxy LM cannot learn code from the "
            "survivors. Code is measured by the Stage 2 execution tier instead."
        ),
    )
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    root = Path(args.data)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    sizes = [int(x) for x in args.sizes.split(",")]

    all_raw = list(read_jsonl(root / "raw.jsonl"))
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()} if args.kinds else None
    if kinds:
        all_raw = [t for t in all_raw if t.get("kind") in kinds]

    # Deterministic in-distribution 90/10 split. The disjoint-template held-out set
    # is for the contamination audit; a data-scaling law needs an eval drawn from the
    # same distribution, otherwise loss can rise with more data and the fit is
    # undefined (which is exactly what the first version of this harness showed).
    def is_eval(t: dict[str, Any]) -> bool:
        return stable_hash(str(t["trace_id"]).encode()) % 10 == 0

    train_raw = [t for t in all_raw if not is_eval(t)]
    train_text = {trace_text(t) for t in train_raw}
    eval_candidates = [
        t for t in all_raw if is_eval(t) and is_correct(t) and trace_text(t) not in train_text
    ]
    # One copy per unique eval text: duplicates would silently reweight the metric.
    heldout = list({trace_text(t): t for t in eval_candidates}.values())
    raw = train_raw
    texts = [trace_text(t) for t in raw]
    eval_tokens = token_stream([trace_text(t) for t in heldout], seed=999)
    print(
        f"loaded {len(all_raw):,} traces (kinds={sorted(kinds) if kinds else 'all'}); "
        f"train {len(raw):,}, in-distribution eval {len(heldout):,} "
        f"({len(eval_tokens):,} tokens)"
    )

    s1_cfg = json.loads(json.dumps(DEFAULT_STAGE1))
    s1_cfg["min_jaccard"] = 0.80

    s1_idx, s1_stats = dedup_texts(texts, s1_cfg, "trace")
    s1_texts = [texts[i] for i in s1_idx]
    s2_cfg = json.loads(json.dumps(DEFAULT_STAGE2))
    s2_cfg["judge"]["threshold"] = 0.571  # measured operating point, results/stage2.md
    s2_texts, s2_stats = verify_traces(raw, s2_cfg, seed=args.seed)

    # both: S1 first, then S2 on the survivors
    s1_traces = [raw[i] for i in s1_idx]
    both_texts, both_stats = verify_traces(s1_traces, s2_cfg, seed=args.seed)
    both_pipeline = {
        "n_in": len(texts),
        "n_kept": len(both_texts),
        "s1_kept": len(s1_idx),
        "s1_dedup_rate": s1_stats["dedup_rate"],
        "s2_yield_on_s1": both_stats["yield"],
        "precision": both_stats["precision"],
        "recall_of_correct": both_stats["recall_of_correct"],
        "recall_of_correct_after_dedup": both_stats["recall_of_correct_after_dedup"],
    }

    variants = {
        "none": {"texts": texts, "pipeline": {}},
        "s1": {"texts": s1_texts, "pipeline": s1_stats},
        "s2": {"texts": s2_texts, "pipeline": s2_stats},
        "both": {"texts": both_texts, "pipeline": both_pipeline},
    }

    # token streams and achievable budgets. The per-variant seed offset is derived
    # from the variant name with a stable hash: Python's builtin hash() is salted
    # per process, which would make the reported curves irreproducible.
    streams: dict[str, list[str]] = {}
    for name, v in variants.items():
        streams[name] = token_stream(v["texts"], seed=args.seed + stable_hash(name.encode()) % 1000)
    max_common = min(len(s) for s in streams.values())
    use_sizes = [d for d in sizes if d <= max_common]
    if len(use_sizes) < 4:
        # A 3-parameter fit on 3 points is exact and its bootstrap CI is degenerate.
        # Fall back to four fractions of the smallest pool so the fit is overdetermined.
        use_sizes = [int(max_common * f) for f in (0.25, 0.5, 0.75, 0.95)]
    print("token pools:", {k: len(v) for k, v in streams.items()}, "sizes:", use_sizes)

    curves: dict[str, list[dict[str, float]]] = {}
    for name, stream in streams.items():
        rows = []
        for d in use_sizes:
            lm = TrigramLM(vocab_size=3000).fit(stream[:d])
            fit = lm.evaluate(eval_tokens)
            rows.append(
                {
                    "tokens": d,
                    "bits_per_token": fit.bits_per_token,
                    "unk_rate": fit.unk_rate,
                    "vocab": fit.vocab,
                    "seconds": 0.0,
                }
            )
        curves[name] = rows
        print(name, [(r["tokens"], round(r["bits_per_token"], 4)) for r in rows])

    # clean curve = "both"
    clean_rows = curves["both"]
    clean_tokens = [r["tokens"] for r in clean_rows]
    clean_losses = [r["bits_per_token"] for r in clean_rows]
    clean_fit = fit_loss_curve(clean_tokens, clean_losses)

    gains: dict[str, Any] = {}
    d_star = clean_tokens[-1]
    for name, rows in curves.items():
        loss_at = next(r["bits_per_token"] for r in rows if r["tokens"] == d_star)
        g = effective_gain(loss_at, d_star, clean_fit)
        ci = bootstrap_gain(clean_tokens, clean_losses, loss_at, d_star, n_boot=300, seed=0)
        gains[name] = {
            "tokens": d_star,
            "bits_per_token": loss_at,
            "clean_bits_per_token": clean_fit.predict(d_star),
            "loss_gap": loss_at - float(clean_fit.predict(d_star)),
            "effective_token_gain": g["effective_token_gain"],
            "token_multiplier": 1.0 / g["effective_token_gain"] if g["effective_token_gain"] else float("inf"),
            "gain_ci": [ci["gain_p05"], ci["gain_p95"]],
        }

    result = {
        "scope": sorted(kinds) if kinds else ["all"],
        "seed": args.seed,
        "config_hash": config_hash({"stage1": s1_cfg, "stage2": s2_cfg}),
        "corpus": {
            "traces": len(raw),
            "heldout_traces": len(heldout),
            "eval_tokens": len(eval_tokens),
            "token_pools": {k: len(v) for k, v in streams.items()},
        },
        "sizes": use_sizes,
        "variants": {
            name: {
                "pipeline": v["pipeline"],
                "docs": len(v["texts"]),
                "tokens": len(streams[name]),
                "curve": curves[name],
            }
            for name, v in variants.items()
        },
        "clean_fit": clean_fit.as_dict(),
        "effective_gain": gains,
        "notes": [
            "Trigram LM is a proxy; direction and fit are measured, magnitude is not a 7B result.",
            "S2 runs with the dedup tier disabled so the S1 column is not double-counted.",
            "Eval is an in-distribution 10% split; the contamination audit uses the disjoint-template held-out set.",
            "Default scope is math only: the synthetic code set has ~14 unique implementations, so dedup removes 99.7% of code traces.",
        ],
    }
    write_json(outdir / "ablation.json", result)

    L: list[str] = []
    L.append("# Four-way ablation (measured, proxy LM)\n")
    scope = ", ".join(sorted(kinds)) if kinds else "all kinds"
    L.append(
        f"Scope: **{scope}**. Corpus: **{len(raw):,} training traces**; eval on "
        f"{len(heldout):,} held-out correct traces ({len(eval_tokens):,} tokens) from a "
        f"deterministic in-distribution 10% split (by `trace_id` hash), with exact-text "
        f"overlap removed. Config hash `{result['config_hash']}`, seed `{args.seed}`.\n"
    )
    L.append(
        "> Code traces are excluded from the default scope because the synthetic corpus has "
        "only ~14 unique implementations. Stage 1 correctly dedups 99.7% of them, which "
        "starves the proxy LM of code vocabulary; that is a corpus artifact, not a pipeline "
        "recommendation. Code is measured by the Stage 2 execution tier (99.9% pass on "
        "4,132 traces). Run with `--kinds math,code` to reproduce the full-corpus artifact.\n"
    )
    L.append(
        "> Model is an interpolated trigram LM, not a transformer. The scaling fit and the "
        "effective-token arithmetic are real; the absolute loss values are not a 7B result. "
        "The same harness swaps in a transformer at `proxy_lm.py`.\n"
    )
    L.append("\n## Pipeline yield\n")
    L.append("| variant | docs in | docs kept | yield | dedup rate | S2 precision | S2 recall(unique correct) |")
    L.append("|---|---|---|---|---|---|---|")
    for name in ("none", "s1", "s2", "both"):
        p = variants[name]["pipeline"]
        n_in = p.get("n_in", len(raw))
        kept = len(variants[name]["texts"])
        dedup = p.get("dedup_rate", p.get("s1_dedup_rate"))
        def fmt(x: Any) -> str:
            return "-" if x is None else f"{x:.3f}"

        L.append(
            f"| {name} | {n_in:,} | {kept:,} | {kept/n_in:.3f} | "
            f"{'-' if dedup is None else f'{100*dedup:.1f}%'} | "
            f"{fmt(p.get('precision'))} | "
            f"{fmt(p.get('recall_of_correct_after_dedup'))} |"
        )

    L.append("\n## Held-out bits/token by token budget\n")
    L.append("| tokens | none | S1 | S2 | both |")
    L.append("|---|---|---|---|---|")
    for i, d in enumerate(use_sizes):
        row = [f"{d:,}"]
        for name in ("none", "s1", "s2", "both"):
            row.append(f"{curves[name][i]['bits_per_token']:.4f}")
        L.append("| " + " | ".join(row) + " |")

    L.append("\n## Scaling fit (clean = both)\n")
    L.append(
        f"`L(D) = {clean_fit.E:.4f} + {clean_fit.B:.4f} * D^(-{clean_fit.beta:.4f})`, "
        f"R² = {clean_fit.r2:.4f}.\n"
    )
    L.append("## Effective-token gain at the largest common budget\n")
    L.append("| variant | loss | clean loss | gap | effective gain | 90% CI | tokens needed for clean loss |")
    L.append("|---|---|---|---|---|---|---|")
    for name in ("none", "s1", "s2", "both"):
        g = gains[name]
        L.append(
            f"| {name} | {g['bits_per_token']:.4f} | {g['clean_bits_per_token']:.4f} | "
            f"{g['loss_gap']:+.4f} | {g['effective_token_gain']:.3f}x | "
            f"[{g['gain_ci'][0]:.3f}, {g['gain_ci'][1]:.3f}] | {g['token_multiplier']:.2f}x |"
        )
    L.append(
        "\n`effective gain` is how many clean tokens one dirty token is worth. "
        "`tokens needed` is the multiplier on the dirty budget required to match the clean loss. "
        "A value below 1.0 means the dirty corpus is worse per token, not that it is cheaper.\n"
    )
    (outdir / "ablation.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
