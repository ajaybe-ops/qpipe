"""Stage 1 benchmark: accuracy, throughput, memory, determinism, contamination.

Run:  python experiments/run_stage1.py --data data/web --out results
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen_corpus import TOPICS, gen_web_doc, make_vocab, mutate_words  # noqa: E402
from qpipe.costs import Prices, Stage1Model, stage1_economics  # noqa: E402
from qpipe.minhash import MinHashConfig, banding_curve, config_grid  # noqa: E402
from qpipe.stage1 import DEFAULT_STAGE1, DedupPipeline, Doc, build_data_card  # noqa: E402
from qpipe.util import load_config, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402


def load_docs(path: Path, limit: int | None = None) -> list[Doc]:
    out = []
    for row in read_jsonl(path, limit):
        out.append(Doc(doc_id=int(row["doc_id"]), text=row["text"], meta=row))
    return out


def positive_pairs(docs: list[Doc]) -> set[tuple[int, int]]:
    fam: dict[int, list[int]] = defaultdict(list)
    for i, d in enumerate(docs):
        if d.meta.get("kind") != "template":
            fam[int(d.meta["family"])].append(i)
    out: set[tuple[int, int]] = set()
    for members in fam.values():
        for a, b in combinations(sorted(members), 2):
            out.add((a, b))
    return out


def template_pairs(docs: list[Doc]) -> set[tuple[int, int]]:
    grp: dict[int, list[int]] = defaultdict(list)
    for i, d in enumerate(docs):
        if d.meta.get("kind") == "template":
            grp[int(d.meta["template_group"])].append(i)
    out: set[tuple[int, int]] = set()
    for members in grp.values():
        out.update(combinations(sorted(members), 2))
    return out


def hard_negative_pairs(docs: list[Doc]) -> set[tuple[int, int]]:
    """(hard_neg, its source doc) pairs: same page, different numbers."""
    fam: dict[int, list[int]] = defaultdict(list)
    for i, d in enumerate(docs):
        if d.meta.get("kind") in ("unique", "hard_neg"):
            fam[int(d.meta["family"])].append(i)
    out: set[tuple[int, int]] = set()
    for i, d in enumerate(docs):
        if d.meta.get("kind") != "hard_neg":
            continue
        src_fam = int(d.meta.get("twin_of", -1))
        for j in fam.get(src_fam, []):
            if docs[j].meta.get("kind") == "unique":
                out.add((min(i, j), max(i, j)))
    return out


def pair_metrics(
    res, pos: set[tuple[int, int]], tmpl: set[tuple[int, int]], thr: float,
    hard: set[tuple[int, int]] | None = None, use_clusters: bool = False,
) -> dict:
    if use_clusters:
        # final decision: every pair inside a cluster is a predicted merge
        groups: dict[int, list[int]] = defaultdict(list)
        for i, c in enumerate(res.cluster_id.tolist()):
            groups[c].append(i)
        pred: set[tuple[int, int]] = set()
        for members in groups.values():
            if len(members) > 1:
                pred.update(combinations(sorted(members), 2))
    else:
        # candidate-level approximation for threshold sweeps: apply the same
        # post-filters (numeric guard) but not the transitive closure
        mask = (res.pair_est >= thr) & res.pair_kept
        pred = set(zip(res.pair_lo[mask].tolist(), res.pair_hi[mask].tolist()))
        groups = defaultdict(list)
        for i, g in enumerate(res.exact_group.tolist()):
            groups[g].append(i)
        for members in groups.values():
            if len(members) > 1:
                pred.update(combinations(sorted(members), 2))
    tp = len(pred & pos)
    prec = tp / len(pred) if pred else 1.0
    rec = tp / len(pos) if pos else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    cid = res.cluster_id
    cluster_tp = sum(1 for a, b in pos if cid[a] == cid[b])
    over = sum(1 for a, b in tmpl if cid[a] == cid[b]) / len(tmpl) if tmpl else 0.0
    hard_merge = sum(1 for a, b in (hard or set()) if cid[a] == cid[b]) / len(hard) if hard else 0.0
    return {
        "threshold": thr,
        "predicted_pairs": len(pred),
        "tp": tp,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "cluster_recall": cluster_tp / len(pos) if pos else 0.0,
        "template_overmerge": over,
        "hard_negative_merge": hard_merge,
    }


def cluster_purity(docs: list[Doc], cid: np.ndarray) -> float:
    groups: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(cid.tolist()):
        groups[c].append(i)
    good = 0
    for members in groups.values():
        fams = Counter(int(docs[i].meta["family"]) for i in members)
        good += fams.most_common(1)[0][1]
    return good / len(docs)


def contamination_eval(docs: list[Doc], kept: list[Doc], raw_texts: list[str], kept_texts: list[str]):
    from qpipe.contamination import ngram_containment

    rng = np.random.default_rng(99)
    base = [d for d in docs if d.meta.get("kind") == "unique"]
    picks = list(rng.choice(len(base), size=60, replace=False))
    eval_texts: list[str] = []
    for i in picks:
        eval_texts.append(base[int(i)].text)
    vocab = sorted({w for d in docs[:2000] for w in d.text.split() if w.isalpha()})[:2000]
    import random as _r

    rr = _r.Random(5)
    for i in picks[:60]:
        eval_texts.append(mutate_words(base[int(i)].text, 0.05, rr, vocab))
    # genuinely fresh docs from the same generator, unseen ids
    fr = _r.Random(1234)
    v2 = make_vocab(fr)
    for k in range(60):
        eval_texts.append(gen_web_doc(fr, v2, fr.choice(list(TOPICS)), 900000 + k))

    raw = ngram_containment(raw_texts, eval_texts, n=13)
    ded = ngram_containment(kept_texts, eval_texts, n=13)

    # explicit decontamination pass: drop training docs with high eval containment
    eval_grams = set()
    from qpipe.contamination import _hashes

    for t in eval_texts:
        eval_grams |= _hashes(t, 13)
    purge_kept: list[str] = []
    purged = 0
    for t in kept_texts:
        h = _hashes(t, 13)
        if h and len(h & eval_grams) / len(h) >= 0.5:
            purged += 1
            continue
        purge_kept.append(t)
    pur = ngram_containment(purge_kept, eval_texts, n=13)
    return {
        "eval_docs": len(eval_texts),
        "raw": raw.as_dict(),
        "after_dedup": ded.as_dict(),
        "after_explicit_purge": pur.as_dict(),
        "purged_docs": purged,
    }


def family_subset(docs: list[Doc], target: int, seed: int = 0) -> list[Doc]:
    """Sample whole duplicate families, not individual docs.

    Random doc sampling shreds duplicate clusters: siblings land on different
    sides of the split, so measured dedup rate and recall become meaningless.
    Grouping by family (and template group / hard-negative twin) keeps clusters
    intact and includes template and hard-negative cases.
    """
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, d in enumerate(docs):
        kind = d.meta.get("kind")
        if kind == "template":
            key = ("t", int(d.meta["template_group"]))
        elif kind == "hard_neg":
            key = ("f", int(d.meta.get("twin_of", -1)))
        else:
            key = ("f", int(d.meta["family"]))
        groups[key].append(i)
    keys = list(groups)
    np.random.default_rng(seed).shuffle(keys)
    idx: list[int] = []
    for k in keys:
        if len(idx) >= target:
            break
        idx.extend(groups[k])
    return [docs[i] for i in sorted(idx)]


def run_pipeline(docs: list[Doc], cfg: dict) -> tuple[object, float]:
    t0 = time.perf_counter()
    res = DedupPipeline(cfg).run(docs)
    return res, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/web")
    ap.add_argument("--out", default="results")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subset", type=int, default=8000)
    args = ap.parse_args()

    root = Path(args.data)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config, DEFAULT_STAGE1)
    docs = load_docs(root / "docs.jsonl", args.limit)
    raw_texts = [d.text for d in docs]
    raw_bytes = sum(len(t.encode()) for t in raw_texts)
    pos = positive_pairs(docs)
    tmpl = template_pairs(docs)
    hard = hard_negative_pairs(docs)
    print(f"loaded {len(docs):,} docs, {raw_bytes/1e6:.1f} MB, {len(pos):,} positive pairs, {len(tmpl):,} template pairs, {len(hard):,} hard negatives")

    # ---------------- main run -------------------------------------------
    res, wall = run_pipeline(docs, cfg)
    thr = float(cfg["min_jaccard"])
    # final decision is the cluster partition, so score every intra-cluster pair
    pm = pair_metrics(res, pos, tmpl, thr, hard, use_clusters=True)
    purity = cluster_purity(docs, res.cluster_id)
    # MinHash estimation error on positive pairs (compare to true shingle Jaccard)
    from qpipe.minhash import MinHasher
    from qpipe.util import shingle_hashes

    mh = MinHasher(MinHashConfig(num_perm=cfg["num_perm"], bands=cfg["bands"], rows=cfg["rows"], seed=cfg["seed"]))
    idx = list(range(min(120, len(res.pair_lo))))
    errs = []
    for k in idx:
        a, b = int(res.pair_lo[k]), int(res.pair_hi[k])
        sa = set(shingle_hashes(res.docs[a].text, mode="word", word_n=cfg["word_shingles"]).tolist())
        sb = set(shingle_hashes(res.docs[b].text, mode="word", word_n=cfg["word_shingles"]).tolist())
        true = len(sa & sb) / len(sa | sb) if sa | sb else 1.0
        errs.append(abs(true - float(res.pair_est[k])))
    # threshold sweep on generated candidates
    sweep = [pair_metrics(res, pos, tmpl, t, hard) for t in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]]

    prices = Prices()
    s1_model = Stage1Model(measured_mb_s_core=res.stats["throughput_mb_s"])
    econ_1tb = stage1_economics(prices, s1_model, tb=1)
    econ_1pb = stage1_economics(prices, s1_model, tb=1000)
    econ_1pb_std = stage1_economics(prices, s1_model, tb=1000, storage_tier="std")

    # determinism: same input twice => identical cluster ids
    det_docs = docs[: min(len(docs), 4000)]
    d1, _ = run_pipeline(det_docs, cfg)
    d2, _ = run_pipeline(det_docs, cfg)
    det_hash = hashlib.sha256(d1.cluster_id.tobytes()).hexdigest()[:16]
    deterministic = bool(np.array_equal(d1.cluster_id, d2.cluster_id))

    # ---------------- banding tradeoff on a subset ------------------------
    sub = family_subset(docs, args.subset, seed=0)
    sub_pos = positive_pairs(sub)
    sub_tmpl = template_pairs(sub)
    sub_hard = hard_negative_pairs(sub)
    band_rows = []
    for rows in (16, 8, 4, 2, 1):
        bands = cfg["num_perm"] // rows
        c = json.loads(json.dumps(cfg))
        c["bands"], c["rows"] = bands, rows
        r, w = run_pipeline(sub, c)
        m = pair_metrics(r, sub_pos, sub_tmpl, thr, sub_hard)
        band_rows.append(
            {
                "bands": bands,
                "rows": rows,
                "theory_threshold": (1 / bands) ** (1 / rows),
                "theory_p_at_op": float(banding_curve(np.array([thr]), bands, rows)[0]),
                "candidate_pairs": int(len(r.pair_lo)),
                "candidates_per_doc": float(len(r.pair_lo) / len(sub)),
                "dedup_rate": r.stats["dedup_rate"],
                "seconds": w,
                **{k: m[k] for k in ("precision", "recall", "f1", "template_overmerge", "hard_negative_merge")},
            }
        )

    # ---------------- ablations on the subset -----------------------------
    ablations = []
    variants = [
        ("word_5_default", {}),
        ("no_boilerplate", {"boilerplate": {**cfg["boilerplate"], "enabled": False}}),
        ("no_template_mask", {"boilerplate": {**cfg["boilerplate"], "mask_template_lines": False}}),
        ("no_numeric_guard", {"policy": {**cfg["policy"], "numeric_conflict_guard": False}}),
        ("char_5", {"shingle_mode": "char"}),
        ("hybrid_word_char", {"shingle_mode": "hybrid"}),
    ]
    for name, over in variants:
        c = json.loads(json.dumps(cfg))
        for k, v in over.items():
            c[k] = v
        r, w = run_pipeline(sub, c)
        m = pair_metrics(r, sub_pos, sub_tmpl, thr, sub_hard)
        ablations.append(
            {
                "variant": name,
                "dedup_rate": r.stats["dedup_rate"],
                "throughput_mb_s": r.stats["throughput_mb_s"],
                "seconds": w,
                **{k: m[k] for k in ("precision", "recall", "f1", "template_overmerge", "hard_negative_merge")},
                "docs_with_boilerplate_stripped": r.stats.get("docs_with_boilerplate_stripped"),
            }
        )

    cont = contamination_eval(docs, res.kept_docs(), raw_texts, [res.stripped[i] for i in res.kept])

    result = {
        "corpus": {
            "docs": len(docs),
            "bytes": raw_bytes,
            "positive_pairs": len(pos),
            "template_pairs": len(tmpl),
            "docs_with_boilerplate": sum(1 for d in docs if "cookies" in d.text.lower()),
        },
        "config": cfg,
        "run": res.stats,
        "pair_metrics": pm,
        "cluster_purity": purity,
        "minhash_abs_error_mean": float(np.mean(errs)) if errs else None,
        "threshold_sweep": sweep,
        "deterministic_across_runs": deterministic,
        "cluster_hash": det_hash,
        "banding": band_rows,
        "ablations": ablations,
        "contamination": cont,
        "economics": {"one_tb": econ_1tb, "one_pb_ia": econ_1pb, "one_pb_std": econ_1pb_std},
        "theory_grid": [
            {
                "bands": c.bands,
                "rows": c.rows,
                "threshold": c.threshold,
                "p_at_0.7": float(banding_curve(np.array([0.7]), c.bands, c.rows)[0]),
                "p_at_0.8": float(banding_curve(np.array([0.8]), c.bands, c.rows)[0]),
                "p_at_0.9": float(banding_curve(np.array([0.9]), c.bands, c.rows)[0]),
            }
            for c in config_grid(int(cfg["num_perm"]))
        ],
    }
    write_json(outdir / "stage1.json", result)
    card = build_data_card(res, str(root / "docs.jsonl"), cfg, None)
    write_json(outdir / "stage1_data_card.json", card)

    # markdown report
    L = []
    L.append("# Stage 1 results (measured)\n")
    L.append(
        f"Corpus: **{len(docs):,} docs / {raw_bytes/1e6:.1f} MB**, seed `{cfg['seed']}`, "
        f"{cfg['num_perm']} perms, {cfg['bands']}x{cfg['rows']} bands/rows, threshold {thr}.\n"
    )
    L.append(
        f"Throughput **{res.stats['throughput_mb_s']:.2f} MB/s** single process "
        f"(peak RSS {res.stats['peak_rss_mb']:.0f} MB). Dedup rate **{100*res.stats['dedup_rate']:.1f}%** "
        f"(byte reduction {100*res.stats['byte_reduction']:.1f}%). Cluster purity {100*purity:.2f}%.\n"
    )
    L.append(
        f"Pair precision {pm['precision']:.3f} / recall {pm['recall']:.3f} / F1 {pm['f1']:.3f}; "
        f"cluster recall {pm['cluster_recall']:.3f}; template over-merge {100*pm['template_overmerge']:.2f}%; "
        f"hard-negative merge {100*pm['hard_negative_merge']:.2f}%.\n"
    )
    L.append(f"Deterministic across runs: **{deterministic}** (cluster hash `{det_hash}`).\n")
    L.append("\n## Banding tradeoff (subset, operating threshold on MinHash estimate)\n")
    L.append("| b | r | theory thr | P(cand)@op | candidates/doc | dedup % | precision | recall | F1 | over-merge | hard-neg merge |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for b in band_rows:
        L.append(
            f"| {b['bands']} | {b['rows']} | {b['theory_threshold']:.2f} | {b['theory_p_at_op']:.3f} | "
            f"{b['candidates_per_doc']:.2f} | {100*b['dedup_rate']:.1f} | {b['precision']:.3f} | "
            f"{b['recall']:.3f} | {b['f1']:.3f} | {100*b['template_overmerge']:.2f}% | {100*b['hard_negative_merge']:.2f}% |"
        )
    L.append("\n## Shingle/boilerplate ablations (subset)\n")
    L.append("| variant | dedup % | precision | recall | F1 | over-merge | hard-neg merge | MB/s |")
    L.append("|---|---|---|---|---|---|---|---|")
    for a in ablations:
        L.append(
            f"| {a['variant']} | {100*a['dedup_rate']:.1f} | {a['precision']:.3f} | {a['recall']:.3f} | "
            f"{a['f1']:.3f} | {100*a['template_overmerge']:.2f}% | {100*a['hard_negative_merge']:.2f}% | {a['throughput_mb_s']:.2f} |"
        )
    L.append("\n## Threshold sweep (candidate-conditional)\n")
    L.append("| est >= t | predicted | precision | recall | F1 | hard-neg merge |")
    L.append("|---|---|---|---|---|---|")
    for s in sweep:
        L.append(
            f"| {s['threshold']:.2f} | {s['predicted_pairs']:,} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | {100*s['hard_negative_merge']:.2f}% |"
        )
    L.append("\n## Cost (bottom-up, see costs.py)\n")
    L.append("| quantity | value |")
    L.append("|---|---|")
    L.append(f"| measured MB/s/core | {res.stats['throughput_mb_s']:.2f} |")
    L.append(f"| modeled node MB/s (64 vCPU, 6x kernel, IO cap) | {econ_1tb['node_mb_s']:.1f} |")
    L.append(f"| TB/node-hour | {econ_1tb['tb_per_node_hr']:.3f} |")
    L.append(f"| $/TB (compute only) | ${econ_1tb['usd_per_tb']:.2f} |")
    L.append(f"| 1 PB compute | ${econ_1pb['compute_usd']:,.0f} |")
    L.append(f"| 1 PB storage, 2 months, IA | ${econ_1pb['storage_usd']:,.0f} |")
    L.append(f"| 1 PB storage, 2 months, Standard | ${econ_1pb_std['storage_usd']:,.0f} |")
    L.append("\n## Contamination\n")
    L.append(
        f"13-gram containment on {cont['eval_docs']} eval docs (60 exact copies, 60 near copies, 60 fresh):\n"
    )
    L.append("| corpus | docs with >=10% containment | docs with >=50% containment | max doc containment |")
    L.append("|---|---|---|---|")
    for name, key in (("raw", "raw"), ("after dedup", "after_dedup"), ("after explicit purge", "after_explicit_purge")):
        c = cont[key]
        L.append(
            f"| {name} | {100*c['docs_overlap_10pct']/cont['eval_docs']:.1f}% | "
            f"{100*c['docs_overlap_50pct']/cont['eval_docs']:.1f}% | {100*c['max_doc_containment']:.1f}% |"
        )
    L.append(
        f"\nExplicit purge removed {cont['purged_docs']} training docs. Dedup alone does not fix eval leakage: "
        "it keeps one representative of every leaked cluster.\n"
    )
    (outdir / "stage1.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
