"""Stage 1: exact + near-duplicate removal with boilerplate masking.

Pipeline per shard:
    read JSONL -> normalise -> exact hash dedup -> boilerplate learn/strip
    -> MinHash -> LSH band index -> candidate pairs -> MinHash estimate cut
    -> union-find -> representative selection -> kept/dropped + data card.

The pipeline is single-shard and deterministic by construction. Multi-shard runs
use the Spark job (spark/stage1_spark.py) with the same hash/seed constants and a
two-phase (local then global) union-find.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .lsh import PairStats, band_keys, bucket_size_histogram, pairs_from_keys
from .minhash import MinHashConfig, MinHasher, banding_curve
from .unionfind import UnionFind, transitive_closure_stats
from .util import (
    TokenEncoder,
    config_hash,
    human_bytes,
    normalize_text,
    peak_rss_mb,
    shingle_hashes,
    stable32,
    stable64,
    tokenize,
)

log = logging.getLogger("qpipe.stage1")

DEFAULT_STAGE1: dict[str, Any] = {
    "shingle_mode": "word",       # word | char | hybrid
    "word_shingles": 5,
    "char_shingles": 5,
    "num_perm": 128,
    "bands": 32,
    "rows": 4,
    "seed": 20240501,
    "min_jaccard": 0.80,          # decision threshold on the MinHash estimate
    "band_key_salt": 17,
    "max_bucket_size": 256,
    "max_pairs_per_doc": 4096,
    "max_char_shingles": 200_000,
    "boilerplate": {
        "enabled": True,
        "first_k": 3,
        "last_k": 3,
        "min_count_frac": 0.01,
        "min_count": 10,
        "min_line_chars": 8,
        "max_strip_lines": 6,
        # templated boilerplate (invoice skeletons, legal notices, nav fragments
        # that appear in the body) is masked for shingling but kept in output.
        "mask_template_lines": True,
        "template_min_count_frac": 0.02,
        "template_min_count": 40,
        "template_min_line_chars": 24,
    },
    "policy": {
        "representative": "longest",  # longest | first | min_id
        "keep_boilerplate": False,    # strip nav/license from emitted text
        # do not merge two documents whose numeric facts disagree (invoices,
        # stats tables, dated records). Text similarity alone over-merges them.
        "numeric_conflict_guard": True,
        "numeric_jaccard_min": 0.34,
        "numeric_min_tokens": 1,
        # Optional semantic key(s): if both docs carry a non-empty value for a
        # key and the values differ, they are different records even when the
        # surface text is nearly identical. Used for reasoning traces (answer,
        # code) and harmless for plain web docs (keys absent).
        "semantic_conflict_guard": True,
        "semantic_keys": ["answer", "code"],
    },
}

_BOILER_NUM = re.compile(r"\d+")
_CODE_HINT = re.compile(r"[={};]|\bdef\b|\breturn\b|\bprint\(|\bimport\b")


def _norm_line(line: str) -> str:
    return _BOILER_NUM.sub("<N>", " ".join(line.split())).lower()


def _is_prose_line(line: str, min_alpha: int) -> bool:
    """Guard against masking code/structured lines that share a skeleton.

    Digit normalisation makes `total = total - v581` and `total = total - v12`
    identical. Without this guard, a code-heavy crawl collapses every snippet to
    the same template line and dedup destroys the corpus. Prose boilerplate has
    many alphabetic words and no code punctuation.
    """
    alpha = len(re.findall(r"[A-Za-z]{2,}", line))
    if alpha < min_alpha:
        return False
    return _CODE_HINT.search(line) is None


@dataclass
class BoilerplateModel:
    boundary: set[str]
    template: set[str]


def learn_boilerplate(
    texts: Sequence[str], cfg: dict[str, Any]
) -> tuple[BoilerplateModel, dict[str, Any]]:
    """Learn boundary chrome and templated body lines by document frequency.

    Two different problems, two different policies:

    * boundary (first_k/last_k lines): nav bars, cookie banners, footers, license
      blocks. Stripped from the document entirely (configurable).
    * template (any line): invoice skeletons, "Payment due within 30 days",
      repeated legal paragraphs. Masked to a single placeholder *for shingling
      only*, so distinct records that share a skeleton do not collapse, while
      true duplicates (identical values too) still match exactly.

    Digits are normalised to <N> before counting so paginated/copyright-year
    variants collapse. Boundary-only stripping is deliberate: a repeated body
    sentence is content, and deleting it creates false merges.
    """
    if not cfg.get("enabled", True):
        return BoilerplateModel(set(), set()), {"enabled": False}
    first_k = int(cfg["first_k"])
    last_k = int(cfg["last_k"])
    min_chars = int(cfg["min_line_chars"])
    boundary_counter: Counter[str] = Counter()
    all_counter: Counter[str] = Counter()
    tpl_min_chars = int(cfg.get("template_min_line_chars", 12))
    for text in texts:
        lines = [ln for ln in normalize_text(text).split("\n") if ln.strip()]
        for ln in lines[:first_k] + lines[-last_k:]:
            if len(ln) >= min_chars and _is_prose_line(ln, 4):
                boundary_counter[_norm_line(ln)] += 1
        if cfg.get("mask_template_lines", True):
            for ln in lines:
                if len(ln) >= tpl_min_chars and _is_prose_line(ln, 4):
                    all_counter[_norm_line(ln)] += 1
    threshold = max(int(cfg["min_count"]), math.ceil(float(cfg["min_count_frac"]) * len(texts)))
    boundary = {ln for ln, c in boundary_counter.items() if c >= threshold}
    tpl_threshold = max(
        int(cfg.get("template_min_count", 40)),
        math.ceil(float(cfg.get("template_min_count_frac", 0.02)) * len(texts)),
    )
    template = {ln for ln, c in all_counter.items() if c >= tpl_threshold} - boundary
    stats = {
        "enabled": True,
        "boundary_candidates": len(boundary_counter),
        "learned_lines": len(boundary),
        "template_lines": len(template),
        "threshold_docs": threshold,
        "template_threshold_docs": tpl_threshold,
        "top": boundary_counter.most_common(8),
    }
    return BoilerplateModel(boundary=boundary, template=template), stats


def strip_boilerplate(
    text: str, model: BoilerplateModel, cfg: dict[str, Any]
) -> tuple[str, int, int]:
    """Strip learned boundary lines from the head/tail.

    Returns (text, stripped_chars, stripped_lines).
    """
    boiler = model.boundary
    if not boiler:
        return text, 0, 0
    lines = normalize_text(text).split("\n")
    max_strip = int(cfg.get("max_strip_lines", 6))
    stripped = 0
    chars = 0
    while lines and stripped < max_strip and _norm_line(lines[0]) in boiler:
        chars += len(lines[0])
        lines.pop(0)
        stripped += 1
    tail = 0
    while lines and tail < max_strip and _norm_line(lines[-1]) in boiler:
        chars += len(lines[-1])
        lines.pop()
        tail += 1
        stripped += 1
    return "\n".join(lines), chars, stripped


def mask_template_lines(text: str, model: BoilerplateModel) -> str:
    """Replace learned template lines with a placeholder for shingling only."""
    if not model.template:
        return text
    out = []
    for ln in normalize_text(text).split("\n"):
        out.append("<boilerplate>" if _norm_line(ln) in model.template else ln)
    return "\n".join(out)


@dataclass
class Doc:
    doc_id: int
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class DedupResult:
    docs: list[Doc]
    stripped: list[str]
    cluster_id: np.ndarray          # length = len(docs), for every input doc
    exact_group: np.ndarray
    kept: list[int]
    pair_lo: np.ndarray
    pair_hi: np.ndarray
    pair_est: np.ndarray
    pair_kept: np.ndarray
    stats: dict[str, Any]

    def kept_docs(self) -> list[Doc]:
        return [self.docs[i] for i in self.kept]


class DedupPipeline:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.mh_cfg = MinHashConfig(
            num_perm=int(cfg["num_perm"]),
            seed=int(cfg["seed"]),
            bands=int(cfg["bands"]),
            rows=int(cfg["rows"]),
        )
        self.hasher = MinHasher(self.mh_cfg)
        self.encoder = TokenEncoder()
        self._boiler: BoilerplateModel = BoilerplateModel(set(), set())
        self._boiler_stats: dict[str, Any] = {}

    # -- phase 1: boilerplate + exact dedup ---------------------------------
    def prepare(
        self, docs: Sequence[Doc]
    ) -> tuple[list[str], list[str], np.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        texts = [normalize_text(d.text) for d in docs]
        self._boiler, self._boiler_stats = learn_boilerplate(texts, self.cfg["boilerplate"])
        stripped: list[str] = []
        masked: list[str] = []
        stripped_chars = 0
        docs_stripped = 0
        for t in texts:
            s, chars, nlines = strip_boilerplate(t, self._boiler, self.cfg["boilerplate"])
            s = s if s.strip() else t  # never strip a doc to empty
            stripped.append(s)
            masked.append(mask_template_lines(s, self._boiler))
            stripped_chars += chars
            docs_stripped += int(nlines > 0)
        t_strip = time.perf_counter() - t0

        # Exact dedup on the *normalised full* text (not stripped): two pages
        # with the same body but different nav are different documents until the
        # near-dup stage decides otherwise on their stripped bodies.
        t1 = time.perf_counter()
        groups: dict[int, int] = {}
        exact_group = np.empty(len(docs), dtype=np.int32)
        for i, t in enumerate(texts):
            h = stable64(t.encode("utf-8"))
            exact_group[i] = groups.setdefault(h, i)
        exact_stats = {
            "exact_groups": len(groups),
            "exact_dups": len(docs) - len(groups),
        }
        return stripped, masked, exact_group, {
            "normalise_seconds": t_strip,
            "exact_seconds": time.perf_counter() - t1,
            "boilerplate": self._boiler_stats,
            "docs_with_boilerplate_stripped": docs_stripped,
            "boilerplate_chars_stripped": stripped_chars,
            **exact_stats,
        }

    # -- phase 2: signatures -------------------------------------------------
    def signatures(self, stripped: Sequence[str], exact_group: np.ndarray) -> tuple[list[int], np.ndarray, float]:
        """Compute one signature per exact-content group representative."""
        reps: list[int] = []
        seen: set[int] = set()
        for i, g in enumerate(exact_group.tolist()):
            if g not in seen:
                seen.add(g)
                reps.append(i)
        sigs = np.empty((len(reps), self.mh_cfg.num_perm), dtype=np.uint64)
        t0 = time.perf_counter()
        for row, i in enumerate(reps):
            sh = shingle_hashes(
                stripped[i],
                mode=self.cfg["shingle_mode"],
                word_n=int(self.cfg["word_shingles"]),
                char_n=int(self.cfg["char_shingles"]),
                encoder=self.encoder,
                max_char_shingles=int(self.cfg["max_char_shingles"]),
                rng_seed=int(self.cfg["seed"]) + i,
            )
            sigs[row] = self.hasher.signature(sh)
        return reps, sigs, time.perf_counter() - t0

    # -- phase 3: LSH + union-find ------------------------------------------
    def run(self, docs: Sequence[Doc]) -> DedupResult:
        if not docs:
            raise ValueError("empty document list")
        t_start = time.perf_counter()
        n = len(docs)
        stripped, masked, exact_group, prep_stats = self.prepare(docs)
        orig_texts = [normalize_text(d.text) for d in docs]

        reps, sigs, sig_seconds = self.signatures(masked, exact_group)
        n_reps = len(reps)

        t_lsh = time.perf_counter()
        keys = band_keys(sigs, self.mh_cfg.bands, self.mh_cfg.rows, int(self.cfg["band_key_salt"]))
        keys_flat = keys.reshape(-1)
        rep_ids = np.repeat(np.arange(n_reps, dtype=np.int32), self.mh_cfg.bands)
        lo, hi, pstats = pairs_from_keys(
            keys_flat,
            rep_ids,
            n_reps,
            max_bucket_size=int(self.cfg["max_bucket_size"]),
            max_pairs_per_doc=int(self.cfg["max_pairs_per_doc"]),
        )
        lsh_seconds = time.perf_counter() - t_lsh

        t_est = time.perf_counter()
        est = np.array(
            [self.hasher.estimate(sigs[a], sigs[b]) for a, b in zip(lo.tolist(), hi.tolist())],
            dtype=np.float64,
        )
        keep_edge = est >= float(self.cfg["min_jaccard"])
        if self.cfg["policy"].get("numeric_conflict_guard", True) and lo.size:
            keep_edge = keep_edge & self._numeric_ok(orig_texts, reps, lo, hi)
        if self.cfg["policy"].get("semantic_conflict_guard", True) and lo.size:
            keep_edge = keep_edge & self._semantic_ok(docs, reps, lo, hi)
        lo_e, hi_e, est_e = lo[keep_edge], hi[keep_edge], est[keep_edge]
        est_seconds = time.perf_counter() - t_est

        # Map representative rows back to document indices for reporting and
        # for any downstream consumer that joins on doc_id.
        rep_arr = np.asarray(reps, dtype=np.int32)
        pair_doc_lo = rep_arr[lo] if lo.size else lo
        pair_doc_hi = rep_arr[hi] if hi.size else hi

        # Union-find over representatives; seed with exact groups.
        t_uf = time.perf_counter()
        uf = UnionFind(n_reps)
        pos = {r: k for k, r in enumerate(reps)}
        # Exact-group members already share the group representative row; only
        # near-duplicate edges need unioning.
        uf.union_pairs(lo_e, hi_e)
        rep_cid = uf.component_ids()
        uf_seconds = time.perf_counter() - t_uf

        # Project representative clusters back to every input document.
        cluster_id = np.empty(n, dtype=np.int32)
        for i, g in enumerate(exact_group.tolist()):
            cluster_id[i] = int(rep_cid[pos[g]])

        kept = self._select_representatives(docs, stripped, cluster_id)
        cluster_sizes = Counter(cluster_id.tolist())
        t_total = time.perf_counter() - t_start
        raw_bytes = sum(len(d.text.encode("utf-8")) for d in docs)
        kept_bytes = sum(len(docs[i].text.encode("utf-8")) for i in kept)

        stats: dict[str, Any] = {
            "docs_in": n,
            "bytes_in": raw_bytes,
            "unique_content_groups": n_reps,
            "signatures": int(sigs.size),
            "signature_bytes": int(sigs.nbytes),
            "candidate_pairs": int(lo.size),
            "pairs_above_threshold": int(lo_e.size),
            "clusters": len(cluster_sizes),
            "docs_kept": len(kept),
            "bytes_kept": kept_bytes,
            "dedup_rate": 1.0 - len(kept) / n,
            "byte_reduction": 1.0 - kept_bytes / raw_bytes if raw_bytes else 0.0,
            "max_cluster": max(cluster_sizes.values()),
            "cluster_hist": dict(Counter(cluster_sizes.values()).most_common(10)),
            "pair_stats": pstats.__dict__,
            "bucket_hist": bucket_size_histogram(keys_flat),
            "seconds": {
                "total": t_total,
                "signatures": sig_seconds,
                "lsh": lsh_seconds,
                "estimate": est_seconds,
                "unionfind": uf_seconds,
                "prepare": prep_stats.get("normalise_seconds", 0.0) + prep_stats.get("exact_seconds", 0.0),
            },
            "throughput_mb_s": (raw_bytes / 1e6) / t_total,
            "peak_rss_mb": peak_rss_mb(),
            "lsh_theory": {
                "bands": self.mh_cfg.bands,
                "rows": self.mh_cfg.rows,
                "threshold": self.mh_cfg.threshold,
                "p_at_0.5": float(banding_curve(np.array([0.5]), self.mh_cfg.bands, self.mh_cfg.rows)[0]),
                "p_at_0.8": float(banding_curve(np.array([0.8]), self.mh_cfg.bands, self.mh_cfg.rows)[0]),
            },
            "config_hash": config_hash(self.cfg),
        }
        stats.update(prep_stats)
        stats["transitive_closure"] = transitive_closure_stats(cluster_id)
        log.info(
            "dedup %.2f%% (%d -> %d), %.1f MB/s, %.0fs",
            100 * stats["dedup_rate"], n, len(kept), stats["throughput_mb_s"], t_total,
        )
        return DedupResult(
            docs=list(docs),
            stripped=stripped,
            cluster_id=cluster_id,
            exact_group=exact_group,
            kept=kept,
            pair_lo=pair_doc_lo,
            pair_hi=pair_doc_hi,
            pair_est=est,
            pair_kept=keep_edge,
            stats=stats,
        )

    def _semantic_ok(
        self,
        docs: Sequence[Doc],
        reps: Sequence[int],
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> np.ndarray:
        """Reject edges whose verifiable answer/code keys disagree.

        Near-identical surface text can hide a different answer (a math problem
        with new operands) or a different implementation (one operator changed).
        When the caller supplies a semantic key, it outranks shingle similarity.
        """
        keys = self.cfg["policy"].get("semantic_keys", [])
        if not keys:
            return np.ones(lo.size, dtype=bool)
        out = np.ones(lo.size, dtype=bool)
        for k, (a, b) in enumerate(zip(lo.tolist(), hi.tolist())):
            ma = docs[reps[a]].meta
            mb = docs[reps[b]].meta
            for key in keys:
                va, vb = ma.get(key), mb.get(key)
                if va not in (None, "") and vb not in (None, "") and va != vb:
                    out[k] = False
                    break
        return out

    def _numeric_ok(
        self, texts: Sequence[str], reps: Sequence[int], lo: np.ndarray, hi: np.ndarray
    ) -> np.ndarray:
        """Reject edges whose documents disagree on their numeric facts.

        MinHash measures surface overlap; it cannot tell "invoice total 120" from
        "invoice total 980" when the skeleton dominates. Two docs that both carry
        >=2 numbers and share <34% of them are different records, not duplicates.
        This is the templated-boilerplate / legal-adjacent over-dedup guard.
        """
        pol = self.cfg["policy"]
        min_j = float(pol.get("numeric_jaccard_min", 0.34))
        min_t = int(pol.get("numeric_min_tokens", 2))
        cache: dict[int, set[str]] = {}

        def nums(doc_idx: int) -> set[str]:
            s = cache.get(doc_idx)
            if s is None:
                s = set(re.findall(r"\d+(?:\.\d+)?", texts[doc_idx]))
                cache[doc_idx] = s
            return s

        out = np.ones(lo.size, dtype=bool)
        for k, (a, b) in enumerate(zip(lo.tolist(), hi.tolist())):
            sa, sb = nums(reps[a]), nums(reps[b])
            if len(sa) >= min_t and len(sb) >= min_t:
                union = len(sa | sb)
                if union and len(sa & sb) / union < min_j:
                    out[k] = False
        return out

    def _select_representatives(
        self, docs: Sequence[Doc], stripped: Sequence[str], cluster_id: np.ndarray
    ) -> list[int]:
        policy = self.cfg["policy"].get("representative", "longest")
        by_cluster: dict[int, list[int]] = {}
        for i, c in enumerate(cluster_id.tolist()):
            by_cluster.setdefault(c, []).append(i)
        kept: list[int] = []
        for members in by_cluster.values():
            if policy == "first":
                best = min(members)
            elif policy == "min_id":
                best = min(members, key=lambda i: docs[i].doc_id)
            else:  # longest content, deterministic tie-break on doc_id
                best = max(members, key=lambda i: (len(stripped[i]), -docs[i].doc_id))
            kept.append(best)
        kept.sort()
        return kept

    def emit_kept(self, res: DedupResult, path: str | Path) -> int:
        """Write the deduplicated shard with cluster metadata."""
        from .util import write_jsonl

        csize = Counter(res.cluster_id.tolist())
        rows = []
        for i in res.kept:
            d = res.docs[i]
            text = d.text if self.cfg["policy"].get("keep_boilerplate") else res.stripped[i]
            row = {
                "doc_id": d.doc_id,
                "cluster_id": int(res.cluster_id[i]),
                "cluster_size": int(csize[int(res.cluster_id[i])]),
                "text": text,
                "shard": d.meta.get("shard", ""),
                "domain": d.meta.get("domain", ""),
                "meta": {k: v for k, v in d.meta.items() if k not in ("text",)},
            }
            rows.append(row)
        return write_jsonl(path, rows)


def build_data_card(
    res: DedupResult, input_path: str, cfg: dict[str, Any], output_path: str | None = None
) -> dict[str, Any]:
    from .util import sha256_file

    s = res.stats
    card = {
        "schema_version": "qpipe.data_card/v1",
        "stage": "stage1_dedup",
        "created_unix": int(time.time()),
        "config_hash": config_hash(cfg),
        "seed": cfg.get("seed"),
        "inputs": {
            "path": input_path,
            "sha256": sha256_file(input_path) if Path(input_path).exists() else None,
            "docs": s["docs_in"],
            "bytes": s["bytes_in"],
        },
        "outputs": {
            "path": output_path,
            "sha256": sha256_file(output_path) if output_path and Path(output_path).exists() else None,
            "docs": s["docs_kept"],
            "bytes": s["bytes_kept"],
        },
        "quality": {
            "dedup_rate": s["dedup_rate"],
            "byte_reduction": s["byte_reduction"],
            "max_cluster": s["max_cluster"],
            "lsh_theory": s["lsh_theory"],
            "config_hash": s["config_hash"],
        },
        "cluster_id_scheme": "min(doc_id) over the connected component; stable for a fixed corpus",
        "known_limitations": [
            "Cluster ids are stable across shard order but not across corpus mutations.",
            "Buckets above max_bucket_size are sampled, not exhaustively paired.",
            "Boilerplate stripping is boundary-only and tuned for web chrome.",
        ],
        "stats": s,
    }
    return card


__all__ = [
    "DEFAULT_STAGE1",
    "DedupPipeline",
    "DedupResult",
    "Doc",
    "build_data_card",
    "learn_boilerplate",
    "strip_boilerplate",
]
