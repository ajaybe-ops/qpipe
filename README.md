# QPIPE: two-stage data quality for LLM corpora

QPIPE turns raw crawl and teacher-generated reasoning traces into a registered,
reproducible training manifest. It is two pipelines that share hashing, config and
data-card conventions:

* **Stage 1** removes exact and near duplicates and masks boilerplate from
  web-scale text with MinHash/LSH, numeric/semantic guards and deterministic
  connected components.
* **Stage 2** filters reasoning traces with a verifier cascade: structural
  heuristics, k-sample self-consistency, sandboxed execution, symbolic math, a
  reward model and a calibrated LLM judge.

Every number in `results/` is produced by a script in `experiments/`. The code is
the reference implementation; the PB-scale execution path is
`spark/stage1_spark.py`.

## Headline measured results

| | Stage 1 (web) | Stage 2 (reasoning) |
|---|---|---|
| Corpus | 42,052 docs / 54.3 MB | 13,800 traces (460 dev, 13,340 test) |
| Output | 34,076 docs, **19.0% dedup** (19.3% bytes) | **29.5% yield**, precision **1.000** |
| Quality | pair P **1.000** / R **0.624** / F1 **0.769**; purity 100% | unique-correct recall **0.954**; gamed accept **0%** |
| Cost | **$3.76/TB** compute | **$243 / 1M accepted traces** ($0.35/Mtok verification) |
| Determinism | identical cluster hash on rerun | identical decisions on rerun |
| Contamination | dedup alone is not enough; explicit purge takes 64.4% -> 0% | 0% on new-template held-out |

The full four-way ablation (none / S1 / S2 / both) is in
[`results/ablation.md`](results/ablation.md); the economics and break-even table
is in [`results/stage2.md`](results/stage2.md).

## Quickstart

Windows PowerShell, Python 3.11+ (developed on 3.14), `numpy`, `pyyaml`, `pytest`.
No GPU, Spark, pandas or scipy is required for the local pipeline.

```powershell
cd qpipe
$env:PYTHONPATH = "src;experiments"

# 1. reproducible synthetic corpora with exact ground truth
python experiments/gen_corpus.py --out data --web-docs 25000 --traces 12000

# 2. Stage 1: accuracy, throughput, memory, determinism, contamination
python experiments/run_stage1.py --data data/web --out results

# 3. Stage 2: judge calibration, cascade, gaming, format shift, economics
python experiments/run_stage2.py --data data/reasoning --out results

# 4. four-way ablation and data-scaling fit
python experiments/run_ablation.py --data data/reasoning --out results

# 5. tests
$env:PYTHONPATH = "src"
python -m pytest tests -q
```

Outputs are written to `results/` as both JSON (machine-readable) and Markdown
(the report). A run is reproducible from its `config_hash` and `seed`.

## Repository map

```
qpipe/
  src/qpipe/
    minhash.py        seeded MinHash signatures, banding curve
    lsh.py            band keys, bucket histograms, capped pair generation
    unionfind.py      union-find, transitive-closure stats
    stage1.py         dedup pipeline, boilerplate/template model, data card
    verifiers.py      heuristics, self-consistency, execution, math, RM, trace dedup
    judge.py          rubric prompt, Mock/OpenAI judge, kappa, threshold, bias audits
    cascade.py        tier order, funnel, frontier, gaming audit
    costs.py          price sheet, $/TB, $/1M traces, effective-token cost, break-even
    scaling.py        loss-curve fit, effective tokens, bootstrap
    proxy_lm.py       interpolated trigram LM used by the ablation
    contamination.py  13-gram containment, MinHash leakage, format audit
    registry.py       append-only, content-addressed dataset registry
  experiments/
    gen_corpus.py     synthetic web + reasoning corpora, exact labels
    run_stage1.py     Stage 1 benchmark and report
    run_stage2.py     Stage 2 calibration, cascade, audits, economics
    run_ablation.py   4-way ablation, scaling fit, effective-token gain
  configs/            stage1.yaml, stage2.yaml, costs.yaml (config-as-code)
  results/            measured outputs: *.md + *.json + data card
  docs/               architecture.mmd, runbook.md, data_card_template.md
  spark/              distributed Stage 1 (production path, not run locally)
  tests/              34 unit/integration tests
```

## Stage 1: design and measured tradeoffs

Pipeline per shard: normalise -> exact hash -> learn/strip boundary boilerplate
and mask template lines -> MinHash (128 perms, seeded blake2b) -> LSH banding
(32 x 4) -> capped candidate pairs -> MinHash estimate cut at 0.80 -> numeric and
semantic conflict guards -> union-find -> representative selection -> data card.

Key measured choices:

| choice | why | measured cost of the alternative |
|---|---|---|
| 32 x 4 bands | knee of the candidate/recall curve | 8 x 16 loses 6 recall points; 64 x 2 generates 290x more candidates for no recall gain |
| threshold 0.80 | precision-first | 0.90 loses ~9 recall points; 0.50 adds candidates with no precision gain |
| numeric guard | invoices/tables share a skeleton, differ in facts | without it, **80.15%** of hard-negative pairs merge |
| template-line masking | strips repeated skeleton lines before hashing | the probe shows 0.00% over-merge with or without it (the numeric guard already covers numeric templates); kept as defence for non-numeric templates, at ~0.2 MB/s |
| boundary-only boilerplate | strip chrome, never body | no stripping: dedup 24.5%, recall 0.778, but page furniture stays in the training text and unrelated pages share chrome on real crawl |
| cluster id = min(doc_id) | deterministic for a fixed corpus | not stable across corpus mutation; documented in the data card |

Measured: 19.0% dedup, pair precision 1.000, recall 0.624, cluster purity 100%,
hard-negative merge 0%, template over-merge 0%, 1.43 MB/s/core, peak RSS 384 MB.
The 19.0% is real redundancy; a representative is kept per component, not one per
pair.

### Distributed story

`spark/stage1_spark.py` is the same algorithm with a two-phase union-find: local
components per partition, then label propagation on the much smaller local-root
graph. Hot band keys are capped at 256 docs with a deterministic prefix sample
(not a random sample), so reruns are identical. Signatures are 1 KB/doc, so the
shuffle is signatures, not the 1 PB corpus.

### Contamination is not dedup

Dedup keeps one representative of every leaked cluster, so it cannot remove
eval leakage. Measured on the Stage 1 probe: 64.4% of eval docs had >=50%
13-gram containment in raw training data, 62.8% after dedup, 0% after an explicit
purge. The purge is a separate, mandatory step in the runbook.

## Stage 2: design and measured tradeoffs

Tier order is a cost/recall optimisation, not a quality ranking: cheap checks
that can *prove* failure run first, and execution/math run before the judge so a
confident-but-wrong trace cannot buy its way past a rubric.

```
dedup -> heuristics -> self-consistency -> execution -> math -> reward model -> judge
```

Measured funnel on 13,340 test traces:

| tier | pass rate | why it exists |
|---|---|---|
| dedup | 52.5% | the corpus has 7,312 unique texts in 13,800 traces; the 47.5% removed is genuine redundancy |
| heuristics | 90.3% | too short / no extractable answer |
| self-consistency | 78.6% | answer disagrees with the k-sample majority |
| execution | 99.9% | sandboxed unit tests for code |
| math | 82.9% | reference-answer check |
| reward model | 100.0% | **adds cost, rejects nothing after execution/math** |
| judge | 95.4% | calibrated rubric on the survivors |

The reward-model result is the honest negative finding: as ordered, it is
redundant. Keep it only if it can reject traces the judge accepts; here it cannot,
so the production default should either drop it or move it before the judge and
measure the judge-call saving.

Policy comparison (test set):

| policy | yield | precision | unique-correct recall | $/1M accepted | gamed accept |
|---|---|---|---|---|---|
| accept all | 100% | 0.571 | 1.000 | $0 | 100% |
| judge only | 58.1% | 0.950 | 0.965 | $138 | 30.0% |
| reward model only | 47.3% | 0.653 | 1.000 | $151 | 55.2% |
| cascade without execution/math | 29.9% | 0.987 | 0.954 | $288 | 5.3% |
| **full cascade** | **29.5%** | **1.000** | **0.954** | **$243** | **0.0%** |

Judge calibration on 460 human-labelled dev traces: Cohen's kappa **0.763** at
the default 0.55, **0.786** at the utility-tuned 0.571, **0.841** with an
execution/reference override (95% CI [0.786, 0.887]). Position-swap consistency
is **0.850** (below the 0.90 SLO; production must average both orders), verbosity
coefficient **0.067**, ECE **0.150** (0.085 with the override). The judge is a
`MockJudge` that simulates these biases; the calibration code is the production
path, and an OpenAI-compatible client is included but untested without a key.

Format-shift audit on 500 semantics-preserving held-out traces: heuristic 0.0,
math 0.0, judge +0.1, cascade +0.3 points. The deliberately format-sensitive
negative control drops **-51.0 points**, which proves the audit can detect the
failure it is designed to catch.

## Four-way ablation

| variant | docs kept | held-out bits/token @197.7k | effective-token gain | dirty tokens needed to match clean |
|---|---|---|---|---|
| none | 8,688 | 2.8258 | 0.859x | 1.16x |
| S1 only | 6,249 | 2.8027 | 0.935x | 1.07x |
| S2 only | 4,827 | 2.8271 | 0.855x | 1.17x |
| **both** | **3,570** | **2.7834** | **1.004x** | **1.00x** |

Clean-curve fit: `L(D) = 0.0107 + 9.1184 * D^-0.0976`, R² = 0.9995.

Reading: cleaning is worth ~16% more effective tokens (`none` 0.859x -> `both`
1.004x). Stage 1 supplies most of it. Stage 2 alone is ~neutral on *surface* loss
because a trigram LM cannot see whether an answer is correct; S2's value is
measured by the cascade (precision 0.571 -> 1.000, gamed accept 100% -> 0%), not
by bits/token. Do not use this table to justify S2 on pretraining FLOPs.

Scope: math only, 8,688 training traces, 383 held-out correct traces from a
deterministic 10% split. Code is excluded because the synthetic corpus has only
14 unique implementations; Stage 1 correctly removes 99.7% of them, which starves
the proxy LM. Code correctness is measured by the Stage 2 execution tier.

## Scale: 54 MB measured, 1 TB / 1 PB modeled

The runnable demo is 54.3 MB of web text and 13,800 traces. A literal 1 TB local
run would take ~194 core-hours at the measured 1.43 MB/s Python rate, and a 1 PB
run is a cluster job. The TB/PB figures below are therefore a **model with
explicit inputs**, not a measurement:

| input | value |
|---|---|
| measured single-core throughput | 1.43 MB/s |
| kernel gain (Rust/C++ shingle+hash vs Python reference) | 6x |
| node | 64 vCPU, 200 MB/s S3 GET cap |
| passes / utilization / retry | 2.5 / 0.85 / 1.15 |
| modeled node throughput | 68.0 MB/s |
| 1 TB | 4.1 node-hours |
| 1 PB | 4,085 node-hours (~170 node-days) |
| 1 PB compute at $0.80/node-hr | **$3,758** |
| 1 PB storage, 2 months, IA ($12.5/TB-month) | **$25,000** |
| 1 PB storage, 2 months, Standard ($23/TB-month) | **$46,000** |

Memory bound: 128 perms x 8 B = 1 KB/doc of signatures. The measured
single-process peak is 384 MB for 42k docs (~9 KB/doc all-in, dominated by
Python text objects). A Spark executor handles ~1M docs per shard (~1 GB of
signatures plus text), and the global union-find runs on local roots. A 1 PB
corpus is ~250M docs at 4 KB/doc, i.e. ~250 shards.

**What was not run here:** 1 TB or 1 PB, PySpark, an OpenAI judge, or a
transformer. `spark/stage1_spark.py` is syntax-checked, not executed. The memo
labels every PB number as modeled; the measured artifacts are the 54 MB Stage 1
run, the 13,800-trace Stage 2 run and the trigram ablation.

## Reproducibility

* Every hash is seeded blake2b; Python's `hash()` is never used for signatures,
  band keys or cluster ids.
* `configs/stage1.yaml` and `configs/costs.yaml` are loaded at run time; Stage 2
  and the ablation pin their configs in code. `load_config` rejects unknown keys.
* Every result JSON records `config_hash` and `seed`; the Stage 1 data card also
  carries input/output hashes.
* Reruns are deterministic: Stage 1 cluster hash and Stage 2 decision hash are
  compared across two runs in the reports.
* `tests/` has 34 tests covering hashing, banding, union-find, guards, verifier
  tiers, kappa, threshold selection, scaling and cost math.

## Assumptions and limitations

* **Synthetic corpora.** Text is generated so ground truth is exact; the
  pipeline never consumes labels. Synthetic web is easier than real crawl, and
  the dedup rate/precision will move on real data.
* **MockJudge.** Kappa, position and verbosity numbers are a simulation of an
  imperfect judge, not a GPT result. The calibration/threshold code is real.
* **Trigram proxy.** The ablation measures direction and a real scaling fit on an
  interpolated trigram LM. The magnitude does not transfer to a 7B transformer;
  the harness swaps in a transformer at `proxy_lm.py`.
* **No 1 TB run.** The PB story is a model plus a distributed job, not a local
  measurement.
* **Cluster ids** are deterministic for a fixed corpus and shard order, not
  stable across corpus mutation. Rollback uses manifests, not ids.

## Docs

* [`docs/architecture.mmd`](docs/architecture.mmd) - data path, governance, sharding.
* [`docs/runbook.md`](docs/runbook.md) - SLOs, alerts, backfill, rollback, re-calibration.
* [`docs/data_card_template.md`](docs/data_card_template.md) - field contract and promotion checklist.
* [`results/stage1.md`](results/stage1.md), [`results/stage2.md`](results/stage2.md),
  [`results/ablation.md`](results/ablation.md) - measured reports.
* `MEMO.md` - the staff-engineer decision memo, including the $50k budget.
