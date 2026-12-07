# MEMO: QPIPE, a two-stage data-quality pipeline for 1 PB corpora

**To:** VP Engineering, Data Platform
**From:** Staff Engineer, Data Quality
**Date:** 2026-12-06
**Re:** Measured results, economics, failure modes, and a $50k ask

---

## 0. Decision requested

Approve **$50k incremental spend for one quarter** to productionise QPIPE:

1. **Ship Stage 1 now** on all web shards. It is measured, deterministic, cheap
   and positive-ROI on storage and duplicate compute.
2. **Pilot Stage 2** on one reasoning/SFT dataset with a human-audited calibration
   set. Do not gate pretraining on the full cascade.
3. **Fund the label set and the drift audit** that make the judge's kappa and the
   gamed-accept rate trustworthy.

Kill criteria are in §10. The short version: if Stage 2 does not buy at least 5
points of human-audited precision over judge-only, or costs more than 10% of
teacher generation, stop.

---

## 1. Why this exists

At 1 PB the data *is* the training run. Four failures are expensive and invisible
on a loss curve:

* **Duplicates** waste compute and cause memorisation. A 19% duplicate rate is
  19% of a multi-hundred-thousand-dollar run spent re-learning the same text.
* **Boilerplate** (nav, licences, cookie banners) consumes context and teaches
  the model to emit chrome.
* **Eval contamination** invalidates every benchmark number you report.
* **Wrong reasoning traces** teach wrong reasoning. A verbose, confident, wrong
  trace is the failure mode a reward model and a judge are most likely to miss.

QPIPE makes each of these measurable, cheap to remove, and reversible. It is not
a research project: the reference implementation runs today, the measured
artifacts are in `results/`, and the PB path is a Spark job with the same hash
and seed constants.

---

## 2. What was built, and what is actually measured

| component | state | evidence |
|---|---|---|
| Stage 1 dedup (MinHash/LSH, guards, union-find) | measured | `results/stage1.md`, `stage1.json`, `stage1_data_card.json` |
| Stage 2 cascade (7 tiers, calibration, economics) | measured | `results/stage2.md`, `stage2.json` |
| 4-way ablation + scaling fit | measured | `results/ablation.md`, `ablation.json` |
| 34 unit/integration tests | passing | `pytest tests -q` |
| Spark PB job | written, syntax-checked, **not executed** | `spark/stage1_spark.py` |
| OpenAI judge client | written, **not executed** (no key) | `src/qpipe/judge.py` |
| 7B transformer ablation | **not run** (no GPU); trigram proxy | `src/qpipe/proxy_lm.py` |
| 1 TB / 1 PB run | **modeled**, not measured | §6, `costs.py` |

The local corpora are synthetic with exact ground truth: 42,052 web docs / 54.3 MB
and 13,800 reasoning traces. The pipeline never consumes the labels; they exist
only to score it. Synthetic text is easier than real crawl, and every conclusion
below is labelled with that caveat.

---

## 3. Stage 1: dedup

### 3.1 Pipeline

`normalise -> exact hash -> learn/strip boundary boilerplate + mask template lines
-> MinHash (128 perms, seeded blake2b) -> LSH 32x4 -> capped candidate pairs ->
MinHash estimate cut at 0.80 -> numeric + semantic conflict guards -> union-find ->
representative selection -> data card`.

### 3.2 Measured results

| metric | value |
|---|---|
| docs in / kept | 42,052 / 34,076 |
| dedup rate / byte reduction | **19.0%** / 19.3% |
| pair precision / recall / F1 | **1.000 / 0.624 / 0.769** |
| cluster purity | **100.0%** |
| hard-negative merge | **0.00%** |
| template over-merge | **0.00%** |
| throughput (single Python process) | 1.43 MB/s/core |
| peak RSS | 384 MB |
| determinism | identical cluster hash on rerun |
| cost | **$3.76/TB** compute |

### 3.3 The three load-bearing findings

**1. The numeric guard is not optional.** Invoices, stats tables and product
pages share a skeleton and differ only in numbers. Without the guard, **80.15%**
of the labelled hard-negative pairs merge and pair precision falls to 0.851. With
it, the merge rate is 0.00% and precision is 1.000. This is the difference between
a deduper and a corpus shredder.

**2. Dedup is not decontamination.** Measured on the Stage 1 probe: 64.4% of eval
docs had >=50% 13-gram containment in raw training data, **62.8% after dedup**,
and **0% only after an explicit purge**. Dedup keeps one representative of every
leaked cluster, which is exactly the wrong behaviour for an eval set. The purge is
a separate, mandatory step in the runbook.

**3. The operating point is 0.80, not 0.90.** The threshold sweep is flat from
0.50 to 0.80 (precision 1.000, recall 0.624); at 0.85 recall falls to 0.572, at
0.90 to 0.532 and at 0.95 to 0.509. Raising the threshold buys no precision and
costs 5-11 recall points. 32x4 is the knee of the banding curve: 64x2 generates **101.4
candidates/doc vs 0.35** (290x) for no recall gain, and 8x16 loses 6 recall points.

### 3.4 Sharding and memory

The Spark job uses two-phase connected components: local union-find per partition,
then label propagation on the much smaller local-root graph. Hot band keys are
capped at 256 docs with a **deterministic prefix sample**, not a random one, so
reruns are identical. Signatures are 128 x 8 B = **1 KB/doc**; the shuffle is
signatures, not the 1 PB corpus. A 1 PB corpus at 4 KB/doc is ~250M docs, ~250
shards of ~1M docs.

---

## 4. Stage 2: verifier cascade

### 4.1 Tier order

`dedup -> heuristics -> self-consistency -> execution -> math -> reward model -> judge`

This is a cost/recall ordering, not a quality ranking. Cheap checks that can
*prove* failure run first; execution and math run before the judge so a
confident-but-wrong trace cannot buy its way past a rubric. The judge never sees
what a unit test can decide.

### 4.2 Funnel (13,340 test traces)

| tier | pass rate | dominant reason |
|---|---|---|
| dedup | 52.5% | near-duplicate trace |
| heuristics | 90.3% | too short / no extractable answer |
| self-consistency | 78.6% | answer disagrees with the k-sample majority |
| execution | 99.9% | unit tests failed (3 traces) |
| math | 82.9% | answer mismatch (847) |
| reward model | **100.0%** | **rejects nothing after execution/math** |
| judge | 95.4% | below the calibrated threshold |

The corpus has 7,312 unique texts in 13,800 traces, so the 47.5% removed by the
dedup tier is genuine redundancy, not over-merge. The reward-model result is the honest negative
finding: as ordered, it adds **$150/1M checked** and rejects zero traces. Either
drop it or move it before the judge and prove a judge-call saving. Do not ship it
because the architecture diagram has a box for it.

### 4.3 Policy comparison

| policy | yield | precision | unique-correct recall | $/1M accepted | gamed accept |
|---|---|---|---|---|---|
| accept all | 100% | 0.571 | 1.000 | $0 | 100% |
| judge only | 58.1% | 0.950 | 0.965 | $138 | 30.0% |
| reward model only | 47.3% | 0.653 | 1.000 | $151 | 55.2% |
| cascade without execution/math | 29.9% | 0.987 | 0.954 | $288 | 5.3% |
| **full cascade** | **29.5%** | **1.000** | **0.954** | **$243** | **0.0%** |

Read the last two rows together: the execution/math tiers are the anti-gaming
countermeasure. Remove them and the gamed accept rate goes from 0% to 5.3%; the
judge alone is 30%. Precision 1.000 is on synthetic data with exact labels; on
real traces expect 0.97-0.99 and a larger human audit.

### 4.4 Judge calibration

| threshold | accuracy | precision | recall | kappa | 95% CI | ECE |
|---|---|---|---|---|---|---|
| 0.55 default | 0.885 | 0.854 | 0.957 | 0.763 | [0.696, 0.820] | 0.150 |
| 0.57 utility-tuned | 0.896 | 0.874 | 0.949 | 0.786 | [0.712, 0.839] | 0.150 |
| 0.57 + execution override | 0.922 | 0.914 | 0.949 | **0.841** | [0.786, 0.887] | 0.085 |

Position-swap consistency **0.850** (below the 0.90 SLO), verbosity coefficient
**0.067**, ECE 0.150. The judge is a `MockJudge` that simulates these biases
deterministically; the calibration and threshold code is the production path. The
0.850 consistency is a warning, not a footnote: **average both orders in
production**, never trust a single-order pairwise call.

### 4.5 Format and contamination audits

On 500 semantics-preserving held-out traces (all math converted from `\boxed{}`
to plain), the real verifiers are invariant: heuristic 0.0, math 0.0, judge +0.1,
cascade +0.3 points. The deliberately format-sensitive negative control drops
**-51.0 points**, proving the audit can detect the failure it is designed to
catch. Held-out contamination is **0%** at >=50% 13-gram containment and 0%
MinHash leakage at Jaccard >= 0.5, because the held-out set uses different surface
templates from training. That is the correct way to test contamination: a
same-template held-out set is contaminated by construction and would measure the
generator, not the pipeline.

---

## 5. Four-way ablation

Math-only, 8,688 training traces, 383 held-out correct traces (23,670 tokens) from
a deterministic in-distribution 10% split. Code is excluded because the synthetic
corpus has only 14 unique implementations; Stage 1 correctly removes 99.7% of
them and starves a trigram LM of code vocabulary. Code correctness is measured by
the execution tier (99.9% pass on 4,132 traces).

| variant | docs kept | held-out bits/token @197.7k | effective-token gain | dirty tokens needed |
|---|---|---|---|---|
| none | 8,688 | 2.8258 | 0.859x | 1.16x |
| S1 only | 6,249 | 2.8027 | 0.935x | 1.07x |
| S2 only | 4,827 | 2.8271 | 0.855x | 1.17x |
| **both** | **3,570** | **2.7834** | **1.004x** | **1.00x** |

Clean-curve fit: `L(D) = 0.0107 + 9.1184 * D^-0.0976`, R² = 0.9995.

**Reading.** Cleaning is worth ~16% more effective tokens (`none` 0.859x ->
`both` 1.004x). Stage 1 supplies most of it. Stage 2 alone is ~neutral on surface
loss because a trigram LM cannot see whether an answer is correct; its value is
measured by precision/gaming (0.571 -> 1.000, gamed 100% -> 0%), not by
bits/token. **Do not use this table to justify S2 on pretraining FLOPs.**

**Honesty constraint.** This is a real model with a real held-out cross-entropy
and a real fit, but it is an interpolated trigram, not a 7B transformer. The
direction and the arithmetic are measured; the magnitude does not transfer. The
harness swaps in a transformer at `proxy_lm.py` when a GPU is available.

---

## 6. Economics

### 6.1 Stage 1

| quantity | value |
|---|---|
| $/TB (compute, retry included) | **$3.76** |
| 1 PB compute | **$3,758** |
| 1 PB storage, 2 months, IA | **$25,000** |
| 1 PB storage, 2 months, Standard | **$46,000** |

Stage 1 removes 19% of bytes. On a fixed raw corpus you either train 19% fewer
steps or spend the same compute on 19% more unique data. At 7B and 1T tokens
($0.112/Mtok), 19% of the run is **~$21k**; the storage saving is **~$4.8k**. The
pipeline costs **$3.8k** compute. Stage 1 is positive-ROI on the duplicate
fraction alone, before any quality argument.

### 6.2 Stage 2

| quantity | value |
|---|---|
| verification cost | **$0.35/Mtok** ($243/1M accepted traces) |
| all-in (teacher generation + verification) | $13.44/Mtok |
| generation | $2,700/1M input traces ($0.0027/trace) |
| break-even penalty, verification-only, 7B | **3.10x** |
| break-even penalty, verification-only, 70B | **0.31x** |
| break-even penalty, all-in, 7B | 119.81x |

Two readings, and the difference matters:

* **All-in is the wrong number for a go/no-go.** Teacher generation is incurred
  whether or not you verify; the incremental cost of the pipeline is the
  verification column. The all-in break-even (119.8x at 7B) compares a sunk cost
  to a marginal one.
* **Verification-only is the right number, and it is still demanding.** At 7B the
  pipeline must buy 3.1x effective tokens to pay back on pretraining compute. The
  full pipeline buys 1.16x (a ~16% gain), and almost all of that is Stage 1;
  Stage 2 alone is ~neutral on surface loss. So **Stage 2 is not justified by
  pretraining loss at 7B.** At 70B the penalty falls to 0.31x and the case is
  closer, but the proxy cannot prove it.

The real Stage 2 payback is **SFT correctness and label substitution**, not
pretraining FLOPs. Human verification of a reasoning trace is ~$1-5; the cascade
is **$0.00007 per input trace** ($0.00024 per accepted). On 100M input traces that
is $7.2k of verification against $100-500M of human review. Even a 1% human audit
is $1-5M. That is the argument; the pretraining-loss argument is not.

### 6.3 The $50k

| line item | detail | cost |
|---|---|---|
| human labels | 10,000 reasoning traces x $2.50, stratified by teacher/kind | $25,000 |
| compute | 1 PB Stage 1 ($3.8k) + 100M trace verification ($7.2k) + reruns/ablations ($1.0k) | $12,000 |
| storage | 200 TB IA x 3 months x $12.5/TB-month | $7,500 |
| contingency | incidents, re-runs, a second judge model | $5,500 |
| **total** | | **$50,000** |

Expected first-quarter return: Stage 1 ~$26k (avoided duplicate compute + storage),
Stage 2 label substitution >$1M at even a 1% audit of 100M traces, plus avoided
bad-release risk. The ask is not a bet on a speculative gain; it is the cost of measuring the
gain on real data before committing a training run.

---

## 7. Failure modes, named

| failure | symptom | mitigation | detected by |
|---|---|---|---|
| boilerplate over-strip | dedup rate jumps; docs lose body | boundary-only strip; template lines masked, not deleted | dedup-rate alert + 1% replay |
| templated over-merge | invoices/legal docs collapse | numeric guard + template masking + semantic keys | template over-merge probe |
| transitive over-merge | one bridge merges two topics | threshold 0.8; cluster purity probe; max-cluster alert | purity + max cluster |
| LSH skew | one bucket dominates runtime | cap 256; deterministic prefix sample; salt hot bands | bucket histogram |
| hash instability | rerun changes cluster ids | seeded blake2b; no Python `hash`; config hash in card | nightly 1% replay |
| judge position bias | same pair flips under swap | blind order-swap, average, consistency SLO | position audit |
| judge verbosity bias | long wrong answers pass | rubric forbids style; length-stratified thresholds; execution first | verbosity coefficient |
| reward hacking | verbose/confident wrong traces | execution/math before judge; gamed monitor | gamed accept rate |
| eval contamination | eval n-grams in training | explicit purge, not dedup; per-eval-set audit | 13-gram + MinHash |
| format leakage | verifier pass rate shifts with formatting | format-shift audit with negative control | one-way format shift |
| cost blow-up | judge called on all traces | cascade order; judge only on survivors | $/1M accepted alert |
| sandbox escape | code tier runs untrusted code | gVisor/Firecracker, no network, read-only FS, 2 vCPU/512 MB, timeout | sandbox telemetry |

Two failures found **during this build**, which is why the guards exist:

* A truncation heuristic rejected every complete trace ending in a number
  (`Answer: 42`), silently zeroing the cascade. Fixed to trigger only on an
  explicit ellipsis.
* Trace dedup merged distinct math problems and correct/broken code variants on
  surface 8-grams. Fixed with numeric-conflict and answer/code guards; the
  over-dedup is now 0% on the probes.

---

## 8. Reproducibility and governance

* **Seeded hashing.** Every signature, band key and cluster id derives from
  blake2b; Python's randomised `hash()` is never used. Stage 1 reruns produce an
  identical cluster hash; Stage 2 reruns produce an identical decision hash.
* **Config-as-code.** `configs/stage1.yaml` and `configs/costs.yaml` are loaded by
  the runners; Stage 2 and the ablation pin their configs in code and write
  `config_hash` + `seed` into the result JSON. Unknown keys are rejected.
* **Data cards.** Input/output hashes, docs, bytes, quality metrics, known
  limitations, source/licence/PII/contamination blocks. Template and promotion
  checklist in `docs/data_card_template.md`.
* **Registry.** Append-only, content-addressed. Rollback is a manifest pointer,
  never an in-place mutation.
* **Runbook.** `docs/runbook.md`: SLOs, dashboards, six alerts with first
  response, backfill, rollback, judge re-calibration.

Reproduce:

```powershell
cd qpipe
$env:PYTHONPATH = "src;experiments"
python experiments/gen_corpus.py --out data --web-docs 25000 --traces 12000
python experiments/run_stage1.py --data data/web --out results
python experiments/run_stage2.py --data data/reasoning --out results
python experiments/run_ablation.py --data data/reasoning --out results --kinds math
$env:PYTHONPATH = "src"; python -m pytest tests -q
```

---

## 9. Threats to validity

| threat | effect | de-risking |
|---|---|---|
| synthetic web is easier than crawl | 19% dedup and 1.000 precision may not transfer | 1% real-shard pilot with a labelled probe |
| MockJudge is not a frontier judge | kappa 0.84 and 0% gamed are optimistic | 10k human labels; re-fit threshold; OpenAI client |
| trigram proxy cannot see correctness | S2's value is invisible in bits/token | judge by precision/gaming, not loss |
| no 1 TB / 1 PB run | throughput and cost are modeled | Spark pilot on 10 TB, then 1 PB |
| code subpopulation is degenerate | 14 unique implementations | real code corpus; per-kind yield monitor |
| human-label price is an assumption | $2.50/trace could be $5-10 | quote from two vendors before commit |

The conclusion most likely to change: **Stage 2's compute justification**. If the
real judge's kappa is 0.70 and the real SFT gain is 5 points of correctness, the
pilot still pays back on label substitution but not on pretraining FLOPs. That is
already the recommendation.

---

## 10. Recommendation

1. **Ship Stage 1 now.** Low risk, deterministic, positive-ROI on the duplicate
   fraction. Keep the numeric/semantic guards and the explicit purge.
2. **Pilot Stage 2 on one SFT dataset.** Promote only if, on 500 human-audited
   traces: kappa >= 0.70, position consistency >= 0.90 after swap-averaging,
   gamed accept <= 2%, and precision >= 5 points above judge-only.
3. **Drop or reorder the reward model.** It rejects nothing after execution/math
   and costs $150/1M checked. Prove a judge-call saving or remove it.
4. **Do not gate pretraining on the full cascade.** Stage 1 + contamination purge
   is the pretraining path; the cascade is for SFT/reasoning data.
5. **Fund the labels.** The judge is a measurement instrument; without 10k labels
   the kappa and the 2% gamed SLO are unfalsifiable.

Kill Stage 2 if the pilot misses the precision or gamed threshold, or if
verification exceeds 10% of teacher generation. The pipeline is modular; Stage 1
survives that decision.

---

## Appendix: artifact map

| claim | artifact |
|---|---|
| Stage 1 accuracy, throughput, memory, cost | `results/stage1.md`, `stage1.json`, `stage1_data_card.json` |
| Stage 1 contamination | `results/stage1.md` §Contamination |
| Stage 2 calibration, funnel, policies, gaming | `results/stage2.md`, `stage2.json` |
| Format-shift and contamination audits | `results/stage2.md` |
| Economics and break-even | `results/stage2.json` (`economics`) |
| 4-way ablation and scaling fit | `results/ablation.md`, `ablation.json` |
| Architecture | `docs/architecture.mmd` |
| Ops | `docs/runbook.md` |
| Data card contract | `docs/data_card_template.md` |
| PB execution path | `spark/stage1_spark.py` |
