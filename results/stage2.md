# Stage 2 results (measured)

Corpus: **13,800 traces** (460 dev with human labels, 13,340 test), 1,200 held-out correct, 500 format-shifted. Test correct rate 57.1%; 393 gamed traces.

> The judge is `MockJudge`: it simulates a rubric judge with measured position/verbosity bias and noise. Kappa and bias numbers are therefore a *simulation* of an imperfect judge, not an OpenAI result. The calibration and thresholding code is the production code path.


## Judge calibration (dev, human labels)

| threshold | accuracy | precision | recall | F1 | kappa | 95% CI | ECE |
|---|---|---|---|---|---|---|---|
| 0.55 default | 0.885 | 0.854 | 0.957 | 0.902 | 0.763 | [0.696, 0.820] | 0.150 |
| 0.57 utility-tuned | 0.896 | 0.874 | 0.949 | 0.910 | 0.786 | [0.712, 0.839] | 0.150 |
| 0.57 + execution override | 0.922 | 0.914 | 0.949 | 0.931 | 0.841 | [0.786, 0.887] | 0.085 |

Position bias: order-swap self-consistency **0.850** (bias magnitude 0.150, n=200). Verbosity: OLS log-length coefficient **0.067** (0 is unbiased).

| score bin | n | mean score | empirical accuracy |
|---|---|---|---|
| 0.0-0.2 | 29 | 0.158 | 0.034 |
| 0.2-0.4 | 102 | 0.296 | 0.039 |
| 0.4-0.6 | 62 | 0.501 | 0.258 |
| 0.6-0.8 | 131 | 0.720 | 0.878 |
| 0.8-1.0 | 136 | 0.855 | 0.882 |

## Cascade funnel (test set)

| tier | in | pass | fail | pass rate | cost | $/1M checked | top reasons |
|---|---|---|---|---|---|---|---|
| dedup | 13,340 | 6,999 | 6,341 | 52.5% | $0.01 | $0 | near_duplicate_trace:6341 |
| heuristics | 6,999 | 6,321 | 678 | 90.3% | $0.00 | $0 | too_short:617, no_extractable_answer:337 |
| self_consistency | 6,321 | 4,969 | 1,352 | 78.6% | $0.00 | $0 | answer_disagrees_with_majority:1352 |
| execution | 4,969 | 4,966 | 3 | 99.9% | $0.00 | $0 | tests_failed:3 |
| math | 4,966 | 4,119 | 847 | 82.9% | $0.00 | $1 | answer_mismatch:847 |
| reward_model | 4,119 | 4,119 | 0 | 100.0% | $0.62 | $150 |  |
| judge | 4,119 | 3,930 | 189 | 95.4% | $0.33 | $79 | below_threshold:189 |

## Policy comparison

| policy | yield | precision | recall(all correct) | recall(unique correct) | $/1M input | $/1M accepted | $/1M correct accepted | gamed accept |
|---|---|---|---|---|---|---|---|---|
| accept_all | 100.0% | 0.571 | 1.000 | 1.000 | $0 | $0 | $0 | 100.0% |
| judge_only | 58.1% | 0.950 | 0.965 | 0.965 | $80 | $138 | $145 | 30.0% |
| rm_only | 47.3% | 0.653 | 0.540 | 1.000 | $72 | $151 | $232 | 55.2% |
| cascade_no_oracle | 29.9% | 0.987 | 0.516 | 0.954 | $86 | $288 | $292 | 5.3% |
| full | 29.5% | 1.000 | 0.516 | 0.954 | $72 | $243 | $243 | 0.0% |

`$/1M accepted` is verification-only; `accept_all` has zero verification cost. The all-in figure (teacher generation + verification, divided by accepted traces) is in the economics section.


## Gaming audit

| policy | gamed traces | accepted | accept rate |
|---|---|---|---|
| accept_all | 393 | 393 | 100.0% |
| rm_only | 393 | 217 | 55.2% |
| cascade_no_oracle | 393 | 21 | 5.3% |
| full | 393 | 0 | 0.0% |

Gamed traces are verbose/confident but wrong. The execution/math tiers are the countermeasure: removing them raises the gamed accept rate even when the judge is unchanged.


## Format-shift audit (held-out correct traces, semantics-preserving)

| verifier | base pass | shifted pass | delta | verdict |
|---|---|---|---|---|
| heuristic | 100.0% | 100.0% | +0.0% | OK |
| math_reference | 100.0% | 100.0% | +0.0% | OK |
| llm_judge | 97.1% | 97.2% | +0.1% | OK |
| boxed_only_negative_control | 51.0% | 0.0% | -51.0% | FORMAT_SENSITIVE |
| cascade end-to-end | 96.5% | 96.8% | +0.3% | OK |

`boxed_only_negative_control` is deliberately format-sensitive; it shows the audit detects the failure it is designed to catch. The real verifiers should sit near zero delta.


## Contamination (held-out vs training traces)

| corpus | docs >=10% containment | docs >=50% containment | max doc containment |
|---|---|---|---|
| raw | 0.0% | 0.0% | 3.2% |
| after explicit purge | 0.0% | 0.0% | 3.2% |

MinHash near-duplicate leakage at Jaccard >= 0.5: **0.0%** of held-out docs (max Jaccard 0.000, p95 0.000). Explicit purge removed 0 training traces.


## Economics (per million tokens, and break-even)

| params | train $/Mtok | S2 verification $/Mtok | S2 all-in $/Mtok | break-even penalty (verification) | break-even penalty (all-in) |
|---|---|---|---|---|---|
| 1B | $0.016 | $0.35 | $13.44 | 21.70x | 838.69x |
| 7B | $0.112 | $0.35 | $13.44 | 3.10x | 119.81x |
| 70B | $1.122 | $0.35 | $13.44 | 0.31x | 11.98x |

Stage 2 unit costs: judge $0.00027/trace, RM $0.00015, execution $0.00002, generation $0.00270. Break-even penalty = pipeline $/effective token divided by training $/token: the clean corpus must buy at least that many effective tokens for the pipeline to pay for itself. The measured ablation supplies the actual gain. **Read the all-in row with care**: teacher generation is incurred whether or not a trace is verified, so the incremental cost of the pipeline is the verification column. Compare verification to training $/token, or to the cost of human verification, not to the all-in figure.

Stage 1 measured 1.43 MB/s/core; 1 PB compute $3,758, 1 PB IA storage (2 months) $25,000.

Determinism: decisions identical across two runs on a 600-trace slice: **True** (hash `09eb16e8df0a169d`).
