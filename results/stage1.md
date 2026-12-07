# Stage 1 results (measured)

Corpus: **42,052 docs / 54.3 MB**, seed `20240501`, 128 perms, 32x4 bands/rows, threshold 0.8.

Throughput **1.43 MB/s** single process (peak RSS 384 MB). Dedup rate **19.0%** (byte reduction 19.3%). Cluster purity 100.00%.

Pair precision 1.000 / recall 0.624 / F1 0.769; cluster recall 0.624; template over-merge 0.00%; hard-negative merge 0.00%.

Deterministic across runs: **True** (cluster hash `53e3874668951812`).


## Banding tradeoff (subset, operating threshold on MinHash estimate)

| b | r | theory thr | P(cand)@op | candidates/doc | dedup % | precision | recall | F1 | over-merge | hard-neg merge |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 16 | 0.88 | 0.204 | 0.06 | 16.4 | 1.000 | 0.562 | 0.720 | 0.00% | 0.00% |
| 16 | 8 | 0.71 | 0.947 | 0.17 | 18.7 | 1.000 | 0.623 | 0.768 | 0.00% | 0.00% |
| 32 | 4 | 0.42 | 1.000 | 0.35 | 18.7 | 1.000 | 0.624 | 0.768 | 0.00% | 0.00% |
| 64 | 2 | 0.12 | 1.000 | 101.43 | 18.7 | 1.000 | 0.624 | 0.768 | 0.00% | 0.00% |
| 128 | 1 | 0.01 | 1.000 | 838.56 | 18.7 | 0.999 | 0.624 | 0.768 | 0.00% | 0.00% |

## Shingle/boilerplate ablations (subset)

| variant | dedup % | precision | recall | F1 | over-merge | hard-neg merge | MB/s |
|---|---|---|---|---|---|---|---|
| word_5_default | 18.7 | 1.000 | 0.624 | 0.768 | 0.00% | 0.00% | 1.46 |
| no_boilerplate | 24.5 | 1.000 | 0.778 | 0.875 | 0.00% | 0.00% | 2.25 |
| no_template_mask | 18.7 | 1.000 | 0.624 | 0.768 | 0.00% | 0.00% | 1.63 |
| no_numeric_guard | 22.7 | 0.851 | 0.624 | 0.720 | 0.00% | 80.15% | 1.43 |
| char_5 | 19.4 | 1.000 | 0.644 | 0.783 | 0.00% | 0.00% | 0.46 |
| hybrid_word_char | 19.0 | 1.000 | 0.632 | 0.775 | 0.00% | 0.00% | 0.58 |

## Threshold sweep (candidate-conditional)

| est >= t | predicted | precision | recall | F1 | hard-neg merge |
|---|---|---|---|---|---|
| 0.50 | 9,977 | 1.000 | 0.624 | 0.769 | 0.00% |
| 0.60 | 9,977 | 1.000 | 0.624 | 0.769 | 0.00% |
| 0.70 | 9,977 | 1.000 | 0.624 | 0.769 | 0.00% |
| 0.75 | 9,977 | 1.000 | 0.624 | 0.769 | 0.00% |
| 0.80 | 9,977 | 1.000 | 0.624 | 0.769 | 0.00% |
| 0.85 | 9,143 | 1.000 | 0.572 | 0.728 | 0.00% |
| 0.90 | 8,504 | 1.000 | 0.532 | 0.694 | 0.00% |
| 0.95 | 8,143 | 1.000 | 0.509 | 0.675 | 0.00% |

## Cost (bottom-up, see costs.py)

| quantity | value |
|---|---|
| measured MB/s/core | 1.43 |
| modeled node MB/s (64 vCPU, 6x kernel, IO cap) | 68.0 |
| TB/node-hour | 0.245 |
| $/TB (compute only) | $3.76 |
| 1 PB compute | $3,758 |
| 1 PB storage, 2 months, IA | $25,000 |
| 1 PB storage, 2 months, Standard | $46,000 |

## Contamination

13-gram containment on 180 eval docs (60 exact copies, 60 near copies, 60 fresh):

| corpus | docs with >=10% containment | docs with >=50% containment | max doc containment |
|---|---|---|---|
| raw | 97.2% | 64.4% | 100.0% |
| after dedup | 97.2% | 62.8% | 100.0% |
| after explicit purge | 91.1% | 0.0% | 44.3% |

Explicit purge removed 79 training docs. Dedup alone does not fix eval leakage: it keeps one representative of every leaked cluster.
