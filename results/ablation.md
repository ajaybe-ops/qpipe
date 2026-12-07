# Four-way ablation (measured, proxy LM)

Scope: **math**. Corpus: **8,688 training traces**; eval on 383 held-out correct traces (23,670 tokens) from a deterministic in-distribution 10% split (by `trace_id` hash), with exact-text overlap removed. Config hash `0a4e7b0bbf253026`, seed `7`.

> Code traces are excluded from the default scope because the synthetic corpus has only ~14 unique implementations. Stage 1 correctly dedups 99.7% of them, which starves the proxy LM of code vocabulary; that is a corpus artifact, not a pipeline recommendation. Code is measured by the Stage 2 execution tier (99.9% pass on 4,132 traces). Run with `--kinds math,code` to reproduce the full-corpus artifact.

> Model is an interpolated trigram LM, not a transformer. The scaling fit and the effective-token arithmetic are real; the absolute loss values are not a 7B result. The same harness swaps in a transformer at `proxy_lm.py`.


## Pipeline yield

| variant | docs in | docs kept | yield | dedup rate | S2 precision | S2 recall(unique correct) |
|---|---|---|---|---|---|---|
| none | 8,688 | 8,688 | 1.000 | - | - | - |
| s1 | 8,688 | 6,249 | 0.719 | 28.1% | - | - |
| s2 | 8,688 | 4,827 | 0.556 | - | 1.000 | 0.957 |
| both | 8,688 | 3,570 | 0.411 | 28.1% | 1.000 | 0.954 |

## Held-out bits/token by token budget

| tokens | none | S1 | S2 | both |
|---|---|---|---|---|
| 52,019 | 3.2032 | 3.1952 | 3.1856 | 3.1683 |
| 104,038 | 2.9981 | 2.9998 | 2.9975 | 2.9691 |
| 156,057 | 2.8975 | 2.8681 | 2.8882 | 2.8469 |
| 197,673 | 2.8258 | 2.8027 | 2.8271 | 2.7834 |

## Scaling fit (clean = both)

`L(D) = 0.0107 + 9.1184 * D^(-0.0976)`, R² = 0.9995.

## Effective-token gain at the largest common budget

| variant | loss | clean loss | gap | effective gain | 90% CI | tokens needed for clean loss |
|---|---|---|---|---|---|---|
| none | 2.8258 | 2.7844 | +0.0414 | 0.859x | [0.852, 0.873] | 1.16x |
| s1 | 2.8027 | 2.7844 | +0.0183 | 0.935x | [0.927, 0.954] | 1.07x |
| s2 | 2.8271 | 2.7844 | +0.0427 | 0.855x | [0.848, 0.868] | 1.17x |
| both | 2.7834 | 2.7844 | -0.0010 | 1.004x | [0.996, 1.024] | 1.00x |

`effective gain` is how many clean tokens one dirty token is worth. `tokens needed` is the multiplier on the dirty budget required to match the clean loss. A value below 1.0 means the dirty corpus is worse per token, not that it is cheaper.
