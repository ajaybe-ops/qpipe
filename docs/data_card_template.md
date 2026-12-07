# Data card template (`qpipe.data_card/v1`)

Every registered shard carries one of these. The card is written by the pipeline,
not by hand; the registry stores it append-only so a manifest can always be traced
back to the exact inputs, config and seed that produced it. The JSON emitted by
`qpipe.stage1.build_data_card` is the source of truth. This file is the human
template and the field contract.

A filled example is committed at `results/stage1_data_card.json`.

## 1. Identity

| field | type | required | meaning |
|---|---|---|---|
| `schema_version` | string | yes | `qpipe.data_card/v1`. Bump on breaking field changes. |
| `stage` | string | yes | `stage1_dedup`, `stage2_verify`, `join`, ... |
| `created_unix` | int | yes | Wall-clock creation time (UTC seconds). Not a data timestamp. |
| `seed` | int | yes | Master seed. Every hash derives from it. |
| `config_hash` | string | yes | blake2b of the fully resolved config. Rerun must match. |

## 2. Inputs and outputs

| field | type | required | meaning |
|---|---|---|---|
| `inputs.path` | string | yes | URI or local path of the raw shard. |
| `inputs.sha256` | string | yes | Content hash of the raw bytes. Mismatch = data-integrity incident. |
| `inputs.docs` | int | yes | Records read. |
| `inputs.bytes` | int | yes | Bytes read (UTF-8, post-decompression). |
| `outputs.path` | string\|null | yes | Where the kept records were written. Null if in-memory. |
| `outputs.sha256` | string\|null | yes | Content hash of the output. Null only for in-memory runs. |
| `outputs.docs` | int | yes | Records kept. |
| `outputs.bytes` | int | yes | Bytes kept. |

## 3. Quality (the numbers a reviewer will challenge)

| field | type | meaning |
|---|---|---|
| `quality.dedup_rate` | float | `1 - docs_kept/docs_in`. |
| `quality.byte_reduction` | float | `1 - bytes_kept/bytes_in`. Differs from dedup rate because representatives are chosen by length. |
| `quality.max_cluster` | int | Largest connected component. Alert if it grows suddenly. |
| `quality.lsh_theory` | object | `bands`, `rows`, `threshold`, `p_at_0.5`, `p_at_0.8`. The *candidate* probability, not the final decision. |
| `quality.config_hash` | string | Duplicated for convenience; must equal the top-level value. |

Stage 2 cards add:

| field | type | meaning |
|---|---|---|
| `quality.yield` | float | Accepted / input. |
| `quality.precision` | float | Accepted-and-correct / accepted, on labelled probes. |
| `quality.recall_of_correct_after_dedup` | float | Correct accepted / correct unique. Use this for verifier recall; the all-correct denominator understates it because dedup is intentional. |
| `quality.gamed_accept_rate` | float | Accepted / adversarial (verbose-but-wrong) probes. SLO: <= 2%. |
| `quality.kappa` | float | Judge agreement with human labels, with `kappa_ci`. |
| `quality.position_consistency` | float | Fraction of order-swapped pairs that agree. SLO: >= 0.90. |

## 4. Stats (free-form, but these keys are expected)

`docs_in`, `docs_kept`, `clusters`, `cluster_hist`, `max_cluster`,
`exact_dups`, `exact_groups`, `candidate_pairs`, `pairs_above_threshold`,
`bucket_hist`, `pair_stats`, `peak_rss_mb`, `throughput_mb_s`, `seconds`
(per phase), `boilerplate` (learned lines + counts), `transitive_closure`.

Consumers must tolerate unknown keys: stats are diagnostic, not a stable API.

## 5. Known limitations (must be non-empty)

Write the limitations that actually bind. For the web shard:

```json
[
  "Cluster ids are stable across shard order but not across corpus mutations.",
  "Buckets above max_bucket_size are sampled, not exhaustively paired.",
  "Boilerplate stripping is boundary-only and tuned for web chrome."
]
```

For a reasoning shard add: teacher model and version, prompt template hash,
whether self-consistency samples came from the same teacher, and the
contamination audit result against every eval set.

## 6. Source and compliance block (Stage 2 / external data)

Add these before a shard can be promoted:

```yaml
source:
  name: <crawl | vendor | teacher-model>
  license: <SPDX or contract id>
  url_or_endpoint: <...>
  collected_at: <ISO-8601>
  terms_reviewed_by: <name>
pii:
  scan_tool: <presidio | regex | vendor>
  findings: {email: 0, phone: 0, gov_id: 0, secret: 0}
  redaction: <none | hash | drop>
language:
  detected: {en: 0.97, de: 0.02, other: 0.01}
  min_confidence: 0.80
contamination:
  eval_sets: [<name>]
  max_13gram_containment: 0.00
  purge_applied: true
```

## 7. Promotion checklist

- [ ] `config_hash` matches the registry record and a replay of 1% reproduces it.
- [ ] `inputs.sha256` verified against the source manifest.
- [ ] Probe-set precision/recall recorded (Stage 1) or kappa/position/gamed (Stage 2).
- [ ] Contamination audit run against every eval set; explicit purge applied.
- [ ] PII scan clean or redaction recorded.
- [ ] Known limitations non-empty and specific.
- [ ] Card appended to the registry; manifest points at the record, not at a path.
