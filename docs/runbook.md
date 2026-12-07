# QPIPE operations runbook

Owner: data-quality on-call. This runbook is for the pipeline that turns raw
crawl / teacher traces into a registered training manifest. Every number below is
either measured by `experiments/run_stage1.py` / `run_stage2.py` or is an explicit
model input in `configs/costs.yaml`.

## 1. Service levels

| SLO | Target | Measurement |
|---|---|---|
| Stage 1 freshness | 99% of daily shards registered by 06:00 UTC | registry `registered_unix` - shard `created_unix` |
| Stage 1 throughput | >= 60 MB/s per 64-vCPU node | `stage1.json.run.throughput_mb_s` * kernel gain * vCPU / (passes * utilization) |
| Stage 1 determinism | 100% identical cluster hash on rerun | nightly replay of 1% sample |
| Stage 2 judge agreement | kappa >= 0.70 on the weekly calibration set | `stage2.json.calibration.tuned.kappa` |
| Stage 2 contamination | 0 held-out docs with >=50% 13-gram containment | `stage2.json.contamination` |
| Cost guardrail | <= $0.30 / 1M accepted traces verification-only | `stage2.json.policies.full.cost_per_1m_accepted` |

## 2. Dashboards (what to put on the wall)

1. **Funnel**: docs in, dedup rate, candidates/doc, cluster count, max cluster,
   bytes kept, per-tier pass rate. A sudden change in dedup rate is either a
   corpus shift or a hashing regression; both page.
2. **Quality**: pair precision/recall on the labelled probe set, cluster purity,
   template over-merge, hard-negative merge. Probe set is fixed and versioned.
3. **Verifier**: kappa + CI, position consistency, verbosity coefficient,
   accept rate by tier, gamed accept rate, judge score distribution.
4. **Cost**: $/TB, $/1M traces, $/1M accepted, break-even penalty, GPU-hours.
5. **Registry**: last registered shard, hash verification failures, manifest age.

## 3. Alerts and first response

### A1. Dedup rate moves > 5 percentage points day over day

* Check `boilerplate.learned_lines` and `template_lines`. A new site-wide banner
  can enter the boundary model and strip real content.
* Check `bucket_hist` and `pair_stats.max_bucket`. A hot bucket at the cap means
  skew, not similarity; raise `max_bucket_size` only after sampling the bucket.
* Replay 1% of the shard with the previous config hash. If the old config is
  stable, pin it and open a corpus-shift ticket.

### A2. Pair precision < 0.95 on the probe set

* Inspect the false-positive sample by `kind`. Template pairs => lower
  `template_min_count_frac` or raise `template_min_line_chars`; numeric pairs =>
  check `numeric_jaccard_min`; answer/code pairs => check `semantic_keys`.
* Do **not** raise `min_jaccard` to fix precision without re-measuring recall:
  at 0.8 the measured pair precision is 1.000 and recall 0.624 on the web probe;
  0.9 buys no precision and costs ~9 points of recall.

### A3. Judge kappa < 0.70 or CI width > 0.15

* Re-run calibration on the current dev set. If the judge model changed, refit
  the threshold with `choose_threshold(fp_cost=5, fn_cost=1)`.
* Check position consistency. If < 0.9, enforce blind order-swap and average the
  two verdicts; never trust a single-order pairwise call.
* Check the score-bin reliability table. A flat bin means the judge is not
  discriminating; escalate to a human-labelled audit before accepting data.

### A4. Gamed accept rate > 2%

* Verify the execution and math tiers are enabled and actually running on the
  right `kind`. Removing execution/math raises gamed accept from 0% to 5.3% in
  the measured set; with the judge alone it is 30.0%.
* Inspect accepted gamed traces. If they are code, check the sandbox is not
  timing out and passing on timeout; if math, check the reference answer is
  present and not the teacher's answer.

### A5. Contamination > 0 at >=50% containment

* Stop the training manifest promotion. Run the explicit purge (drop training
  docs with >=50% eval containment), re-run the audit, and only then promote.
* Dedup alone is not decontamination: it keeps one representative of every
  leaked cluster. Measured: raw 64.4% -> after dedup 62.8% -> after purge 0%.

### A6. Registry hash mismatch

* Do not mutate data in place. Point the manifest at the previous record set,
  mark the shard quarantined, and re-run from the raw input with the recorded
  config hash and seed.
* Hash mismatch on an input means the raw shard changed under us; treat it as a
  data-integrity incident, not a pipeline bug.

## 4. Standard procedures

### Backfill a day

```bash
# 1. replay with the pinned config and seed
spark-submit spark/stage1_spark.py \
  --input s3://corpus/raw/date=2026-06-01 \
  --output s3://corpus/dedup/date=2026-06-01 \
  --config configs/stage1.yaml

# 2. register the output card (append-only)
python -c "from qpipe.registry import DatasetRegistry; ..."

# 3. verify hashes before promotion
python -c "from qpipe.registry import DatasetRegistry; ... verify()"
```

### Roll back a bad pipeline version

1. Find the last good registry record for the stage (`registry.latest(stage)`).
2. Export its manifest (`registry.export_manifest`).
3. Point the trainer at that manifest. Never delete or rewrite shards.
4. Keep the bad record for forensics; add a `quarantined` tag.

### Re-calibrate the judge

1. Pull the latest dev labels (human, stratified by teacher and kind).
2. Score with the production judge, including execution/reference overrides.
3. `choose_threshold` at the current FP:FN ratio (default 5:1).
4. Record kappa, CI, position consistency, verbosity coefficient and ECE in the
   data card. Promote only if kappa >= 0.70 and position consistency >= 0.90.

### Add a new corpus source

1. Run Stage 1 on a 1% sample. Check dedup rate, template over-merge, hard-negative
   merge, and throughput.
2. Run the contamination audit against every eval set that will be used.
3. Add a data card with source, license, PII scan, language mix, and known
   limitations.
4. Shadow-run for one week before promoting to the training manifest.

## 5. Failure modes and mitigations (named)

| Failure | Symptom | Mitigation |
|---|---|---|
| Boilerplate over-strip | dedup rate jumps, docs lose body | boundary-only stripping; template lines masked, not deleted; min line length |
| Templated over-merge | invoice/legal docs collapse | numeric conflict guard + template masking + semantic keys |
| Transitive over-merge | one bridge merges two topics | threshold 0.8, cluster purity probe, max cluster alert |
| LSH skew | one bucket dominates runtime | bucket cap 256, deterministic prefix sample, salted hot bands |
| Hash instability | rerun changes cluster ids | blake2b seeds, no Python `hash`, config hash in card |
| Judge position bias | same pair flips under swap | blind order-swap, average, consistency SLO |
| Judge verbosity bias | long wrong answers pass | rubric forbids style; length-stratified thresholds; execution first |
| Reward hacking | verbose/confident wrong traces | execution/math before judge; gamed accept monitor |
| Contamination | eval n-grams in training | explicit purge, not dedup; per-eval-set audit |
| Format leakage | verifier pass rate shifts with formatting | format-shift audit with negative control |
| Cost blow-up | judge called on all traces | cascade order; judge only on survivors; $/1M accepted alert |
| Sandbox escape | code tier runs untrusted code | gVisor/Firecracker, no network, read-only FS, 2 vCPU / 512 MB, timeout |

## 6. Cost guardrails

* Stage 1 measured 1.43 MB/s/core in Python; the model assumes a 6x kernel gain,
  a 200 MB/s/node IO cap, 2.5 passes and 85% utilization. At $0.80/node-hour this
  is $3.76/TB. A 1 PB run is ~$3.8k compute; 2-month IA storage is ~$25k.
* Stage 2 verification is ~$240/1M accepted traces in the measured cascade;
  teacher generation is ~$2,700/1M input traces. Generation dominates, so the
  cheapest win is rejecting before generation, not judging harder.
* Hard-stop a run if projected spend > 120% of the approved envelope. The
  projection is `bytes / modeled_MB_s / 3600 * node_usd_hr` plus storage.

## 7. On-call checklist (first 10 minutes)

- [ ] Which stage, which shard, which config hash?
- [ ] Is the failure data (corpus shift) or code (hash/config regression)?
- [ ] Replay 1% with the previous config; compare cluster hash and dedup rate.
- [ ] Check registry hash verification and the last good manifest.
- [ ] If quality is at risk, stop promotion first, debug second.
- [ ] Open an incident with the data card, the probe-set metrics, and the cost
      delta. Link the registry record.
