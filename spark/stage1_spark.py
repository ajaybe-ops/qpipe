"""Distributed Stage 1 for 1 PB-class corpora (PySpark 3.5+).

This job is the production shape of ``qpipe.stage1``. It is deliberately *not*
run in CI: the local package is the reference implementation and the Spark job
reuses its hash/seed constants so signatures and cluster ids agree. Run it on a
cluster with ``qpipe`` installed on the executors.

    spark-submit --master yarn --deploy-mode cluster \
        --conf spark.sql.shuffle.partitions=20000 \
        --conf spark.executor.memory=32g \
        stage1_spark.py --input s3://corpus/raw --output s3://corpus/dedup \
        --config configs/stage1.yaml

Scale notes
-----------
* One pass to normalise + exact-hash; one pass to sign; one shuffle for band
  keys; one shuffle for the pair join; one for connected components; one for
  output. Budget 6 passes over the data.
* Signatures are 128 * 8 B = 1 KB/doc. At 250 B docs (1 PB / 4 KB) that is
  250 GB of shuffle, not 1 PB, because signatures are computed once per exact
  group and carried as arrays.
* Skew: a hot band key (license text, a common template) can contain millions of
  docs. Buckets are capped at ``max_bucket_size``; the cap is applied with a
  deterministic hash-prefix sample, not a random sample, so reruns are identical.
* Connected components: two-phase local union-find then global label
  propagation on the (much smaller) local-root graph. Labels are min(doc_id),
  which is deterministic for a fixed corpus and shard order.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Iterable

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

# These imports resolve on executors; the local repo is installed as a wheel.
from qpipe.minhash import MinHashConfig, MinHasher  # noqa: E402
from qpipe.stage1 import DEFAULT_STAGE1, learn_boilerplate, mask_template_lines, strip_boilerplate  # noqa: E402
from qpipe.util import config_hash, load_config, normalize_text, shingle_hashes, stable64  # noqa: E402


SIG_T = T.ArrayType(T.LongType())


def read_corpus(spark: SparkSession, path: str) -> DataFrame:
    if path.endswith(".parquet") or path.rstrip("/").endswith("parquet"):
        return spark.read.parquet(path)
    return (
        spark.read.text(path)
        .select(F.from_json("value", "doc_id LONG, text STRING, shard STRING, domain STRING, meta MAP<STRING,STRING>").alias("r"))
        .select("r.*")
    )


def make_udfs(cfg: dict):
    mh = MinHasher(
        MinHashConfig(
            num_perm=int(cfg["num_perm"]),
            seed=int(cfg["seed"]),
            bands=int(cfg["bands"]),
            rows=int(cfg["rows"]),
        )
    )
    encoder = None  # per-partition TokenEncoder is created inside the UDF

    @F.udf(SIG_T)
    def signature_udf(text: str):
        from qpipe.util import TokenEncoder

        nonlocal encoder
        if encoder is None:
            encoder = TokenEncoder()
        sh = shingle_hashes(
            text,
            mode=cfg["shingle_mode"],
            word_n=int(cfg["word_shingles"]),
            char_n=int(cfg["char_shingles"]),
            encoder=encoder,
            max_char_shingles=int(cfg["max_char_shingles"]),
        )
        return [int(x) for x in mh.signature(sh).tolist()]

    @F.udf(T.DoubleType())
    def estimate_udf(a, b):
        import numpy as np

        return float(mh.estimate(np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64)))

    @F.udf(T.BooleanType())
    def numeric_ok_udf(a: str, b: str):
        import re

        pa = cfg["policy"]
        sa = set(re.findall(r"\d+(?:\.\d+)?", a or ""))
        sb = set(re.findall(r"\d+(?:\.\d+)?", b or ""))
        if len(sa) < int(pa["numeric_min_tokens"]) or len(sb) < int(pa["numeric_min_tokens"]):
            return True
        union = len(sa | sb)
        return not union or len(sa & sb) / union >= float(pa["numeric_jaccard_min"])

    return signature_udf, estimate_udf, numeric_ok_udf


def learn_boilerplate_broadcast(spark: SparkSession, df: DataFrame, cfg: dict):
    """Learn on a deterministic sample, broadcast the line sets.

    Full-corpus line counting is a second 1 PB scan; a 1M-doc sample is enough to
    find chrome that appears in >=1% of docs, and the sample is seeded.
    """
    sample = df.select("text").sample(fraction=0.001, seed=int(cfg["seed"])).limit(1_000_000).collect()
    texts = [normalize_text(r["text"]) for r in sample]
    model, stats = learn_boilerplate(texts, cfg["boilerplate"])
    bc_boundary = spark.sparkContext.broadcast(sorted(model.boundary))
    bc_template = spark.sparkContext.broadcast(sorted(model.template))
    return bc_boundary, bc_template, stats


def normalise_and_exact(spark: SparkSession, df: DataFrame, cfg: dict, bc_boundary, bc_template):
    @F.udf(T.StringType())
    def normalise_udf(t: str):
        return normalize_text(t or "")

    @F.udf(T.StringType())
    def strip_udf(t: str):
        from qpipe.stage1 import BoilerplateModel

        model = BoilerplateModel(set(bc_boundary.value), set(bc_template.value))
        s, _, _ = strip_boilerplate(t, model, cfg["boilerplate"])
        return s if s.strip() else t

    @F.udf(T.StringType())
    def mask_udf(t: str):
        from qpipe.stage1 import BoilerplateModel

        model = BoilerplateModel(set(bc_boundary.value), set(bc_template.value))
        return mask_template_lines(t, model)

    @F.udf(T.LongType())
    def exact_hash_udf(t: str):
        return stable64(t.encode("utf-8"))

    norm = (
        df.withColumn("text_norm", normalise_udf("text"))
        .withColumn("text_stripped", strip_udf("text_norm"))
        .withColumn("text_masked", mask_udf("text_stripped"))
        .withColumn("exact_hash", exact_hash_udf("text_norm"))
    )
    # One representative per exact group: the smallest doc_id. This is the same
    # deterministic label the local pipeline uses.
    w = Window.partitionBy("exact_hash").orderBy("doc_id")
    exact = (
        norm.withColumn("exact_group", F.min("doc_id").over(w))
        .withColumn("rn", F.row_number().over(w))
        .withColumn("is_exact_rep", F.col("rn") == 1)
        .drop("rn")
    )
    return exact


def signatures_and_bands(spark: SparkSession, exact: DataFrame, cfg: dict, signature_udf):
    reps = exact.filter("is_exact_rep").select("doc_id", "exact_group", "text_masked")
    reps = reps.withColumn("sig", signature_udf("text_masked"))
    bands = int(cfg["bands"])
    rows = int(cfg["rows"])
    # 32 bands -> 32 rows per doc. explode is the shuffle that makes LSH work.
    band_rows = reps.select(
        "doc_id",
        "sig",
        F.posexplode(F.sequence(F.lit(0), F.lit(bands - 1))).alias("band", "idx"),
    )
    # A band key is a hash of the r rows in that band; compute it in Python UDF
    # over the slice so it matches qpipe.lsh.band_keys exactly.
    @F.udf(T.LongType())
    def band_key_udf(sig, band: int):
        import numpy as np

        arr = np.asarray(sig, dtype=np.uint64)
        lo = int(band) * rows
        hi = lo + rows
        return stable64(arr[lo:hi].tobytes())

    band_rows = band_rows.withColumn("band_key", band_key_udf("sig", "band")).drop("sig", "idx")
    return reps, band_rows


def candidate_pairs(spark: SparkSession, band_rows: DataFrame, cfg: dict) -> DataFrame:
    """Pairs inside a bucket, capped deterministically for skew."""
    cap = int(cfg["max_bucket_size"])
    # Deterministic prefix sample: order by doc_id and keep the first `cap`.
    w = Window.partitionBy("band", "band_key").orderBy("doc_id")
    capped = band_rows.withColumn("rn", F.row_number().over(w)).filter(F.col("rn") <= cap).drop("rn")
    # Self-join the capped bucket. A bucket of 256 yields <=32k pairs; the cap
    # bounds the quadratic blow-up on hot keys.
    a = capped.select(F.col("band"), F.col("band_key"), F.col("doc_id").alias("lo"))
    b = capped.select(F.col("band"), F.col("band_key"), F.col("doc_id").alias("hi"))
    pairs = (
        a.join(b, on=["band", "band_key"])
        .filter(F.col("lo") < F.col("hi"))
        .select("lo", "hi")
        .dropDuplicates(["lo", "hi"])
    )
    return pairs


def score_and_filter(spark: SparkSession, pairs: DataFrame, reps: DataFrame, exact: DataFrame, cfg: dict, estimate_udf, numeric_ok_udf) -> DataFrame:
    left = reps.select(F.col("doc_id").alias("lo"), F.col("sig").alias("sig_lo"))
    right = reps.select(F.col("doc_id").alias("hi"), F.col("sig").alias("sig_hi"))
    scored = pairs.join(left, on="lo").join(right, on="hi")
    scored = scored.withColumn("est", estimate_udf("sig_lo", "sig_hi")).filter(
        F.col("est") >= float(cfg["min_jaccard"])
    )
    texts = exact.select(
        F.col("doc_id").alias("lo"), F.col("text_norm").alias("text_lo")
    ).join(
        exact.select(F.col("doc_id").alias("hi"), F.col("text_norm").alias("text_hi")), on="hi"
    )
    scored = scored.join(texts, on=["lo", "hi"]).filter(numeric_ok_udf("text_lo", "text_hi"))
    return scored.select("lo", "hi", "est")


def connected_components(spark: SparkSession, edges: DataFrame) -> DataFrame:
    """Two-phase connected components with deterministic min-id labels.

    Phase 1: local union-find inside each partition of edges.
    Phase 2: the local-root graph is small; iterative label propagation converges
    in a handful of rounds. This avoids shipping the full 1 PB graph to one node
    and avoids GraphFrames as a hard dependency.
    """
    # Phase 1: local components.
    def local_components(rows: Iterable):
        parent: dict[int, int] = {}

        def find(x: int) -> int:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        for r in rows:
            union(int(r["lo"]), int(r["hi"]))
        for x in list(parent):
            yield (x, find(x))

    schema = T.StructType([T.StructField("node", T.LongType()), T.StructField("local_root", T.LongType())])
    local = spark.createDataFrame(edges.rdd.mapPartitions(local_components), schema=schema).distinct()
    local.cache()

    # Phase 2: propagate the minimum root across the local-root graph.
    roots = local.select(F.col("node"), F.col("local_root").alias("label"))
    for _ in range(20):  # diameter is tiny in practice; 20 is a safety bound
        nxt = (
            roots.alias("a")
            .join(local.alias("b"), F.col("a.node") == F.col("b.local_root"))
            .select(F.col("a.node"), F.least(F.col("a.label"), F.col("b.local_root")).alias("label"))
        )
        nxt = nxt.groupBy("node").agg(F.min("label").alias("label"))
        changed = (
            roots.alias("a")
            .join(nxt.alias("b"), on="node")
            .filter(F.col("a.label") != F.col("b.label"))
            .limit(1)
            .count()
        )
        roots = nxt
        if changed == 0:
            break
    return roots


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", default="configs/stage1.yaml")
    ap.add_argument("--shuffle-partitions", type=int, default=20000)
    args = ap.parse_args()

    cfg = load_config(args.config, DEFAULT_STAGE1)
    spark = (
        SparkSession.builder.appName("qpipe-stage1")
        .config("spark.sql.shuffle.partitions", args.shuffle_partitions)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.skewJoin.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setCheckpointDir(f"{args.output}/_checkpoints")

    raw = read_corpus(spark, args.input)
    bc_boundary, bc_template, bp_stats = learn_boilerplate_broadcast(spark, raw, cfg)
    exact = normalise_and_exact(spark, raw, cfg, bc_boundary, bc_template).cache()
    signature_udf, estimate_udf, numeric_ok_udf = make_udfs(cfg)
    reps, bands = signatures_and_bands(spark, exact, cfg, signature_udf)
    pairs = candidate_pairs(spark, bands, cfg)
    edges = score_and_filter(spark, pairs, reps, exact, cfg, estimate_udf, numeric_ok_udf).cache()

    labels = connected_components(spark, edges)
    # Project the representative label back to every input doc via exact_group.
    doc_labels = (
        exact.join(labels, exact["doc_id"] == labels["node"], "left")
        .select(
            "doc_id", "exact_group", "text_stripped", "text_norm", "shard", "domain",
            F.coalesce(F.col("label"), F.col("exact_group")).alias("cluster_id"),
        )
    )
    # Representative = longest stripped text, tie-break on min doc_id.
    sized = doc_labels.withColumn(
        "cluster_size", F.count("*").over(Window.partitionBy("cluster_id"))
    )
    w = Window.partitionBy("cluster_id").orderBy(F.length("text_stripped").desc(), F.col("doc_id").asc())
    kept = sized.withColumn("rn", F.row_number().over(w)).filter(F.col("rn") == 1).drop("rn")

    kept.write.mode("overwrite").parquet(args.output)
    stats = {
        "stage": "stage1_dedup_spark",
        "config_hash": config_hash(cfg),
        "boilerplate": bp_stats,
        "docs_in": exact.count(),
        "exact_groups": reps.count(),
        "candidate_pairs": pairs.count(),
        "edges": edges.count(),
        "clusters": kept.select("cluster_id").distinct().count(),
        "docs_kept": kept.count(),
    }
    spark.createDataFrame([(json.dumps(stats),)]).write.mode("overwrite").text(f"{args.output}/_stats")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
