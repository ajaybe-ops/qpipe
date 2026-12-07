import numpy as np

from qpipe.lsh import band_keys, pairs_from_keys
from qpipe.minhash import MinHashConfig, MinHasher, banding_curve, curve_auc, seeded_permutations
from qpipe.util import shingle_hashes


def _sig(text, mh, n=5):
    return mh.signature(shingle_hashes(text, mode="word", word_n=n))


def test_permutations_are_deterministic_and_valid():
    a1, b1 = seeded_permutations(128, seed=42)
    a2, b2 = seeded_permutations(128, seed=42)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
    assert a1.min() >= 1 and b1.min() >= 0
    a3, _ = seeded_permutations(128, seed=43)
    assert not np.array_equal(a1, a3)


def test_jaccard_estimate_error_is_within_binomial_noise():
    rng = np.random.default_rng(0)
    mh = MinHasher(MinHashConfig(num_perm=256, bands=32, rows=8))
    for target in (0.2, 0.5, 0.8, 0.95):
        a = set(rng.integers(0, 10**6, 500).tolist())
        b = set(rng.integers(0, 10**6, 500).tolist())
        # construct overlap to hit target jaccard
        inter = int(target / (2 - target) * len(a))
        b = set(list(a)[:inter] + list(b)[: len(a) - inter])
        sa = mh.signature(np.array(sorted(a), dtype=np.uint64))
        sb = mh.signature(np.array(sorted(b), dtype=np.uint64))
        est = mh.estimate(sa, sb)
        true = len(a & b) / len(a | b)
        assert abs(est - true) < 4 * mh.jaccard_std(true) + 0.02, (target, est, true)


def test_identical_and_disjoint_documents():
    mh = MinHasher(MinHashConfig())
    a = _sig("the quick brown fox jumps over the lazy dog " * 10, mh)
    b = _sig("the quick brown fox jumps over the lazy dog " * 10, mh)
    c = _sig("completely unrelated text about database sharding and compaction", mh)
    assert mh.estimate(a, b) == 1.0
    assert mh.estimate(a, c) == 0.0


def test_banding_curve_is_monotone_and_bounded():
    s = np.linspace(0, 1, 101)
    y = banding_curve(s, bands=32, rows=4)
    assert np.all(np.diff(y) >= 0)
    assert y[0] == 0.0 and y[-1] == 1.0
    # a low-threshold config (64x2) admits far more of the space than a
    # high-threshold config (8x16); AUC on [0,1] reflects that ordering
    assert curve_auc(64, 2) > curve_auc(8, 16)


def test_band_keys_ignore_document_order():
    rng = np.random.default_rng(1)
    sigs = rng.integers(0, 1000, size=(50, 128), dtype=np.uint64)
    k1 = band_keys(sigs, 32, 4)
    perm = rng.permutation(50)
    k2 = band_keys(sigs[perm], 32, 4)
    assert np.array_equal(k1[perm], k2)


def test_pair_generation_dedups_and_respects_bucket_cap():
    # four docs share bands -> pairs; build synthetic keys directly
    keys = np.array([1, 1, 1, 2, 2, 3, 3, 3, 3], dtype=np.uint64)
    ids = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
    lo, hi, st = pairs_from_keys(keys, ids, n_docs=9, max_bucket_size=3)
    got = set(zip(lo.tolist(), hi.tolist()))
    # bucket 1 (0,1,2) -> 3 pairs, bucket 2 -> 1, bucket 3 capped to first 3 -> 3
    assert (0, 1) in got and (1, 2) in got and (3, 4) in got and (5, 6) in got
    assert st.skipped_buckets == 1
    assert len(got) == st.unique_pairs


def test_lsh_recall_matches_theory_on_planted_pairs():
    """Empirical candidate rate must track 1-(1-s^r)^b on sets of known Jaccard."""
    mh = MinHasher(MinHashConfig(num_perm=128, bands=32, rows=4))
    rng = np.random.default_rng(5)
    for s in (0.4, 0.6, 0.8):
        k = int(2500 * s / (1 + s))  # |a∩b| for |a|=1000, |b|=1500
        base = np.arange(1500, dtype=np.uint64)
        hits = 0
        trials = 120
        for _ in range(trials):
            extra = rng.integers(10**6, 10**9, size=1500 - k).astype(np.uint64)
            a = np.sort(base[:1000])
            b = np.sort(np.concatenate([base[:k], extra]))
            sa = mh.signature(a)
            sb = mh.signature(b)
            ka = band_keys(sa.reshape(1, -1), 32, 4)
            kb = band_keys(sb.reshape(1, -1), 32, 4)
            hits += int(np.any(ka == kb))
        theory = float(banding_curve(np.array([s]), 32, 4)[0])
        assert abs(hits / trials - theory) < 0.15, (s, hits / trials, theory)
