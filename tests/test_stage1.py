import numpy as np

from qpipe.stage1 import DEFAULT_STAGE1, DedupPipeline, Doc


def _cfg(**over):
    cfg = {
        **DEFAULT_STAGE1,
        "num_perm": 128,
        "bands": 32,
        "rows": 4,
        "min_jaccard": 0.7,
        "boilerplate": {**DEFAULT_STAGE1["boilerplate"], "enabled": False},
        **over,
    }
    return cfg


BASE = (
    "The industrial revolution began in the eighteenth century and transformed "
    "manufacturing, transport and agriculture across western europe over several "
    "decades of sustained technological change. "
)


def _mutate(text: str, frac: float, seed: int) -> str:
    rng = np.random.default_rng(seed)
    toks = text.split()
    n = max(1, int(len(toks) * frac))
    idx = rng.choice(len(toks), size=n, replace=False)
    for i in idx:
        toks[i] = f"zz{seed}_{i}"
    return " ".join(toks)


def test_exact_duplicates_are_merged_before_minhash():
    other = "A totally different text about marine biology, coral reefs and ocean acidity. " * 3
    docs = [Doc(0, BASE), Doc(1, BASE), Doc(2, other)]
    res = DedupPipeline(_cfg()).run(docs)
    assert res.stats["exact_dups"] == 1
    assert len(res.kept) == 2
    assert res.cluster_id[0] == res.cluster_id[1]
    assert res.cluster_id[2] != res.cluster_id[0]


def test_near_duplicate_is_merged():
    near = _mutate(BASE, 0.02, 1)
    docs = [Doc(0, BASE), Doc(1, near), Doc(2, "A totally different text about marine biology and coral reefs. " * 3)]
    res = DedupPipeline(_cfg(min_jaccard=0.6)).run(docs)
    assert res.cluster_id[0] == res.cluster_id[1]
    assert res.cluster_id[2] != res.cluster_id[0]


def test_cluster_ids_are_deterministic_across_runs():
    rng = np.random.default_rng(0)
    docs = [Doc(i, (_mutate(BASE, 0.02, i) if i % 3 else BASE)) for i in range(12)]
    r1 = DedupPipeline(_cfg(min_jaccard=0.6)).run(docs)
    r2 = DedupPipeline(_cfg(min_jaccard=0.6)).run(list(reversed(docs)))
    # map by doc_id: component membership must be identical
    m1 = {}
    for i, d in enumerate(r1.docs):
        m1.setdefault(int(r1.cluster_id[i]), set()).add(d.doc_id)
    m2 = {}
    for i, d in enumerate(r2.docs):
        m2.setdefault(int(r2.cluster_id[i]), set()).add(d.doc_id)
    assert {frozenset(v) for v in m1.values()} == {frozenset(v) for v in m2.values()}


def test_boilerplate_stripping_prevents_chrome_only_merges():
    header = "Home | Products | Pricing | About | Contact | Login | Sign up"
    footer = "Copyright 2024 Example Corp. All rights reserved. Privacy Policy Terms."
    a = Doc(0, header + "\n" + BASE + "\n" + footer)
    b = Doc(1, header + "\n" + "Quantum computing uses superposition and entanglement for computation. " * 3 + "\n" + footer)
    cfg = _cfg()
    cfg["boilerplate"] = {**cfg["boilerplate"], "enabled": True, "min_count": 2, "min_count_frac": 0.1}
    res = DedupPipeline(cfg).run([a, b])
    assert res.cluster_id[0] != res.cluster_id[1]
    assert res.stats["boilerplate"]["learned_lines"] >= 2
