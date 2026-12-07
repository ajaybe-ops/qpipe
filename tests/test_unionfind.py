import itertools

import numpy as np

from qpipe.unionfind import UnionFind, transitive_closure_stats


def test_rep_is_min_id_and_independent_of_edge_order():
    edges = [(5, 3), (3, 9), (9, 1), (7, 2), (2, 8)]
    results = []
    for perm in itertools.islice(itertools.permutations(edges), 40):
        uf = UnionFind(10)
        for a, b in perm:
            uf.union(a, b)
        results.append(tuple(uf.component_ids().tolist()))
    assert len(set(results)) == 1
    cid = np.array(results[0])
    assert cid[5] == 1 and cid[3] == 1 and cid[9] == 1
    assert cid[7] == 2 and cid[8] == 2
    assert cid[0] == 0 and cid[4] == 4


def test_union_returns_false_for_same_component():
    uf = UnionFind(3)
    assert uf.union(0, 1) is True
    assert uf.union(1, 0) is False
    assert uf.union_pairs(np.array([0, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32)) == 1
    assert uf.find(2) == uf.find(0)


def test_large_chain_does_not_blow_the_stack():
    n = 200_000
    uf = UnionFind(n)
    uf.union_pairs(np.arange(n - 1, dtype=np.int32), np.arange(1, n, dtype=np.int32))
    cid = uf.component_ids()
    assert cid.min() == 0 and cid.max() == 0


def test_closure_stats():
    cid = np.array([0, 0, 2, 2, 2, 5], dtype=np.int32)
    st = transitive_closure_stats(cid)
    assert st["clusters"] == 3
    assert st["dedup_rate"] == 0.5
    assert st["max_cluster"] == 3
