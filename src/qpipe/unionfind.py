"""Union-Find (disjoint set) with deterministic cluster representatives.

Two design choices matter for reproducibility:

1. Union by rank gives near-O(alpha(n)) amortised find.
2. Each set carries ``rep`` = minimum document id in the set. The cluster id of
   every member is therefore the min id of its component, independent of the
   order in which edges arrive, of sharding, and of the union-find tree shape.

This satisfies "deterministic cluster ids across runs" for a fixed corpus. It is
*not* stable under corpus mutation: inserting an older/smaller id can change a
cluster id. Incremental updates therefore version clusters (see docs/data_card.md)
rather than relying on id stability across corpus snapshots.

At 1B nodes we never materialise 1B Python objects: parent/rank/rep are packed
NumPy arrays (4+1+4 bytes/node = 9 GB), and the Spark implementation runs the
same algorithm partition-locally then on a representative graph.
"""
from __future__ import annotations

import numpy as np


class UnionFind:
    def __init__(self, n: int):
        if n < 0:
            raise ValueError("n must be >= 0")
        self.n = n
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.uint8)
        self.rep = np.arange(n, dtype=np.int32)
        self._unions = 0

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            nxt = int(parent[x])
            parent[x] = root
            x = nxt
        return int(root)

    def find_all(self) -> np.ndarray:
        """Vectorised root resolution for every node (path halving)."""
        p = self.parent.copy()
        while True:
            pp = p[p]
            if np.array_equal(pp, p):
                break
            p = pp
        return p

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(int(a)), self.find(int(b))
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        if self.rep[rb] < self.rep[ra]:
            self.rep[ra] = self.rep[rb]
        self._unions += 1
        # rep of non-root is irrelevant; find() + rep lookups go through root.
        return True

    def union_pairs(self, lo: np.ndarray, hi: np.ndarray) -> int:
        if lo.size != hi.size:
            raise ValueError("pair arrays differ in length")
        before = self._unions
        for a, b in zip(lo.tolist(), hi.tolist()):
            self.union(a, b)
        return self._unions - before

    def component_ids(self) -> np.ndarray:
        """cluster_id[i] = minimum doc id in i's component. Deterministic."""
        roots = self.find_all()
        rep = self.rep
        # compress one more level so rep[root] is final, then project.
        return rep[roots].astype(np.int32, copy=False)

    def components(self) -> dict[int, list[int]]:
        cid = self.component_ids()
        out: dict[int, list[int]] = {}
        for i, c in enumerate(cid.tolist()):
            out.setdefault(c, []).append(i)
        return out

    @property
    def n_unions(self) -> int:
        return self._unions


def transitive_closure_stats(cid: np.ndarray) -> dict[str, float]:
    _, counts = np.unique(cid, return_counts=True)
    total = int(counts.sum())
    merged = int(total - counts.size)
    return {
        "clusters": int(counts.size),
        "docs": total,
        "merged_docs": merged,
        "dedup_rate": merged / total if total else 0.0,
        "max_cluster": int(counts.max()) if counts.size else 0,
        "mean_cluster": float(counts.mean()) if counts.size else 0.0,
        "singletons": int(np.count_nonzero(counts == 1)),
        "p99_cluster": float(np.percentile(counts, 99)) if counts.size else 0.0,
    }
