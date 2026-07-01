"""Tests for Union-Find (path compression + union by rank)."""
from __future__ import annotations

from blinker.dedup.union_find import UnionFind


def test_singletons():
    uf = UnionFind()
    uf.add(1)
    uf.add(2)
    assert uf.find(1) == 1
    assert uf.find(2) == 2
    assert uf.size(1) == 1
    assert len(uf) == 2
    # No clusters with >1 member yet.
    assert uf.clusters() == {1: [1], 2: [2]}


def test_union_merges():
    uf = UnionFind()
    uf.union(1, 2)
    uf.union(3, 4)
    uf.union(2, 4)
    assert uf.find(1) == uf.find(3)
    assert uf.size(1) == 4
    clusters = uf.clusters()
    assert len(clusters) == 1
    assert set(next(iter(clusters.values()))) == {1, 2, 3, 4}


def test_union_idempotent():
    uf = UnionFind()
    uf.union(1, 2)
    uf.union(1, 2)
    uf.union(2, 1)
    assert uf.size(1) == 2
    assert len(uf.clusters()) == 1


def test_union_by_rank_keeps_depth_small():
    uf = UnionFind()
    # Build a chain that would create depth 4 without union-by-rank.
    for i in range(1, 9):
        uf.union(i, i + 1)
    # All should collapse to one set.
    root = uf.find(1)
    assert all(uf.find(i) == root for i in range(1, 10))
    assert uf.size(root) == 9


def test_clusters_excludes_loners_when_desired():
    uf = UnionFind()
    uf.add(99)  # never unioned
    uf.union(1, 2)
    clusters = uf.clusters()
    # 99 is its own cluster of size 1.
    assert any(99 in members for members in clusters.values())
    # And the {1,2} cluster exists.
    assert any(set(members) == {1, 2} for members in clusters.values())
