"""Disjoint Set (Union-Find) with path compression + union by rank.

Used to turn verified duplicate pairs into clusters in ~O(α(n)) per op.

Kept dependency-free and pure so it's trivially testable.
"""
from __future__ import annotations

from collections import defaultdict


class UnionFind:
    def __init__(self) -> None:
        self._parent: dict[int, int] = {}
        self._rank: dict[int, int] = defaultdict(int)
        # cluster_size[root] -> count of members; only valid for roots.
        self._size: dict[int, int] = defaultdict(int)

    def add(self, x: int) -> None:
        if x not in self._parent:
            self._parent[x] = x
            self._size[x] = 1

    def find(self, x: int) -> int:
        # iterative path compression
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        # compress
        while self._parent[x] != root:
            nxt = self._parent[x]
            self._parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> int:
        """Merge sets containing a and b. Returns the new root."""
        self.add(a)
        self.add(b)
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        return ra

    def size(self, x: int) -> int:
        return self._size[self.find(x)]

    def clusters(self) -> dict[int, list[int]]:
        """``root -> [member ids...]``. Only singletons+ are returned."""
        groups: dict[int, list[int]] = defaultdict(list)
        for x in self._parent:
            groups[self.find(x)].append(x)
        return dict(groups)

    def __len__(self) -> int:
        return len(self._parent)
