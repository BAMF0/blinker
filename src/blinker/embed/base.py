"""Embedder protocol — turns bug text into dense vectors."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

Vector = list[float]


@runtime_checkable
class Embedder(Protocol):
    """Synchronous embedder. Implementations should batch internally."""

    @property
    def dim(self) -> int:
        """Dimensionality of the vectors produced."""
        ...

    @property
    def model_name(self) -> str:
        """Identifier of the backing model (for caching / logging)."""
        ...

    def embed_texts(self, texts: list[str]) -> list[Vector]:
        """Embed a batch of texts. Returns vectors in input order."""
        ...

    def embed_text(self, text: str) -> Vector:
        """Convenience single-text wrapper."""
        ...
