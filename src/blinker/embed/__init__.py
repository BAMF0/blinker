"""Embedding + vector store layer.

Public API:
    Embedder     — produces dense vectors from bug text.
    Vector        — type alias for a float vector.
    QdrantStore   — wraps qdrant-client for upsert / k-NN search.
"""
from blinker.embed.base import Embedder, Vector

__all__ = ["Embedder", "Vector"]
