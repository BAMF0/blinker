"""Local embedding fallback using :mod:`fastembed` (ONNX-backed, no API key).

Activated when ``OPENROUTER_EMBEDDING_MODEL`` is unset. Pulls the
``BAAI/bge-small-en-v1.5`` model on first use (cached under
``~/.cache/fastembed`` by default). Adds the ``fastembed`` extra; the import
is deferred so the rest of the package works without it.
"""
from __future__ import annotations

import logging

from blinker.embed.base import Vector

log = logging.getLogger(__name__)

_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class FastEmbedEmbedder:
    """Local ONNX embedder via the ``fastembed`` library."""

    def __init__(self, model_name: str = _DEFAULT_MODEL, batch_size: int = 64) -> None:
        self._model_name = model_name
        self.batch_size = batch_size
        self._model = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        if self._model is None:
            self._load()
        # fastembed TextEmbedding has a `model_name` but no direct dim attr;
        # we read it lazily from the first embedding (set in _load).
        return self._dim  # type: ignore[attr-defined]

    def _load(self) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as e:
            raise RuntimeError(
                "fastembed is not installed. Install with: uv sync --extra local"
            ) from e
        log.info("loading local embedder %s (first run downloads weights)", self._model_name)
        self._model = TextEmbedding(model_name=self._model_name)
        # Probe dim with a single token so callers can size Qdrant up front.
        probe = next(self._model.embed(["probe"]))
        self._dim = len(probe.tolist())

    def embed_texts(self, texts: list[str]) -> list[Vector]:
        if not texts:
            return []
        if self._model is None:
            self._load()
        vectors = list(self._model.embed(texts, batch_size=self.batch_size))
        return [v.tolist() for v in vectors]

    def embed_text(self, text: str) -> Vector:
        return self.embed_texts([text])[0]
