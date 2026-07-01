"""Factory: pick an embedder based on settings."""
from __future__ import annotations

from blinker.config import Settings
from blinker.embed.base import Embedder


def get_embedder(settings: Settings) -> Embedder:
    """Return the configured embedder.

    - If ``OPENROUTER_EMBEDDING_MODEL`` and ``OPENROUTER_API_KEY`` are set,
      use :class:`OpenRouterEmbedder`.
    - Otherwise fall back to :class:`FastEmbedEmbedder` (local, no key needed).
    """
    if settings.openrouter_api_key and settings.openrouter_embedding_model:
        from blinker.embed.openrouter import OpenRouterEmbedder

        return OpenRouterEmbedder(
            api_key=settings.openrouter_api_key,
            model=settings.openrouter_embedding_model,
        )

    from blinker.embed.fastembed_local import FastEmbedEmbedder

    return FastEmbedEmbedder()
