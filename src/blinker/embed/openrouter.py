"""OpenRouter embeddings client (httpx, batched, retrying).

Calls ``POST https://openrouter.ai/api/v1/embeddings`` (OpenAI-compatible).
Use when ``OPENROUTER_EMBEDDING_MODEL`` is set in config.
"""
from __future__ import annotations

import logging
import time

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from blinker.embed.base import Vector

log = logging.getLogger(__name__)

_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
_DEFAULT_BATCH = 64
_DEFAULT_TIMEOUT = 60.0


class OpenRouterEmbedder:
    """Embeds text via the OpenRouter embeddings endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str,
        batch_size: int = _DEFAULT_BATCH,
        timeout: float = _DEFAULT_TIMEOUT,
        base_url: str = _OPENROUTER_BASE,
    ) -> None:
        self.api_key = api_key
        self._model = model
        self.batch_size = batch_size
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
        self._client: httpx.Client | None = None
        self._dim: int | None = None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            raise RuntimeError(
                "Embedding dimensionality unknown until first embed_texts() call."
            )
        return self._dim

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError,)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _post_batch(self, texts: list[str]) -> list[Vector]:
        client = self._http()
        resp = client.post(
            "/embeddings",
            json={
                "model": self._model,
                "input": texts,
            },
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"OpenRouter embeddings {resp.status_code}: {resp.text[:300]}"
            )
        data = resp.json()
        vectors = [item["embedding"] for item in data["data"]]
        if self._dim is None and vectors:
            self._dim = len(vectors[0])
        return vectors

    def embed_texts(self, texts: list[str]) -> list[Vector]:
        if not texts:
            return []
        out: list[Vector] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            t0 = time.perf_counter()
            vectors = self._post_batch(chunk)
            out.extend(vectors)
            log.debug(
                "openrouter embed batch %d/%d (%.0fms, dim=%s)",
                i // self.batch_size + 1,
                (len(texts) + self.batch_size - 1) // self.batch_size,
                (time.perf_counter() - t0) * 1000,
                self._dim,
            )
        return out

    def embed_text(self, text: str) -> Vector:
        return self.embed_texts([text])[0]

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
