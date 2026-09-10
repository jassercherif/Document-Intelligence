"""Async embeddings client.

Thin wrapper around `litellm.aembedding`, kept as a single seam so
retrieval/ingestion code depends on this module -- not on litellm
directly -- for provider swaps, batching, and test doubles.
"""
from __future__ import annotations

import asyncio
import logging

import litellm

from app.core.constants import EMBEDDING_DIMENSIONS
from app.core.settings import get_settings

logger = logging.getLogger("documentai.providers.embeddings")

# litellm silently drops kwargs a given provider doesn't support
# (e.g. `dimensions` on non-OpenAI models) instead of raising, which
# keeps this client provider-agnostic.
litellm.drop_params = True
litellm.suppress_debug_info = True


class EmbeddingError(Exception):
    """Raised when an embedding request fails or returns bad data."""


class EmbeddingsClient:
    """Generates embedding vectors for chunk/query text."""

    def __init__(
        self,
        model: str,
        dimensions: int = EMBEDDING_DIMENSIONS,
        api_key: str | None = None,
        batch_size: int = 64,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self._api_key = api_key or (
            get_settings().EMBEDDINGS_API_KEY_RESOLVED
        )
        self.batch_size = batch_size
        self.max_retries = max_retries

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in bounded batches, preserving input order."""
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmbeddingError("Embedding input contains empty or invalid text.")

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            all_vectors.extend(await self._embed_batch(batch))

        if len(all_vectors) != len(texts):
            raise EmbeddingError(
                f"Embedding provider returned {len(all_vectors)} vectors for {len(texts)} inputs."
            )
        return all_vectors

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await litellm.aembedding(
                    model=self.model,
                    input=texts,
                    api_key=self._api_key,
                )
                data = getattr(response, "data", None)
                if not isinstance(data, list):
                    raise EmbeddingError("Embedding provider returned an invalid response payload.")

                ordered = sorted(
                    data,
                    key=lambda item: int(item.get("index", 0)) if isinstance(item, dict) else 0,
                )
                vectors: list[list[float]] = []
                for item in ordered:
                    vector = item.get("embedding") if isinstance(item, dict) else None
                    if not isinstance(vector, list) or not vector:
                        raise EmbeddingError("Embedding provider returned an invalid vector.")
                    if len(vector) != self.dimensions:
                        raise EmbeddingError(
                            f"Model '{self.model}' returned a {len(vector)}-dim vector; "
                            f"expected {self.dimensions}. Check EMBEDDING_MODEL / EMBEDDING_DIMENSIONS."
                        )
                    vectors.append([float(value) for value in vector])

                if len(vectors) != len(texts):
                    raise EmbeddingError(
                        f"Embedding provider returned {len(vectors)} vectors for {len(texts)} inputs."
                    )
                return vectors
            except EmbeddingError:
                raise
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                await asyncio.sleep(0.5 * (2**attempt))

        raise EmbeddingError(
            f"Embedding request failed for model '{self.model}': {last_error}"
        ) from last_error

    async def embed_one(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0]


def create_embeddings_client() -> "EmbeddingsClient | LocalEmbeddingsClient":
    """Factory: select a local or remote embedding client.

    Reads ``EMBEDDING_PROVIDER`` from settings:

    * ``"local"`` (default) → returns a
      :class:`~app.providers.embeddings.local.LocalEmbeddingsClient`
      that requires **no** API key or network access.
    * ``"remote"`` → returns an :class:`EmbeddingsClient` backed by
      litellm (OpenAI / OpenRouter / etc.).

    This lets the rest of the codebase depend on a single seam --
    ``create_embeddings_client()`` -- without caring which backend
    is active.
    """
    from app.providers.embeddings.local import LocalEmbeddingsClient

    settings = get_settings()
    provider = (settings.EMBEDDING_PROVIDER or "local").lower()

    if provider == "local":
        logger.info(
            "Using local TF-IDF embeddings (dim=%d)", EMBEDDING_DIMENSIONS
        )
        return LocalEmbeddingsClient(dimensions=EMBEDDING_DIMENSIONS)

    if provider == "remote":
        logger.info(
            "Using remote embeddings: model=%s",
            settings.EMBEDDING_MODEL,
        )
        return EmbeddingsClient(
            model=settings.EMBEDDING_MODEL,
            dimensions=EMBEDDING_DIMENSIONS,
            api_key=settings.EMBEDDINGS_API_KEY_RESOLVED,
            batch_size=settings.INGESTION_EMBEDDING_BATCH_SIZE,
        )

    raise ValueError(
        f"Unknown EMBEDDING_PROVIDER '{provider}'. "
        "Expected 'local' or 'remote'."
    )
