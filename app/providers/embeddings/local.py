"""Local, dependency-free embeddings client.

Produces dense ``EMBEDDING_DIMENSIONS``-length vectors using a
TF-IDF-weighted feature-hashing scheme implemented on top of
``numpy`` only.  No external API key or heavy ML runtime (torch,
transformers, scikit-learn) is required, which makes the project
fully self-contained for development, demo, and local-deployment
scenarios.

Quality notes / trade-offs
--------------------------
* Retrieval quality is lower than a real embedding model (e.g.
  OpenAI ``text-embedding-3-small``) because semantic similarity is
  approximated by bag-of-words overlap rather than learned
  contextual representations.
* Multiple hash functions per token reduce collisions, but the
  vectors are deterministic given the seed.
* Cosine-similarity ranking still degrades gracefully: documents
  sharing vocabulary will score higher, which is exactly the signal
  BM25 already provides.  Vector search here is supplementary; the
  ``rank_bm25`` BM25 signal in the hybrid retriever remains the
  dominant ranking signal.
"""
from __future__ import annotations

import hashlib
import logging
import re

import numpy as np

from app.core.constants import EMBEDDING_DIMENSIONS
TOKEN_PATTERN = re.compile(r"(?u)\b\w+[\w-]*\b")


def _tokenize(text: str) -> list[str]:
    """Small provider-local tokenizer; embeddings must not depend on retrieval."""
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]

logger = logging.getLogger("documentai.providers.embeddings.local")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "the", "of", "to", "in", "on", "at", "for",
        "is", "are", "was", "were", "be", "been", "being", "have",
        "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "shall", "must", "or",
        "but", "if", "then", "else", "when", "while", "with", "by",
        "from", "as", "into", "about", "than", "its", "it", "this",
        "that", "these", "those", "i", "you", "he", "she", "we",
        "they", "them", "their", "our", "your", "my", "his", "her",
        "not", "no", "nor", "so", "too", "very", "won",
    }
)

_SEED = 42
_NUM_HASHES = 4


class LocalEmbeddingsClient:
    """Stateless, deterministic embeddings via TF-IDF + feature hashing.

    Implements the same interface (``embed`` / ``embed_one``) as
    :class:`app.providers.embeddings.client.EmbeddingsClient` so the
    two are interchangeable behind the ``create_embeddings_client``
    factory.
    """

    def __init__(
        self,
        dimensions: int = EMBEDDING_DIMENSIONS,
        num_hashes: int = _NUM_HASHES,
        seed: int = _SEED,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        if num_hashes <= 0:
            raise ValueError("num_hashes must be positive")

        self.dimensions = dimensions
        self.num_hashes = num_hashes
        self._seed = seed
        self._rng = np.random.RandomState(seed)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, preserving input order."""
        if not texts:
            return []
        logger.debug(
            "Local embedding %d text(s), dim=%d", len(texts), self.dimensions
        )
        vectors = [self._embed_one_sync(t) for t in texts]
        return [v.tolist() for v in vectors]

    async def embed_one(self, text: str) -> list[float]:
        """Embed a single text string."""
        return self._embed_one_sync(text).tolist()

    def _embed_one_sync(self, text: str) -> np.ndarray:
        """Vectorise a single text into a normalised dimensions vector."""
        tokens = [
            t
            for t in _tokenize(text)
            if t not in _STOPWORDS and len(t) >= 2
        ]

        vec = np.zeros(self.dimensions, dtype=np.float64)

        if not tokens:
            return vec.astype(np.float32)

        counts: dict[str, int] = {}
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1

        for word, count in counts.items():
            tf = 1.0 + float(np.log(count))
            for h_idx in range(self.num_hashes):
                bin_idx, sign = self._project(word, h_idx)
                vec[bin_idx] += sign * tf

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm

        return vec.astype(np.float32)

    def _project(self, word: str, hash_index: int) -> tuple[int, float]:
        """Hash *word* to a signed bin for the given hash function index."""
        key = f"{self._seed}:{hash_index}:{word}".encode("utf-8")
        digest = hashlib.md5(key).digest()
        raw = int.from_bytes(digest[:8], byteorder="little", signed=False)
        bin_idx = raw % self.dimensions
        sign = 1.0 if (raw >> 1) % 2 == 0 else -1.0
        return bin_idx, sign
