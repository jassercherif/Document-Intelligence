"""Pure scoring primitives used by the retrievers.

No I/O, no database, no LLM calls -- everything here is unit
testable with plain lists of floats and strings.
"""
from __future__ import annotations

import math
import re

_TOKEN_RE = re.compile(r"[^\W\d_][\w]*|\d+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokenizer shared by BM25 and overlap scoring."""

    return _TOKEN_RE.findall(text.lower())


def cosine_similarity(
    a: tuple[float, ...],
    b: tuple[float, ...],
) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
) -> dict[str, float]:
    """Fuse several rankings of the same id space into one score per id.

    Standard RRF: `score(id) = sum(1 / (k + rank))` over every ranking
    the id appears in. Robust to the very different score scales of
    BM25 and cosine similarity, and needs no normalization step.
    """

    scores: dict[str, float] = {}

    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (
                k + rank
            )

    return scores
