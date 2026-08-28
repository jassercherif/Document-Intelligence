"""Hybrid (BM25 + vector) retriever.

Used directly for documents without a reliable hierarchy (fallback
chunking) and reused by `HierarchicalRetriever` to rank whatever
chunk pool a section scope narrows down to -- hierarchy changes the
*search space*, not the scoring method.
"""
from __future__ import annotations

from rank_bm25 import BM25Okapi

from app.services.retrieval.ranking import (
    cosine_similarity,
    reciprocal_rank_fusion,
    tokenize,
)
from app.services.retrieval.schemas import (
    IndexedChunk,
    RetrievalMethod,
    RetrievedChunk,
)


class HybridRetriever:
    """Ranks a pool of chunks by fusing BM25 and cosine-similarity rankings."""

    def retrieve(
        self,
        chunks: list[IndexedChunk],
        query: str,
        query_embedding: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        rankings: list[list[str]] = []

        tokenized_corpus = [tokenize(c.text) for c in chunks]
        if any(tokenized_corpus):
            bm25 = BM25Okapi(tokenized_corpus)
            bm25_scores = bm25.get_scores(tokenize(query))
            bm25_ranking = [
                chunk.id
                for chunk, _ in sorted(
                    zip(chunks, bm25_scores),
                    key=lambda pair: pair[1],
                    reverse=True,
                )
            ]
            rankings.append(bm25_ranking)

        embedded = tuple(float(v) for v in query_embedding)
        vector_scored = [
            (chunk, cosine_similarity(embedded, chunk.embedding))
            for chunk in chunks
            if chunk.embedding is not None
        ]
        if vector_scored:
            vector_ranking = [
                chunk.id
                for chunk, _ in sorted(
                    vector_scored,
                    key=lambda pair: pair[1],
                    reverse=True,
                )
            ]
            rankings.append(vector_ranking)

        if not rankings:
            # Neither signal is available (no text, no embeddings):
            # fall back to document order rather than raising.
            fused_ids = [c.id for c in chunks][:top_k]
            by_id = {c.id: c for c in chunks}
            return [
                RetrievedChunk(
                    chunk=by_id[cid],
                    score=0.0,
                    method=RetrievalMethod.HYBRID,
                )
                for cid in fused_ids
            ]

        fused = reciprocal_rank_fusion(rankings)
        ranked_ids = sorted(
            fused, key=lambda cid: fused[cid], reverse=True
        )[:top_k]

        by_id = {c.id: c for c in chunks}

        return [
            RetrievedChunk(
                chunk=by_id[cid],
                score=fused[cid],
                method=RetrievalMethod.HYBRID,
            )
            for cid in ranked_ids
            if cid in by_id
        ]
