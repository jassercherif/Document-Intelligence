"""Hierarchical (table-of-contents-scoped) retriever."""
from __future__ import annotations

from app.services.retrieval.hybrid_retriever import HybridRetriever
from app.services.retrieval.schemas import (
    IndexedChunk,
    RetrievalMethod,
    RetrievalScope,
    RetrievedChunk,
)


class HierarchicalRetriever:
    """Narrows the corpus to one breadcrumb, then hybrid-ranks it.

    An empty `scope.section_path_prefix` means "whole document" --
    the same code path degrades gracefully to a document-wide search
    when routing did not confidently pick a section.
    """

    def __init__(self, hybrid: HybridRetriever | None = None) -> None:
        self._hybrid = hybrid or HybridRetriever()

    def retrieve(
        self,
        chunks: list[IndexedChunk],
        query: str,
        query_embedding: list[float],
        scope: RetrievalScope,
    ) -> list[RetrievedChunk]:
        prefix = scope.section_path_prefix

        if prefix:
            scoped = [
                c
                for c in chunks
                if c.section_path[: len(prefix)] == prefix
            ]
        else:
            scoped = chunks

        # An over-narrow or stale scope must never starve retrieval;
        # widen back to the whole document rather than returning
        # nothing.
        pool = scoped or chunks

        ranked = self._hybrid.retrieve(
            pool, query, query_embedding, top_k=scope.top_k
        )

        return [
            RetrievedChunk(
                chunk=r.chunk,
                score=r.score,
                method=RetrievalMethod.HIERARCHICAL,
            )
            for r in ranked
        ]
