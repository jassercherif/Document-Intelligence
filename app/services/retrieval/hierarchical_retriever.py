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

        # Rank the FULL pool (not just top_k) once; diversity padding
        # below then reads the best chunk per missing section without
        # a second search.
        full_ranked = self._hybrid.retrieve(
            pool, query, query_embedding, top_k=len(pool)
        )

        ranked = full_ranked[: scope.top_k]

        if not prefix:
            ranked = _ensure_section_diversity(
                pool, full_ranked, ranked, cap=min(
                    len(pool), 2 * scope.top_k
                )
            )

        return [
            RetrievedChunk(
                chunk=r.chunk,
                score=r.score,
                method=RetrievalMethod.HIERARCHICAL,
            )
            for r in ranked
        ]


def _section_key(chunk: IndexedChunk) -> tuple[str, ...]:
    """Two-level breadcrumb used as a chunk's "section" identity.

    `("Jasser Cherif", "Education")`, `("Part I", "2. Executive
    Summary")`, or `("Flying Section",)` for a lone top-level chunk.
    """
    path = chunk.section_path

    return path[:2] if path else ("(no section)",)


def _ensure_section_diversity(
    pool: list[IndexedChunk],
    full_ranked: list,
    ranked: list,
    *,
    cap: int,
) -> list:
    """Append the best-ranked chunk of every uncovered section.

    Scope is the whole document, so the evidence handed to the
    generator must represent EVERY section the document has -- a
    hybrid top-k that lands on a single similar section is exactly
    how "what is this document about?" used to be answered from one
    section only. Unit-testable, LLM-free, bounded by `cap` so a
    hundred-section document still fits the generation context.
    """
    if len(pool) <= 1:
        return ranked

    pool_sections: list[tuple[str, ...]] = []
    for chunk in pool:
        key = _section_key(chunk)
        if key not in pool_sections:
            pool_sections.append(key)

    ranked_ids = {r.chunk.id for r in ranked}
    covered_sections = {
        _section_key(r.chunk)
        for r in ranked
        if r.chunk.id in ranked_ids
    }

    diversifying = list(ranked)

    for section in pool_sections:
        if section in covered_sections:
            continue

        for ranked_chunk in full_ranked:
            if len(diversifying) >= cap:
                break

            chunk = ranked_chunk.chunk

            if (
                chunk.id not in ranked_ids
                and _section_key(chunk) == section
            ):
                diversifying.append(ranked_chunk)
                ranked_ids.add(chunk.id)
                covered_sections.add(section)
                break

    return diversifying
