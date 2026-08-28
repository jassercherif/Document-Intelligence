"""Retrieval façade: picks a strategy and returns ranked evidence."""
from __future__ import annotations

from app.providers.embeddings.client import EmbeddingsClient
from app.services.retrieval.hierarchical_retriever import (
    HierarchicalRetriever,
)
from app.services.retrieval.hybrid_retriever import HybridRetriever
from app.services.retrieval.schemas import (
    IndexedChunk,
    RetrievalMethod,
    RetrievalResult,
    RetrievalScope,
)
from app.services.retrieval.section_router import SectionRouter


class RetrievalService:

    def __init__(
        self,
        embeddings_client: EmbeddingsClient,
        section_router: SectionRouter,
        hierarchical_retriever: HierarchicalRetriever | None = None,
        hybrid_retriever: HybridRetriever | None = None,
    ) -> None:
        self._embeddings = embeddings_client
        self._router = section_router
        self._hybrid = hybrid_retriever or HybridRetriever()
        self._hierarchical = (
            hierarchical_retriever
            or HierarchicalRetriever(hybrid=self._hybrid)
        )

    async def retrieve(
        self,
        *,
        chunks: list[IndexedChunk],
        has_hierarchy: bool,
        question: str,
        scope: RetrievalScope,
        route: bool = False,
    ) -> RetrievalResult:
        """Retrieve evidence for `question` from `chunks`.

        Args:
            has_hierarchy:
                Whether the document was chunked hierarchically
                (`ChunkingStrategy.HIERARCHICAL`). Fallback-chunked
                documents always use hybrid search.

            scope:
                Current retrieval parameters. Ignored for hybrid
                search except for `top_k`.

            route:
                When True and `has_hierarchy`, run the LLM section
                router to (re)pick `scope.section_path_prefix` before
                retrieving. Only needed on the first attempt of a
                question -- retries reuse the scope the retry planner
                already computed.
        """

        query_embedding = await self._embeddings.embed_one(question)

        if not has_hierarchy:
            ranked = self._hybrid.retrieve(
                chunks, question, query_embedding, top_k=scope.top_k
            )
            return RetrievalResult(
                chunks=ranked,
                method=RetrievalMethod.HYBRID,
                scope=scope,
            )

        if route:
            available_paths = sorted(
                {c.section_path for c in chunks if c.section_path}
            )
            scope = await self._router.select_scope(
                question, available_paths, scope.top_k
            )

        ranked = self._hierarchical.retrieve(
            chunks, question, query_embedding, scope
        )

        return RetrievalResult(
            chunks=ranked,
            method=RetrievalMethod.HIERARCHICAL,
            scope=scope,
        )
