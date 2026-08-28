"""LLM-based section routing for hierarchical retrieval.

Given the question and the document's breadcrumb outline, picks a
starting scope -- this is the "hierarchical retrieval via table of
contents" behavior: search inside the likely section first instead
of the whole document. A wrong or failed routing call must never
block the answer, so every failure mode here degrades to an unscoped
search rather than raising.
"""
from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from app.providers.llm.client import LLMClient, LLMError
from app.services.retrieval.schemas import RetrievalScope

logger = logging.getLogger("documentai.retrieval.router")

SECTION_ROUTER_SYSTEM_PROMPT = (
    "You are a routing component in a document question-answering "
    "system. Given a user question and the list of section "
    "breadcrumbs available in one document's table of contents, "
    "pick the single breadcrumb most likely to contain the answer. "
    "If no section looks relevant, or the question needs the whole "
    "document, return an empty section_path."
)


class SectionSelection(BaseModel):
    section_path: list[str] = Field(
        default_factory=list,
        description=(
            "Breadcrumb of the most relevant section, ordered from "
            "the top-level ancestor to the most specific title. "
            "Empty if unsure or the question spans the whole document."
        ),
    )
    reason: str = Field(default="", description="One short sentence.")


class SectionRouter:

    def __init__(self, llm_client: LLMClient, model: str) -> None:
        self._llm = llm_client
        self._model = model

    async def select_scope(
        self,
        question: str,
        available_paths: list[tuple[str, ...]],
        default_top_k: int,
    ) -> RetrievalScope:
        if not available_paths:
            return RetrievalScope(top_k=default_top_k)

        options = "\n".join(
            " > ".join(path) for path in available_paths
        )

        try:
            selection = await self._llm.complete_structured(
                model=self._model,
                system_prompt=SECTION_ROUTER_SYSTEM_PROMPT,
                user_prompt=(
                    f"Question: {question}\n\n"
                    f"Available sections:\n{options}"
                ),
                schema=SectionSelection,
            )
        except LLMError:
            logger.warning(
                "Section routing failed; falling back to an "
                "unscoped (whole-document) search.",
                exc_info=True,
            )
            return RetrievalScope(top_k=default_top_k)

        path = tuple(selection.section_path)

        if path not in available_paths:
            return RetrievalScope(top_k=default_top_k)

        return RetrievalScope(
            section_path_prefix=path, top_k=default_top_k
        )
