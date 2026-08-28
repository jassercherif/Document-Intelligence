"""Domain schemas for retrieval.

Deliberately independent of SQLAlchemy: `IndexedChunk` is what
`app.repositories.section_repository.SectionRepository` rows get
mapped to (see `mappers.to_indexed_chunk`) before any scoring logic
runs, so ranking/scope code is unit-testable without a database.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class RetrievalMethod(StrEnum):
    """Which strategy produced a `RetrievalResult`."""

    HIERARCHICAL = "hierarchical"
    HYBRID = "hybrid"


@dataclass(slots=True, frozen=True)
class IndexedChunk:
    """A retrievable chunk, decoupled from the ORM `Section` model."""

    id: str
    text: str
    section_path: tuple[str, ...]
    heading_title: str | None
    page_start: int
    page_end: int
    embedding: tuple[float, ...] | None

    @property
    def breadcrumb(self) -> str:
        return " > ".join(self.section_path)


@dataclass(slots=True, frozen=True)
class RetrievedChunk:
    """One scored chunk returned by a retriever."""

    chunk: IndexedChunk
    score: float
    method: RetrievalMethod


@dataclass(slots=True, frozen=True)
class RetrievalScope:
    """Reproducible retrieval parameters for one attempt.

    Carried across the answer-validation retry loop
    (`app.services.validation.retry_planner.AnswerRetryPlanner`) so
    every attempt is fully described by its scope, and two scopes can
    be compared to guarantee a retry always changes *something* --
    mirrors `ReconstructionParameters` on the ingestion side.
    """

    # () = whole document. Otherwise the breadcrumb of the section
    # hierarchical retrieval is currently scoped to.
    section_path_prefix: tuple[str, ...] = ()

    top_k: int = 6

    # Breadcrumbs already scoped to in a previous attempt for this
    # question, including the current one once we move away from it.
    # Prevents the retry planner from oscillating between two scopes.
    tried_prefixes: frozenset[tuple[str, ...]] = field(
        default_factory=frozenset
    )

    def moved_to(
        self, prefix: tuple[str, ...]
    ) -> "RetrievalScope":
        """Return a copy scoped to a different breadcrumb."""

        return RetrievalScope(
            section_path_prefix=prefix,
            top_k=self.top_k,
            tried_prefixes=self.tried_prefixes
            | {self.section_path_prefix},
        )

    def with_expanded_top_k(
        self, extra: int = 4
    ) -> "RetrievalScope":
        """Return a copy that considers more candidates at the same scope."""

        return RetrievalScope(
            section_path_prefix=self.section_path_prefix,
            top_k=self.top_k + extra,
            tried_prefixes=self.tried_prefixes,
        )


@dataclass(slots=True)
class RetrievalResult:
    """Outcome of one retrieval call."""

    chunks: list[RetrievedChunk]
    method: RetrievalMethod
    scope: RetrievalScope
