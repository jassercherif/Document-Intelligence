"""Pure helpers for navigating a document's breadcrumb tree.

Used by `AnswerRetryPlanner` to decide the concrete next move
("descend into a more specific untried section" vs. "widen to the
parent") without needing the full `OutlineNode` tree -- the flat set
of breadcrumbs already carried by `IndexedChunk.section_path` is
enough.
"""
from __future__ import annotations

from app.services.retrieval.ranking import tokenize


def children_of(
    prefix: tuple[str, ...],
    available_paths: list[tuple[str, ...]],
) -> list[tuple[str, ...]]:
    """Return the immediate child breadcrumbs of `prefix`.

    A "child" is any available path exactly one segment longer than
    `prefix` that starts with it. `prefix = ()` (document root)
    yields the top-level sections.
    """

    depth = len(prefix) + 1

    return sorted(
        {
            path
            for path in available_paths
            if len(path) == depth and path[: len(prefix)] == prefix
        }
    )


def parent_of(
    prefix: tuple[str, ...],
) -> tuple[str, ...]:
    return prefix[:-1]


def best_child_by_keyword_overlap(
    question: str,
    children: list[tuple[str, ...]],
) -> tuple[str, ...] | None:
    """Pick the child breadcrumb whose title best overlaps the question.

    Deterministic and LLM-free on purpose: descending a level happens
    inside the retry loop, where an extra LLM round-trip per attempt
    would add cost and latency for a decision a simple keyword match
    already handles well (heading titles are short, high-signal text).

    Returns `None` when NO child shares a token with the question.
    Descending with zero lexical evidence of specificity is how broad
    questions ("summarize the document") used to be funneled into the
    alphabetically-first section; now such questions stay at the
    current (wider) scope, where whole-document evidence is already
    available.
    """

    if not children:
        return None

    question_tokens = set(tokenize(question))

    def overlap(path: tuple[str, ...]) -> int:
        return len(question_tokens & set(tokenize(path[-1])))

    ranked = sorted(children, key=overlap, reverse=True)

    if overlap(ranked[0]) == 0:
        return None

    return ranked[0]
