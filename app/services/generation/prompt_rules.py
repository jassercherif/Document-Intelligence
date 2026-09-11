"""Deterministic prompt-rule selection.

Each `PromptRule` is an isolated predicate over a `GenerationContext`;
`select_rules` is the current if/else-style matcher.

NOTE (deliberate, known limitation): this deterministic matching is
simple and works well for the small, well-defined rule set below, but
does not scale to implicit/ambiguous questions -- exactly the
limitation raised when this project's design was first discussed.
The extension point is `select_rules` itself: replace it with a
query-intent classifier (LLM or trained) that still returns a
`list[PromptRule]` from the same `BASE_RULES` / `CONDITIONAL_RULES`
pool, and nothing downstream (`PromptBuilder`, `GenerationService`)
needs to change.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.services.retrieval.schemas import RetrievedChunk

_NUMERIC_QUESTION_RE = re.compile(
    r"\b(how many|how much|combien|montant|amount|percentage|"
    r"pourcentage|date|when|quand|price|cost|prix)\b",
    re.IGNORECASE,
)

# Questions about the document's own organization ("what are the
# sections", "how is this structured"), in English and French.
_STRUCTURAL_QUESTION_RE = re.compile(
    r"\b(sections?|chapters?|chapitres?|parts?|parties?|headings?|"
    r"outline|structure|structur[ée]e?|organi[sz]ed|organis[ée]e?|"
    r"table of contents|table des mati[eè]res|sommaire)\b",
    re.IGNORECASE,
)

# Questions that ask about the document AS A WHOLE rather than one
# specific fact inside it ("summarize this", "what is it about",
# "describe it"). These must be answered from breadth, never from a
# single section -- the retry planner uses this to refuse descending
# into (or staying stuck in) one section, and the validator uses it to
# require the answer to cover the document's sections.
_WHOLE_DOC_QUESTION_RE = re.compile(
    r"\b(summariz\w*|summary|synth\w+|r[ée]sum\w+|overview|"
    r"describe|d[ée]cris|about|overall|generalement|"
    r"entier|whole\s+(document|content)|tout\s+(le\s+)?document|"
    r"covers?|consist\w*\s+of|contain\w*|aborde|contenu|"
    r"structur\w+)\b",
    re.IGNORECASE,
)


def is_whole_document_question(question: str) -> bool:
    """True when `question` asks about the document as a whole.

    Single shared definition used by the retry planner (to keep broad
    questions served at whole-document scope instead of one section)
    and the answer validator (to require whole-document answers to
    cover the document's sections).
    """
    return bool(_WHOLE_DOC_QUESTION_RE.search(question or ""))


@dataclass(slots=True, frozen=True)
class ConversationTurn:
    """One prior (user question / assistant answer) exchange.

    Kept minimal on purpose: only what the generation model needs to
    resolve follow-up questions ("what about page 3?") -- not full
    message metadata like citations or attempt traces.
    """

    role: str
    content: str


@dataclass(slots=True, frozen=True)
class GenerationContext:
    question: str
    evidence: list[RetrievedChunk]
    history: list[ConversationTurn] | None = None


@dataclass(slots=True, frozen=True)
class PromptRule:
    id: str
    instruction: str
    applies: Callable[[GenerationContext], bool]


BASE_RULES: list[PromptRule] = [
    PromptRule(
        id="always_cite",
        instruction=(
            "Every factual claim in your answer must be backed by "
            "at least one citation referencing a numbered source."
        ),
        applies=lambda ctx: True,
    ),
    PromptRule(
        id="no_outside_knowledge",
        instruction=(
            "Use only the information in the numbered sources below. "
            "Do not use prior or general knowledge to fill gaps."
        ),
        applies=lambda ctx: True,
    ),
]

CONDITIONAL_RULES: list[PromptRule] = [
    PromptRule(
        id="no_evidence",
        instruction=(
            "No sources were retrieved for this question. Set "
            "insufficient_evidence to true and briefly state what "
            "is missing instead of guessing."
        ),
        applies=lambda ctx: len(ctx.evidence) == 0,
    ),
    PromptRule(
        id="numeric_precision",
        instruction=(
            "The question asks for a specific number, amount, or "
            "date. Quote the exact figure verbatim from the source; "
            "do not round or approximate it."
        ),
        applies=lambda ctx: bool(
            _NUMERIC_QUESTION_RE.search(ctx.question)
        ),
    ),
    PromptRule(
        id="conflicting_sources",
        instruction=(
            "The retrieved sources come from different sections and "
            "may disagree. If they conflict, say so explicitly "
            "instead of silently picking one."
        ),
        applies=lambda ctx: len(
            {c.chunk.section_path for c in ctx.evidence}
        )
        > 1,
    ),
    PromptRule(
        id="structural_question_flat_evidence",
        instruction=(
            "The question asks about the document's sections, "
            "chapters, or overall structure, but the retrieved "
            "sources below carry no extracted section metadata "
            "(shown as \"section: n/a\"): this document had no "
            "reliable table of contents or heading hierarchy to "
            "extract, so it was chunked as flat text instead. Do "
            "NOT treat \"n/a\" as meaning the document has no "
            "organization -- read the source text itself for "
            "heading-like labels, category names, or visually "
            "distinct short lines (for example \"Experience\", "
            "\"Education\", or \"Skills\" on a resume) and report "
            "those as the document's sections, citing the exact "
            "source text where each label appears. Only set "
            "insufficient_evidence to true if the source text "
            "itself truly contains no such organizational cues."
        ),
        applies=lambda ctx: (
            bool(_STRUCTURAL_QUESTION_RE.search(ctx.question))
            and bool(ctx.evidence)
            and all(
                not chunk.chunk.section_path
                for chunk in ctx.evidence
            )
        ),
    ),
    PromptRule(
        id="conversation_history",
        instruction=(
            "This question is part of an ongoing conversation. "
            "Resolve pronouns and shorthand (\"it\", \"that section\", "
            "\"the same amount\") against the conversation history, "
            "but answer only from the numbered sources -- never let "
            "the history introduce facts that the sources do not "
            "support."
        ),
        applies=lambda ctx: bool(ctx.history),
    ),
]


def select_rules(ctx: GenerationContext) -> list[PromptRule]:
    """Return the rules that apply to this question/evidence pair."""

    return [r for r in BASE_RULES if r.applies(ctx)] + [
        r for r in CONDITIONAL_RULES if r.applies(ctx)
    ]