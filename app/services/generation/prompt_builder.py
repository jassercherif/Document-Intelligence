"""Assembles the final prompt from a base prompt + selected rules."""
from __future__ import annotations

from dataclasses import dataclass

from app.core.settings import get_settings
from app.services.generation.prompt_rules import (
    ConversationTurn,
    GenerationContext,
    select_rules,
)
from app.services.retrieval.schemas import RetrievedChunk

BASE_PROMPT = (
    "You are a document-intelligence assistant. Answer the user's "
    "question strictly from the numbered sources provided below, "
    "which were retrieved from one document. Respond with the "
    "required JSON object only."
)


@dataclass(slots=True, frozen=True)
class AssembledPrompt:
    system_prompt: str
    user_prompt: str
    applied_rule_ids: list[str]


class PromptBuilder:
    """Builds `base prompt + per-question rules + history + sources`."""

    def build(
        self,
        question: str,
        evidence: list[RetrievedChunk],
        history: list[ConversationTurn] | None = None,
    ) -> AssembledPrompt:
        ctx = GenerationContext(
            question=question,
            evidence=evidence,
            history=history,
        )
        rules = select_rules(ctx)

        rules_block = "\n".join(
            f"- {rule.instruction}" for rule in rules
        )
        system_prompt = (
            f"{BASE_PROMPT}\n\nRules for this question:\n{rules_block}"
        )

        if evidence:
            sources_block = "\n\n".join(
                f"[{i}] (section: {chunk.chunk.breadcrumb or 'n/a'}, "
                f"page {chunk.chunk.page_start}-{chunk.chunk.page_end})\n"
                f"{chunk.chunk.text}"
                for i, chunk in enumerate(evidence, start=1)
            )
        else:
            sources_block = "(no sources retrieved)"

        sections = [f"Question: {question}"]

        if history_block := self._format_history(history):
            sections.append(f"Conversation so far:\n{history_block}")

        sections.append(f"Sources:\n{sources_block}")

        return AssembledPrompt(
            system_prompt=system_prompt,
            user_prompt="\n\n".join(sections),
            applied_rule_ids=[rule.id for rule in rules],
        )

    def _format_history(
        self,
        history: list[ConversationTurn] | None,
    ) -> str | None:
        if not history:
            return None

        max_chars = get_settings().HISTORY_TURN_MAX_CHARS

        lines: list[str] = []

        for turn in history:
            content = turn.content.strip()

            if len(content) > max_chars:
                content = content[:max_chars].rstrip() + " [...]"

            prefix = "User" if turn.role == "user" else "Assistant"

            lines.append(f"{prefix}: {content}")

        return "\n\n".join(lines)
