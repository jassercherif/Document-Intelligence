"""Generates a typed `AnswerContract` for one question + evidence set."""
from __future__ import annotations

import logging

from app.providers.llm.client import LLMClient, LLMError
from app.services.generation.prompt_builder import (
    AssembledPrompt,
    PromptBuilder,
)
from app.services.generation.prompt_rules import ConversationTurn
from app.services.generation.schemas import AnswerContract
from app.services.retrieval.schemas import RetrievedChunk

logger = logging.getLogger("documentai.generation")


class GenerationService:

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self._llm = llm_client
        self._prompt_builder = prompt_builder or PromptBuilder()

    async def generate(
        self,
        question: str,
        evidence: list[RetrievedChunk],
        model: str,
        history: list[ConversationTurn] | None = None,
    ) -> tuple[AnswerContract, AssembledPrompt]:
        prompt = self._prompt_builder.build(
            question, evidence, history=history
        )

        try:
            answer = await self._llm.complete_structured(
                model=model,
                system_prompt=prompt.system_prompt,
                user_prompt=prompt.user_prompt,
                schema=AnswerContract,
            )
        except LLMError:
            logger.warning(
                "Generation failed for model '%s'; returning an "
                "insufficient-evidence placeholder.",
                model,
                exc_info=True,
            )
            answer = AnswerContract(
                answer="",
                citations=[],
                confidence="low",
                insufficient_evidence=True,
            )

        return answer, prompt
