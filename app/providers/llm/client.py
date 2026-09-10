"""Async LLM client.

Thin wrapper around `litellm.acompletion`, kept as a single seam so
application services depend on this module -- not on litellm
directly -- for provider swaps, structured-output parsing, and test
doubles (services accept an `LLMClient` and can be given a fake in
unit tests without any network access).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TypeVar

import litellm
from pydantic import BaseModel, ValidationError

from app.core.settings import get_settings

logger = logging.getLogger("documentai.providers.llm")

# litellm silently drops kwargs a given provider doesn't support
# (e.g. `response_format` on providers without JSON mode) instead of
# raising, which keeps this client provider-agnostic.
litellm.drop_params = True
litellm.suppress_debug_info = True

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMError(Exception):
    """Raised when a completion request fails or output is unusable."""


@dataclass(slots=True)
class LLMCompletion:
    content: str
    model: str


class LLMClient:
    """Chat-completion client with an optional structured-output mode."""

    def __init__(self, api_key: str | None = None) -> None:
        # Resolved once: pydantic-settings reads .env into the
        # Settings object only, so litellm's own env lookup would
        # miss OPENROUTER_API_KEY -- we pass it explicitly instead.
        self._api_key = api_key or get_settings().LLM_API_KEY

    async def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMCompletion:
        try:
            response = await litellm.acompletion(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                api_key=self._api_key,
            )
        except Exception as exc:
            raise LLMError(
                f"LLM completion failed for model '{model}': {exc}"
            ) from exc

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise LLMError(
                f"Model '{model}' returned an empty completion."
            )

        return LLMCompletion(content=content, model=model)

    async def complete_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[SchemaT],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> SchemaT:
        """Call the model and parse+validate a JSON object against `schema`.

        Raises `LLMError` on transport failure or on output that
        cannot be parsed as JSON matching `schema` -- callers decide
        how to degrade (e.g. `SectionRouter` falls back to an
        unscoped search; `GenerationService` returns an
        insufficient-evidence placeholder).
        """

        schema_instruction = (
            "\n\nRespond with a single JSON object only -- no markdown "
            "fences, no commentary -- matching this JSON schema:\n"
            f"{json.dumps(schema.model_json_schema())}"
        )

        completion = await self.complete(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt + schema_instruction,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return self._parse(completion.content, schema, model)

    @staticmethod
    def _parse(
        content: str,
        schema: type[SchemaT],
        model: str,
    ) -> SchemaT:
        cleaned = content.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if "\n" in cleaned:
                first_line, _, rest = cleaned.partition("\n")
                cleaned = rest if first_line.strip().lower() in (
                    "", "json"
                ) else cleaned

        try:
            data = json.loads(cleaned)
            return schema.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMError(
                f"Model '{model}' returned output that does not "
                f"match {schema.__name__}: {exc}"
            ) from exc
