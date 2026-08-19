from enum import StrEnum

from app.core.settings import get_settings


class LLMTask(StrEnum):
    QUERY_ANALYSIS = "query_analysis"
    GENERATION = "generation"
    VALIDATION = "validation"


class LLMRouter:
    """
    Maps application-level tasks to configured LLM models.

    The application knows about tasks.
    LiteLLM knows about providers.
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    def get_model(self, task: LLMTask) -> str:
        models = {
            LLMTask.QUERY_ANALYSIS: self.settings.QUERY_ANALYSIS_MODEL,
            LLMTask.GENERATION: self.settings.GENERATION_MODEL,
            LLMTask.VALIDATION: self.settings.VALIDATION_MODEL,
        }

        try:
            return models[task]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported LLM task: {task}"
            ) from exc

    def get_fallback_model(self, task: LLMTask) -> str | None:
        if task == LLMTask.GENERATION:
            return self.settings.GENERATION_FALLBACK_MODEL

        return None


llm_router = LLMRouter()
