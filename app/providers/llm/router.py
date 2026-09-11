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

    def get_generation_candidates(self) -> list[str]:
        """Ordered list of candidate generation models, primary first.

        The retry loop advances to the next candidate on each
        SWITCH_MODEL, so consecutive attempts never re-use a model
        that already failed (transport error, rate limit, or a
        retired free-model id).
        """
        return self.settings.GENERATION_MODEL_CANDIDATES


llm_router = LLMRouter()
