from typing import Annotated
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # -- Database ---------------------------------------------------------
    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_DB: str
    POSTGRES_HOST: str
    POSTGRES_PORT: int = 5433

    @property
    def DATABASE_URL(self) -> str:
        """Async SQLAlchemy URL using the asyncpg driver."""
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:"
            f"{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:"
            f"{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # -- JWT / Auth tokens ------------------------------------------------
    # Two-token model (production grade):
    #   * ACCESS_TOKEN  -- short-lived JWT (HS256) used to call the API.
    #   * REFRESH_TOKEN -- long-lived opaque token stored HASHED in the DB,
    #     rotated on every refresh and revocable server-side (logout, session
    #     management, password change, admin lockout).
    # The SECRET_KEY must be >= 32 bytes for HS256. Generate one with:
    #   python -c "import secrets; print(secrets.token_urlsafe(48))"
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 30
    REFRESH_TOKEN_ROTATION: bool = True
    REFRESH_TOKEN_REUSE_GRACE_SECONDS: int = 30
    TOKEN_ISSUER: str = "documentai"

    # -- CORS -------------------------------------------------------------
    # Comma-separated list of allowed origins.
    BACKEND_CORS_ORIGINS: Annotated[
        str | None, Field(default=None, validation_alias="BACKEND_CORS_ORIGINS")
    ] = None

    @property
    def BACKEND_CORS_ORIGINS_LIST(self) -> list[str]:
        if self.BACKEND_CORS_ORIGINS is None:
            return []
        return [o.strip() for o in self.BACKEND_CORS_ORIGINS.split(",") if o.strip()]

    # -- Frontend ----------------------------------------------------------
    FRONTEND_URL: str = "http://localhost:3000"

    # -- Debugging ---------------------------------------------------------
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # -- Rate limiting (per client IP, sliding window) ----------------------
    # Applied to credential endpoints (login / register / refresh).
    AUTH_RATE_LIMIT_REQUESTS: int = 10
    AUTH_RATE_LIMIT_WINDOW_SECONDS: float = 60.0

    # -- Conversation memory -------------------------------------------------
    # Prior turns fed back into the generation prompt for follow-up
    # questions; each turn is truncated to this many characters.
    CONVERSATION_HISTORY_TURNS: int = 6
    HISTORY_TURN_MAX_CHARS: int = 600

    # -- LLM models --------------------------------------------------------
    # Defaults use OpenRouter FREE-tier models (ids end with ":free").
    # Any litellm-supported id works (e.g. "gpt-4o-mini",
    # "mistral/mistral-embed"). Free-model availability rotates; these
    # were verified against https://openrouter.ai/api/v1/models.
    QUERY_ANALYSIS_MODEL: str = (
        "openrouter/nex-agi/nex-n2.5-mini:free"
    )
    GENERATION_MODEL: str = "openrouter/nex-agi/nex-n2.5-pro:free"
    # Ordered fallback list, comma-separated, used by the retry loop's
    # SWITCH_MODEL lever: each retry advances to the NEXT candidate so
    # a dead/rate-limited/free-quota-exhausted model never repeats
    # itself. Free model ids rotate on OpenRouter; when one retires
    # replace it from https://openrouter.ai/models?pricing=free.
    GENERATION_FALLBACK_MODEL: str | None = (
        "openrouter/nex-agi/nex-n2.5-mini:free,"
        "openrouter/google/gemma-4-26b-a4b-it:free,"
        "openrouter/google/gemma-4-31b-it:free"
    )
    VALIDATION_MODEL: str = (
        "openrouter/nex-agi/nex-n2.5-mini:free"
    )

    @property
    def GENERATION_MODEL_CANDIDATES(self) -> list[str]:
        """Ordered [primary, *fallbacks]; empty fallback = [primary]."""
        primary = self.GENERATION_MODEL
        fallbacks = [
            model.strip()
            for model in (self.GENERATION_FALLBACK_MODEL or "").split(",")
            if model.strip()
        ]
        return [primary, *fallbacks]

    # API key for chat-completion calls. Passed explicitly to litellm
    # because pydantic-settings loads .env into this object only --
    # it never reaches litellm's own environment lookup.
    LLM_API_KEY: str | None = None

    # API key for embedding calls (OpenRouter serves no embeddings).
    # Falls back to LLM_API_KEY when unset.
    EMBEDDING_API_KEY: str | None = None

    @property
    def EMBEDDINGS_API_KEY_RESOLVED(self) -> str | None:
        return self.EMBEDDING_API_KEY or self.LLM_API_KEY

    # -- Document ingestion ----------------------------------------------
    INGESTION_MAX_PAGES: int = 500
    INGESTION_MAX_FILE_SIZE: int = 50 * 1024 * 1024
    INGESTION_ENABLE_TYPOGRAPHY_ANALYSIS: bool = True

    # Optional Docling deep-conversion (heavy ML deps, installed via the
    # `docling` extra). Disabled by default: PyMuPDF typography and
    # embedded bookmarks cover the ingestion pipeline's current needs.
    INGESTION_ENABLE_DOCLING: bool = False
    # Docling is observational only today; failures must not fail the core PDF ingestion path.
    INGESTION_DOCLING_STRICT: bool = False
    INGESTION_MIN_TEXT_CHARS: int = 32
    INGESTION_MIN_NON_EMPTY_PAGE_RATIO: float = 0.10
    INGESTION_EMBEDDING_BATCH_SIZE: int = 64

    # -- Embeddings ---------------------------------------------------------
    # "local" (default): dependency-free TF-IDF feature-hashing vectors
    #   (no API key, no network) -- ideal for the demo deployment.
    # "remote": litellm-backed embeddings using EMBEDDING_MODEL below.
    EMBEDDING_PROVIDER: str = "local"

    # Any litellm-supported embedding model id (e.g. "text-embedding-3-small",
    # "mistral/mistral-embed", "gemini/text-embedding-004"). Must return
    # vectors of app.core.constants.EMBEDDING_DIMENSIONS length.
    EMBEDDING_MODEL: str = "text-embedding-3-small"

    # -- Retrieval ------------------------------------------------------------
    RETRIEVAL_TOP_K: int = 6

    # -- Answer generation / validation retry loop --------------------------
    # Maximum attempts of (retrieve -> generate -> validate) per question
    # before giving up and returning an honest "insufficient evidence"
    # answer instead of an unsupported one. Mirrors
    # RecoveryPlannerConfig.max_attempts on the ingestion side.
    QA_MAX_ATTEMPTS: int = 3
    QA_MAX_TOP_K: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
