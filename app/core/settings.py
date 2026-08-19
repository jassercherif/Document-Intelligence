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
    POSTGRES_PORT: int = 5432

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

    # -- LLM models --------------------------------------------------------
    QUERY_ANALYSIS_MODEL: str = "gpt-4o-mini"
    GENERATION_MODEL: str = "gpt-4o"
    GENERATION_FALLBACK_MODEL: str | None = "gpt-4o-mini"
    VALIDATION_MODEL: str = "gpt-4o-mini"


@lru_cache
def get_settings() -> Settings:
    return Settings()
