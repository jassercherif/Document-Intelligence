"""FastAPI application factory.

Creates and configures the FastAPI application:
    * Structured logging
    * Correlation-ID / access-log / security-headers middlewares
    * CORS + gzip compression
    * Alembic migrations on startup (no create_all in production)
    * API routers, static files, HTML frontend
    * Health-check endpoint
"""

import logging
from asyncio import to_thread
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routers.auth_router import router as auth_router
from app.api.routers.conversation_router import (
    router as conversation_router,
)
from app.api.routers.document_router import router as document_router
from app.api.routers.qa_router import router as qa_router
from app.core.middleware import (
    AccessLogMiddleware,
    CorrelationIdMiddleware,
    SecurityHeadersMiddleware,
)
from app.core.settings import get_settings
from app.db.postgres.migrations import run_migrations

logger = logging.getLogger("documentai.app")

# server/app/ directory
BASE_DIR = Path(__file__).resolve().parent

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


def _configure_logging() -> None:
    settings = get_settings()

    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
        format=(
            "%(asctime)s %(levelname)-7s %(name)s -- %(message)s"
        ),
    )

    # Third-party noise down a notch unless debugging.
    if not settings.DEBUG:
        for noisy in ("uvicorn.access", "httpx", "litellm"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown."""

    _configure_logging()

    # Schema evolution goes through versioned Alembic migrations.
    # Runs in a worker thread: alembic drives its own sync engine.
    await to_thread(run_migrations)

    logger.info("Application started")

    yield

    from app.db.postgres.session import engine as db_engine

    await db_engine.dispose()

    logger.info("Application shutting down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""

    settings = get_settings()

    app = FastAPI(
        title="Document Intelligence API",
        description=(
            "AI-powered document intelligence: ingestion with "
            "structure recovery, hierarchical + hybrid retrieval, "
            "and validated citation-grounded answers."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )

    # ============================================================
    # MIDDLEWARE (outermost first)
    # ============================================================

    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(CorrelationIdMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    if settings.BACKEND_CORS_ORIGINS_LIST:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.BACKEND_CORS_ORIGINS_LIST,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # ============================================================
    # STATIC FILES
    # ============================================================
    app.mount(
        "/static",
        StaticFiles(directory=str(BASE_DIR / "static")),
        name="static",
    )

    # ============================================================
    # API ROUTERS
    # ============================================================
    app.include_router(auth_router)
    app.include_router(document_router)
    app.include_router(qa_router)
    app.include_router(conversation_router)

    # ============================================================
    # FRONTEND
    # ============================================================
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def home(request: Request):
        """Serve the Document Intelligence frontend."""
        return templates.TemplateResponse(
            request=request,
            name="index.html",
        )

    # ============================================================
    # HEALTH CHECK
    # ============================================================
    @app.get("/health", tags=["Health"])
    async def health() -> dict:
        return {"status": "ok"}

    return app


app = create_app()
