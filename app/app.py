"""FastAPI application factory.

Creates and configures the FastAPI application:
    * CORS middleware
    * Application lifespan
    * API routers
    * Static files
    * HTML frontend
    * Health-check endpoint
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routers.auth_router import router as auth_router
from app.api.routers.document_router import router as document_router
from app.core.settings import get_settings
from app.db.postgres.init_db import init_db

logger = logging.getLogger("documentai.app")

# app/ directory
BASE_DIR = Path(__file__).resolve().parent

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown."""

    # Create tables.
    # In production, prefer Alembic migrations.
    await init_db()

    logger.info("Application started")

    yield

    # Dispose database connections.
    from app.db.postgres.session import engine as db_engine

    await db_engine.dispose()

    logger.info("Application shutting down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""

    app = FastAPI(
        title="Document Intelligence API",
        description="AI-powered document intelligence System with JWT authentication.",
        version="0.1.0",
        lifespan=lifespan,
    )

    # ============================================================
    # CORS
    # ============================================================
    if get_settings().BACKEND_CORS_ORIGINS_LIST:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=get_settings().BACKEND_CORS_ORIGINS_LIST,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # ============================================================
    # STATIC FILES
    # CSS, JavaScript, images, etc.
    # Example: /static/style.css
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