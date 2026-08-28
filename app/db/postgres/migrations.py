"""Programmatic Alembic runner used by the application lifespan.

Schema changes go through versioned migrations -- never ``create_all``
-- so production deployments evolve predictably and every environment
runs an auditable, reproducible schema.
"""

from __future__ import annotations

import logging
from pathlib import Path

from alembic import command
from alembic.config import Config

logger = logging.getLogger("documentai.db.migrations")

# server/ (this file lives at server/app/db/postgres/)
SERVER_ROOT = Path(__file__).resolve().parents[3]


def build_alembic_config() -> Config:
    config = Config(str(SERVER_ROOT / "alembic.ini"))

    # Absolute paths so the runner works from any working directory.
    config.set_main_option(
        "script_location", str(SERVER_ROOT / "migrations")
    )

    return config


def run_migrations() -> None:
    """Apply pending migrations up to head (blocking)."""

    logger.info("Applying database migrations")

    command.upgrade(build_alembic_config(), "head")

    logger.info("Database schema is up to date")
