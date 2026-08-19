"""Database initialization -- creates all tables if they don't exist.

In production, use Alembic migrations instead of calling ``init_db`` directly.
The ``app.models`` package import registers every model with
``Base.metadata`` so ``create_all`` discovers all tables automatically.
"""
from app.db.postgres.base import Base
from app.db.postgres.session import engine

# Import every model so SQLAlchemy registers it with Base.metadata.
from app.models import (  # noqa: F401
    Document,
    DocumentFile,
    RagConversation,
    RefreshToken,
    User,
)


async def init_db() -> None:
    """Create all tables defined on ``Base.metadata``."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("[OK] Database tables created successfully!")
