"""SQLAlchemy models package.

Importing this package registers every model with ``Base.metadata`` so that
``init_db`` / Alembic migrations can discover all tables without an explicit
import list elsewhere.
"""
from app.models.rag_conversation import RagConversation  # noqa: F401
from app.models.refresh_token import RefreshToken  # noqa: F401
from app.models.user import User  # noqa: F401

__all__ = ["User", "RefreshToken", "RagConversation"]
