"""SQLAlchemy model for the ``users`` table.

Security notes:
    * ``password`` stores a bcrypt hash (pre-hashed with SHA-256 to defeat
      bcrypt's 72-byte truncation).
"""
import uuid

from sqlalchemy import Column, DateTime, String, Uuid
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.db.postgres.base import Base
from app.enums.user_role import UserRole


class User(Base):
    __tablename__ = "users"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password = Column(String(255), nullable=False)
    role = Column(String(20), default=UserRole.USER, nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    # -- Relationships ----------------------------------------------------
    refresh_tokens = relationship(
        "RefreshToken", back_populates="user", cascade="all, delete-orphan"
    )
    rag_conversations = relationship(
        "RagConversation", back_populates="user", cascade="all, delete-orphan"
    )
