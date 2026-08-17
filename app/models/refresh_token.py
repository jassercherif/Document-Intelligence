"""SQLAlchemy model for the ``refresh_tokens`` table.

Security model:
    * Only the SHA-256 *hash* of the opaque token is stored — a DB leak
      does not expose usable tokens.
    * Every refresh ROTATES the token: the old record is revoked and a new
      one is created within the same ``family_id`` lineage.
    * A refresh token presented AFTER its rotation grace window is a strong
      signal of theft → the whole family is revoked (reuse-detection).
    * Sessions can be individually revoked (logout) or wholesale revoked
      (logout-all / password change / admin lockout) — instant, no JWT
      blacklist needed because the access token's ``sid`` claim references
      this record.
"""
import uuid

from sqlalchemy import Column, DateTime, ForeignKey, String, Uuid
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.db.postgres.base import Base


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # SHA-256 hex digest of the opaque token returned to the client.
    token_hash = Column(String(64), unique=True, nullable=False, index=True)
    # Rotation lineage. The first token of a session creates a family; every
    # rotation keeps the same family_id, so we can revoke a whole lineage.
    family_id = Column(Uuid(as_uuid=True), nullable=False, index=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    replaced_by_token_id = Column(
        Uuid(as_uuid=True),
        ForeignKey("refresh_tokens.id", ondelete="CASCADE"),
        nullable=True,
    )

    # Context captured at issue time (for session management / audit).
    ip_address = Column(String(45), nullable=True)
    user_agent = Column(String(255), nullable=True)

    user = relationship("User", back_populates="refresh_tokens")

    @property
    def is_active(self) -> bool:
        """True when the token is neither revoked nor expired."""
        return self.revoked_at is None and self.expires_at is not None
