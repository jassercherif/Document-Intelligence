"""Repository layer for the ``RefreshToken`` aggregate."""
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.refresh_token import RefreshToken
from app.repositories.base import BaseRepository


def _now() -> datetime:
    return datetime.now(timezone.utc)


class RefreshTokenRepository(BaseRepository):
    """Data-access object for ``refresh_tokens`` table operations."""

    def __init__(self, db: AsyncSession):
        super().__init__(db)

    async def create(
        self,
        *,
        user_id: UUID,
        token_hash: str,
        family_id: UUID,
        expires_at: datetime,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> RefreshToken:
        record = RefreshToken(
            user_id=user_id,
            token_hash=token_hash,
            family_id=family_id,
            expires_at=expires_at,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        self.db.add(record)
        await self.db.flush()
        await self.db.refresh(record)
        return record

    async def get_by_hash(self, token_hash: str) -> RefreshToken | None:
        result = await self.db.execute(
            select(RefreshToken).where(RefreshToken.token_hash == token_hash)
        )
        return result.scalar_one_or_none()

    async def get_by_id(self, token_id: UUID) -> RefreshToken | None:
        result = await self.db.execute(
            select(RefreshToken).where(RefreshToken.id == token_id)
        )
        return result.scalar_one_or_none()

    async def get_by_id_for_user(
        self, token_id: UUID, user_id: UUID
    ) -> RefreshToken | None:
        result = await self.db.execute(
            select(RefreshToken).where(
                RefreshToken.id == token_id,
                RefreshToken.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def revoke(
        self,
        record: RefreshToken,
        *,
        replaced_by_token_id: UUID | None = None,
        revoked_at: datetime | None = None,
    ) -> None:
        record.revoked_at = revoked_at or _now()
        record.replaced_by_token_id = replaced_by_token_id
        await self.db.flush()

    async def revoke_family(self, family_id: UUID) -> int:
        """Revoke every active token in a rotation lineage (reuse-detection)."""
        result = await self.db.execute(
            update(RefreshToken)
            .where(
                RefreshToken.family_id == family_id,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=_now())
        )
        await self.db.flush()
        return result.rowcount or 0

    async def revoke_all_for_user(self, user_id: UUID) -> int:
        """Revoke every active refresh token for a user (logout-all)."""
        result = await self.db.execute(
            update(RefreshToken)
            .where(
                RefreshToken.user_id == user_id,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=_now())
        )
        await self.db.flush()
        return result.rowcount or 0

    async def list_active_for_user(self, user_id: UUID) -> list[RefreshToken]:
        result = await self.db.execute(
            select(RefreshToken)
            .where(
                RefreshToken.user_id == user_id,
                RefreshToken.revoked_at.is_(None),
                RefreshToken.expires_at > _now(),
            )
            .order_by(RefreshToken.created_at.desc())
        )
        return list(result.scalars().all())

    async def delete_expired(self, before: datetime | None = None) -> int:
        """Housekeeping: purge expired records."""
        cutoff = before or _now()
        result = await self.db.execute(
            delete(RefreshToken).where(RefreshToken.expires_at < cutoff)
        )
        await self.db.flush()
        return result.rowcount or 0
