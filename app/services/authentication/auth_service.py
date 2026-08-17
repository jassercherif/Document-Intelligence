"""Authentication service -- business logic for register, login, refresh,
and session management.

Architecture:
    Router (HTTP)  ->  Service (business logic)  ->  Repository (persistence)
                                              ->  Model (SQLAlchemy ORM)
"""
import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import (
    access_token_ttl_seconds,
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_token,
    refresh_token_expiry,
    verify_password,
)
from app.core.settings import settings
from app.enums.user_role import UserRole
from app.models.refresh_token import RefreshToken
from app.models.user import User
from app.repositories.refresh_token_repository import RefreshTokenRepository
from app.repositories.user_repository import UserRepository

logger = logging.getLogger("documentai.auth")


class AuthenticationError(Exception):
    """Raised for any auth failure that should map to HTTP 401/400."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _token_pair_payload(access_token: str, refresh_token: str) -> dict:
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": access_token_ttl_seconds(),
    }


async def _issue_pair(
    db: AsyncSession,
    user: User,
    client_info: dict,
    family_id: uuid.UUID | None = None,
) -> dict:
    """Create a refresh-token DB record and mint a matching access token.

    The access token carries ``sid`` (the refresh-token / session id) so that
    revoking a session instantly dies its access tokens too.
    """
    family = family_id or uuid.uuid4()
    raw_refresh = generate_refresh_token()
    record = await RefreshTokenRepository(db).create(
        user_id=user.id,
        token_hash=hash_token(raw_refresh),
        family_id=family,
        expires_at=refresh_token_expiry(),
        ip_address=client_info.get("ip_address"),
        user_agent=client_info.get("user_agent"),
    )
    access_token = create_access_token(
        sub=str(user.id),
        role=user.role,
        extra={"sid": str(record.id)},
    )
    return {
        "refresh_token_id": record.id,
        "payload": _token_pair_payload(access_token, raw_refresh),
    }


_MAX_ROTATION_CHAIN_DEPTH = 10


async def _active_rotation_head(
    db: AsyncSession, record: RefreshToken, now: datetime
) -> RefreshToken | None:
    """Walk a rotation chain to its current live head token.

    Within the reuse-grace window a just-rotated token can be presented again
    (concurrent tabs, or a request already in flight during the last rotation).
    """
    repo = RefreshTokenRepository(db)
    current = record
    for _ in range(_MAX_ROTATION_CHAIN_DEPTH):
        if current.replaced_by_token_id is not None:
            current = await repo.get_by_id(current.replaced_by_token_id)
            if current is None:
                return None
            continue
        if current.revoked_at is None and current.expires_at > now:
            return current
        return None
    return None


async def register_user(
    db: AsyncSession,
    name: str,
    email: str,
    password: str,
    role: UserRole = UserRole.USER,
) -> User:
    user_repo = UserRepository(db)
    existing = await user_repo.get_by_email(email.strip().lower())
    if existing:
        raise AuthenticationError("An account with this email already exists")
    user = await user_repo.create(
        name=name.strip(),
        email=email.strip().lower(),
        password_hash=hash_password(password),
        role=role,
    )
    await db.commit()
    await db.refresh(user)
    return user


async def login_user(
    db: AsyncSession, email: str, password: str, client_info: dict
) -> dict:
    user = await UserRepository(db).get_by_email(email.strip().lower())
    # Generic message to prevent user enumeration.
    if user is None or not verify_password(password, user.password):
        raise AuthenticationError("Invalid email or password")
    pair = await _issue_pair(db, user, client_info)
    await db.commit()
    return pair["payload"]



# ======================================================================
# REFRESH (with rotation + reuse detection)
# ======================================================================
async def refresh_tokens(
    db: AsyncSession, raw_refresh_token: str, client_info: dict
) -> dict:
    repo = RefreshTokenRepository(db)
    record = await repo.get_by_hash(hash_token(raw_refresh_token))
    now = _now()

    if record is None:
        raise AuthenticationError("Invalid refresh token")

    # -- Reuse detection ---------------------------------------------------
    if record.revoked_at is not None:
        grace = timedelta(seconds=settings.REFRESH_TOKEN_REUSE_GRACE_SECONDS)
        if settings.REFRESH_TOKEN_ROTATION and (now - record.revoked_at) <= grace:
            # Rotated moments ago by a concurrent request (multi-tab, or a
            # request already in flight during the last rotation) -- a benign
            # race, NOT theft.  Rotate the chain's live head forward so this
            # caller gets a fresh pair too, keeping both sessions usable.
            head = await _active_rotation_head(db, record, now)
            if head is not None:
                user = await UserRepository(db).get_by_id(head.user_id)
                if user is not None:
                    new_pair = await _issue_pair(
                        db, user, client_info, family_id=head.family_id
                    )
                    await repo.revoke(
                        head,
                        replaced_by_token_id=new_pair["refresh_token_id"],
                    )
                    await db.commit()
                    return new_pair["payload"]
            # No live head (e.g. the session was explicitly revoked) -- reject
            # without nuking the family: replayed logout tokens are stale
            # client retries, not theft.
            raise AuthenticationError("Refresh token already used")
        # Old token presented outside the grace window -> token theft -> revoke
        # the whole lineage.
        await repo.revoke_family(record.family_id)
        await db.commit()
        raise AuthenticationError(
            "Refresh token reuse detected; all sessions for this device were revoked"
        )

    # -- Expiry ------------------------------------------------------------
    if record.expires_at <= now:
        await repo.revoke(record)
        await db.commit()
        raise AuthenticationError("Refresh token has expired")

    user = await UserRepository(db).get_by_id(record.user_id)
    if user is None:
        raise AuthenticationError("Account no longer exists")

    # -- Rotation ----------------------------------------------------------
    if settings.REFRESH_TOKEN_ROTATION:
        new_pair = await _issue_pair(
            db, user, client_info, family_id=record.family_id
        )
        await repo.revoke(
            record,
            replaced_by_token_id=new_pair["refresh_token_id"],
        )
        await db.commit()
        return new_pair["payload"]

    # Rotation disabled (legacy mode): reuse the same refresh token.
    access_token = create_access_token(
        sub=str(user.id),
        role=user.role,
        extra={"sid": str(record.id)},
    )
    await db.commit()
    return _token_pair_payload(access_token, raw_refresh_token)



# ======================================================================
# LOGOUT / SESSION MANAGEMENT
# ======================================================================
async def revoke_refresh_token(db: AsyncSession, raw_refresh_token: str) -> bool:
    """Revoke a session by its refresh token. Returns True if revoked."""
    record = await RefreshTokenRepository(db).get_by_hash(hash_token(raw_refresh_token))
    if record is None or record.revoked_at is not None:
        return False
    await RefreshTokenRepository(db).revoke(record)
    await db.commit()
    return True


async def revoke_session_by_id(
    db: AsyncSession, session_id: uuid.UUID, user_id: uuid.UUID | None = None
) -> bool:
    """Revoke a session by its ID.

    When ``user_id`` is provided, ownership is verified first -- preventing a
    user from revoking another user's session by guessing its UUID.
    """
    record = await RefreshTokenRepository(db).get_by_id(session_id)
    if record is None or record.revoked_at is not None:
        return False
    if user_id is not None and record.user_id != user_id:
        return False
    await RefreshTokenRepository(db).revoke(record)
    await db.commit()
    return True


async def revoke_all_user_sessions(db: AsyncSession, user_id: uuid.UUID) -> int:
    count = await RefreshTokenRepository(db).revoke_all_for_user(user_id)
    await db.commit()
    return count


async def list_user_sessions(
    db: AsyncSession,
    user_id: uuid.UUID,
    current_session_id: uuid.UUID | None = None,
) -> list[dict]:
    tokens = await RefreshTokenRepository(db).list_active_for_user(user_id)
    return [
        {
            "id": t.id,
            "created_at": t.created_at,
            "expires_at": t.expires_at,
            "ip_address": t.ip_address,
            "user_agent": t.user_agent,
            "is_current": bool(current_session_id and t.id == current_session_id),
        }
        for t in tokens
    ]
