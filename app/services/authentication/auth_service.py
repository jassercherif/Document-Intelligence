"""
Authentication service.

Responsibilities:
    - User registration
    - User authentication
    - Access/refresh token issuance
    - Refresh-token rotation
    - Refresh-token reuse detection
    - Session revocation
    - Session listing

Architecture:

    Router
       ↓
    AuthenticationService
       ↓
    ┌──────────────────────────┐
    │ UserRepository           │
    │ RefreshTokenRepository   │
    └──────────────────────────┘
       ↓
    PostgreSQL

A RefreshToken record represents one authenticated session.
There is intentionally no separate SessionRepository.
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
from app.core.settings import get_settings
from app.enums.user_role import UserRole
from app.models.refresh_token import RefreshToken
from app.models.user import User
from app.repositories.refresh_token_repository import (
    RefreshTokenRepository,
)
from app.repositories.user_repository import (
    UserRepository,
)


logger = logging.getLogger("documentai.authentication")


class AuthenticationError(Exception):
    """
    Domain-level authentication error.

    The API layer converts this exception into an HTTP response.
    The service itself knows nothing about HTTP.
    """


def _now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class AuthenticationService:
    """
    Authentication business logic.

    The service owns transaction boundaries.
    Repositories only perform persistence operations.
    """

    _MAX_ROTATION_CHAIN_DEPTH = 10

    def __init__(self, db: AsyncSession):
        self.db = db

        self.users = UserRepository(db)
        self.refresh_tokens = RefreshTokenRepository(db)

        self.settings = get_settings()

    # ==================================================================
    # Helpers
    # ==================================================================

    @staticmethod
    def _normalize_email(email: str) -> str:
        """
        Normalize an email address before persistence/lookup.

        This should be consistent everywhere in the authentication flow.
        """
        return email.strip().lower()

    @staticmethod
    def _token_pair_payload(
        access_token: str,
        refresh_token: str,
    ) -> dict:
        """Build the API token response payload."""
        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "bearer",
            "expires_in": access_token_ttl_seconds(),
        }

    # ==================================================================
    # TOKEN ISSUANCE
    # ==================================================================

    async def _issue_token_pair(
        self,
        user: User,
        client_info: dict,
        family_id: uuid.UUID | None = None,
    ) -> dict:
        """
        Create a refresh-token record and its corresponding access token.

        The refresh token itself is NEVER persisted.
        Only its SHA-256/HMAC-style hash is stored.
        """

        session_id = family_id or uuid.uuid4()

        raw_refresh_token = generate_refresh_token()

        refresh_token = await self.refresh_tokens.create(
            user_id=user.id,
            token_hash=hash_token(raw_refresh_token),
            family_id=session_id,
            expires_at=refresh_token_expiry(),
            ip_address=client_info.get("ip_address"),
            user_agent=client_info.get("user_agent"),
        )

        access_token = create_access_token(
            sub=str(user.id),
            role=user.role,
            extra={
                "sid": str(refresh_token.id),
            },
        )

        return {
            "refresh_token_id": refresh_token.id,
            "payload": self._token_pair_payload(
                access_token=access_token,
                refresh_token=raw_refresh_token,
            ),
        }

    # ==================================================================
    # REGISTER
    # ==================================================================

    async def register(
        self,
        name: str,
        email: str,
        password: str,
        role: UserRole = UserRole.USER,
    ) -> User:
        """
        Register a new user.

        No session is automatically created here.
        The client must explicitly log in.
        """

        normalized_email = self._normalize_email(email)

        existing_user = await self.users.get_by_email(
            normalized_email
        )

        if existing_user is not None:
            raise AuthenticationError(
                "An account with this email already exists."
            )

        user = await self.users.create(
            name=name.strip(),
            email=normalized_email,
            password_hash=hash_password(password),
            role=role,
        )

        try:
            await self.db.commit()
            await self.db.refresh(user)

        except Exception:
            await self.db.rollback()
            logger.exception(
                "Failed to register user",
                extra={
                    "email": normalized_email,
                },
            )
            raise

        return user

    # ==================================================================
    # LOGIN
    # ==================================================================

    async def login(
        self,
        email: str,
        password: str,
        request_info: dict,
    ) -> dict:
        """
        Authenticate a user and create a new session.

        The same generic error is returned for:
            - unknown email
            - incorrect password

        This prevents basic user enumeration.
        """

        normalized_email = self._normalize_email(email)

        user = await self.users.get_by_email(
            normalized_email
        )

        if user is None:
            raise AuthenticationError(
                "Invalid email or password."
            )

        if not verify_password(
            password,
            user.password,
        ):
            raise AuthenticationError(
                "Invalid email or password."
            )

        pair = await self._issue_token_pair(
            user=user,
            client_info=request_info,
        )

        try:
            await self.db.commit()

        except Exception:
            await self.db.rollback()
            logger.exception(
                "Failed to create authentication session",
                extra={
                    "user_id": str(user.id),
                },
            )
            raise

        return pair["payload"]

    # ==================================================================
    # REFRESH
    # ==================================================================

    async def refresh(
        self,
        refresh_token: str,
        request_info: dict,
    ) -> dict:
        """
        Refresh an access token.

        When rotation is enabled:

            old refresh token
                    ↓
                 revoked
                    ↓
              new refresh token
                    ↓
              same token family

        Reuse of an old token outside the grace window causes
        the complete token family to be revoked.
        """

        if not refresh_token:
            raise AuthenticationError(
                "Refresh token is required."
            )

        token_hash = hash_token(refresh_token)

        record = await self.refresh_tokens.get_by_hash(
            token_hash
        )

        now = _now()

        if record is None:
            raise AuthenticationError(
                "Invalid refresh token."
            )

        # --------------------------------------------------------------
        # REVOKED TOKEN
        # --------------------------------------------------------------

        if record.revoked_at is not None:

            if await self._is_within_rotation_grace_period(
                record,
                now,
            ):
                return await self._handle_graceful_reuse(
                    record=record,
                    now=now,
                    request_info=request_info,
                )

            # Outside grace period:
            # treat it as refresh-token reuse/theft.
            await self.refresh_tokens.revoke_family(
                record.family_id
            )

            try:
                await self.db.commit()
            except Exception:
                await self.db.rollback()
                raise

            raise AuthenticationError(
                "Refresh token reuse detected; "
                "all sessions for this device were revoked."
            )

        # --------------------------------------------------------------
        # EXPIRED TOKEN
        # --------------------------------------------------------------

        if record.expires_at <= now:

            await self.refresh_tokens.revoke(
                record
            )

            try:
                await self.db.commit()
            except Exception:
                await self.db.rollback()
                raise

            raise AuthenticationError(
                "Refresh token has expired."
            )

        # --------------------------------------------------------------
        # USER
        # --------------------------------------------------------------

        user = await self.users.get_by_id(
            record.user_id
        )

        if user is None:

            await self.refresh_tokens.revoke(
                record
            )

            try:
                await self.db.commit()
            except Exception:
                await self.db.rollback()
                raise

            raise AuthenticationError(
                "Account no longer exists."
            )

        # --------------------------------------------------------------
        # ROTATION
        # --------------------------------------------------------------

        if self.settings.REFRESH_TOKEN_ROTATION:

            new_pair = await self._issue_token_pair(
                user=user,
                client_info=request_info,
                family_id=record.family_id,
            )

            await self.refresh_tokens.revoke(
                record,
                replaced_by_token_id=(
                    new_pair["refresh_token_id"]
                ),
            )

            try:
                await self.db.commit()

            except Exception:
                await self.db.rollback()
                logger.exception(
                    "Refresh-token rotation failed",
                    extra={
                        "user_id": str(user.id),
                        "refresh_token_id": str(record.id),
                    },
                )
                raise

            return new_pair["payload"]

        # --------------------------------------------------------------
        # ROTATION DISABLED
        # --------------------------------------------------------------

        access_token = create_access_token(
            sub=str(user.id),
            role=user.role,
            extra={
                "sid": str(record.id),
            },
        )

        return self._token_pair_payload(
            access_token=access_token,
            refresh_token=refresh_token,
        )

    # ==================================================================
    # REFRESH TOKEN GRACE PERIOD
    # ==================================================================

    async def _is_within_rotation_grace_period(
        self,
        record: RefreshToken,
        now: datetime,
    ) -> bool:
        """
        Determine whether a revoked refresh token was rotated recently.

        This handles legitimate concurrent requests caused by:
            - multiple browser tabs
            - concurrent API calls
            - mobile clients with overlapping refresh requests
        """

        if not self.settings.REFRESH_TOKEN_ROTATION:
            return False

        if record.revoked_at is None:
            return False

        grace_seconds = (
            self.settings
            .REFRESH_TOKEN_REUSE_GRACE_SECONDS
        )

        return (
            now - record.revoked_at
        ) <= timedelta(
            seconds=grace_seconds
        )

    async def _active_rotation_head(
        self,
        record: RefreshToken,
        now: datetime,
    ) -> RefreshToken | None:
        """
        Follow a refresh-token replacement chain until its live head.

        A bounded traversal protects against malformed/corrupted chains.
        """

        current = record

        for _ in range(
            self._MAX_ROTATION_CHAIN_DEPTH
        ):

            replacement_id = (
                current.replaced_by_token_id
            )

            if replacement_id is None:

                if (
                    current.revoked_at is None
                    and current.expires_at > now
                ):
                    return current

                return None

            current = await self.refresh_tokens.get_by_id(
                replacement_id
            )

            if current is None:
                return None

        logger.warning(
            "Refresh-token rotation chain exceeded maximum depth",
            extra={
                "refresh_token_id": str(record.id),
            },
        )

        return None

    async def _handle_graceful_reuse(
        self,
        record: RefreshToken,
        now: datetime,
        request_info: dict,
    ) -> dict:
        """
        Handle a refresh token replay occurring inside the configured
        rotation grace period.
        """

        head = await self._active_rotation_head(
            record,
            now,
        )

        if head is None:
            raise AuthenticationError(
                "Refresh token already used."
            )

        user = await self.users.get_by_id(
            head.user_id
        )

        if user is None:
            raise AuthenticationError(
                "Account no longer exists."
            )

        new_pair = await self._issue_token_pair(
            user=user,
            client_info=request_info,
            family_id=head.family_id,
        )

        await self.refresh_tokens.revoke(
            head,
            replaced_by_token_id=(
                new_pair["refresh_token_id"]
            ),
        )

        try:
            await self.db.commit()

        except Exception:
            await self.db.rollback()
            raise

        return new_pair["payload"]

    # ==================================================================
    # LOGOUT
    # ==================================================================

    async def logout_by_refresh_token(
        self,
        refresh_token: str,
    ) -> bool:
        """
        Revoke the session represented by a refresh token.

        The raw token is never persisted or logged.
        """

        if not refresh_token:
            return False

        record = await self.refresh_tokens.get_by_hash(
            hash_token(refresh_token)
        )

        if (
            record is None
            or record.revoked_at is not None
        ):
            return False

        await self.refresh_tokens.revoke(
            record
        )

        try:
            await self.db.commit()

        except Exception:
            await self.db.rollback()
            raise

        return True

    async def logout_session(
        self,
        session_id: uuid.UUID,
        user_id: uuid.UUID | None = None,
    ) -> bool:
        """
        Revoke one persisted authentication session.

        If user_id is supplied, ownership is enforced.
        """

        record = await self.refresh_tokens.get_by_id(
            session_id
        )

        if record is None:
            return False

        if record.revoked_at is not None:
            return False

        if (
            user_id is not None
            and record.user_id != user_id
        ):
            return False

        await self.refresh_tokens.revoke(
            record
        )

        try:
            await self.db.commit()

        except Exception:
            await self.db.rollback()
            raise

        return True

    async def logout_all(
        self,
        user_id: uuid.UUID,
    ) -> int:
        """
        Revoke all active sessions belonging to a user.
        """

        count = await self.refresh_tokens.revoke_all_for_user(
            user_id
        )

        try:
            await self.db.commit()

        except Exception:
            await self.db.rollback()
            raise

        return count

    # ==================================================================
    # SESSION LISTING
    # ==================================================================

    async def list_sessions(
        self,
        user_id: uuid.UUID,
        current_session_id: uuid.UUID | None = None,
    ) -> list[dict]:
        """
        Return active sessions for the authenticated user.

        Refresh-token secrets are never exposed.
        """

        tokens = (
            await self.refresh_tokens.list_active_for_user(
                user_id
            )
        )

        return [
            {
                "id": token.id,
                "created_at": token.created_at,
                "expires_at": token.expires_at,
                "ip_address": token.ip_address,
                "user_agent": token.user_agent,
                "is_current": (
                    current_session_id is not None
                    and token.id == current_session_id
                ),
            }
            for token in tokens
        ]

    # ==================================================================
    # REVOKE ONE SESSION
    # ==================================================================

    async def revoke_session(
        self,
        session_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> bool:
        """
        Revoke a specific session belonging to the user.

        Ownership filtering should ideally happen inside the repository
        query itself rather than retrieving another user's session first.
        """

        record = (
            await self.refresh_tokens.get_by_id_for_user(
                session_id=session_id,
                user_id=user_id,
            )
        )

        if record is None:
            return False

        if record.revoked_at is not None:
            return False

        await self.refresh_tokens.revoke(
            record
        )

        try:
            await self.db.commit()

        except Exception:
            await self.db.rollback()
            raise

        return True