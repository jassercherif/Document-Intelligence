"""FastAPI dependencies for authentication and request context.

Public symbols (imported by routers):
    oauth2_scheme     — OAuth2PasswordBearer tied to the /auth/login endpoint.
    get_current_user  — Resolves the bearer token to a *live* ``User`` entity.
    client_info       — Captures IP + User-Agent for audit / session tracking.
    CurrentUser       — Convenience ``Annotated`` alias for ``get_current_user``.
"""
import logging
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import InvalidTokenError, decode_access_token
from app.db.postgres.session import get_db
from app.models.user import User

logger = logging.getLogger("documentai.deps")

# ----------------------------------------------------------------------
# OAuth2 scheme — tells FastAPI to look for an Authorization: Bearer <token>
# header and extract the token.  The *tokenUrl* is only a hint for the
# OpenAPI docs; the actual verification happens in ``get_current_user``.
# ----------------------------------------------------------------------
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/login",
    auto_error=True,
)


# ----------------------------------------------------------------------
# Client info (IP + UA) — captured at every authenticated request for
# session management and audit trails.
# ----------------------------------------------------------------------
def _get_client_ip(request: Request) -> str | None:
    """Extract the real client IP, honoring X-Forwarded-For from reverse proxies."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        # Use the first (original) IP in the chain.
        return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return None


def client_info(request: Request) -> dict:
    """Capture request context for audit / session tracking."""
    return {
        "ip_address": _get_client_ip(request),
        "user_agent": request.headers.get("user-agent"),
    }


# ----------------------------------------------------------------------
# Current-user dependency
# ----------------------------------------------------------------------
async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Resolve the bearer-token JWT to a live ``User`` entity.

    Raises ``HTTPException`` (401) when the token is missing, malformed,
    expired, or refers to a user that no longer exists.
    """
    try:
        payload = decode_access_token(token)
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    sub = payload.get("sub")
    if not sub:
        raise HTTPException(
            status_code=401,
            detail="Token is missing subject claim",
            headers={"WWW-Authenticate": "Bearer"},
        )

    result = await db.execute(select(User).where(User.id == sub))
    user = result.scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


# Convenience alias for use in route signatures:
#   current_user: User = Depends(get_current_user)
CurrentUser = Annotated[User, Depends(get_current_user)]
