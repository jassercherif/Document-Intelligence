"""Authentication router -- register, login, refresh, logout, sessions."""
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import (
    client_info,
    get_current_user,
    oauth2_scheme,
)
from app.core.security import decode_access_token
from app.db.postgres.session import get_db
from app.models.user import User
from app.schemas.auth import (
    LogoutRequest,
    MessageResponse,
    RefreshRequest,
    RegisterRequest,
    SessionResponse,
    TokenResponse,
)
from app.services.authentication import (
    AuthenticationError,
    list_user_sessions,
    login_user,
    refresh_tokens,
    register_user,
    revoke_all_user_sessions,
    revoke_refresh_token,
    revoke_session_by_id,
)

logger = logging.getLogger("documentai.auth")
router = APIRouter(prefix="/auth", tags=["Auth"])


def _auth_error(exc: AuthenticationError) -> HTTPException:
    """Map an AuthenticationError to a 401 response."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=str(exc),
        headers={"WWW-Authenticate": "Bearer"},
    )


def _bearer_token(request: Request) -> str | None:
    """Extract the Bearer token without raising (unlike oauth2_scheme)."""
    header = request.headers.get("Authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return None


# =========================
# REGISTER
# =========================
@router.post("/register", response_model=MessageResponse, status_code=status.HTTP_201_CREATED)
async def register(
    data: RegisterRequest,
    db: AsyncSession = Depends(get_db),
):
    try:
        await register_user(db, data.name, data.email, data.password)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    return MessageResponse(message="Registration successful.")


# =========================
# LOGIN
# =========================
@router.post("/login", response_model=TokenResponse)
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    request_info: dict = Depends(client_info),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await login_user(
            db,
            form_data.username,
            form_data.password,
            request_info,
        )
    except AuthenticationError as exc:
        raise _auth_error(exc)


# =========================
# REFRESH
# =========================
@router.post("/refresh", response_model=TokenResponse)
async def refresh(
    data: RefreshRequest,
    request_info: dict = Depends(client_info),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await refresh_tokens(db, data.refresh_token, request_info)
    except AuthenticationError as exc:
        raise _auth_error(exc)


# =========================
# LOGOUT -- revoke a specific session
# =========================
@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    data: LogoutRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    if data.refresh_token:
        await revoke_refresh_token(db, data.refresh_token)
        return None

    token = _bearer_token(request)
    if token:
        try:
            payload = decode_access_token(token)
            if payload.get("sid"):
                await revoke_session_by_id(db, UUID(payload["sid"]))
        except Exception:
            # If we can't decode the access token there's nothing to revoke.
            # Return 204 anyway -- the client believes it's logged out.
            pass
    return None


# =========================
# LOGOUT-ALL -- revoke every session for the current user
# =========================
@router.post("/logout-all", status_code=status.HTTP_204_NO_CONTENT)
async def logout_all(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await revoke_all_user_sessions(db, current_user.id)
    return None


# =========================
# ACTIVE SESSIONS (session management UI)
# =========================
@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions(
    token: str = Depends(oauth2_scheme),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    current_session_id = None
    try:
        current_session_id = UUID(decode_access_token(token).get("sid"))
    except Exception:
        pass
    return await list_user_sessions(db, current_user.id, current_session_id)


# =========================
# REVOKE A SINGLE SESSION
# =========================
@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # Pass current_user.id to enforce ownership -- a user cannot revoke
    # another user's session by guessing its UUID.
    revoked = await revoke_session_by_id(db, session_id, current_user.id)
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found or already revoked",
        )
    return None
