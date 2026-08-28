"""Authentication API routes.

Provides:
    - User registration
    - Login
    - Access-token refresh
    - Logout
    - Logout from all sessions
    - Active-session listing
    - Individual-session revocation

The router is intentionally thin:
    HTTP request
        ↓
    AuthenticationService
        ↓
    Repositories
        ↓
    PostgreSQL
"""

import logging
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    status,
)
from fastapi.security import OAuth2PasswordRequestForm

from app.api.dependencies.authentication_dependencies import (
    get_authentication_service,
)
from app.core.dependencies import (
    CurrentUser,
    client_info,
    oauth2_scheme,
)
from app.core.rate_limit import SlidingWindowRateLimiter, rate_limit
from app.core.security import (
    InvalidTokenError,
    decode_access_token,
)
from app.core.settings import get_settings
from app.schemas.auth import (
    LogoutRequest,
    MessageResponse,
    RefreshRequest,
    RegisterRequest,
    SessionResponse,
    TokenResponse,
)
from app.services.authentication.auth_service import (
    AuthenticationError,
    AuthenticationService,
)


logger = logging.getLogger("documentai.auth")

# One shared limiter instance per process; credential endpoints are
# the brute-force surface, so they get the strict budget.
_auth_limiter = SlidingWindowRateLimiter(
    max_requests=get_settings().AUTH_RATE_LIMIT_REQUESTS,
    window_seconds=get_settings().AUTH_RATE_LIMIT_WINDOW_SECONDS,
)

require_auth_rate_limit = rate_limit(_auth_limiter)


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _auth_error(
    exc: AuthenticationError,
) -> HTTPException:
    """Convert an authentication-domain error into an HTTP 401 response."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=str(exc),
        headers={
            "WWW-Authenticate": "Bearer",
        },
    )


def _extract_bearer_token(
    request: Request,
) -> str | None:
    """
    Extract a Bearer token without raising an HTTP exception.

    Used specifically by logout because logout should be idempotent:
    an already-expired/invalid access token should not prevent the
    client from completing its logout flow.
    """
    authorization = request.headers.get("Authorization")

    if not authorization:
        return None

    scheme, _, credentials = authorization.partition(" ")

    if scheme.lower() != "bearer" or not credentials:
        return None

    return credentials.strip() or None


def _extract_session_id_from_token(
    token: str,
) -> UUID | None:
    """
    Extract the session ID (`sid`) from an access token.

    Invalid or malformed tokens simply produce None because this helper
    is used by the idempotent logout endpoint.
    """
    try:
        payload = decode_access_token(token)

    except InvalidTokenError:
        return None

    raw_session_id = payload.get("sid")

    if not raw_session_id:
        return None

    try:
        return UUID(str(raw_session_id))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# REGISTER
# ---------------------------------------------------------------------------


@router.post(
    "/register",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user",
)
async def register(
    data: RegisterRequest,
    _rate_limit: None = Depends(require_auth_rate_limit),
    service: AuthenticationService = Depends(
        get_authentication_service,
    ),
) -> MessageResponse:
    """
    Register a new user account.
    """

    try:
        await service.register(
            name=data.name,
            email=data.email,
            password=data.password,
        )

    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return MessageResponse(
        message="Registration successful.",
    )


# ---------------------------------------------------------------------------
# LOGIN
# ---------------------------------------------------------------------------


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate a user",
)
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    request_info: dict = Depends(client_info),
    _rate_limit: None = Depends(require_auth_rate_limit),
    service: AuthenticationService = Depends(
        get_authentication_service,
    ),
) -> TokenResponse:
    """
    Authenticate a user and create a new session.

    OAuth2PasswordRequestForm provides:
        username
        password

    In this application, `username` contains the user's email.
    """

    try:
        return await service.login(
            email=form_data.username,
            password=form_data.password,
            request_info=request_info,
        )

    except AuthenticationError as exc:
        raise _auth_error(exc) from exc


# ---------------------------------------------------------------------------
# REFRESH
# ---------------------------------------------------------------------------


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Refresh access and refresh tokens",
)
async def refresh(
    data: RefreshRequest,
    request_info: dict = Depends(client_info),
    _rate_limit: None = Depends(require_auth_rate_limit),
    service: AuthenticationService = Depends(
        get_authentication_service,
    ),
) -> TokenResponse:
    """
    Rotate/refresh authentication tokens using a valid refresh token.
    """

    try:
        return await service.refresh(
            refresh_token=data.refresh_token,
            request_info=request_info,
        )

    except AuthenticationError as exc:
        raise _auth_error(exc) from exc


# ---------------------------------------------------------------------------
# LOGOUT
# ---------------------------------------------------------------------------


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Logout from the current session",
)
async def logout(
    data: LogoutRequest,
    request: Request,
    service: AuthenticationService = Depends(
        get_authentication_service,
    ),
) -> None:
    """
    Logout from a session.

    Preferred path:
        refresh_token → revoke the refresh-token session.

    Fallback:
        Authorization Bearer token → extract `sid` and revoke that
        session.

    Logout is intentionally idempotent. Invalid/expired credentials
    do not cause the endpoint to fail.
    """

    # ------------------------------------------------------------------
    # Preferred: revoke using refresh token.
    # ------------------------------------------------------------------

    if data.refresh_token:
        await service.logout_by_refresh_token(
            refresh_token=data.refresh_token,
        )
        return

    # ------------------------------------------------------------------
    # Fallback: revoke using access-token session ID.
    # ------------------------------------------------------------------

    access_token = _extract_bearer_token(request)

    if not access_token:
        return

    session_id = _extract_session_id_from_token(
        access_token,
    )

    if session_id is None:
        return

    await service.logout_session(
        session_id=session_id,
    )


# ---------------------------------------------------------------------------
# LOGOUT ALL
# ---------------------------------------------------------------------------


@router.post(
    "/logout-all",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Logout from all sessions",
)
async def logout_all(
    current_user: CurrentUser,
    service: AuthenticationService = Depends(
        get_authentication_service,
    ),
) -> None:
    """
    Revoke all active sessions belonging to the authenticated user.
    """

    await service.logout_all(
        user_id=current_user.id,
    )


# ---------------------------------------------------------------------------
# ACTIVE SESSIONS
# ---------------------------------------------------------------------------


@router.get(
    "/sessions",
    response_model=list[SessionResponse],
    status_code=status.HTTP_200_OK,
    summary="List active sessions",
)
async def list_sessions(
    current_user: CurrentUser,
    token: str = Depends(oauth2_scheme),
    service: AuthenticationService = Depends(
        get_authentication_service,
    ),
) -> list[SessionResponse]:
    """
    Return the authenticated user's active sessions.

    The current session is identified using the `sid` claim in the
    access token.
    """

    current_session_id = _extract_session_id_from_token(
        token,
    )

    return await service.list_sessions(
        user_id=current_user.id,
        current_session_id=current_session_id,
    )


# ---------------------------------------------------------------------------
# REVOKE SINGLE SESSION
# ---------------------------------------------------------------------------


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke a session",
)
async def revoke_session(
    session_id: UUID,
    current_user: CurrentUser,
    service: AuthenticationService = Depends(
        get_authentication_service,
    ),
) -> None:
    """
    Revoke one session belonging to the authenticated user.

    Ownership must be enforced by the service/repository, not by the
    router, so a user cannot revoke another user's session by UUID.
    """

    revoked = await service.revoke_session(
        session_id=session_id,
        user_id=current_user.id,
    )

    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found or already revoked.",
        )