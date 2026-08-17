"""Authentication service package.

Re-exports the most commonly used functions and exceptions so that routers
can do:

    from app.services.authentication import (
        login_user,
        register_user,
        AuthenticationError,
    )
"""
from app.services.authentication.auth_service import (
    AuthenticationError,
    list_user_sessions,
    login_user,
    refresh_tokens,
    register_user,
    revoke_all_user_sessions,
    revoke_refresh_token,
    revoke_session_by_id,
)

__all__ = [
    "AuthenticationError",
    "list_user_sessions",
    "login_user",
    "refresh_tokens",
    "register_user",
    "revoke_all_user_sessions",
    "revoke_refresh_token",
    "revoke_session_by_id",
]
