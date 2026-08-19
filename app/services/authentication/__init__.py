"""Authentication service package.

Re-exports the most commonly used symbols so that routers
and dependencies can do:

    from app.services.authentication import (
        AuthenticationService,
        AuthenticationError,
    )
"""

from app.services.authentication.auth_service import (
    AuthenticationError,
    AuthenticationService,
)

__all__ = [
    "AuthenticationError",
    "AuthenticationService",
]
