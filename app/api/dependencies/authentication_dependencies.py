from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres.session import get_db
from app.services.authentication.auth_service import (
    AuthenticationService,
)


def get_authentication_service(
    db: AsyncSession = Depends(get_db),
) -> AuthenticationService:

    return AuthenticationService(db)