"""Pydantic schemas for authentication endpoints."""
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.fields import EmailField


# -- Registration -------------------------------------------------------
class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    email: EmailField
    password: str = Field(min_length=8, max_length=128)


# -- Login --------------------------------------------------------------
class LoginRequest(BaseModel):
    email: EmailField
    password: str


# -- Token pair response ------------------------------------------------
class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int  # Seconds until the access token expires.


# -- Refresh ------------------------------------------------------------
class RefreshRequest(BaseModel):
    refresh_token: str


# -- Logout -------------------------------------------------------------
class LogoutRequest(BaseModel):
    refresh_token: str | None = None


# -- Session management --------------------------------------------------
class SessionResponse(BaseModel):
    id: UUID
    created_at: datetime
    expires_at: datetime
    ip_address: str | None = None
    user_agent: str | None = None
    is_current: bool = False


# -- Generic message ----------------------------------------------------
class MessageResponse(BaseModel):
    message: str
