"""Security utilities -- password hashing, JWT access tokens, and opaque
refresh-token hashing.

Password hashing:
    We use ``bcrypt`` directly (not ``passlib``) because passlib is no longer
    maintained and is incompatible with bcrypt >= 4.0.  Passwords are first
    SHA-256 hashed to a fixed 64-byte hex digest, which both defeats bcrypt's
    72-byte truncation for long/UTF-8 passwords and feeds a consistent-length
    input to bcrypt.

Tokens:
    * Access tokens  -- short-lived JWTs (HS256) carrying ``sub``, ``role``,
      ``sid`` (session id), ``iss``, ``iat``, ``exp``, ``jti``, ``type``.
    * Refresh tokens  -- cryptographically random opaque strings.  Only their
      SHA-256 hash is stored in the DB (see ``hash_token``).
"""
import hashlib
import logging
import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
from jose import JWTError, jwt

from app.core.settings import get_settings

logger = logging.getLogger("documentai.security")


# ------------------------------------------------------------------
# PASSWORD HASHING
# ------------------------------------------------------------------
def _normalize_password(password: str) -> str:
    """SHA-256 the password to a fixed-length digest.

    bcrypt truncates input at 72 bytes.  Pre-hashing with SHA-256 gives
    users with long or UTF-8 passwords a consistent, safe input length.
    """
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    """Hash a password using bcrypt (with SHA-256 pre-hashing)."""
    normalized = _normalize_password(password)
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(normalized.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    """Verify a password against a bcrypt hash. Returns False on mismatch."""
    normalized = _normalize_password(password)
    try:
        return bcrypt.checkpw(
            normalized.encode("utf-8"), hashed.encode("utf-8")
        )
    except (ValueError, TypeError):
        return False


# ------------------------------------------------------------------
# TOKEN UTILITIES
# ------------------------------------------------------------------
SECRET_KEY = get_settings().SECRET_KEY
ALGORITHM = get_settings().ALGORITHM
ISSUER = get_settings().TOKEN_ISSUER

if len(SECRET_KEY) < 32:
    logger.warning(
        "SECRET_KEY is shorter than 32 bytes -- HS256 signatures are weak. "
        "Generate a strong key with: python -c \"import secrets; print(secrets.token_urlsafe(48))\""
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


class InvalidTokenError(Exception):
    """Raised when a token is malformed, expired, or has the wrong type."""


def _encode_token(payload: dict, expires_delta: timedelta) -> str:
    """Mint a JWT with standard claims (sub, iat, exp, iss, type, jti)."""
    now = _now()
    claims = {
        **payload,
        "iat": now,
        "exp": now + expires_delta,
        "iss": ISSUER,
        "type": payload.get("type", "access"),
    }
    claims.setdefault("jti", secrets.token_urlsafe(16))
    return jwt.encode(claims, SECRET_KEY, algorithm=ALGORITHM)


def _decode_token(token: str, expected_type: str | None = None) -> dict:
    """Decode and verify a JWT. Raises InvalidTokenError on any problem."""
    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            issuer=ISSUER,
            options={"verify_aud": False},
        )
    except JWTError as exc:
        raise InvalidTokenError(f"Invalid token: {exc}") from exc

    if expected_type is not None and payload.get("type") != expected_type:
        raise InvalidTokenError(
            f"Token type mismatch: expected '{expected_type}', got '{payload.get('type')}'"
        )
    return payload


# ------------------------------------------------------------------
# ACCESS TOKEN
# ------------------------------------------------------------------
def create_access_token(sub: str, role: str, extra: dict | None = None) -> str:
    """Short-lived JWT used for API authorization."""
    payload = {
        "sub": str(sub),
        "role": role,
        "type": "access",
        **(extra or {}),
    }
    return _encode_token(
        payload,
        timedelta(minutes=get_settings().ACCESS_TOKEN_EXPIRE_MINUTES),
    )


def decode_access_token(token: str) -> dict:
    """Decode and verify an access token. Raises InvalidTokenError."""
    return _decode_token(token, expected_type="access")


def access_token_ttl_seconds() -> int:
    return get_settings().ACCESS_TOKEN_EXPIRE_MINUTES * 60


# ------------------------------------------------------------------
# REFRESH TOKEN
# ------------------------------------------------------------------
def generate_refresh_token() -> str:
    """Random opaque token returned to the client (only its hash is stored)."""
    return secrets.token_urlsafe(48)


def hash_token(token: str) -> str:
    """Deterministic digest used as the DB lookup key for refresh tokens."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def refresh_token_expiry() -> datetime:
    return _now() + timedelta(days=get_settings().REFRESH_TOKEN_EXPIRE_DAYS)
