"""ASGI middlewares: correlation IDs, security headers, access logs.

Kept as small, dependency-free ASGI/Starlette components so request
handling stays explicit -- every cross-cutting concern is visible in
`app.py`, not hidden inside framework magic.
"""

from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("documentai.access")


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Attach a request ID to every request.

    The ID is echoed back in `X-Request-ID` (honoring an incoming one,
    e.g. from a reverse proxy) and stored on `request.state` so error
    handlers and log records can reference the exact failing request.
    """

    async def dispatch(
        self, request: Request, call_next
    ) -> Response:
        request_id = (
            request.headers.get("X-Request-ID")
            or uuid.uuid4().hex[:16]
        )

        request.state.request_id = request_id

        response = await call_next(request)

        response.headers["X-Request-ID"] = request_id

        return response


class AccessLogMiddleware(BaseHTTPMiddleware):
    """One structured INFO line per request with duration."""

    async def dispatch(
        self, request: Request, call_next
    ) -> Response:
        started = time.perf_counter()

        response = await call_next(request)

        duration_ms = (time.perf_counter() - started) * 1000

        logger.info(
            "%s %s -> %s (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            extra={
                "request_id": getattr(
                    request.state, "request_id", None
                ),
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(duration_ms, 1),
            },
        )

        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Sensible hardening headers for browser-facing responses."""

    async def dispatch(
        self, request: Request, call_next
    ) -> Response:
        response = await call_next(request)

        response.headers.setdefault(
            "X-Content-Type-Options", "nosniff"
        )
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Referrer-Policy", "same-origin"
        )
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )

        return response
