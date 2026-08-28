"""In-process sliding-window rate limiting.

Protects credential endpoints (login/register/refresh) from brute
force without external infrastructure. Single-instance only: behind
multiple replicas this becomes per-replica budgeting, and the natural
upgrade path is a shared store (Redis) -- the interface here is kept
deliberately narrow so that swap is one class.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """Allows at most `max_requests` per rolling `window_seconds` per key."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock

        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> None:
        window = self._hits[key]

        while window and now - window[0] >= self.window_seconds:
            window.popleft()

    def check(self, key: str) -> bool:
        """Consume one slot for `key`; True when allowed."""

        now = self._clock()

        with self._lock:
            self._prune(key, now)

            window = self._hits[key]

            if len(window) >= self.max_requests:
                return False

            window.append(now)

            return True

    def retry_after(self, key: str) -> float:
        """Seconds until `key` may call again (best-effort)."""

        now = self._clock()

        with self._lock:
            self._prune(key, now)

            window = self._hits[key]

            if len(window) < self.max_requests or not window:
                return 0.0

            oldest = window[0]

            return max(0.0, self.window_seconds - (now - oldest))


def client_key(request: Request) -> str:
    """Rate-limit key: real client IP, honoring X-Forwarded-For."""

    forwarded = request.headers.get("x-forwarded-for")

    if forwarded:
        return f"ip:{forwarded.split(',')[0].strip()}"

    return f"ip:{request.client.host if request.client else 'unknown'}"


def rate_limit(
    limiter: SlidingWindowRateLimiter,
    key_fn: Callable[[Request], str] = client_key,
):
    """Build a FastAPI dependency enforcing `limiter` per client."""

    async def dependency(request: Request) -> None:
        key = key_fn(request)

        if not limiter.check(key):
            retry_after = limiter.retry_after(key)

            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    "Too many requests; please slow down and "
                    "try again shortly."
                ),
                headers={
                    "Retry-After": str(int(retry_after) + 1),
                },
            )

    return dependency
