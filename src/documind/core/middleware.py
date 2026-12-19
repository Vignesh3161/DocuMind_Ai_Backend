"""Pure-ASGI middleware for request IDs and defensive response headers.

These are implemented as raw ASGI middleware (not BaseHTTPMiddleware) so SSE
responses keep streaming without being buffered.
"""

import time
import uuid

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from documind.core.metrics import metrics

REQUEST_ID_HEADER = "X-Request-ID"

_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"


class RequestContextMiddleware:
    """Attach a request ID to logs and echo it back to the caller."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        request_id = headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=scope.get("method"),
            path=scope.get("path"),
        )

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            structlog.contextvars.clear_contextvars()


class SecurityHeadersMiddleware:
    """Add conservative security headers to every response."""
    def __init__(self, app: ASGIApp, *, production: bool) -> None:
        self.app = app
        self.production = production

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Cross-Origin-Opener-Policy"] = "same-origin"
                headers["Cross-Origin-Resource-Policy"] = "same-origin"
                headers["X-Permitted-Cross-Domain-Policies"] = "none"
                headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
                if path.startswith("/api"):
                    headers["Cache-Control"] = "no-store"
                if self.production:
                    headers["Strict-Transport-Security"] = (
                        "max-age=31536000; includeSubDomains"
                    )
                # JSON API responses need no resources; skip the CSP on the
                # Swagger/Redoc HTML pages so the docs UI keeps working.
                if path.startswith("/api") or path in {"/healthz", "/readyz"}:
                    headers["Content-Security-Policy"] = _CSP
            await send(message)

        await self.app(scope, receive, send_with_headers)


class MetricsMiddleware:
    """Record request counts and latency for Prometheus-style scraping."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        status_holder = {"status": 500}

        async def send_with_metrics(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = int(message["status"])
            await send(message)

        metrics.request_started()
        try:
            await self.app(scope, receive, send_with_metrics)
        finally:
            route = scope.get("route")
            route_path = getattr(route, "path", None) or "unmatched"
            metrics.request_finished(
                method=scope.get("method", "UNKNOWN"),
                route=route_path,
                status=status_holder["status"],
                duration_seconds=time.perf_counter() - started,
            )
