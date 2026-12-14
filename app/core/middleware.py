"""HTTP middlewares for Private Network Access (PNA), strict Origin CSRF protection, and correlation IDs."""

from __future__ import annotations

from uuid import uuid4

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


class PrivateNetworkAccessMiddleware(BaseHTTPMiddleware):
    """Send `Access-Control-Allow-Private-Network: true` strictly to allowlisted origins."""

    def __init__(self, app: object, allowed_origins: list[str]) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._allowed_origins = set(allowed_origins)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        origin = request.headers.get("origin")
        if (
            origin
            and origin in self._allowed_origins
            and request.headers.get("access-control-request-private-network") == "true"
        ):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        elif "access-control-allow-private-network" in response.headers:
            del response.headers["access-control-allow-private-network"]
        return response


class StrictOriginMiddleware(BaseHTTPMiddleware):
    """Block untrusted browser `Origin` requests to `/api/*` (defense against localhost CSRF & DNS rebinding)."""

    def __init__(self, app: object, allowed_origins: list[str]) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._allowed_origins = set(allowed_origins)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        origin = request.headers.get("origin")
        if (
            origin
            and request.url.path.startswith("/api/")
            and not request.url.path.startswith("/api/oauth/callback/")
            and origin not in self._allowed_origins
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Origin not allowed for local PostHub API.", "error_code": "forbidden_origin"},
            )
        return await call_next(request)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Bind a correlation request_id into structlog contextvars and response headers."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        req_id = request.headers.get("x-request-id") or str(uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            structlog.contextvars.clear_contextvars()
