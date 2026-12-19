"""Proxy-aware rate limiting backed by memory (dev/test) or Redis (production)."""

import ipaddress

from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.responses import JSONResponse

from documind.core.config import get_settings

settings = get_settings()


def _is_trusted_proxy(peer_ip: str) -> bool:
    trusted = settings.trusted_proxies_list
    if not trusted:
        return False
    if "*" in trusted:
        return True
    try:
        peer_addr = ipaddress.ip_address(peer_ip)
    except ValueError:
        return False

    for entry in trusted:
        try:
            if "/" in entry:
                if peer_addr in ipaddress.ip_network(entry, strict=False):
                    return True
            elif peer_addr == ipaddress.ip_address(entry):
                return True
        except ValueError:
            continue
    return False


def get_client_ip(request: Request) -> str:
    """Resolve client IP, honoring X-Forwarded-For only from trusted proxies."""
    peer_ip = get_remote_address(request)
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for and _is_trusted_proxy(peer_ip):
        candidate = forwarded_for.split(",", 1)[0].strip()
        if candidate:
            try:
                ipaddress.ip_address(candidate)
                return candidate
            except ValueError:
                pass
    return peer_ip


limiter = Limiter(
    key_func=get_client_ip,
    enabled=settings.rate_limit_enabled,
    storage_uri=settings.effective_rate_limit_storage_uri,
)


async def rate_limit_exceeded_handler(request: Request, exc: Exception) -> JSONResponse:
    detail = getattr(exc, "detail", "Too many requests")
    return JSONResponse(
        status_code=429,
        content={
            "success": False,
            "error": {
                "code": "rate_limited",
                "message": f"Rate limit exceeded: {detail}",
            },
        },
    )
