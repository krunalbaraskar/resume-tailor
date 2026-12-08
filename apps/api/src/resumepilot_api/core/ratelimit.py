"""Rate limiting (slowapi).

- Login/register are limited per client IP: it stops password guessing and signup spam.
- Chat and uploads are limited per logged-in user: they cost money (model calls) or disk.
Counters live in this process's memory. That is right for one API container; with several
instances, point slowapi at Redis instead (`storage_uri=...`) so they share counters.
"""

from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from resumepilot_api.core.config import settings


def client_ip(request: Request) -> str:
    """The caller's address. Behind our reverse proxy (TRUST_PROXY_HEADERS=true) the real
    address is the first X-Forwarded-For entry; otherwise that header is ignored, because
    anyone could forge it to dodge the limit."""
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def ip_key(request: Request) -> str:
    return f"ip:{client_ip(request)}"


def user_key(request: Request) -> str:
    """Use the account resolved by the authentication dependency."""
    user_id = getattr(request.state, "authenticated_user_id", None)
    return f"user:{user_id}" if user_id is not None else ip_key(request)


limiter = Limiter(key_func=ip_key, enabled=settings.rate_limit_enabled)


async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        {"detail": "Too many requests. Please wait a minute and try again."},
        status_code=429,
        headers={"Retry-After": "60"},
    )
