import re
from functools import lru_cache
from typing import Any

import httpx
import jwt
from fastapi import HTTPException, status
from jwt.exceptions import PyJWKClientConnectionError, PyJWTError

from resumepilot_api.core.config import settings


def unauthorized() -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )


def clerk_unavailable() -> HTTPException:
    return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Clerk is temporarily unavailable")


@lru_cache(maxsize=1)
def _jwks(issuer: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(f"{issuer}/.well-known/jwks.json", timeout=5)


def verify_clerk_session(token: str) -> dict[str, Any]:
    try:
        header = jwt.get_unverified_header(token)
        if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
            raise unauthorized()
        key = _jwks(settings.clerk_issuer).get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            issuer=settings.clerk_issuer,
            options={"require": ["azp", "exp", "iat", "iss", "nbf", "sid", "sub"]},
            leeway=5,
        )
    except PyJWKClientConnectionError as exc:
        raise clerk_unavailable() from exc
    except PyJWTError as exc:
        raise unauthorized() from exc

    subject = claims["sub"]
    session = claims["sid"]
    origin = claims["azp"]
    if (not isinstance(subject, str) or not re.fullmatch(r"user_[A-Za-z0-9]{1,123}", subject)
            or not isinstance(session, str) or not re.fullmatch(r"sess_[A-Za-z0-9]+", session)
            or not isinstance(origin, str) or origin not in settings.clerk_origins
            or claims.get("sts", "active") != "active" or claims.get("act") is not None):
        raise unauthorized()
    return claims


async def clerk_user_request(method: str, user_id: str) -> bool:
    """Read or delete an identity through the selected instance's Backend API."""
    try:
        async with httpx.AsyncClient(
            base_url="https://api.clerk.com/v1",
            headers={"Authorization": f"Bearer {settings.clerk_secret_key}"},
            timeout=8,
        ) as client:
            response = await client.request(method, "users/" + user_id)
        if response.status_code == 404:
            return False
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise clerk_unavailable() from exc
    return True
