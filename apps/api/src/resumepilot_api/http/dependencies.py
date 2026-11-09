import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from resumepilot_api.adapters.orm import ResumeSession, User
from resumepilot_api.core.db import get_db
from resumepilot_api.core.security import decode_access_token

# Tells FastAPI (and the /docs "Authorize" button) where to get a token.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

DbDep = Annotated[AsyncSession, Depends(get_db)]


async def current_user(
    token: Annotated[str, Depends(oauth2_scheme)], db: DbDep
) -> User:
    """Add `user: CurrentUser` to any route to require login."""
    user_id = decode_access_token(token)
    user = await db.get(User, user_id) if user_id else None
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


CurrentUser = Annotated[User, Depends(current_user)]


async def owned_session(
    session_id: uuid.UUID, user: CurrentUser, db: DbDep
) -> ResumeSession:
    """Load a session only if it belongs to the logged-in user.

    Returns 404 (not 403) for someone else's session, so its existence isn't leaked.
    """
    result = await db.execute(
        select(ResumeSession).where(
            ResumeSession.id == session_id, ResumeSession.user_id == user.id
        )
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")
    return session


OwnedSession = Annotated[ResumeSession, Depends(owned_session)]
