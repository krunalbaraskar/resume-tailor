import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from resumepilot_api.adapters.orm import ResumeSession, User
from resumepilot_api.core.clerk import (
    clerk_user_request,
    unauthorized,
    verify_clerk_session,
)
from resumepilot_api.core.config import settings
from resumepilot_api.core.db import get_db
from resumepilot_api.core.security import decode_access_token

bearer_scheme = HTTPBearer(auto_error=False)

DbDep = Annotated[AsyncSession, Depends(get_db)]
BearerToken = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)]


async def current_user(request: Request, token: BearerToken, db: DbDep) -> User:
    """Add `user: CurrentUser` to any route to require login."""
    if token is None:
        raise unauthorized()
    if settings.auth_provider == "clerk":
        claims = await run_in_threadpool(verify_clerk_session, token.credentials)
        user = await _clerk_account(db, claims["sub"])
    else:
        user_id = decode_access_token(token.credentials)
        user = await db.get(User, user_id) if user_id else None
        if user is None or user.clerk_user_id is not None:
            raise unauthorized()
    request.state.authenticated_user_id = user.id
    return user


async def _clerk_account(db: AsyncSession, clerk_user_id: str) -> User:
    query = select(User).where(User.clerk_user_id == clerk_user_id)
    user = await db.scalar(query)
    if user is not None:
        return user

    # Validate new identities upstream so a still-unexpired token cannot bring back a deleted account.
    if not await clerk_user_request("GET", clerk_user_id):
        raise unauthorized()
    await db.execute(
        insert(User).values(clerk_user_id=clerk_user_id)
        .on_conflict_do_nothing(index_elements=[User.clerk_user_id])
    )
    user = (await db.execute(query)).scalar_one()
    await db.commit()
    return user


CurrentUser = Annotated[User, Depends(current_user)]


async def get_owned_session(
    db: AsyncSession, user: User, session_id: uuid.UUID
) -> ResumeSession:
    """Load a session only if it belongs to `user`.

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


async def owned_session(
    session_id: uuid.UUID, user: CurrentUser, db: DbDep
) -> ResumeSession:
    """Dependency form: session_id comes from the URL path or query string."""
    return await get_owned_session(db, user, session_id)


OwnedSession = Annotated[ResumeSession, Depends(owned_session)]
