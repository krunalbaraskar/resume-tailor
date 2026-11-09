from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession

from resumepilot_api.adapters.orm import User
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
