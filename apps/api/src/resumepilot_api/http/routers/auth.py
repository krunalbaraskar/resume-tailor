import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from resumepilot_api.adapters.orm import User
from resumepilot_api.core.clerk import (
    clerk_user_request,
    unauthorized,
    verify_clerk_session,
)
from resumepilot_api.core.config import settings
from resumepilot_api.core.ratelimit import limiter
from resumepilot_api.core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from resumepilot_api.http.dependencies import BearerToken, CurrentUser, DbDep
from resumepilot_api.http.schemas import (
    DeleteAccountRequest,
    RegisterRequest,
    TokenOut,
    UserOut,
)
from resumepilot_api.services.ingestion import remove_user_storage

log = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


def require_legacy_auth() -> None:
    if settings.auth_provider != "legacy":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Local sign-in is disabled")


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED,
             dependencies=[Depends(require_legacy_auth)])
@limiter.limit(settings.rate_limit_auth)
async def register(request: Request, body: RegisterRequest, db: DbDep) -> User:
    email = body.email.lower()
    user = User(email=email, hashed_password=hash_password(body.password))
    db.add(user)
    try:
        await db.commit()
    except IntegrityError:  # unique email constraint
        await db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered")
    return user


@router.post("/login", response_model=TokenOut, dependencies=[Depends(require_legacy_auth)])
@limiter.limit(settings.rate_limit_auth)
async def login(
    request: Request, form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DbDep
) -> TokenOut:
    # OAuth2 form field is called "username"; we use it for the email.
    result = await db.execute(select(User).where(User.email == form.username.lower()))
    user = result.scalar_one_or_none()
    # Same error for "no such user" and "wrong password" so emails can't be probed.
    if user is None or not user.hashed_password or not verify_password(form.password, user.hashed_password):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return TokenOut(access_token=create_access_token(user.id))


@router.get("/me", response_model=UserOut)
async def me(user: CurrentUser) -> User:
    return user


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
@limiter.limit(settings.rate_limit_auth)
async def delete_account(
    request: Request, user: CurrentUser, db: DbDep, token: BearerToken, body: DeleteAccountRequest | None = None
) -> Response:
    """Delete the account and everything in it: sessions, messages, versions and uploads.

    Database rows go by ON DELETE CASCADE; the uploaded files on disk are removed explicitly
    afterwards. Tokens stop working at once (every request re-loads the user).
    """
    if user.clerk_user_id is not None:
        if token is None:
            raise unauthorized()
        claims = await run_in_threadpool(verify_clerk_session, token.credentials)
        ages = claims.get("fva")
        if (not isinstance(ages, list) or len(ages) != 2 or any(type(age) is not int for age in ages)
                or not 0 <= ages[0] < 10 or (ages[1] != -1 and not 0 <= ages[1] < 10)):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Recent Clerk verification is required")
        await clerk_user_request("DELETE", user.clerk_user_id)
    elif body is None or not user.hashed_password or not verify_password(body.password, user.hashed_password):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Incorrect password")
    user_id = user.id
    await db.delete(user)
    await db.commit()
    try:
        await remove_user_storage(user_id)
    except OSError:
        # The account is gone and its files are unreachable; the purge script removes leftovers.
        log.exception("Account %s deleted but its upload folder could not be removed", user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
