from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from resumepilot_api.adapters.orm import User
from resumepilot_api.core.config import settings
from resumepilot_api.core.ratelimit import limiter
from resumepilot_api.core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from resumepilot_api.http.dependencies import CurrentUser, DbDep
from resumepilot_api.http.schemas import RegisterRequest, TokenOut, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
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


@router.post("/login", response_model=TokenOut)
@limiter.limit(settings.rate_limit_auth)
async def login(
    request: Request, form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DbDep
) -> TokenOut:
    # OAuth2 form field is called "username"; we use it for the email.
    result = await db.execute(select(User).where(User.email == form.username.lower()))
    user = result.scalar_one_or_none()
    # Same error for "no such user" and "wrong password" so emails can't be probed.
    if user is None or not verify_password(form.password, user.hashed_password):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return TokenOut(access_token=create_access_token(user.id))


@router.get("/me", response_model=UserOut)
async def me(user: CurrentUser) -> User:
    return user
