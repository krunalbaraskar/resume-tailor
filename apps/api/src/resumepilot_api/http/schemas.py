"""Request/response shapes. Pydantic validates incoming data and filters outgoing data."""

import uuid

from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class UserOut(BaseModel):
    id: uuid.UUID
    email: EmailStr

    model_config = {"from_attributes": True}  # build from the ORM object


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
