"""Request/response shapes. Pydantic validates incoming data and filters outgoing data."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, computed_field


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class DeleteAccountRequest(BaseModel):
    password: str = Field(min_length=1, max_length=128)  # re-confirmed: a stolen token alone can't delete


class UserOut(BaseModel):
    id: uuid.UUID
    email: EmailStr | None

    model_config = {"from_attributes": True}  # build from the ORM object


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


MAX_JD_CHARS = 20_000


class SessionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class SessionUpdate(BaseModel):
    """PATCH body: only fields the client actually sends are changed."""

    name: str | None = Field(default=None, min_length=1, max_length=200)
    jd_text: str | None = Field(default=None, max_length=MAX_JD_CHARS)


class SessionOut(BaseModel):
    id: uuid.UUID
    name: str
    jd_text: str | None
    created_at: datetime

    model_config = {"from_attributes": True}

    @computed_field  # type: ignore[prop-decorator]
    @property
    def jd_title(self) -> str | None:
        """First non-empty line of the JD, for the dashboard list."""
        for line in (self.jd_text or "").splitlines():
            if line.strip():
                return line.strip()[:120]
        return None


class FileOut(BaseModel):
    id: uuid.UUID
    session_id: uuid.UUID
    filename: str
    file_type: str
    kind: str  # context | base
    status: str  # pending | ready | failed
    size_bytes: int
    error: str | None  # why it failed, when status == "failed"
    created_at: datetime

    model_config = {"from_attributes": True}


class OutputOut(BaseModel):
    usable: bool = True
    quality_issue: str | None = None
    id: uuid.UUID
    session_id: uuid.UUID
    version: int
    has_pdf: bool
    warnings: list[str]
    created_at: datetime

    @classmethod
    def from_row(cls, o) -> "OutputOut":
        from resumepilot_api.domain.saved_resume import output_resume
        from resumepilot_api.services.draft_quality import incomplete_reason
        try:
            issue = incomplete_reason(output_resume(o))
        except ValueError:
            issue = "This saved version could not be safely read. Restore a complete version."
        return cls(
            usable=issue is None, quality_issue=issue,
            id=o.id, session_id=o.session_id, version=o.version, has_pdf=o.pdf is not None,
            warnings=o.warnings or [], created_at=o.created_at,
        )


MAX_MESSAGE_CHARS =20_000  # hard transport limit; the guard enforces the real 4,000 limit


class MessageIn(BaseModel):
    session_id: uuid.UUID
    base_output_id: uuid.UUID | None = None
    content: str = Field(max_length=MAX_MESSAGE_CHARS)
    # Which model should answer: auto = the API with the local model as a fallback.
    # Left out = the server's default (LLM_MODE).
    llm: Literal["auto", "api", "local"] | None = None


class MessageOut(BaseModel):
    id: uuid.UUID
    role: str  # user | assistant
    content: str
    task_type: str | None  # tailor | gap | prep | qa | refused
    created_at: datetime

    model_config = {"from_attributes": True}
