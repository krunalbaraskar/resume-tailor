"""What the assistant decided to do, as plain data the rest of the app acts on."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EditGoal(BaseModel):
    """A change to the resume: what it is about and which material it needs."""
    model_config = ConfigDict(extra="ignore")
    understanding: str = Field(default="", max_length=600)
    about: Literal["content", "layout", "both"]
    text_size: Literal["unchanged", "larger", "smaller"] = "unchanged"
    fill_page: bool = False
    entries: list[str] = Field(default_factory=list, max_length=40)
    as_uploaded: bool = False  # wants the uploaded resume's own wording
    claim: bool = False  # the request also dictated a fact the files don't show
    additions: Literal["none", "some", "all"] = "some"  # lines, entries or skills to add


class RemovalTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    section: Literal["projects", "experience", "education", "skills", "achievements"]
    reference: str = Field(min_length=1, max_length=300)
    selector: Literal["name", "ordinal", "all", "context"] = "name"
    position: int | None = Field(default=None, ge=1, le=40)
    context_reference: str | None = Field(default=None, max_length=300)


class RequestIntent(BaseModel):
    """The assistant's decision plus fields filled in later by code (resolved deletion targets)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    task: Literal["tailor", "gap", "prep", "qa"]
    # "restructure": headings, order, entry details, skill groups, a summary, sections of their
    # own and facts they state (services/resume_operations.py); "rewrite": bullet lines.
    edit: Literal["none", "fit", "remove", "rewrite", "rebuild", "restore", "restructure"] = "none"
    target_pages: int | None = Field(default=None, ge=1, le=3)
    remove_ids: list[str] = Field(default_factory=list, max_length=40)
    remove_scope: Literal["one", "many", "section"] = "one"
    remove_targets: list[RemovalTarget] = Field(default_factory=list, max_length=40)
    restore_version: int | None = Field(default=None, ge=1)
    restore_source: Literal["saved", "upload"] = "saved"
    goal: EditGoal | None = None  # for edit="rewrite"
