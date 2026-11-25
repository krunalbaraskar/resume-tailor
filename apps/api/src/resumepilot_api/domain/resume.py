"""The structured resume the model must produce.

The model never writes LaTeX. It fills in this shape; our code turns it into LaTeX.
That makes the output predictable, escapable and checkable.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Bullet = Annotated[str, Field(max_length=1000)]
Skill = Annotated[str, Field(max_length=120)]


class ResumeModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Header(ResumeModel):
    name: str = Field(default="", max_length=120)
    phone: str = Field(default="", max_length=40)
    email: str = Field(default="", max_length=200)
    linkedin: str = Field(default="", max_length=300)
    github: str = Field(default="", max_length=300)


class Education(ResumeModel):
    institution: str = Field(max_length=200)
    location: str = Field(default="", max_length=120)
    degree: str = Field(default="", max_length=200)
    dates: str = Field(default="", max_length=60)


class Experience(ResumeModel):
    company: str = Field(max_length=200)
    url: str = Field(default="", max_length=300)
    location: str = Field(default="", max_length=120)
    title: str = Field(default="", max_length=200)
    dates: str = Field(default="", max_length=60)
    bullets: list[Bullet] = Field(default_factory=list, max_length=10)


class Project(ResumeModel):
    name: str = Field(max_length=200)
    url: str = Field(default="", max_length=300)
    tech: list[Skill] = Field(default_factory=list, max_length=25)
    year: str = Field(default="", max_length=30)
    bullets: list[Bullet] = Field(default_factory=list, max_length=10)


class SkillGroup(ResumeModel):
    label: str = Field(max_length=60)  # e.g. "Languages"
    items: list[Skill] = Field(default_factory=list, max_length=40)


class Achievement(ResumeModel):
    title: str = Field(max_length=200)
    description: str = Field(default="", max_length=400)
    date: str = Field(default="", max_length=40)


class Resume(ResumeModel):
    header: Header = Field(default_factory=Header)
    education: list[Education] = Field(default_factory=list, max_length=8)
    experience: list[Experience] = Field(default_factory=list, max_length=12)
    projects: list[Project] = Field(default_factory=list, max_length=12)
    skills: list[SkillGroup] = Field(default_factory=list, max_length=10)
    achievements: list[Achievement] = Field(default_factory=list, max_length=12)
    # The candidate's documented skills that the JD asks for. Computed by code (never by the
    # model); the renderer lists them first and sets them in bold.
    emphasis: list[Skill] = Field(default_factory=list, max_length=20)
