"""The structured resume the model must produce.

The model never writes LaTeX. It fills in this shape; our code turns it into LaTeX.
That makes the output predictable, escapable and checkable.
"""

from pydantic import BaseModel, Field


class Header(BaseModel):
    name: str = Field(default="", max_length=120)
    phone: str = Field(default="", max_length=40)
    email: str = Field(default="", max_length=200)
    linkedin: str = Field(default="", max_length=300)
    github: str = Field(default="", max_length=300)


class Education(BaseModel):
    institution: str = Field(max_length=200)
    location: str = Field(default="", max_length=120)
    degree: str = Field(default="", max_length=200)
    dates: str = Field(default="", max_length=60)


class Experience(BaseModel):
    company: str = Field(max_length=200)
    url: str = Field(default="", max_length=300)
    location: str = Field(default="", max_length=120)
    title: str = Field(default="", max_length=200)
    dates: str = Field(default="", max_length=60)
    bullets: list[str] = Field(default_factory=list, max_length=6)


class Project(BaseModel):
    name: str = Field(max_length=200)
    url: str = Field(default="", max_length=300)
    tech: list[str] = Field(default_factory=list, max_length=15)
    year: str = Field(default="", max_length=30)
    bullets: list[str] = Field(default_factory=list, max_length=6)


class SkillGroup(BaseModel):
    label: str = Field(max_length=60)  # e.g. "Languages"
    items: list[str] = Field(default_factory=list, max_length=30)


class Achievement(BaseModel):
    title: str = Field(max_length=200)
    description: str = Field(default="", max_length=400)
    date: str = Field(default="", max_length=40)


class Resume(BaseModel):
    header: Header = Field(default_factory=Header)
    education: list[Education] = Field(default_factory=list, max_length=6)
    experience: list[Experience] = Field(default_factory=list, max_length=8)
    projects: list[Project] = Field(default_factory=list, max_length=8)
    skills: list[SkillGroup] = Field(default_factory=list, max_length=8)
    achievements: list[Achievement] = Field(default_factory=list, max_length=8)
