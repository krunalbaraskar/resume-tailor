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
    grade: str = Field(default="", max_length=60)  # "CPI: 8.53"; set in bold after the degree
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


class ExtraItem(ResumeModel):
    """One line of a section the candidate adds themselves (Certifications, Languages, ...)."""
    title: str = Field(max_length=200)
    detail: str = Field(default="", max_length=400)
    date: str = Field(default="", max_length=40)


class ExtraSection(ResumeModel):
    title: str = Field(min_length=1, max_length=60)
    items: list[ExtraItem] = Field(default_factory=list, max_length=12)


# Sections every resume can have, in their default order. A custom section's key is "x:<title>".
SECTION_KEYS = ("summary", "education", "experience", "projects", "skills", "achievements")
DEFAULT_TITLES = {"summary": "Summary", "education": "Education", "experience": "Work Experience",
                  "projects": "Projects", "skills": "Skills", "achievements": "Achievements"}


def extra_key(section: "ExtraSection | str") -> str:
    title = section if isinstance(section, str) else section.title
    return "x:" + " ".join(title.split()).casefold()


class Layout(ResumeModel):
    """How the document is typeset. Never content: changing it cannot add or drop a fact."""
    compact: bool = False  # 10pt body, used when a page limit needs it
    scale: int = Field(default=100, ge=100, le=120)  # text size in percent of the template's
    tall: bool = False  # text runs down to a small bottom margin instead of the template's
    spacing: int = Field(default=0, ge=0, le=8)  # extra points between sections and bullets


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
    # Kept with the content so a later edit doesn't undo a text size the user asked for.
    layout: Layout = Field(default_factory=Layout)
    # What the candidate shapes in chat: a short summary, sections of their own, the order of the
    # sections and their headings. All empty by default, which renders exactly as before.
    summary: str = Field(default="", max_length=700)
    extra_sections: list[ExtraSection] = Field(default_factory=list, max_length=6)
    section_order: list[Annotated[str, Field(max_length=70)]] = Field(default_factory=list, max_length=16)
    section_titles: dict[Annotated[str, Field(max_length=20)], Annotated[str, Field(min_length=1, max_length=60)]] = Field(
        default_factory=dict, max_length=6)
    # Skill groups whose order the candidate set: shown as listed, not with job keywords first.
    ordered_skill_groups: list[Annotated[str, Field(max_length=60)]] = Field(default_factory=list, max_length=10)
