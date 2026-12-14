"""The candidate's profile: the details every resume needs, entered once at sign-up.

Name and email are required; everything else is optional. Whatever is filled in here is what
the resume's header and Education section show, so a session without an uploaded resume still
gets a complete header. A field left empty is simply left out of the PDF (see latex_render).
"""

import re

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from resumepilot_api.domain.resume import Education, Header, Resume

_SCHEME = re.compile(r"^https?://", re.IGNORECASE)
_HOST_PATH = re.compile(r"^[a-z0-9.-]+\.[a-z]{2,}(?:/\S*)?$", re.IGNORECASE)


def _text(value: str) -> str:
    return " ".join(value.split())


def normalise_link(value: str, site: str) -> str:
    """"linkedin.com/in/ada" and "https://www.linkedin.com/in/ada/" both become a full https link."""
    value = value.strip()
    if not value:
        return ""
    bare = _SCHEME.sub("", value)
    if " " in bare or not _HOST_PATH.match(bare) or site not in bare.casefold():
        raise ValueError(f"Enter your {site} link, for example {site}/your-name")
    return value if _SCHEME.match(value) else f"https://{bare}"


class ProfileEducation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    institution: str = Field(min_length=1, max_length=200)
    location: str = Field(default="", max_length=120)
    degree: str = Field(default="", max_length=200)
    grade: str = Field(default="", max_length=60)  # "CPI: 8.53", "85.8%"
    dates: str = Field(default="", max_length=60)  # "Aug 2023 – May 2027"

    @field_validator("location", "degree", "grade", "dates")
    @classmethod
    def _tidy(cls, value: str) -> str:
        return _text(value)

    @field_validator("institution")
    @classmethod
    def _named(cls, value: str) -> str:
        value = _text(value)
        if not value:
            raise ValueError("Enter the school or university name")
        return value


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    email: EmailStr = Field(max_length=200)
    phone: str = Field(default="", max_length=40)
    linkedin: str = Field(default="", max_length=300)
    github: str = Field(default="", max_length=300)
    education: list[ProfileEducation] = Field(default_factory=list, max_length=8)

    @field_validator("phone")
    @classmethod
    def _tidy(cls, value: str) -> str:
        return _text(value)

    @field_validator("name")
    @classmethod
    def _named(cls, value: str) -> str:
        value = _text(value)
        if not value:
            raise ValueError("Enter your name")
        return value

    @field_validator("linkedin")
    @classmethod
    def _linkedin(cls, value: str) -> str:
        return normalise_link(value, "linkedin.com")

    @field_validator("github")
    @classmethod
    def _github(cls, value: str) -> str:
        return normalise_link(value, "github.com")


def apply_profile(resume: Resume, profile: Profile | None) -> Resume:
    """The profile's details replace the header and Education section the files gave.

    Header fields are taken one by one: an empty profile field keeps what the uploaded resume
    says. Education is taken as a whole when the profile lists any, since the profile is where
    the candidate keeps it up to date; otherwise the uploaded resume's education stays.
    """
    if profile is None:
        return resume
    result = resume.model_copy(deep=True)
    current = result.header
    result.header = Header(
        name=profile.name or current.name,
        email=str(profile.email) or current.email,
        phone=profile.phone or current.phone,
        linkedin=profile.linkedin or current.linkedin,
        github=profile.github or current.github,
    )
    if profile.education:
        result.education = [Education(**item.model_dump()) for item in profile.education]
    return result
