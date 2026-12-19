"""The last pass over a new resume before it is typeset: consistent, tidy, ready to send.

Everything here is presentation. The facts were selected from the candidate's files and their
rewording was checked before this step, and nothing below can add one. What it fixes are the
small things that make a correct resume look careless, each seen on a real build: half the
bullets ending in a full stop, "remote" and "present" copied in lowercase from notes, the same
skill listed twice (once with a course code), two groups that mean the same thing.

`review` is the other half: what the candidate should look at before sending, read from the
finished resume and from the text an employer's system will extract from the PDF.
"""

import io
import re

from resumepilot_api.domain.resume import Resume, SkillGroup

_COURSE_CODE = re.compile(r"\s*\(\s*[A-Z]{2,4}[\s-]?\d{3,4}[A-Z]?\s*\)")
_MULTI_SENTENCE = re.compile(r"[a-z0-9)%][.!?]\s+[A-Z]")
_LOWER_DATE_WORD = re.compile(
    r"\b(?:present|current|ongoing|jan|feb|mar|apr|may|jun|jul|aug|sept?|oct|nov|dec|january|february|march|"
    r"april|june|july|august|september|october|november|december)\b")
_PLACEHOLDER = re.compile(r"\[(?:confirm|todo|tbd|insert|your|x+)\b[^\]]*\]|\b(?:TODO|TBD|XX+%?)\b|lorem ipsum",
                          re.IGNORECASE)
# Labels that mean the same line of a skills section. The first one used names the line.
_LABEL_FAMILIES = (
    ("languages", re.compile(r"\blanguages?\b")),
    ("backend", re.compile(r"\bback[ -]?end\b|\bapis?\b")),
    ("frontend", re.compile(r"\bfront[ -]?end\b")),
    ("databases", re.compile(r"\bdatabases?\b")),
    ("cloud", re.compile(r"\bcloud\b|\bdevops\b")),
    ("tools", re.compile(r"\btools?\b")),
    ("ml", re.compile(r"\bml\b|\bmachine learning\b|\bdata science\b")),
    ("cs", re.compile(r"\bfundamentals\b|\bcoursework\b|\bcomputer science\b")),
)


def label_key(label: str) -> str:
    """"Backend Development" and "Backend & APIs" are one line of a skills section, not two."""
    low = " ".join(label.casefold().split())
    return next((name for name, pattern in _LABEL_FAMILIES if pattern.search(low)), low)


def skill_key(name: str) -> str:
    """"Data Structures & Algorithms" == "Data Structures and Algorithms (CS1202)": one skill."""
    name = re.sub(r"\s*\([^)]*\)", "", name.casefold()).replace("&", " and ")
    return " ".join(name.split())


def tidy_skills(groups: list[SkillGroup]) -> list[SkillGroup]:
    """One line per kind of skill, each skill once, no course codes, one-item lines last."""
    merged: dict[str, SkillGroup] = {}
    seen: set[str] = set()
    for group in groups:
        items = []
        for item in group.items:
            name = _COURSE_CODE.sub("", item).strip()
            if name and skill_key(name) not in seen:
                seen.add(skill_key(name))
                items.append(name)
        if not items:
            continue
        line = merged.setdefault(label_key(group.label), SkillGroup(label=group.label, items=[]))
        line.items = [*line.items, *items][:40]
    return sorted(merged.values(), key=lambda group: len(group.items) == 1)


def _case(value: str) -> str:
    """"remote" -> "Remote", "may 2026 - present" -> "May 2026 - Present"."""
    value = _LOWER_DATE_WORD.sub(lambda match: match[0].capitalize(), value)
    return value[:1].upper() + value[1:] if value.islower() else value


def _end_alike(resume: Resume) -> None:
    """Every bullet ends the way most of the candidate's do. When any of them holds two
    sentences they all get a full stop: the last sentence would look cut off without one."""
    entries = [*resume.experience, *resume.projects]
    bullets = [bullet.strip() for entry in entries for bullet in entry.bullets]
    stop = (any(_MULTI_SENTENCE.search(bullet) for bullet in bullets)
            or sum(bullet.endswith(".") for bullet in bullets) * 2 > len(bullets))
    for entry in entries:
        bullets = [bullet.strip() for bullet in entry.bullets]
        entry.bullets = [bullet if bullet.endswith(("!", "?", "…"))
                         else bullet.rstrip(" .;,") + ("." if stop else "") for bullet in bullets]


def introduces(project: str, bullet: str) -> bool:
    """Does this bullet say what the project IS ("Built Resume Tailor, an application that ...")?"""
    name = re.split(r"\s+[–—-]\s+|:", project)[0].strip()
    return len(name) >= 4 and bool(
        re.match(rf"(?:\w+ed|built|wrote|made)\s+(?:the\s+)?{re.escape(name)}\b", bullet.strip(), re.IGNORECASE))


def polish(resume: Resume) -> Resume:
    result = resume.model_copy(deep=True)
    for entry in result.experience:
        entry.location, entry.dates = _case(entry.location), _case(entry.dates)
    for school in result.education:
        school.location, school.dates = _case(school.location), _case(school.dates)
        school.degree = re.sub(r"\s*;\s*(?=\S)", "; ", school.degree)  # a PDF loses the space after it
    for project in result.projects:
        project.year = _case(project.year)
    result.skills = tidy_skills(result.skills)
    _end_alike(result)
    return Resume.model_validate(result.model_dump())


def missing_contact(resume: Resume) -> list[str]:
    """What an employer needs to reply at all. The profile form requires the same two."""
    return [label for label, value in (("name", resume.header.name), ("email address", resume.header.email))
            if not value.strip()]


def pdf_text(pdf: bytes | None) -> str:
    """The text an applicant tracking system reads out of the PDF; "" when it can't be read."""
    from pypdf import PdfReader

    if not pdf:
        return ""
    try:
        return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)
    except Exception:  # noqa: BLE001 - a review hint must never break a build
        return ""


def review(resume: Resume, pdf: bytes | None = None) -> list[str]:
    """Notes for the candidate: only things worth fixing before this resume is sent."""
    notes = []
    for entry in resume.experience:
        if not entry.dates.strip():
            notes.append(f"{entry.company} has no dates. Employers expect them: tell me the start and end month.")
    for entry in [*resume.experience, *resume.projects]:
        for bullet in entry.bullets:
            if found := _PLACEHOLDER.search(bullet):
                notes.append(f"A line still has a placeholder to fill in ({found[0]}): {bullet[:90]}")
    extracted = "".join(pdf_text(pdf).split()).casefold()
    if extracted:
        for label, value in (("name", resume.header.name), ("email address", resume.header.email)):
            if value.strip() and "".join(value.split()).casefold() not in extracted:
                notes.append(f"An application system may misread your {label} in this PDF, because of the template's "
                             "font. Check it after uploading, or build with the default template.")
    return notes
