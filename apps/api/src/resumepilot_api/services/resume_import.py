"""Import conventional uploaded resumes independently of generated draft history.

This parser accepts a deliberately bounded layout: named sections, two-column entry
headers, and explicit bullet lists. Unknown or ambiguous layouts fail as a whole; a
partial parse must never become a supposedly complete restoration.
"""

import asyncio
import io
import re
from dataclasses import dataclass

from pydantic import ValidationError

from resumepilot_api.domain.resume import (
    Achievement,
    Education,
    Experience,
    Header,
    Project,
    Resume,
    SkillGroup,
)
from resumepilot_api.domain.saved_resume import SavedResumeError, from_saved_tex
from resumepilot_api.services.grounding import (
    contains_phrase,
    is_instruction,
    normalized,
)
from resumepilot_api.services.ingestion import storage_path
from resumepilot_api.services.pdf_text import BULLET, HEADINGS, logical_lines


@dataclass
class ImportedResume:
    resume: Resume
    pdf: bytes | None = None


def _columns(line: str) -> list[str]:
    return re.split(r"\s{3,}", line.strip())


def _items(line: str) -> list[str]:
    return [item.strip() for item in re.split(r",\s*(?![^()]*\))", line) if item.strip()]


def from_pdf_layout(text: str, links: list[str] | None = None) -> Resume | None:
    """Parse every entry, or decline the layout. Never guess missing facts."""
    lines = logical_lines(text)
    if not lines or any(is_instruction(line) for line in lines):
        return None
    groups: dict[str, list[str]] = {"header": []}
    section = "header"
    for line in lines:
        heading = line.casefold().rstrip(":")
        if heading in HEADINGS:
            section = {"work experience": "experience", "employment": "experience",
                       "technical projects": "projects", "technical skills": "skills",
                       "awards": "achievements", "relevant coursework": "coursework"}.get(heading, heading)
            groups.setdefault(section, [])
        else:
            groups[section].append(line)
    if not groups["header"] or not any(key != "header" for key in groups):
        return None
    # A contact block must be identifiable; don't turn an arbitrary paragraph into a name.
    header = " ".join(groups["header"])
    if not re.search(r"@|\bLinkedIn\b|\bGitHub\b|\+?\d[\d ()-]{7,}", header, re.IGNORECASE):
        return None
    result = Resume(header=Header(name=groups["header"][0]))
    phone = re.search(r"\+?\d[\d ()-]{7,}\d", header)
    email = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", header)
    result.header.phone = phone.group().strip() if phone else ""
    result.header.email = email.group() if email else ""
    for link in links or []:
        if "linkedin.com/" in link.casefold():
            result.header.linkedin = link
        elif "github.com/" in link.casefold():
            result.header.github = link
        elif link.startswith("mailto:") and not result.header.email:
            result.header.email = link.removeprefix("mailto:")
    try:
        for name, rows in groups.items():
            if name == "header":
                continue
            if name in ("experience", "projects", "education"):
                i = 0
                while i < len(rows):
                    if i + 1 >= len(rows) or BULLET.match(rows[i]) or BULLET.match(rows[i + 1]):
                        return None
                    first, second = _columns(rows[i]), _columns(rows[i + 1])
                    if len(first) > 2 or len(second) > 2:
                        return None
                    # Dates must be explicitly separated from the degree/title; no inference.
                    if len(second) != 2 or not re.search(r"\b(?:19|20)\d{2}\b", second[-1]):
                        return None
                    i += 2
                    bullets = []
                    while i < len(rows) and BULLET.match(rows[i]):
                        bullets.append(BULLET.sub("", rows[i]))
                        i += 1
                    if name == "education":
                        if bullets:
                            return None
                        result.education.append(Education(institution=first[0], location=first[1] if len(first) > 1 else "",
                                                          degree=second[0], dates=second[1]))
                    elif name == "experience":
                        if not bullets:
                            return None
                        result.experience.append(Experience(company=first[0], location=first[1] if len(first) > 1 else "",
                                                            title=second[0], dates=second[1], bullets=bullets))
                    else:
                        # The second row is a project type + explicit year, not a job title.
                        if second[0].casefold() not in {"personal project", "academic project", "project"} or not bullets:
                            return None
                        result.projects.append(Project(name=first[0], tech=_items(first[1]) if len(first) > 1 else [],
                                                       year=second[1], bullets=bullets))
            elif name == "skills":
                for row in rows:
                    label, sep, values = row.partition(":")
                    if not sep or not values.strip():
                        return None
                    result.skills.append(SkillGroup(label=label, items=_items(values)))
            elif name == "achievements":
                for row in rows:
                    if not BULLET.match(row):
                        return None
                    parts = _columns(BULLET.sub("", row))
                    if len(parts) > 2:
                        return None
                    title_parts = re.split(r":(?![^()]*\))", parts[0], maxsplit=1)
                    result.achievements.append(Achievement(title=title_parts[0].strip(), description=title_parts[1].strip() if len(title_parts) > 1 else "",
                                                           date=parts[1] if len(parts) > 1 else ""))
            elif name == "coursework":
                values = " ".join(BULLET.sub("", row) for row in rows)
                result.skills.append(SkillGroup(label="Coursework", items=_items(values)))
        # Validate list/field limits after accumulating entries as well.
        return Resume.model_validate(result.model_dump())
    except ValidationError:
        return None


def attach_pdf_links(resume: Resume, reader) -> None:
    """Associate link annotations with their visible text, not every URL in the PDF.

    Project repositories must never overwrite the candidate's header GitHub URL.
    Geometry is used only to associate a link with an already imported source label.
    """
    for page_index, page in enumerate(reader.pages):
        positions = []

        def collect(text, cm, tm, font, size, positions=positions):
            if text.strip():
                positions.append((text.strip(), cm[0] * tm[4] + cm[2] * tm[5] + cm[4],
                                  cm[1] * tm[4] + cm[3] * tm[5] + cm[5]))

        page.extract_text(visitor_text=collect)
        heading_y = max((y for text, _, y in positions if normalized(text).rstrip(":") in HEADINGS), default=None)
        for reference in page.get("/Annots", []):
            annotation = reference.get_object()
            uri = str(annotation.get("/A", {}).get("/URI", ""))
            rectangle = annotation.get("/Rect")
            if not rectangle or not uri.startswith(("https://", "http://", "mailto:")):
                continue
            x1, y1, x2, y2 = map(float, rectangle)
            label = " ".join(text for text, x, y in positions
                             if min(x1, x2) - 2 <= x <= max(x1, x2) + 2
                             and min(y1, y2) - 2 <= y <= max(y1, y2) + 2)
            compact = "".join(normalized(label).split())
            entries = [entry for entry in [*resume.projects, *resume.experience]
                       if compact and compact == "".join(normalized(getattr(entry, "name", getattr(entry, "company", ""))).split())]
            if len(entries) == 1:
                entries[0].url = uri
            elif page_index == 0 and heading_y is not None and min(y1, y2) > heading_y:
                if label.casefold() == "github" or label.casefold().startswith(("github.com/", "https://github.com/")):
                    resume.header.github = uri
                elif label.casefold() == "linkedin" or "linkedin.com/" in label.casefold():
                    resume.header.linkedin = uri
                elif "@" in label and uri.startswith("mailto:"):
                    resume.header.email = uri.removeprefix("mailto:")


async def import_uploaded_resume(file) -> ImportedResume | None:
    def read():
        data = storage_path(file.user_id, file.content_hash, file.file_type).read_bytes()
        if file.file_type == "tex":
            try:
                return ImportedResume(from_saved_tex(data.decode("utf-8-sig")))
            except (SavedResumeError, ValueError):
                return None
        if file.file_type != "pdf":
            return None
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False) or ""
                         for page in reader.pages)
        resume = from_pdf_layout(text)
        if resume:
            attach_pdf_links(resume, reader)
            resume = Resume.model_validate(resume.model_dump())
        return ImportedResume(resume, data) if resume else None
    return await asyncio.to_thread(read)


def preserve_uploaded_content(base: Resume, generated: Resume) -> Resume:
    """Legacy lossless merge; not used by the role-tailoring builder.

    This intentionally reinstates every original entry and bullet. Fresh JD selection
    must use role_tailoring instead: calling this helper would undo editorial choices.
    Retained for import compatibility; snapshot editing uses resume_edits directly.
    """
    result = generated.model_copy(deep=True)
    result.header = base.header.model_copy(deep=True)
    for section, anchor in (("experience", "company"), ("projects", "name"), ("education", "institution"),
                            ("achievements", "title"), ("skills", "label")):
        originals = getattr(base, section)
        items = list(getattr(result, section))
        merged = []
        for original in originals:
            original_name = getattr(original, anchor)
            matches = [i for i, item in enumerate(items) if normalized(getattr(item, anchor)) == normalized(original_name)]
            if not matches and section in ("experience", "projects", "education"):
                matches = [i for i, item in enumerate(items)
                           if contains_phrase(getattr(item, anchor), original_name)
                           and normalized(original_name).startswith(normalized(getattr(item, anchor)))]
            match = matches[0] if len(matches) == 1 else None
            replacement = original.model_copy(deep=True)
            if match is not None:
                addition = items.pop(match)
                if hasattr(original, "bullets"):
                    replacement.bullets = list(dict.fromkeys([*original.bullets, *addition.bullets]))[:10]
            merged.append(replacement)
        # Source entries have priority over model additions at schema capacity. Never crash
        # or truncate original entries when a model fills every available slot.
        limit = next(meta.max_length for meta in Resume.model_fields[section].metadata if hasattr(meta, "max_length"))
        setattr(result, section, [*merged, *items[:max(0, limit - len(merged))]])
    return Resume.model_validate(result.model_dump())
