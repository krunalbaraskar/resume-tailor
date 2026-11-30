"""Import conventional uploaded resumes independently of generated draft history.

The parser understands a bounded layout: named sections, one- or two-row entry headers
with explicit dates, and explicit bullet lists. Each entry is parsed on its own:

- `parse_pdf_resume` keeps every entry it can place and returns the raw text of the ones it
  can't (`leftover`), which the verified copy-only extractor reads next. A single odd line
  must never discard the candidate's name, education and every other entry.
- `from_pdf_layout` is the strict view: a resume only when EVERYTHING was placed. Restoring
  or editing "the uploaded original" uses it, because a partial parse must never become a
  supposedly complete restoration.
"""

import asyncio
import io
import logging
import re
from dataclasses import dataclass

from pydantic import ValidationError

from resumepilot_api.domain.latex_render import without_layout
from resumepilot_api.domain.latex_text import tex_layout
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
from resumepilot_api.services.pdf_text import (
    BULLET,
    HEADINGS,
    heading_section,
    logical_lines,
)

log = logging.getLogger(__name__)

@dataclass
class ImportedResume:
    resume: Resume
    pdf: bytes | None = None
    # False when some entries could not be placed: fine as build material (the leftover text
    # goes to the verified extractor), never as an "unchanged original" to restore or edit.
    complete: bool = True
    leftover: str = ""


@dataclass
class PdfParse:
    resume: Resume
    complete: bool
    leftover: str
    problems: list[str]


_DATE = r"(?:(?:[A-Z][a-z]{2,8}\.?\s+)?(?:19|20)\d{2}|Present|Current|Ongoing|Now)"
_DATES = re.compile(rf"(?:{_DATE})(?:\s*[–—-]\s*(?:{_DATE}))?", re.IGNORECASE)
_TRAILING_DATES = re.compile(rf"\s{{2,}}({_DATES.pattern})\s*$", re.IGNORECASE)
_ROLE_WORDS = re.compile(
    r"\b(?:intern(?:ship)?|engineer|developer|programmer|assistant|analyst|scientist|manager|lead|"
    r"researcher|consultant|associate|fellow|designer|architect|specialist|officer|director|head|"
    r"volunteer|tutor|teaching|president|coordinator|founder|co-founder|trainee|apprentice|"
    r"administrator|technician|sde|swe|cto|ceo)\b", re.IGNORECASE)
_INSTITUTION_WORDS = re.compile(
    r"\b(?:university|institute|college|school|academy|polytechnic|iit|nit|iiit|bits|mit|"
    r"universit[äé]t?|hochschule|école|campus)\b", re.IGNORECASE)
_NOT_A_NAME = re.compile(
    r"\b(?:resume|résumé|curriculum|vitae|cv|summary|profile|objective|contact|work|experience|"
    r"education|skills|projects|of|and|the|for|in|at|page|email|phone|address)\b", re.IGNORECASE)
_PROJECT_KINDS = {"personal project", "academic project", "project", "course project", "team project",
                  "hackathon project", "research project", "open source", "open-source project"}


def _columns(line: str) -> list[str]:
    return re.split(r"\s{3,}", line.strip())


def _items(line: str) -> list[str]:
    return [item.strip() for item in re.split(r",\s*(?![^()]*\))", line) if item.strip()]


def _clean_glyphs(text: str) -> str:
    """PDF glyph artifacts that are not facts: a LaTeX `\\textasciitilde` extracts as U+02DC,
    and a currency sign is often separated from its amount ("˜$  828K" -> "~$828K")."""
    text = text.replace("˜", "~").replace(" ", " ")
    return re.sub(r"([$€£₹])\s+(?=\d)", r"\1", text)


def _is_dates(value: str) -> bool:
    return bool(_DATES.fullmatch(value.strip())) and bool(re.search(r"(?:19|20)\d{2}", value))


def _split_trailing_dates(value: str) -> tuple[str, str]:
    """'Python, Docker  2025' -> ('Python, Docker', '2025'). Only an explicitly spaced date."""
    match = _TRAILING_DATES.search(value)
    if match and re.search(r"(?:19|20)\d{2}", match[1]):
        return value[: match.start()].strip(), match[1].strip()
    return value.strip(), ""


def _entry_header(rows: list[str], i: int, section: str):
    """Recognise one entry header at rows[i]. Returns (fields, rows consumed) or None.

    Two-row form:  Name    Location|Stack  /  Title|Degree|Project kind    Dates
    One-row form (projects): Name | Stack    Year   or   Name    Stack    Year
    """
    if i >= len(rows) or BULLET.match(rows[i]):
        return None
    first = _columns(rows[i])
    second = _columns(rows[i + 1]) if i + 1 < len(rows) and not BULLET.match(rows[i + 1]) else None
    if second and len(first) <= 2 and len(second) == 2 and _is_dates(second[1]):
        return {"name": first[0], "aside": first[1] if len(first) > 1 else "", "role": second[0],
                "dates": second[1]}, 2
    if (second and len(first) == 2 and _is_dates(first[1]) and len(second) <= 2
            and not _is_dates(second[-1]) and section in ("experience", "education")):
        # Jake's original order: "Title  Dates" over "Company  Location" (or Institution over
        # Degree). Which row is which is decided only by recognisable words, never guessed:
        # an ambiguous pair is left to the verified extractor.
        top, bottom, aside = first[0], second[0], second[1] if len(second) > 1 else ""
        kind = _ROLE_WORDS if section == "experience" else _INSTITUTION_WORDS
        top_hit, bottom_hit = bool(kind.search(top)), bool(kind.search(bottom))
        if top_hit == bottom_hit:
            return None
        if section == "experience":
            name, role = (bottom, top) if top_hit else (top, bottom)
        else:
            name, role = (top, bottom) if top_hit else (bottom, top)
        return {"name": name, "aside": aside, "role": role, "dates": first[1]}, 2
    if section == "projects":
        line = rows[i].strip()
        name, _, stack = line.partition(" | ") if " | " in line else (first[0], "", "   ".join(first[1:]))
        stack, year = _split_trailing_dates(stack)
        if not year and _is_dates(stack):
            stack, year = "", stack
        stack = stack.strip(" |")
        if name.strip() and (year or stack) and len(_columns(name)) == 1:
            return {"name": name.strip(), "aside": stack, "role": "", "dates": year}, 1
    return None


def _header(rows: list[str], links: list[str] | None, strict: bool = True) -> Header | None:
    """Name + contacts from the lines above the first section. None if not identifiable.

    `strict=False` (LaTeX, whose sections are explicit): a missing contact line or name gives
    an emptier header instead of rejecting the whole resume; the name rules still apply.
    """
    if not rows:
        return None if strict else Header()
    joined = " ".join(rows)
    # A contact block must be identifiable; don't turn an arbitrary paragraph into a name.
    if strict and not re.search(r"@|\bLinkedIn\b|\bGitHub\b|\+?\d[\d ()-]{7,}", joined, re.IGNORECASE):
        return None
    name = _columns(rows[0])[0].strip()
    if len(name) > 80 or not re.fullmatch(r"[^\W\d_]+(?:[ .'’-]+[^\W\d_]+){0,5}\.?", name) or _NOT_A_NAME.search(name):
        if strict:
            return None
        name = ""
    header = Header(name=name)

    def split(row: str) -> list[str]:
        # With explicit separators, wide gaps inside one field are layout noise, not columns.
        pieces = re.split(r"\s+[|•·◦]\s+", row) if re.search(r"\s[|•·◦]\s", row) else _columns(row)
        return [piece.strip() for piece in pieces if piece.strip()]

    parts = [part for row in rows[1:] for part in split(row)]
    if len(rows) == 1:
        parts = split(rows[0])[1:]
    for part in parts:
        if "@" in part and not header.email:
            # Layout extraction can split an address around an underscore ("ada     99@x.org").
            email = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", re.sub(r"\s+", "", part))
            header.email = email.group() if email else ""
        elif not header.phone and (phone := re.fullmatch(r"\+?\d[\d ()-]{7,}\d", part)):
            header.phone = phone.group().strip()
        elif "linkedin.com/" in part.casefold() and not header.linkedin:
            header.linkedin = "https://" + part.split("://")[-1]
        elif "github.com/" in part.casefold() and not header.github:
            header.github = "https://" + part.split("://")[-1]
    for link in links or []:
        if "linkedin.com/" in link.casefold():
            header.linkedin = link
        elif "github.com/" in link.casefold():
            header.github = link
        elif link.startswith("mailto:"):
            header.email = link.removeprefix("mailto:").split("?")[0].strip()
    # A value too long for its field is extraction noise, not a contact detail.
    limits = {"phone": 40, "email": 200, "linkedin": 300, "github": 300}
    for field_name, limit in limits.items():
        if len(getattr(header, field_name)) > limit:
            setattr(header, field_name, "")
    return header


def header_from_text(text: str) -> Header | None:
    """Name and contact details stated at the top of a resume whose layout couldn't be read.

    Every value is copied from the text by pattern (email, phone, profile URLs); the name only
    when the first line starts with 2-5 capitalised words. None when no contact detail is found.
    """
    lines = [line.strip().lstrip("#").strip() for line in text.splitlines() if line.strip()][:6]
    top = "\n".join(lines)[:1500]
    email = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}", top)
    phones = [m.group().strip() for m in re.finditer(r"\+?\(?\d[\d ()-]{7,}\d", top)
              if len(re.sub(r"\D", "", m.group())) >= 9 and not re.search(r"(?:19|20)\d{2}\s*[-–]\s*(?:19|20)\d{2}", m.group())]
    linkedin = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[\w%.-]+/?", top, re.IGNORECASE)
    github = re.search(r"(?:https?://)?(?:www\.)?github\.com/[\w.-]+/?", top, re.IGNORECASE)
    if not (email or phones or linkedin or github):
        return None
    name = ""
    if lines:
        match = re.match(r"((?:[A-Z][^\W\d_]*\.?|[A-Z]{2,})(?:[ '’-]+(?:[A-Z][^\W\d_]*\.?|[A-Z]{2,})){1,4})(?=$|\s*[|,•·+(]|\s+\S*[@\d])",
                         lines[0])
        if match and not heading_section(match[1]) and not _NOT_A_NAME.search(match[1]):
            name = match[1].strip()
    header = Header(name=name[:120], email=email.group()[:200] if email else "", phone=phones[0][:40] if phones else "")
    if linkedin:
        header.linkedin = "https://" + linkedin.group().split("://")[-1]
    if github:
        header.github = "https://" + github.group().split("://")[-1]
    return header


def parse_pdf_resume(text: str, links: list[str] | None = None) -> PdfParse | None:
    """Parse each entry independently. Never guess a missing fact; unplaced text is returned.

    Returns None only when there is no identifiable resume at all (no contact header or no
    known section). Instruction-bearing lines are never imported and make the parse incomplete.
    """
    return parse_resume_rows([_clean_glyphs(line) for line in logical_lines(text)], links)


def parse_tex_resume(tex: str) -> PdfParse | None:
    """Any conventional LaTeX resume (Jake's template and its many variants), read as rows.

    The file's own macros are expanded by `latex_text` (never executed), then the same entry
    parser as the PDF path places each entry. Labelled links become entry URLs only on an
    exact name match, so a project repository can never become the header's GitHub.
    """
    layout = tex_layout(without_layout(tex.replace("\r\n", "\n")))
    if layout is None:
        return None
    parsed = parse_resume_rows(layout.lines, layout.header_links, strict_header=False)
    if parsed is None:
        return None
    for label, url in layout.labelled_links:
        if not url.startswith(("https://", "http://")) or len(url) > 300:
            continue
        key = "".join(normalized(label).split())
        entries = [entry for entry in [*parsed.resume.experience, *parsed.resume.projects]
                   if key and key == "".join(normalized(getattr(entry, "company", "") or getattr(entry, "name", "")).split())]
        if len(entries) == 1 and not entries[0].url:
            entries[0].url = url
    if layout.problems:
        parsed.problems.extend(layout.problems)
        parsed.complete = False
    return parsed


def parse_resume_rows(lines: list[str], links: list[str] | None = None, *,
                      strict_header: bool = True) -> PdfParse | None:
    if not lines:
        return None
    groups: list[tuple[str, str, list[str]]] = [("header", "", [])]
    for line in lines:
        section = heading_section(line)
        if section:
            groups.append((section, line.strip().rstrip(":"), []))
        else:
            groups[-1][2].append(line)
    header = _header(groups[0][2], links, strict=strict_header)
    if header is None or len(groups) == 1:
        return None
    result = Resume(header=header)
    problems: list[str] = []
    leftover: list[str] = []

    def unplaced(title: str, raw: list[str], why: str) -> None:
        problems.append(f"{title}: {why}")
        kept = [row for row in raw if not is_instruction(row)]
        if kept:
            leftover.append(f"# {title}\n" + "\n".join(kept))

    for section, title, rows in groups[1:]:
        if any(is_instruction(row) for row in rows):
            problems.append(f"{title}: instruction-like text was not imported")
            rows = [row for row in rows if not is_instruction(row)]
        if section in ("experience", "projects", "education"):
            _parse_entries(section, title, rows, result, unplaced)
        elif section == "skills":
            raw_values: list[str] = []  # per group, so a wrapped line re-splits correctly
            for row in rows:
                label, sep, values = BULLET.sub("", row).partition(":")
                if sep and values.strip() and len(label) <= 60 and not _is_continuation(row):
                    result.skills.append(SkillGroup.model_construct(label=label.strip(), items=[]))
                    raw_values.append(" ".join(values.split()))
                elif result.skills and raw_values and not BULLET.match(row):
                    # A long skill line wrapped (often mid-parenthesis) onto the next row.
                    raw_values[-1] += " " + " ".join(row.split())
                else:
                    unplaced(title, [row], "skill line without a label")
                    continue
                result.skills[-1].items = _items(raw_values[-1])
        elif section == "achievements":
            for row in rows:
                if not BULLET.match(row):
                    if result.achievements and _is_continuation(row):
                        # The wrapped second line of an achievement, often carrying the date column.
                        text, date = _split_trailing_dates("   ".join(_columns(row)))
                        last = result.achievements[-1]
                        target = "description" if last.description else "title"
                        setattr(last, target, f"{getattr(last, target)} {' '.join(text.split())}".strip())
                        last.date = last.date or date
                        continue
                    unplaced(title, [row], "achievement without a list marker")
                    continue
                parts = _columns(BULLET.sub("", row))
                if len(parts) > 2:
                    unplaced(title, [row], "achievement with too many columns")
                    continue
                title_parts = re.split(r":(?![^()]*\))", parts[0], maxsplit=1)
                result.achievements.append(Achievement.model_construct(
                    title=title_parts[0].strip(), description=title_parts[1].strip() if len(title_parts) > 1 else "",
                    date=parts[1] if len(parts) > 1 else ""))
        elif section == "coursework":
            values = " ".join(BULLET.sub("", row) for row in rows)
            result.skills.append(SkillGroup.model_construct(label="Coursework", items=_items(values)))
        elif section == "other" and rows:
            unplaced(title, rows, "section is read by the extractor")
        elif section == "summary" and rows:
            # A self-description, not a fact source: not build material. It still makes the
            # parse incomplete, so an "unchanged original" restore can't silently drop it.
            problems.append(f"{title}: summary not imported")
    resume = _within_limits(result, unplaced)
    return PdfParse(resume, not problems, "\n\n".join(leftover), problems)


def _is_continuation(row: str) -> bool:
    """A visually wrapped line: starts mid-sentence (lowercase, digit, closing punctuation)."""
    first = row.lstrip()[:1]
    return bool(first) and (first.islower() or first.isdigit() or first in "),;:&/+-.")


def _parse_entries(section: str, title: str, rows: list[str], result: Resume, unplaced) -> None:
    i = 0
    while i < len(rows):
        parsed = _entry_header(rows, i, section)
        if parsed is None:
            # Skip to the next plausible entry header; hand these rows to extraction.
            start = i
            i += 1
            while i < len(rows) and _entry_header(rows, i, section) is None:
                i += 1
            unplaced(title, rows[start:i], "entry layout not recognised")
            continue
        fields, used = parsed
        start, i = i, i + used
        bullets: list[str] = []
        while i < len(rows):
            if BULLET.match(rows[i]):
                bullets.append(" ".join(BULLET.sub("", rows[i]).split()))
            elif bullets and _is_continuation(rows[i]) and _entry_header(rows, i, section) is None:
                # Wrapped bullet text that layout extraction split at a wide justification gap.
                bullets[-1] += " " + " ".join(rows[i].split())
            else:
                break
            i += 1
        raw = rows[start:i]
        if len(bullets) > 10:
            unplaced(title, [rows[start], *(f"- {bullet}" for bullet in bullets[10:])], "more than 10 bullets")
            bullets = bullets[:10]
        try:
            if section == "education":
                if bullets or not fields["role"]:
                    unplaced(title, raw, "education entry without degree/dates")
                    continue
                result.education.append(Education(institution=fields["name"], location=fields["aside"],
                                                  degree=fields["role"], dates=fields["dates"]))
            elif section == "experience":
                if not fields["role"]:
                    unplaced(title, raw, "job without a title and dates")
                    continue
                # A job may legitimately list no bullets (title and dates only).
                result.experience.append(Experience(company=fields["name"], location=fields["aside"],
                                                    title=fields["role"], dates=fields["dates"], bullets=bullets))
            else:
                # In the two-row form the second row is a project kind + year, not a job title.
                if not bullets or (fields["role"] and fields["role"].casefold() not in _PROJECT_KINDS):
                    unplaced(title, raw, "project without bullets or with an unknown second row")
                    continue
                result.projects.append(Project(name=fields["name"], tech=_items(fields["aside"])[:25],
                                               year=fields["dates"], bullets=bullets))
        except ValidationError:
            unplaced(title, raw, "entry exceeds the resume schema limits")


def _within_limits(result: Resume, unplaced) -> Resume:
    """Validate field limits entry by entry; what doesn't fit goes to extraction, never a crash."""
    data = result.model_dump()
    limits = {name: field.metadata[0].max_length for name, field in Resume.model_fields.items()
              if name in ("education", "experience", "projects", "skills", "achievements")}
    models = {"education": Education, "experience": Experience, "projects": Project, "skills": SkillGroup,
              "achievements": Achievement}
    for name, items in data.items():
        if name not in models:
            continue
        kept = []
        for item in items:
            if name == "skills":
                item["items"] = [value for value in item["items"] if len(value) <= 120][:40]
            try:
                kept.append(models[name].model_validate(item))
            except ValidationError:
                unplaced(name.title(), [" ".join(str(value) for value in item.values() if value)], "field too long")
        if len(kept) > limits[name]:
            unplaced(name.title(), [str(item.model_dump()) for item in kept[limits[name]:]], "too many entries")
            kept = kept[:limits[name]]
        data[name] = kept
    return Resume.model_validate({**data, **{name: [item.model_dump() for item in data[name]] for name in models}})


def from_pdf_layout(text: str, links: list[str] | None = None) -> Resume | None:
    """Strict view: the resume only when every line was placed. Never guess missing facts."""
    parsed = parse_pdf_resume(text, links)
    return parsed.resume if parsed and parsed.complete else None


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
            tex = data.decode("utf-8-sig", errors="replace")
            try:
                return ImportedResume(from_saved_tex(tex))  # our own render: exact round trip
            except (SavedResumeError, ValueError):
                pass
            parsed = parse_tex_resume(tex)
            if parsed is None:
                return None
            if parsed.problems:
                log.info("resume_import partial file=%s problems=%s", getattr(file, "filename", "?"), parsed.problems[:8])
            return ImportedResume(parsed.resume, None, complete=parsed.complete, leftover=parsed.leftover)
        if file.file_type != "pdf":
            return None
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False) or ""
                         for page in reader.pages)
        parsed = parse_pdf_resume(text)
        if parsed is None:
            return None
        if parsed.problems:
            log.info("resume_import partial file=%s problems=%s", getattr(file, "filename", "?"), parsed.problems[:8])
        resume = parsed.resume
        try:
            attach_pdf_links(resume, reader)
        except Exception:
            log.warning("resume_import link annotations unreadable file=%s", getattr(file, "filename", "?"),
                        exc_info=True)
        resume = Resume.model_validate(resume.model_dump())
        return ImportedResume(resume, data, complete=parsed.complete, leftover=parsed.leftover)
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
