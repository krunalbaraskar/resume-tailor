"""Owned source facts available to role-specific resume selection.

The inventory is independent of the JD and of retrieval ranking. Original upload
facts remain here even when a particular resume deliberately omits them. Models
select stable entry/bullet IDs; they cannot supply new candidate facts.
"""

import asyncio
import re
from dataclasses import dataclass, field
from typing import Literal

from resumepilot_api.domain.resume import (
    Achievement,
    Education,
    Experience,
    Header,
    Project,
    Resume,
    SkillGroup,
)
from resumepilot_api.services.bullet_diversity import deduplicate_facts
from resumepilot_api.services.grounding import is_instruction, normalized, safe_source
from resumepilot_api.services.ingestion import storage_path
from resumepilot_api.services.parsing import parse_file


@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    filename: str
    text: str
    kind: str = "context"


@dataclass(frozen=True)
class Fact:
    id: str
    text: str
    source: str
    context: str = ""


@dataclass
class InventoryEntry:
    id: str
    section: Literal["experience", "projects"]
    data: Experience | Project
    bullets: list[Fact]
    source_ids: list[str]

    @property
    def name(self) -> str:
        return self.data.company if isinstance(self.data, Experience) else self.data.name


@dataclass
class TailoringInventory:
    header: Header
    education: list[Education]
    entries: list[InventoryEntry]
    skills: list[SkillGroup]
    achievements: list[Achievement]
    documents: list[SourceDocument]
    skill_sources: dict[str, str] = field(default_factory=dict)
    achievement_sources: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_prompt(self) -> dict:
        """All choices, with explicit provenance; no contacts need model interpretation."""
        return {
            "education": [item.model_dump() for item in self.education],
            "entries": [{
                "id": entry.id, "section": entry.section,
                **entry.data.model_dump(exclude={"bullets"}),
                "bullets": [{"id": fact.id, "text": fact.text, "source": fact.source,
                             **({"context": fact.context} if fact.context else {})} for fact in entry.bullets],
            } for entry in self.entries],
            "skills": [{
                "id": f"S{index}", "label": group.label,
                "items": [{"id": f"S{index}.I{item_index}", "text": item,
                           "source": self.skill_sources.get(f"S{index}.I{item_index}", "base_resume")}
                          for item_index, item in enumerate(group.items, 1)],
            } for index, group in enumerate(self.skills, 1)],
            "achievements": [{"id": f"A{index}", **item.model_dump(),
                              "source": self.achievement_sources.get(f"A{index}", "base_resume")}
                             for index, item in enumerate(self.achievements, 1)],
        }

    def as_resume(self) -> Resume:
        """A bounded source snapshot for compatibility, not a tailoring decision."""
        return Resume(
            header=self.header.model_copy(deep=True),
            education=[item.model_copy(deep=True) for item in self.education],
            experience=[entry.data.model_copy(update={"bullets": [fact.text for fact in entry.bullets[:10]]}, deep=True)
                        for entry in self.entries if entry.section == "experience"][:12],
            projects=[entry.data.model_copy(update={"bullets": [fact.text for fact in entry.bullets[:10]]}, deep=True)
                      for entry in self.entries if entry.section == "projects"][:12],
            skills=[group.model_copy(deep=True) for group in self.skills[:10]],
            achievements=[item.model_copy(deep=True) for item in self.achievements[:12]],
        )


_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_BULLET = re.compile(r"^\s*[-*•–]\s+(.*)$")
_JOB_TITLE = re.compile(r"\b(?:intern|engineer|developer|analyst|consultant|manager|scientist|designer|researcher|architect)\b", re.IGNORECASE)
_UNCERTAIN = re.compile(r"\[CONFIRM\b|\b(?:do not claim|don't claim|not implemented|not built|no commits|repository context)\b", re.IGNORECASE)
_RESUME_HEADING = re.compile(r"resume bullets?|ready-made bullet", re.IGNORECASE)
_FUTURE_FACT = re.compile(r"^(?:plan(?:ned)?|intend|aim|want|will|would|should|must|todo|future)\b", re.IGNORECASE)


def _plain(value: str) -> str:
    """Only presentation markup is removed; factual words/numbers are not rewritten."""
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    return value.replace("**", "").replace("__", "").replace("`", "").strip()


def _metadata(text: str) -> dict[str, str]:
    result = {}
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) == 2 and cells[0] and cells[1]:
                result.setdefault(_plain(cells[0]).casefold(), cells[1])
        else:
            match = re.match(r"^\s*(?:[-*]\s+)?([A-Za-z ]{2,30})\s*:\s*(.+)$", _plain(line))
            if match:
                result.setdefault(match[1].strip().casefold(), match[2].strip())
    return result


def _project_blocks(document: SourceDocument) -> list[SourceDocument]:
    """Standard `# Projects / ## Project name` records, scoped before metadata parsing."""
    if _metadata(document.text).get("employer") or _metadata(document.text).get("company"):
        return [document]
    lines = document.text.splitlines()
    result = []
    project_depth = 0
    current_name = ""
    current = []

    def flush():
        if current_name:
            result.append(SourceDocument(document.source_id, document.filename,
                                         "Project: " + current_name + "\n" + "\n".join(current), document.kind))

    for line in lines:
        heading = _HEADING.match(line)
        if heading:
            title, depth = _plain(heading[2]), len(heading[1])
            if title.casefold() in {"projects", "personal projects", "academic projects"}:
                flush()
                project_depth, current_name, current = depth, "", []
                continue
            if project_depth and depth == project_depth + 1:
                flush()
                current_name, current = title, []
                continue
            if project_depth and depth <= project_depth:
                flush()
                project_depth, current_name, current = 0, "", []
                continue
        if current_name:
            current.append(line)
    flush()
    return result or [document]


def _company_and_role(meta: dict[str, str]) -> tuple[str, str, str]:
    company = meta.get("employer", meta.get("company", ""))
    if not company or _UNCERTAIN.search(company):
        return "", "", ""
    bold = re.match(r"\*\*([^*]+)\*\*", company)
    company = bold[1] if bold else _plain(company)
    title = _plain(meta.get("role", meta.get("title", "")))
    bracket = re.fullmatch(r"(.+?)\s*\(([^()]*)\)", company)
    if bracket and _JOB_TITLE.search(bracket[2]):
        company = bracket[1].strip()
        title = title or bracket[2].strip()
    location = _plain(meta.get("location", ""))
    role_parts = title.rsplit(",", 1)
    if len(role_parts) == 2 and role_parts[1].strip().casefold() in {"remote", "hybrid", "onsite", "on-site"}:
        title, location = role_parts[0].strip(), location or role_parts[1].strip()
    return company, title, location


def _dates(meta: dict[str, str]) -> str:
    value = _plain(meta.get("dates", meta.get("date", "")))
    value = re.sub(r"\s*\(as in .*$", "", value, flags=re.IGNORECASE)
    return value if len(value) <= 60 and not _UNCERTAIN.search(value) else ""


def _resume_bullets(text: str, *, allow_plain: bool = False) -> list[tuple[str, str]]:
    """Read explicit candidate bullets, never instructions, design lists or JD prose."""
    result: list[tuple[str, str]] = []
    active = allow_plain
    active_depth = 6 if allow_plain else 0
    context = ""
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            depth, title = len(heading[1]), _plain(heading[2])
            if _RESUME_HEADING.search(title):
                active, active_depth, context = True, depth, ""
            elif allow_plain:
                active = not bool(re.search(r"\b(?:requirements|future|planned|todo|do not|don't|limitations|stack|skills|technologies|keywords)\b", title, re.IGNORECASE))
            elif depth <= active_depth:
                active = False
            continue
        if not active:
            continue
        if line.strip().startswith("**") and not _BULLET.match(line):
            context = _plain(line).rstrip(":")[:160]
            continue
        bullet = _BULLET.match(line)
        if not bullet:
            continue
        value = _plain(bullet[1])
        if value.startswith("*(optional,"):
            prefix, _, remainder = value.partition(")*")
            context = prefix.removeprefix("*(")
            value = remainder.strip()
        if (not value or len(value) > 1000 or is_instruction(value) or _UNCERTAIN.search(value)
                or _FUTURE_FACT.search(value)
                or "summary" in context.casefold() or value.startswith(('"…', "…", "Do not ", "Don't "))):
            continue
        result.append((value, context))
    return result


def _stack_items(text: str, meta: dict[str, str]) -> list[str]:
    rows = []
    for key in ("stack", "technology", "technologies", "tech", "skills"):
        if meta.get(key):
            rows.append(_plain(meta[key]))
    active = False
    depth = 0
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            if _plain(heading[2]).casefold() in {"stack", "skills", "technical skills", "technologies", "tech stack"}:
                active, depth = True, len(heading[1])
            elif len(heading[1]) <= depth:
                active = False
            continue
        if active and line.strip():
            rows.append(_plain(_BULLET.sub(r"\1", line)))
    result = []
    for row in rows:
        # "Redux Toolkit + redux-persist" is two technologies; "C++" has no space before its plus.
        for item in re.split(r",\s*(?![^()]*\))|\s\+\s(?![^()]*\))", row):
            item = item.strip().rstrip(".")
            if _UNCERTAIN.search(item) or is_instruction(item) or re.search(r"\b(?:planned|future|proposed|unimplemented)\b", item, re.IGNORECASE):
                continue
            # A stack annotation describes usage, not a second skill name. Keep the
            # explicit technology label without dumping package lists or prose into CVs.
            item = item.split(" (")[0].split(". ")[0].strip()
            item = re.split(r"\s+with\s+", item, maxsplit=1, flags=re.IGNORECASE)[0]
            item = re.sub(r"\s+\d+(?:\.\d+)*[a-z]?$", "", item)
            if (item and len(item) <= 120 and not _UNCERTAIN.search(item) and not is_instruction(item)
                    and normalized(item) not in {normalized(existing) for existing in result}):
                result.append(item)
    return result


def _versionless(value: str) -> str:
    """'React 18' -> 'react', 'Python 3.12' -> 'python': a version doesn't make a second skill."""
    return normalized(re.sub(r"\s+v?\d+(?:\.\d+)*[a-z]?$", "", value.strip()))


def _add_skills(inventory: TailoringInventory, values: list[str], source_id: str) -> None:
    known = {key for group in inventory.skills for item in group.items for key in (normalized(item), _versionless(item))}
    for item in values:
        if normalized(item) in known or _versionless(item) in known:
            continue
        group = next((group for group in inventory.skills if group.label == "Additional technologies" and len(group.items) < 40), None)
        if group is None:
            if len(inventory.skills) >= 10:
                inventory.warnings.append("Some additional source technologies exceeded the inventory display limit.")
                break
            group = SkillGroup(label="Additional technologies", items=[])
            inventory.skills.append(group)
        group.items.append(item)
        inventory.skill_sources[f"S{inventory.skills.index(group) + 1}.I{len(group.items)}"] = source_id
        known.update((normalized(item), _versionless(item)))


def build_inventory(base: Resume | None, documents: list[SourceDocument]) -> TailoringInventory:
    """Collect all owned source choices before a JD-specific selection is made.

    Employment requires explicit employer + role metadata. A client or product title
    never creates a separate employer. Narrative context is used only from explicit
    resume-bullet sections, avoiding the promotion of plans, requirements or warnings.
    """
    base = base or Resume()
    ordered = sorted(documents, key=lambda doc: (doc.filename.casefold(), doc.source_id))
    base_source = next((doc.source_id for doc in ordered if doc.kind == "base"), "base_resume")
    inventory = TailoringInventory(
        header=base.header.model_copy(deep=True),
        education=[item.model_copy(deep=True) for item in base.education],
        entries=[], skills=[group.model_copy(deep=True) for group in base.skills],
        achievements=[item.model_copy(deep=True) for item in base.achievements], documents=ordered,
    )
    for section, prefix in (("experience", "W"), ("projects", "P")):
        for index, item in enumerate(getattr(base, section), 1):
            entry_id = f"{prefix}{index}"
            inventory.entries.append(InventoryEntry(
                id=entry_id, section=section, data=item.model_copy(deep=True),
                bullets=[Fact(f"{entry_id}.B{i}", text, base_source) for i, text in enumerate(item.bullets, 1)],
                source_ids=[base_source],
            ))
    for group_index, group in enumerate(inventory.skills, 1):
        inventory.skill_sources.update({f"S{group_index}.I{index}": base_source for index in range(1, len(group.items) + 1)})
    inventory.achievement_sources.update({f"A{index}": base_source for index in range(1, len(base.achievements) + 1)})
    # A source-backed project stack is useful candidate evidence even when the original
    # resume did not repeat every framework in its global skills section.
    _add_skills(inventory, [item for project in base.projects for item in project.tech], base_source)

    prepared = []
    for document in [block for source in ordered for block in _project_blocks(source)]:
        if document.kind == "base":
            continue
        text = safe_source(document.text)
        meta = _metadata(text)
        company, title, location = _company_and_role(meta)
        prepared.append((document, text, meta, company, title, location))

    # Overview metadata can supply a job's explicit dates to its client-project files. A file
    # that describes the job itself (explicit Role/Title row, no Client/Project row) wins over
    # client-project files, and a client-project file's "Dates" are that PROJECT's dates, which
    # must never become the employment dates (whichever file happens to sort first).
    def describes_job(meta: dict[str, str]) -> bool:
        return bool(meta.get("role") or meta.get("title")) and not any(
            meta.get(key) for key in ("client", "project", "project name", "product"))

    jobs: dict[tuple[str, str], dict[str, str]] = {}
    for _, _, meta, company, title, location in sorted(prepared, key=lambda item: not describes_job(item[2])):
        if company and title:
            job = jobs.setdefault((normalized(company), normalized(title)), {})
            dates = _dates(meta) if describes_job(meta) or not any(
                meta.get(key) for key in ("client", "project", "project name", "product")) else ""
            job.update({key: value for key, value in {"company": company, "title": title,
                        "location": location, "dates": dates}.items() if value and not job.get(key)})

    for document, text, meta, company, title, location in prepared:
        if re.match(r"^(?:planned|proposed|not started|future work)\b", _plain(meta.get("status", "")), re.IGNORECASE):
            continue
        project_name = _plain(meta.get("project", meta.get("project name", "")))
        entry = None
        if company and title and len(company) <= 200 and len(title) <= 200:
            key = (normalized(company), normalized(title))
            job = jobs[key]
            entry = next((candidate for candidate in inventory.entries if candidate.section == "experience"
                          and normalized(candidate.data.company) == key[0]
                          and normalized(candidate.data.title) == key[1]), None)
            if entry is None:
                entry = InventoryEntry(
                    id=f"W{1 + sum(item.section == 'experience' for item in inventory.entries)}", section="experience",
                    data=Experience(company=company, title=title, dates=job.get("dates", ""), location=job.get("location", "")),
                    bullets=[], source_ids=[],
                )
                inventory.entries.append(entry)
        elif project_name and len(project_name) <= 200 and not company:
            entry = next((candidate for candidate in inventory.entries if candidate.section == "projects"
                          and normalized(candidate.data.name) == normalized(project_name)), None)
            if entry is None:
                year = _plain(meta.get("year", ""))
                url = _plain(meta.get("url", meta.get("repository", "")))
                if len(url) > 300 or not url.startswith(("https://", "http://")):
                    url = ""
                entry = InventoryEntry(
                    id=f"P{1 + sum(item.section == 'projects' for item in inventory.entries)}", section="projects",
                    data=Project(name=project_name, year=year if len(year) <= 30 else "", url=url,
                                 tech=_stack_items(text, meta)[:25]), bullets=[], source_ids=[],
                )
                inventory.entries.append(entry)
        if entry:
            has_curated_bullets = any(_HEADING.match(line) and _RESUME_HEADING.search(_HEADING.match(line)[2])
                                     for line in text.splitlines())
            allow_plain = bool(project_name or company) and not has_curated_bullets
            facts = _resume_bullets(text, allow_plain=allow_plain)
            seen = {normalized(fact.text) for fact in entry.bullets}
            for value, context in facts:
                if normalized(value) not in seen:
                    entry.bullets.append(Fact(f"{entry.id}.B{len(entry.bullets) + 1}", value, document.source_id, context))
                    seen.add(normalized(value))
            if facts and document.source_id not in entry.source_ids:
                entry.source_ids.append(document.source_id)

        # Explicit stack labels are evidence; general keyword lists and JD terms are not.
        explicit_skills = any(_HEADING.match(line) and _plain(_HEADING.match(line)[2]).casefold()
                              in {"skills", "technical skills"} for line in text.splitlines())
        if entry or explicit_skills or "skills" in meta and not company:
            _add_skills(inventory, _stack_items(text, meta), document.source_id)

    # Empty metadata-only jobs are not publishable choices. IDs are kept stable rather
    # than renumbered after filtering, so every selected bullet retains its owner ID.
    inventory.entries = [entry for entry in inventory.entries if entry.bullets]
    # Role-specific source bullet sets can restate the same contribution. Keep the
    # richest original rather than offering multiple paraphrases as separate results.
    # IDs remain unchanged; historical resumes and other entries are never rewritten.
    for entry in inventory.entries:
        entry.bullets = deduplicate_facts(entry.bullets)
    return inventory


LEFTOVER_SUFFIX = "#leftover"


def base_resume_material(imported, documents: list[SourceDocument]) -> tuple[Resume | None, list[SourceDocument], str]:
    """The uploaded resume as build material, never silently dropped.

    `imported` is the layout import of the base upload (None when it couldn't be read, e.g. an
    unusual PDF layout or a .docx). Whatever the layout parser couldn't place is added as an
    extra document, so the verified copy-only extractor reads it like any other notes file.
    Returns (structured base resume or None, documents to build from, a user notice or "").
    """
    from resumepilot_api.services.resume_import import (
        header_from_text,
        parse_pdf_resume,
    )

    base_doc = next((doc for doc in documents if doc.kind == "base"), None)
    if base_doc is None:
        return (imported.resume if imported else None), documents, ""
    resume, leftover, notice = (imported.resume, imported.leftover, "") if imported else (None, "", "")
    if imported is None:
        # Second chance on the plain extracted text (also the path for .docx uploads).
        parsed = parse_pdf_resume(base_doc.text)
        if parsed is not None:
            resume, leftover = parsed.resume, parsed.leftover
        else:
            leftover = base_doc.text
            notice = (f"Your resume {base_doc.filename} isn't in a layout I can read section by section, so its "
                      "content was read by AI extraction (checked against the file). Please check the name, contact "
                      "details, education and achievements in the preview.")
    # The name and contact details are never optional: when the layout parser found no header,
    # copy whatever the top of the file states (pattern-matched, never generated).
    if resume is None or not (resume.header.name and (resume.header.email or resume.header.phone)):
        found = header_from_text(base_doc.text)
        if found is not None:
            resume = resume.model_copy(deep=True) if resume else Resume()
            for field_name in ("name", "email", "phone", "linkedin", "github"):
                if not getattr(resume.header, field_name):
                    setattr(resume.header, field_name, getattr(found, field_name))
    if leftover.strip():
        documents = [*documents, SourceDocument(base_doc.source_id + LEFTOVER_SUFFIX, base_doc.filename,
                                                leftover, "context")]
    return resume, documents, notice


async def load_source_documents(files) -> list[SourceDocument]:
    """Read the complete already-authorized upload set, never a retrieval window."""
    def read():
        documents = []
        for file in files:
            data = storage_path(file.user_id, file.content_hash, file.file_type).read_bytes()
            if file.file_type in {"md", "txt"}:
                text = data.decode("utf-8-sig", errors="replace")
            else:
                sections = parse_file(data, file.file_type)
                text = "\n\n".join((f"# {section.name}\n" if section.name else "") + section.text for section in sections)
            documents.append(SourceDocument(str(file.id), file.filename, text, file.kind))
        return documents
    return await asyncio.to_thread(read)
