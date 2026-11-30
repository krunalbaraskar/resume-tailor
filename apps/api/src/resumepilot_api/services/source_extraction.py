"""Turn free-form project notes into inventory entries when the fast parser can't.

tailoring_inventory.build_inventory reads well-structured notes deterministically (a resume,
or markdown with "Employer:" / "Project:" metadata). Real notes are messier: a write-up titled
"Amazon ML Challenge 2026: Business Entity Resolution" with a "Resume bullets" section has no
"Project:" line, so the parser produced nothing and the project silently never reached the
tailored resume. That silent loss was the main "it doesn't use my context" bug.

For every document the parser couldn't place, one structured call extracts projects/jobs and
their bullets. The model may only COPY: each bullet is checked against the document text with
the parts the author marked "do not claim", planned or future work removed first, so the model
can't resurrect a claim the author explicitly ruled out. Results are cached by content hash.
"""

import hashlib
import logging
import re
from collections import OrderedDict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from resumepilot_api.agent import prompts
from resumepilot_api.domain.resume import Achievement, Education, Experience, Project
from resumepilot_api.ports.llm import LLMError, LLMPort, LLMQuotaError
from resumepilot_api.services.claims import check_extracted, present
from resumepilot_api.services.grounding import is_instruction, normalized, safe_source
from resumepilot_api.services.structured import StructuredOutputError, structured_call
from resumepilot_api.services.tailoring_inventory import (
    _UNCERTAIN,
    LEFTOVER_SUFFIX,
    Fact,
    InventoryEntry,
    TailoringInventory,
    _add_skills,
)

log = logging.getLogger(__name__)

MAX_DOCUMENT_CHARS = 16_000
_CACHE: "OrderedDict[str, Extraction]" = OrderedDict()
_CACHE_SIZE = 256
_EXCLUDED_HEADING = re.compile(
    r"^(#{1,6})\s*(?:do not claim|don'?t claim|not (?:done|built|implemented)|future|planned|"
    r"plans?\b|ideas?\b|todo|limitations|open questions)", re.IGNORECASE)
_HEADING = re.compile(r"^(#{1,6})\s")


class ExtractedEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")
    section: Literal["projects", "experience"]
    name: str = Field(min_length=1, max_length=200)
    organization: str = Field(default="", max_length=200)
    title: str = Field(default="", max_length=200)
    dates: str = Field(default="", max_length=60)
    tech: list[str] = Field(default_factory=list, max_length=25)
    bullets: list[str] = Field(default_factory=list, max_length=8)


class Extraction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    entries: list[ExtractedEntry] = Field(default_factory=list, max_length=8)


class ExtractedEducation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    institution: str = Field(min_length=1, max_length=200)
    location: str = Field(default="", max_length=120)
    degree: str = Field(default="", max_length=200)
    dates: str = Field(default="", max_length=60)


class ExtractedAchievement(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=400)
    date: str = Field(default="", max_length=40)


class ResumeExtraction(Extraction):
    """Only for the candidate's own resume file the layout parser couldn't fully read: its
    education and achievements must never be lost just because the layout was unusual."""
    education: list[ExtractedEducation] = Field(default_factory=list, max_length=8)
    achievements: list[ExtractedAchievement] = Field(default_factory=list, max_length=12)


def claimable_text(text: str) -> str:
    """The document minus sections its author marked as not claimable."""
    kept, skip_depth = [], 0
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            depth = len(heading.group(1))
            if skip_depth and depth <= skip_depth:
                skip_depth = 0
            if not skip_depth and _EXCLUDED_HEADING.match(line):
                skip_depth = depth
        if not skip_depth:
            kept.append(line)
    return safe_source("\n".join(kept))


def _clean(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    return " ".join(text.replace("**", "").replace("`", "").strip(" -•*").split())


def validate(entry: ExtractedEntry, claimable: str) -> ExtractedEntry | None:
    name = _clean(entry.name)
    if not name or not (present(name, claimable) or normalized(name) in normalized(claimable)):
        return None
    bullets = []
    for raw in entry.bullets:
        bullet = _clean(raw)
        if (10 <= len(bullet) <= 400 and not _UNCERTAIN.search(bullet) and not is_instruction(bullet)
                and check_extracted(bullet, claimable).ok):
            bullets.append(bullet)
    if not bullets:
        return None
    def keep(value: str) -> str:  # metadata is kept only when the document states it
        return value if value and normalized(value) in normalized(claimable) else ""

    return ExtractedEntry(
        section=entry.section if entry.section == "projects" or (keep(entry.title) and keep(entry.organization or entry.name)) else "projects",
        name=name, organization=keep(_clean(entry.organization)), title=keep(_clean(entry.title)),
        dates=keep(_clean(entry.dates)), bullets=bullets,
        # One technology per item: "Programming Languages: Python, C, SQL" is a whole skills
        # line, not a skill, even though it is literally in the document.
        tech=[t for t in (_clean(x) for x in entry.tech)
              if t and len(t) <= 40 and ":" not in t and ", " not in t and present(t, claimable)][:20],
    )


def _stated(value: str, claimable: str) -> str:
    """The value when the document states it verbatim (modulo case/spacing), else ""."""
    value = _clean(value)
    return value if value and not is_instruction(value) and normalized(value) in normalized(claimable) else ""


def validate_education(item: ExtractedEducation, claimable: str) -> ExtractedEducation | None:
    institution = _stated(item.institution, claimable)
    if not institution:
        return None
    return ExtractedEducation(institution=institution, location=_stated(item.location, claimable),
                              degree=_stated(item.degree, claimable), dates=_stated(item.dates, claimable))


def validate_achievement(item: ExtractedAchievement, claimable: str) -> ExtractedAchievement | None:
    title = _stated(item.title, claimable)
    if not title or _UNCERTAIN.search(title):
        return None
    return ExtractedAchievement(title=title, description=_stated(item.description, claimable),
                                date=_stated(item.date, claimable))


async def extract_document(llm: LLMPort, filename: str, text: str, *, resume: bool = False) -> Extraction:
    key = hashlib.sha256(f"{resume}\n{text}".encode()).hexdigest()
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    claimable = claimable_text(text)
    model = ResumeExtraction if resume else Extraction
    result = await structured_call(
        llm, system=prompts.EXTRACT_SYSTEM + (prompts.EXTRACT_RESUME_ADDENDUM if resume else ""), model=model,
        max_tokens=3500 if resume else 2500, payload={"filename": filename, "text": claimable[:MAX_DOCUMENT_CHARS]},
    )
    validated = model(entries=[e for e in (validate(item, claimable) for item in result.entries) if e])
    if isinstance(result, ResumeExtraction) and isinstance(validated, ResumeExtraction):
        validated.education = [e for e in (validate_education(item, claimable) for item in result.education) if e]
        validated.achievements = [a for a in (validate_achievement(item, claimable) for item in result.achievements) if a]
    log.info("source_extraction file=%s proposed=%d kept=%d", filename, len(result.entries), len(validated.entries))
    _CACHE[key] = validated
    if len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return validated


async def enrich_inventory(llm: LLMPort, inventory: TailoringInventory) -> list[str]:
    """Add entries from notes the deterministic parser couldn't read. Returns user notices."""
    covered = {source for entry in inventory.entries for source in entry.source_ids}
    covered |= {f.source for entry in inventory.entries for f in entry.bullets}
    notices: list[str] = []
    for document in inventory.documents:
        if document.kind == "base" or document.source_id in covered or len(document.text.strip()) < 80:
            continue
        resume = document.source_id.endswith(LEFTOVER_SUFFIX)
        try:
            extraction = await extract_document(llm, document.filename, document.text, resume=resume)
        except LLMQuotaError:
            raise  # every later call would fail too; don't burn the remaining requests
        except (StructuredOutputError, LLMError) as exc:
            log.warning("source_extraction_failed file=%s %s", document.filename, exc)
            notices.append(f"Couldn't read projects from {document.filename} this time; it was skipped.")
            continue
        if isinstance(extraction, ResumeExtraction):
            schools = {normalized(item.institution) for item in inventory.education}
            for school in extraction.education:
                if normalized(school.institution) not in schools and len(inventory.education) < 8:
                    inventory.education.append(Education(**school.model_dump()))
                    schools.add(normalized(school.institution))
            titles = {normalized(item.title) for item in inventory.achievements}
            for award in extraction.achievements:
                if normalized(award.title) not in titles and len(inventory.achievements) < 12:
                    inventory.achievements.append(Achievement(**award.model_dump()))
                    inventory.achievement_sources[f"A{len(inventory.achievements)}"] = document.source_id
                    titles.add(normalized(award.title))
        for item in extraction.entries:
            section = item.section
            existing = next((e for e in inventory.entries if e.section == section and normalized(e.name) == normalized(
                item.organization or item.name if section == "experience" else item.name)), None)
            if existing is None:
                prefix = "W" if section == "experience" else "P"
                number = 1 + max([int(e.id[1:]) for e in inventory.entries if e.id.startswith(prefix)] or [0])
                data = (Experience(company=item.organization or item.name, title=item.title, dates=item.dates)
                        if section == "experience" else Project(name=item.name, year=item.dates[:30], tech=item.tech))
                existing = InventoryEntry(id=f"{prefix}{number}", section=section, data=data, bullets=[], source_ids=[])
                inventory.entries.append(existing)
            known = {normalized(f.text) for f in existing.bullets}
            for bullet in item.bullets:
                if normalized(bullet) not in known:
                    existing.bullets.append(Fact(f"{existing.id}.B{len(existing.bullets) + 1}", bullet, document.source_id))
                    known.add(normalized(bullet))
            if document.source_id not in existing.source_ids:
                existing.source_ids.append(document.source_id)
            _add_skills(inventory, item.tech, document.source_id)
    return notices
