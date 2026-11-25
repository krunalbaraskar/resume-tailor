"""Skill-gap analysis: the JD's key requirements versus everything the candidate documented.

    JD ─► statements (code) ─► model picks 4-8 key requirement ids            (call 1)
    files ─► fact catalogue (code) ─► shortlist per requirement (embeddings)
          ─► model assesses every requirement against fact ids               (call 2)
          ─► code validates ids, repairs inconsistent statuses, renders evidence text

The model never writes candidate evidence: it points at fact ids, and the reply quotes those
facts from the files. Assessment runs at temperature 0 with a JSON schema, so asking the same
question twice gives the same analysis (the old pipeline flipped "partial" / "not documented"
between runs). "Not documented" is always worded as "your files don't show it", never as
"you lack it".
"""

import logging
import math
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from resumepilot_api.agent import prompts
from resumepilot_api.domain.latex_render import display_text
from resumepilot_api.ports.embedder import EmbedderPort
from resumepilot_api.ports.llm import LLMPort
from resumepilot_api.services.claims import (
    content_words,
    support_ratio,
    unsupported_entities,
)
from resumepilot_api.services.grounding import (
    normalized,
    original_excerpts,
    safe_source,
)
from resumepilot_api.services.role_tailoring import _job_statements
from resumepilot_api.services.structured import StructuredOutputError, structured_call

log = logging.getLogger(__name__)

MAX_FACTS_PER_CALL = 90
FACTS_PER_REQUIREMENT = 12


class GapError(Exception):
    """A comparison could not be made reliably; say so instead of guessing."""


@dataclass(frozen=True)
class GapFact:
    id: str
    text: str
    source: str
    kind: str = "fact"


class RequirementPick(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    label: str = Field(min_length=1, max_length=120)
    importance: Literal["must", "nice", "learn"] = "must"


class RequirementSelection(BaseModel):
    model_config = ConfigDict(extra="ignore")
    requirements: list[RequirementPick] = Field(min_length=1, max_length=10)


class GapAssessment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    requirement_id: str
    evidence_ids: list[str] = Field(default_factory=list, max_length=6)
    status: Literal["documented", "partial", "not_documented"]
    missing: list[str] = Field(default_factory=list, max_length=6)
    advice: str = Field(default="", max_length=400)


class GapComparison(BaseModel):
    model_config = ConfigDict(extra="ignore")
    assessments: list[GapAssessment]


@dataclass
class Requirement:
    id: str
    text: str
    label: str
    importance: str


@dataclass
class GapResult:
    answer: str
    sources: list[dict]
    assessments: list[GapAssessment]
    model_calls: int


# --- facts --------------------------------------------------------------------------------


def build_facts(inventory) -> dict[str, GapFact]:
    """Every documented claim, once: work/project bullets, project stacks, skills, education,
    achievements, and readable excerpts from notes that produced no structured entry."""
    facts: dict[str, GapFact] = {}
    seen: set[str] = set()

    def add(text: str, source: str, kind: str) -> None:
        if text.strip() and normalized(text) not in seen:
            key = f"F{len(facts) + 1}"
            facts[key] = GapFact(key, text.strip(), source, kind)
            seen.add(normalized(text))

    base_source = next((d.source_id for d in inventory.documents if d.kind == "base"), "base_resume")
    for entry in inventory.entries:
        owner = entry.name
        if entry.section == "projects" and entry.data.tech:
            add(f"Project {owner} used: {', '.join(entry.data.tech)}",
                entry.source_ids[0] if entry.source_ids else base_source, "project")
        for fact in entry.bullets:
            add(f"{fact.text} ({owner})", fact.source, "experience" if entry.section == "experience" else "project")
    for i, group in enumerate(inventory.skills, 1):
        for j, value in enumerate(group.items, 1):
            add(f"{group.label}: {value}", inventory.skill_sources.get(f"S{i}.I{j}", base_source), "skill")
    for item in inventory.education:
        add("; ".join(v for v in (item.degree, item.institution, item.dates) if v), base_source, "education")
    for i, item in enumerate(inventory.achievements, 1):
        add("; ".join(v for v in (item.title, item.description) if v),
            inventory.achievement_sources.get(f"A{i}", base_source), "achievement")
    covered = {f.source for f in facts.values()}
    for document in inventory.documents:
        if document.source_id in covered or document.kind == "base":
            continue
        for text in original_excerpts(safe_source(document.text))[:60]:
            if 15 <= len(text) <= 600:
                add(text, document.source_id, "note")
    return facts


async def shortlist(facts: dict[str, GapFact], requirements: list[Requirement],
                    embedder: EmbedderPort | None) -> dict[str, GapFact]:
    """Small catalogues go in whole. Large ones keep, per requirement, the facts closest in
    meaning plus those sharing its words, so no requirement is judged on unrelated facts."""
    if len(facts) <= MAX_FACTS_PER_CALL or embedder is None:
        return dict(list(facts.items())[: MAX_FACTS_PER_CALL * 2])
    keys = list(facts)
    vectors = await embedder.embed_many([facts[k].text for k in keys] + [r.text for r in requirements])
    chosen: dict[str, None] = {}
    for index, requirement in enumerate(requirements):
        query = vectors[len(keys) + index]
        words = content_words(requirement.text)
        scored = sorted(
            range(len(keys)),
            key=lambda i: -(sum(a * b for a, b in zip(query, vectors[i], strict=True))
                            + 0.05 * len(words & content_words(facts[keys[i]].text))),
        )
        for i in scored[:FACTS_PER_REQUIREMENT]:
            chosen[keys[i]] = None
    return {k: facts[k] for k in keys if k in chosen}


# --- model calls --------------------------------------------------------------------------


def _statements(jd: str) -> dict[str, str]:
    statements = {k: re.sub(r"^[●•*\-–]\s*", "", v).strip() for k, v in _job_statements(safe_source(jd)).items()}
    statements = {k: v for k, v in statements.items() if len(v) >= 12}
    if not statements:
        raise GapError("I couldn't find concrete requirements in the saved job description.")
    return dict(list(statements.items())[:80])


async def select_requirements(llm: LLMPort, statements: dict[str, str], question: str) -> list[Requirement]:
    schema = RequirementSelection.model_json_schema()
    schema["$defs"]["RequirementPick"]["properties"]["id"]["enum"] = list(statements)

    def check(result: RequirementSelection) -> None:
        ids = [r.id for r in result.requirements]
        if set(ids) - set(statements):
            raise ValueError(f"unknown statement ids {sorted(set(ids) - set(statements))}")

    selection = await structured_call(
        llm, system=prompts.GAP_REQUIREMENTS_SYSTEM, model=RequirementSelection, max_tokens=700,
        schema=schema, check=check,
        payload={"question": question,
                 "statements": [{"id": k, "text": v} for k, v in statements.items()]},
    )
    picked: list[Requirement] = []
    for item in selection.requirements:
        if item.id in {r.id for r in picked}:
            continue
        text = statements[item.id]
        # A label is a heading for the user; it must be words from the requirement itself.
        label = item.label if support_ratio(item.label, text) >= 0.6 else text[:70]
        picked.append(Requirement(item.id, text, label.strip().rstrip("."), item.importance))
    return picked[:8]


def repair(comparison: GapComparison, requirements: list[Requirement], facts: dict[str, GapFact],
           context: str) -> list[GapAssessment]:
    """Make each assessment internally consistent; never upgrade a status."""
    by_id = {r.id: r for r in requirements}
    rows: dict[str, GapAssessment] = {}
    for row in comparison.assessments:
        requirement = by_id.get(row.requirement_id)
        if requirement is None or row.requirement_id in rows:
            continue
        row.evidence_ids = [k for k in dict.fromkeys(row.evidence_ids) if k in facts][:3]
        if row.status != "not_documented" and not row.evidence_ids:
            row.status = "not_documented"
        if row.status == "not_documented":
            row.evidence_ids = []
        row.missing = [m for m in row.missing if m.strip() and support_ratio(m, requirement.text) >= 0.6][:3]
        if row.status == "documented" and row.missing:
            row.status = "partial"
        if row.advice and unsupported_entities(row.advice, context):
            row.advice = ""  # advice may only name things from the JD or the candidate's files
        rows[row.requirement_id] = row
    return [rows[r.id] for r in requirements if r.id in rows]


async def assess(llm: LLMPort, requirements: list[Requirement], facts: dict[str, GapFact]) -> GapComparison:
    schema = GapComparison.model_json_schema()
    props = schema["$defs"]["GapAssessment"]["properties"]
    props["requirement_id"]["enum"] = [r.id for r in requirements]
    if facts:
        props["evidence_ids"]["items"]["enum"] = list(facts)

    def check(result: GapComparison) -> None:
        missing = {r.id for r in requirements} - {row.requirement_id for row in result.assessments}
        if missing:
            raise ValueError(f"assess every requirement; missing {sorted(missing)}")
        unknown = {k for row in result.assessments for k in row.evidence_ids} - set(facts)
        if unknown:  # a made-up id is a wrong answer, not "no evidence"
            raise ValueError(f"unknown fact ids {sorted(unknown)[:5]}; cite only supplied fact ids")

    return await structured_call(
        llm, system=prompts.GAP_ASSESS_SYSTEM, model=GapComparison, max_tokens=2500,
        schema=schema, check=check,
        payload={"requirements": [{"id": r.id, "text": r.text} for r in requirements],
                 "facts": [{"id": f.id, "text": f.text, "kind": f.kind} for f in facts.values()]},
    )


# --- rendering ----------------------------------------------------------------------------


def render(rows: list[GapAssessment], requirements: list[Requirement], facts: dict[str, GapFact],
           labels: dict[str, str]) -> str:
    by_id = {r.id: r for r in requirements}
    counts = {s: sum(r.status == s for r in rows) for s in ("documented", "partial", "not_documented")}
    summary = (f"**Match summary:** of {len(rows)} key requirements, {counts['documented']} "
               f"{'is' if counts['documented'] == 1 else 'are'} documented in your files, "
               f"{counts['partial']} partly, {counts['not_documented']} not shown.")
    lines = [summary]
    tag = {"must": "", "nice": " (preferred)", "learn": " (you'd learn this on the job)"}
    for status, title in (("not_documented", "Not shown in your files"), ("partial", "Partly documented"),
                          ("documented", "Documented")):
        group = [r for r in rows if r.status == status]
        if not group:
            continue
        lines += ["", f"**{title}**"]
        for row in group:
            requirement = by_id[row.requirement_id]
            parts = [f"**{requirement.label}**{tag[requirement.importance]}"]
            if row.evidence_ids:
                fact = facts[row.evidence_ids[0]]
                parts.append(f"{display_text(fact.text)} [{labels[fact.source]}]")
            else:
                parts.append("[JD]")
            if row.missing:
                parts.append("Not shown: " + "; ".join(row.missing) + ".")
            if row.advice:
                parts.append(row.advice.rstrip(".") + ".")
            lines.append("- " + " ".join(parts[:1]) + ": " + " ".join(parts[1:]))
    lines += ["", "\"Not shown\" means your files don't demonstrate it, not that you lack the skill."]
    return "\n".join(lines)


async def compare_requirements(llm: LLMPort, inventory, jd: str, question: str, *,
                               embedder: EmbedderPort | None = None) -> GapResult:
    statements = _statements(jd)
    facts = build_facts(inventory)
    if not facts:
        raise GapError("Your files don't contain enough readable experience for a skill comparison yet.")
    try:
        requirements = await select_requirements(llm, statements, question)
        catalogue = await shortlist(facts, requirements, embedder)
        budget = getattr(llm, "input_char_budget", None)
        # A small local context window gets requirements in small groups; a cloud model all at once.
        group_size = len(requirements) if not budget else max(1, math.floor(budget / 12_000))
        comparison = GapComparison(assessments=[])
        calls = 1
        for start in range(0, len(requirements), group_size):
            part = await assess(llm, requirements[start:start + group_size], catalogue)
            comparison.assessments += part.assessments
            calls += 1
    except StructuredOutputError as exc:
        log.warning("gap_analysis_failed %s", exc)
        raise GapError("The model couldn't produce a reliable comparison this time. Nothing was guessed; please try again.") from exc
    context = jd + "\n" + "\n".join(f.text for f in facts.values())
    rows = repair(comparison, requirements, catalogue, context)
    labels: dict[str, str] = {}
    sources: list[dict] = []
    for document in inventory.documents:
        if document.source_id not in labels:
            labels[document.source_id] = f"E{len(labels) + 1}"
            sources.append({"label": labels[document.source_id], "filename": document.filename,
                            "section": None, "page": None})
    for fact in facts.values():
        if fact.source not in labels:
            labels[fact.source] = f"E{len(labels) + 1}"
            sources.append({"label": labels[fact.source], "filename": "Your resume", "section": None, "page": None})
    log.info("gap_analysis requirements=%d facts=%d shortlisted=%d calls=%d", len(requirements), len(facts),
             len(catalogue), calls)
    return GapResult(render(rows, requirements, catalogue, labels), sources, rows, calls)
