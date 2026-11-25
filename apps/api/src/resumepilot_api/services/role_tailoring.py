"""Let the model make editorial choices; construct the resume from owned source facts.

A short selection plan replaces asking a small model to reproduce an entire resume.
Fresh tailoring can omit/reorder projects, bullets and skills. Targeted snapshot edits
remain a separate operation and never enter this selection pipeline.
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from resumepilot_api.agent import prompts
from resumepilot_api.domain.resume import Resume, SkillGroup
from resumepilot_api.ports.llm import LLMPort
from resumepilot_api.services.grounding import (
    contains_phrase,
    contains_skill,
    normalized,
)
from resumepilot_api.services.structured import extract_json
from resumepilot_api.services.tailoring_inventory import TailoringInventory

log = logging.getLogger(__name__)
MAX_PLAN_TOKENS = 1400  # stays within the local adapter's 1500-token output reserve
SMALL_MODEL_BUDGET = 40_000  # characters; below this, rank one entry per call
MAX_ENTRIES_PER_RANK_CALL = 14
BULLETS_PER_ENTRY = 2


class RolePlanError(Exception):
    """No verified role-specific selection could be made; don't publish a substitute."""


class PlanModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EntryChoice(PlanModel):
    entry_id: str = Field(min_length=1, max_length=20)
    bullet_ids: list[str] = Field(min_length=1, max_length=6)
    requirement_indices: list[Annotated[int, Field(ge=1, le=6)]] = Field(default_factory=list, max_length=6)
    reason: str = Field(default="", max_length=220)


class RolePlan(PlanModel):
    requirements: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(min_length=1, max_length=6)
    experience: list[EntryChoice] = Field(default_factory=list, max_length=12)
    projects: list[EntryChoice] = Field(default_factory=list, max_length=12)
    skill_ids: list[str] = Field(default_factory=list, max_length=40)
    achievement_ids: list[str] = Field(default_factory=list, max_length=12)
    target_pages: int = Field(default=1, ge=1, le=3)


class JobPriorities(PlanModel):
    requirements: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(min_length=1, max_length=6)
    project_count: int = Field(default=2, ge=0, le=12)
    primary_role: str = "software_engineering"
    role_focus: str = ""


class RequirementSelection(PlanModel):
    requirement_ids: list[str] = Field(min_length=1, max_length=6)
    project_count: int = Field(default=2, ge=0, le=12)
    primary_role: Literal["backend", "frontend", "fullstack", "machine_learning", "data_engineering", "software_engineering", "other"]
    role_focus: str = Field(default="", max_length=300)


class RankedEntry(EntryChoice):
    score: int = Field(ge=0, le=100)
    reason: str = Field(default="", max_length=2000)


class EvidenceRanking(PlanModel):
    ranked: list[RankedEntry] = Field(min_length=1)


class SkillSelection(PlanModel):
    skill_ids: list[str] = Field(default_factory=list, max_length=40)
    achievement_ids: list[str] = Field(default_factory=list, max_length=12)


@dataclass
class TailoredSelection:
    resume: Resume
    plan: RolePlan
    warnings: list[str]
    prompt_chars: int
    model_calls: int


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _unique(items: list[str], label: str) -> None:
    if len(items) != len(set(items)):
        raise RolePlanError(f"Duplicate {label} in the selection plan.")


def validate_plan(plan: RolePlan, inventory: TailoringInventory, jd: str) -> None:
    if not plan.requirements or any(not contains_phrase(quote.rstrip("."), jd) for quote in plan.requirements):
        raise RolePlanError("Each requirement must be an exact quote from the job description.")
    entries = {entry.id: entry for entry in inventory.entries}
    selected = [*plan.experience, *plan.projects]
    _unique([choice.entry_id for choice in selected], "entries")
    if inventory.entries and not selected:
        raise RolePlanError("The selection contains no documented experience or projects.")
    for section in ("experience", "projects"):
        for choice in getattr(plan, section):
            entry = entries.get(choice.entry_id)
            if entry is None or entry.section != section:
                raise RolePlanError(f"Unknown {section} entry {choice.entry_id}.")
            known = {fact.id for fact in entry.bullets}
            _unique(choice.bullet_ids, "bullets")
            if not choice.bullet_ids or set(choice.bullet_ids) - known:
                raise RolePlanError(f"Select nonempty bullet IDs belonging to {choice.entry_id} only.")
            if any(index > len(plan.requirements) for index in choice.requirement_indices):
                raise RolePlanError("A requirement index is outside the quoted requirement list.")
    skills = {f"S{i}.I{j}" for i, group in enumerate(inventory.skills, 1) for j, _ in enumerate(group.items, 1)}
    _unique(plan.skill_ids, "skills")
    if set(plan.skill_ids) - skills:
        raise RolePlanError("Select only documented skill IDs; the JD cannot supply candidate skills.")
    _unique(plan.achievement_ids, "achievements")
    if set(plan.achievement_ids) - {f"A{i}" for i, _ in enumerate(inventory.achievements, 1)}:
        raise RolePlanError("Unknown achievement ID.")


def compose_resume(plan: RolePlan, inventory: TailoringInventory) -> Resume:
    entries = {entry.id: entry for entry in inventory.entries}

    def materialize(choices):
        result = []
        for choice in choices:
            entry = entries[choice.entry_id]
            facts = {fact.id: fact.text for fact in entry.bullets}
            result.append(entry.data.model_copy(update={"bullets": [facts[key] for key in choice.bullet_ids]}, deep=True))
        return result

    # Preserve selected skill/group order; group labels and item text remain source data.
    skill_map = {f"S{i}.I{j}": (i, group.label, value) for i, group in enumerate(inventory.skills, 1)
                 for j, value in enumerate(group.items, 1)}
    groups = {}
    seen_skills = set()
    for key in plan.skill_ids:
        _, label, value = skill_map[key]
        if normalized(value) in seen_skills:
            continue
        seen_skills.add(normalized(value))
        # Groups are keyed by label, so two source groups both called "Additional
        # technologies" (one from the resume, one from notes) print as one line.
        group_key = normalized(label)
        if group_key not in groups:
            groups[group_key] = SkillGroup(label=label, items=[])
        if len(groups[group_key].items) < 40:
            groups[group_key].items.append(value)
    awards = {f"A{i}": item for i, item in enumerate(inventory.achievements, 1)}
    return Resume(
        header=inventory.header.model_copy(deep=True),
        education=[item.model_copy(deep=True) for item in inventory.education],
        experience=materialize(plan.experience), projects=materialize(plan.projects),
        skills=list(groups.values()),
        achievements=[awards[key].model_copy(deep=True) for key in plan.achievement_ids],
    )


def _catalog(inventory: TailoringInventory) -> dict:
    """Exclude immutable contacts and repeated provenance strings from model context."""
    payload = inventory.to_prompt()
    payload.pop("education", None)  # always copied unchanged, never needs model reproduction
    for entry in payload["entries"]:
        entry.pop("url", None)
        entry.pop("location", None)
        # Prior job titles are preserved verbatim in the output, but can prime a 3B
        # ranker to keep that discipline instead of evaluating the actual work facts.
        entry.pop("title", None)
        for fact in entry["bullets"]:
            fact.pop("source", None)
    for group in payload["skills"]:
        for item in group["items"]:
            item.pop("source", None)
    for item in payload["achievements"]:
        item.pop("source", None)
    return payload


def _skills_for_evidence(catalog, selected_evidence, jd):
    """Put demonstrated technologies in front of a small model, not a skills dump.

    These are still the original source-backed IDs. This only narrows/orders cards
    using the evidence the model already selected and explicit terms in the JD.
    It does not infer a new skill or decide whether the user's request is in scope.
    """
    text = "\n".join(" ".join([*entry["tech"], *entry["bullets"]]) for entry in selected_evidence)
    context = text + "\n" + jd
    groups = []
    for group in catalog["skills"]:
        items = []
        for item in group["items"]:
            name = item["text"].split(" (")[0].strip()
            name = re.sub(r"\s+\d+(?:\.\d+)*$", "", name)
            if contains_skill(name, context):
                position = normalized(context).find(normalized(name))
                items.append((position, item))
        if items:
            items.sort(key=lambda pair: pair[0])
            groups.append((items[0][0], {**group, "items": [item for _, item in items]}))
    groups.sort(key=lambda pair: pair[0])
    return [group for _, group in groups] or catalog["skills"]


def _job_statements(jd):
    technical = {"role summary", "responsibilities", "key responsibilities", "what youll do", "what you will do",
                 "required qualifications", "basic qualifications", "minimum qualifications", "qualifications",
                 "requirements", "technical requirements", "required technical background", "what youll bring",
                 "what you will bring", "what were looking for", "skills and experience", "your responsibilities"}
    other = {"about us", "about our organization", "why join us", "benefits", "what we offer", "how you will grow",
             "how youll grow", "equal opportunity", "application process"}
    statements, focused = {}, {}
    active = False
    for line in jd.splitlines():
        heading = normalized(line).strip("#: ").replace("’", "").replace("'", "")
        if heading in technical | other:
            active = heading in technical
            continue
        for paragraph in re.split(r"(?<=[.!?])\s+", line):
            paragraph = paragraph.strip()
            while paragraph:
                end = len(paragraph)
                if end > 450:
                    end = paragraph.rfind(" ", 0, 450)
                    end = end if end > 0 else 450
                value, paragraph = paragraph[:end].strip(), paragraph[end:].strip()
                key = f"J{len(statements) + 1}"
                statements[key] = value
                if active:
                    focused[key] = value
    # Headings describe document structure, not request scope. Unsectioned JDs keep
    # all statements; a sectioned posting avoids forcing marketing into requirement IDs.
    return focused or statements


async def _complete(llm, system, payload, *, max_tokens=MAX_PLAN_TOKENS, schema=None):
    content = _json(payload)
    budget = getattr(llm, "input_char_budget", None)
    if budget and len(system) + len(content) + 250 > budget:
        raise RolePlanError("The selection request exceeds the model context budget.")
    extra = {"json_mode": True} if getattr(llm, "supports_json", False) else {}
    if schema and getattr(llm, "supports_json_schema", False):
        extra["json_schema"] = schema
    reply = await llm.complete(system=system, messages=[{"role": "user", "content": content}],
                               max_tokens=max_tokens, effort="low", **extra)
    try:
        return extract_json(reply)
    except (ValueError, TypeError) as exc:
        raise RolePlanError("The model returned invalid selection JSON.") from exc


def _repair_ranking(ranked: list["RankedEntry"], batch: list[dict], *, fill_skipped: bool = True) -> list["RankedEntry"]:
    """Keep every valid part of a ranking instead of discarding it for one slip.

    Ranking 10-15 entries in one call, a model occasionally cites a bullet id from the
    neighbouring entry or skips an entry. Foreign bullet ids are dropped (they can never move a
    fact to another owner) and duplicates are ignored. Skipped entries are left out when
    `fill_skipped` is False (the caller ranks them in a follow-up call) and otherwise score 0.
    Only a ranking that covers under half the entries is rejected outright.
    """
    supplied = {entry["id"]: [fact["id"] for fact in entry["bullets"]] for entry in batch}
    kept: dict[str, RankedEntry] = {}
    for item in ranked:
        if item.entry_id not in supplied or item.entry_id in kept:
            continue
        ids = [key for key in dict.fromkeys(item.bullet_ids) if key in supplied[item.entry_id]]
        if ids:
            kept[item.entry_id] = item.model_copy(update={"bullet_ids": ids[:3], "requirement_indices": []})
    if len(kept) * 2 < len(supplied):
        raise RolePlanError(f"Rank every supplied entry; only {len(kept)} of {len(supplied)} were ranked validly.")
    for entry_id, facts in supplied.items():
        if entry_id not in kept and fill_skipped:
            log.info("rank_repair entry=%s skipped by the model; scored 0", entry_id)
            kept[entry_id] = RankedEntry(entry_id=entry_id, bullet_ids=facts[:1], score=0)
    return [kept[entry_id] for entry_id in supplied if entry_id in kept]


async def _rank_evidence(llm, catalog, requirements, job_focus, budget):
    """Score all source cards in bounded batches before making the global choice.

    No document is silently cut because it arrived late or retrieval ranked it poorly.
    Every entry and bullet is presented in a ranking batch. The final editor compares
    the strongest ranked facts globally, using the same JD for every batch.
    """
    overhead = len(prompts.ROLE_RANK_SYSTEM) + len(_json({"job_focus": job_focus, "requirements": requirements, "entries": []})) + 500
    room = (budget or 40_000) - overhead
    if room < 1500:
        raise RolePlanError("This job description leaves too little context for candidate evidence.")
    units = []
    for entry in catalog["entries"]:
        card = {**entry, "bullets": []}
        for fact in entry["bullets"]:
            trial = {**card, "bullets": [*card["bullets"], fact]}
            if (len(_json(trial)) > room or len(card["bullets"]) >= 6) and card["bullets"]:
                units.append(card)
                card = {**entry, "bullets": []}
            card["bullets"].append(fact)
        if card["bullets"]:
            units.append(card)
    # A small local model (8k-token window) scores one entry per call reliably; given a long
    # array it copied example IDs or skipped employers. A cloud model compares everything in
    # one call, which is both better (relative ranking) and ~10x fewer requests.
    per_batch = 1 if budget and budget < SMALL_MODEL_BUDGET else MAX_ENTRIES_PER_RANK_CALL
    batches, batch = [], []
    for card in units:
        if batch and (len(batch) >= per_batch or len(_json([*batch, card])) > room):
            batches.append(batch)
            batch = []
        batch.append(card)
    if batch:
        batches.append(batch)
    scores = {}
    entry_scores = {}
    reasons = {}
    requirement_map = {}
    calls = 0
    queue = [(batch, False) for batch in batches]
    while queue:
        batch, follow_up = queue.pop(0)
        payload = {"job_focus": job_focus, "requirements": requirements, "entries": batch}
        schema = EvidenceRanking.model_json_schema()
        schema["properties"]["ranked"].update({"minItems": len(batch), "maxItems": len(batch)})
        properties = schema["$defs"]["RankedEntry"]["properties"]
        schema["$defs"]["RankedEntry"]["properties"] = {key: properties[key] for key in ("entry_id", "bullet_ids", "score")}
        properties["entry_id"]["enum"] = [entry["id"] for entry in batch]
        properties["bullet_ids"]["items"]["enum"] = [fact["id"] for entry in batch for fact in entry["bullets"]]
        ranked = None
        for attempt in range(2):
            try:
                result = await _complete(llm, prompts.ROLE_RANK_SYSTEM, payload, schema=schema)
                calls += 1
                ranked = _repair_ranking(EvidenceRanking.model_validate(result).ranked, batch,
                                         fill_skipped=follow_up or len(batch) == 1)
                break
            except (ValidationError, RolePlanError) as exc:
                if attempt:
                    raise RolePlanError("The model couldn't rank the documented evidence. No resume was saved.") from exc
                payload["correction"] = str(exc)[:250]
        skipped = {card["id"] for card in batch} - {item.entry_id for item in ranked}
        if skipped:
            # Entries the model forgot get their own call instead of a silent 0: the last
            # upload (often the newest, most relevant project) is exactly what gets forgotten.
            log.info("rank_follow_up entries=%s", sorted(skipped))
            queue.append(([card for card in batch if card["id"] in skipped], True))
        for item in ranked:
            entry_id, ids, score = item.entry_id, item.bullet_ids, item.score
            facts = scores.setdefault(entry_id, {})
            if score >= entry_scores.get(entry_id, -1):
                entry_scores[entry_id] = score
                reasons[entry_id] = item.reason[:220]
                requirement_map[entry_id] = item.requirement_indices
            for index, key in enumerate(ids):
                facts[key] = max(facts.get(key, -1), score - index * 0.1)
    choices = {}
    for entry_id, facts in scores.items():
        choices[entry_id] = RankedEntry(entry_id=entry_id, bullet_ids=sorted(facts, key=lambda key: -facts[key])[:3],
                                        requirement_indices=requirement_map[entry_id], reason=reasons[entry_id], score=entry_scores[entry_id])
    return choices, calls


async def select_for_role(
    llm: LLMPort, inventory: TailoringInventory, jd: str, request: str,
    *, target_pages: int | None = None,
) -> TailoredSelection:
    catalog = _catalog(inventory)
    if not inventory.entries:
        raise RolePlanError("No documented experience or project bullets were available for role selection.")
    budget = getattr(llm, "input_char_budget", None)
    # Let the model choose JD statement IDs too. Reproducing requirement prose caused
    # spurious rejections when the 3B model inserted a full stop inside a source clause.
    statements = _job_statements(jd)
    payload = {"jd": jd, "jd_statements": [{"id": key, "text": value} for key, value in statements.items()],
               "request": request, "page_limit": target_pages or 1}
    if getattr(llm, "supports_json_schema", False):
        payload.pop("jd")  # the complete eligible source statements already contain the JD
    requirement_schema = RequirementSelection.model_json_schema()
    requirement_schema["properties"]["requirement_ids"]["items"]["enum"] = list(statements)
    calls = 0
    priorities = None
    for attempt in range(2):
        try:
            data = await _complete(llm, prompts.ROLE_REQUIREMENTS_SYSTEM, payload, max_tokens=600, schema=requirement_schema)
            calls += 1
            if "requirement_ids" in data:
                selected = RequirementSelection.model_validate(data)
                _unique(selected.requirement_ids, "job requirements")
                if set(selected.requirement_ids) - set(statements):
                    raise RolePlanError("Choose only supplied JD statement IDs.")
                priorities = JobPriorities(requirements=[statements[key] for key in selected.requirement_ids],
                                           project_count=selected.project_count, primary_role=selected.primary_role,
                                           role_focus=selected.role_focus)
            else:  # JSON-only providers/test doubles may still return exact source quotes.
                priorities = JobPriorities.model_validate(data)
            if any(not contains_phrase(quote.rstrip("."), jd) for quote in priorities.requirements):
                raise RolePlanError("Copy each requirement exactly from the JD; do not paraphrase it.")
            break
        except (ValidationError, RolePlanError) as exc:
            if attempt:
                raise RolePlanError("The model couldn't produce a valid role-specific selection. No new resume was saved.") from exc
            payload["correction"] = str(exc)[:250]

    job_focus = {"primary_role": priorities.primary_role, "role_focus": priorities.role_focus}
    logging.getLogger("uvicorn.error").info("role_priorities discipline=%s requirement_ids=%s",
                                           priorities.primary_role, data.get("requirement_ids", []))
    ranked, rank_calls = await _rank_evidence(llm, catalog, priorities.requirements, job_focus, budget)
    calls += rank_calls
    projects = [entry for entry in inventory.entries if entry.section == "projects"]
    projects.sort(key=lambda entry: -ranked[entry.id].score)
    projects = projects[:priorities.project_count]
    experience = [entry for entry in inventory.entries if entry.section == "experience"]
    # All actual employment remains, with the most relevant source bullets; do not turn
    # one employer's client work into fabricated standalone jobs or personal projects.
    def employment_order(entry):
        dates = normalized(entry.data.dates)
        years = [int(value) for value in re.findall(r"\b(?:19|20)\d{2}\b", dates)]
        return (bool(re.search(r"\b(?:present|current|ongoing)\b", dates)), max(years, default=0))
    experience.sort(key=employment_order, reverse=True)

    def choice(entry):
        rank = ranked[entry.id]
        ids = list(rank.bullet_ids[:BULLETS_PER_ENTRY])
        if entry.section == "projects":
            # A chosen project's other bullets describe the same relevant work, so when the
            # model names only one, top up from the project's own facts (the measured page
            # fit trims later if space runs out). Work entries keep the model's judgement:
            # a job's generic bullets must not displace its one relevant result.
            ids += [fact.id for fact in entry.bullets if fact.id not in ids][: BULLETS_PER_ENTRY - len(ids)]
        return EntryChoice(entry_id=entry.id, bullet_ids=ids,
                           requirement_indices=rank.requirement_indices, reason=rank.reason)

    plan = RolePlan(requirements=priorities.requirements, experience=[choice(entry) for entry in experience],
                    projects=[choice(entry) for entry in projects], target_pages=target_pages or 1)
    logging.getLogger("uvicorn.error").info("role_evidence choices=%s",
                                           {item.entry_id: item.bullet_ids for item in [*plan.experience, *plan.projects]})
    skill_payload = {"job_focus": job_focus, "requirements": priorities.requirements, "skills": catalog["skills"],
                     "achievements": catalog["achievements"],
                     "selected_evidence": [{"name": entry.name, "tech": getattr(entry.data, "tech", []),
                                            "bullets": [fact.text for fact in entry.bullets
                                                        if fact.id in next(item.bullet_ids for item in [*plan.experience, *plan.projects]
                                                                           if item.entry_id == entry.id)]}
                                           for entry in [*experience, *projects]]}
    skill_payload["skills"] = _skills_for_evidence(catalog, skill_payload["selected_evidence"], jd)
    skill_schema = SkillSelection.model_json_schema()
    for field, allowed in (
        ("skill_ids", [item["id"] for group in skill_payload["skills"] for item in group["items"]]),
        ("achievement_ids", [item["id"] for item in catalog["achievements"]]),
    ):
        if allowed:
            skill_schema["properties"][field]["items"]["enum"] = allowed
        else:
            skill_schema["properties"][field]["maxItems"] = 0
    for attempt in range(2):
        try:
            data = await _complete(llm, prompts.ROLE_SKILLS_SYSTEM, skill_payload, max_tokens=600, schema=skill_schema)
            calls += 1
            skills = SkillSelection.model_validate(data)
            plan.skill_ids, plan.achievement_ids = skills.skill_ids, skills.achievement_ids
            # Selected project stacks are explicit candidate evidence. Include their
            # known skills even if a tiny model accidentally omits the main language.
            known_skills = {normalized(item): f"S{i}.I{j}" for i, group in enumerate(inventory.skills, 1)
                            for j, item in enumerate(group.items, 1)}
            selected_work = "\n".join(fact.text for entry in experience for fact in entry.bullets
                                       if fact.id in next(choice.bullet_ids for choice in plan.experience if choice.entry_id == entry.id))
            for group in skill_payload["skills"]:
                for item in group["items"]:
                    name = re.sub(r"\s+\d+(?:\.\d+)*$", "", item["text"].split(" (")[0].strip())
                    if contains_skill(name, selected_work) and item["id"] not in plan.skill_ids and len(plan.skill_ids) < 20:
                        plan.skill_ids.append(item["id"])
            for entry in projects:
                for technology in entry.data.tech:
                    key = known_skills.get(normalized(technology))
                    if key and key not in plan.skill_ids and len(plan.skill_ids) < 40:
                        plan.skill_ids.append(key)
            validate_plan(plan, inventory, jd)
            if inventory.skills and not plan.skill_ids:
                raise RolePlanError("Select at least one documented skill relevant to the job.")
            break
        except (ValidationError, RolePlanError) as exc:
            if attempt:
                raise RolePlanError("The model couldn't select verified skills. No resume was saved.") from exc
            skill_payload["correction"] = str(exc)[:250]
    result = compose_resume(plan, inventory)
    if not any(entry.bullets for entry in [*result.experience, *result.projects]):
        raise RolePlanError("No supported narrative content was selected.")
    log.info("role_selection entries=%d projects=%d bullets=%d calls=%d", len(inventory.entries), len(result.projects),
             sum(len(item.bullets) for item in [*result.experience, *result.projects]), calls)
    return TailoredSelection(result, plan, list(inventory.warnings), len(_json(catalog)), calls)
