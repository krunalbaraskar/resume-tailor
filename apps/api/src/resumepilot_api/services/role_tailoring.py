"""Let the model make editorial choices; construct the resume from owned source facts.

A short selection plan replaces asking a small model to reproduce an entire resume.
Fresh tailoring can omit/reorder projects, bullets and skills. Targeted snapshot edits
remain a separate operation and never enter this selection pipeline.
"""

import itertools
import json
import logging
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from resumepilot_api.agent import prompts
from resumepilot_api.domain.resume import Resume, SkillGroup
from resumepilot_api.ports.llm import LLMError, LLMPort
from resumepilot_api.services.bullet_diversity import may_repeat, restates
from resumepilot_api.services.claims import known_technology
from resumepilot_api.services.grounding import (
    contains_phrase,
    contains_skill,
    normalized,
)
from resumepilot_api.services.polish import introduces, label_key, skill_key
from resumepilot_api.services.structured import extract_json
from resumepilot_api.services.tailoring_inventory import TailoringInventory

log = logging.getLogger(__name__)
MAX_PLAN_TOKENS = 1400  # stays within the local adapter's 1500-token output reserve
SMALL_MODEL_BUDGET = 40_000  # characters; below this, rank one entry per call
MAX_ENTRIES_PER_RANK_CALL = 14
MAX_RANKED_BULLETS = 6  # per entry, in the model's relevance order
# Bullets offered per page. Deliberately a little more than a typical page holds: the PDF is
# measured afterwards and the least relevant bullets are trimmed until it fits, so a sparse
# candidate gets a full page instead of two bullets per entry.
BULLETS_PER_PAGE = 18
MAX_SKILLS = 24
REPEAT_CHECKS = 2  # a replacement bullet is compared once more, then the selection stands
# Name, contacts, education and achievements are always on the resume; the model only orders
# achievements. Page fitting may still drop the last ones, never below one.
MAX_ACHIEVEMENTS = 6
# Labels a skills line may use besides the candidate's own group labels. Labels are layout,
# not claims: only the skills under them come from the candidate's files.
SKILL_CATEGORIES = ("Languages", "Frontend", "Backend & APIs", "Mobile", "Databases", "Cloud & DevOps",
                    "Testing & Tools", "Data & ML", "Enterprise Integration", "CS Fundamentals", "Other")
_EXPLICIT_PROJECT_COUNT = re.compile(
    r"\b(?:no|zero|without|skip|exclude|remove|drop|only|single|\d+|one|two|three|four|five)\s+(?:\w+\s+)?projects?\b",
    re.IGNORECASE)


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
    # skill id -> display group label chosen for this job (falls back to the source label).
    skill_labels: dict[str, str] = Field(default_factory=dict)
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


class SkillGroupChoice(PlanModel):
    label: str = Field(min_length=1, max_length=60)
    skill_ids: list[str] = Field(min_length=1, max_length=30)


class SkillSelection(PlanModel):
    # Cloud models return grouped skills; small local models and older doubles a flat list.
    skill_ids: list[str] = Field(default_factory=list, max_length=40)
    skill_groups: list[SkillGroupChoice] = Field(default_factory=list, max_length=8)
    achievement_ids: list[str] = Field(default_factory=list, max_length=12)


class SameWork(PlanModel):
    same: list[str] = Field(default_factory=list, max_length=60)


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
        label = plan.skill_labels.get(key) or label
        if normalized(label) == "additional technologies":
            label = "Technologies"
        if skill_key(value) in seen_skills:
            continue
        seen_skills.add(skill_key(value))
        # Groups are keyed by what their label means: "Additional technologies" from the resume
        # and from notes, or "Backend Development" and "Backend & APIs", print as one line.
        group_key = label_key(label)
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


_TECHNICAL_HEADINGS = {
    "role summary", "responsibilities", "key responsibilities", "what youll do", "what you will do",
    "required qualifications", "basic qualifications", "minimum qualifications", "qualifications",
    "preferred qualifications", "requirements", "technical requirements", "required technical background",
    "what youll bring", "what you will bring", "what were looking for", "what we are looking for",
    "skills and experience", "your responsibilities", "about the role", "the role", "role overview",
    "must have", "must haves", "nice to have", "good to have", "bonus points",
    "required skills", "preferred skills", "desired skills", "key skills", "skills", "who you are",
    "responsibilities and requirements", "duties", "key duties", "your role", "what youll work on",
}
_OTHER_HEADINGS = {
    "about us", "about our organization", "why join us", "benefits", "what we offer", "how you will grow",
    "how youll grow", "equal opportunity", "application process",
}
# Company marketing, logistics and onboarding schedules: never candidate requirements.
_OTHER_HEADING = re.compile(
    r"^(?:about\b|benefits|perks|what we offer|compensation|salary|stipend|location|how to apply|"
    r"application|equal opportunity|monthly plan|month \d+|week \d+|internship (?:period|plan|timeline|"
    r"structure|duration)|timeline|schedule|onboarding|our (?:culture|values|team|mission|story)|"
    r"why (?:join|work)|who we are|life at|company overview|working hours|duration)\b")
_LIST_MARKER = re.compile(r"^\s*(?:[●•▪◦‣∙·■□►➢✓✔*–—-]|\d{1,2}[.)])\s+")


def _heading_kind(line: str) -> str | None:
    """'technical' / 'other' for a section heading line, None for content."""
    text = normalized(_LIST_MARKER.sub("", line)).strip("#: ").replace("’", "").replace("'", "")
    if text in _TECHNICAL_HEADINGS:
        return "technical"
    if text in {"job description", "description", "overview", "job details"}:
        return "neutral"  # usually introduces marketing copy; doesn't change the section state
    if text in _OTHER_HEADINGS:
        return "other"
    # "About Gracenote:", "Monthly Plan:", "Month 1: Onboarding & Foundation". Short lines only,
    # so a requirement sentence that happens to start with "Location" is still content.
    if _OTHER_HEADING.match(text) and (line.rstrip().endswith(":") or len(text.split()) <= 6):
        return "other"
    return None


def _jd_lines(jd: str) -> list[str]:
    """Join visual line wraps (a PDF-pasted JD breaks sentences mid-clause) into logical lines.

    A line continues the previous one when the previous didn't end a sentence or heading and the
    line isn't a new list item or heading, and either starts in lowercase or follows a long
    (wrapped-width) line. Short unpunctuated list lines ("Python" / "SQL") stay separate.
    """
    result: list[str] = []
    for raw in jd.splitlines():
        line = raw.strip()
        if not line:
            result.append("")
            continue
        previous = result[-1] if result else ""
        if (previous and not previous.endswith((".", "!", "?", ":", ";")) and not _heading_kind(previous)
                and not _heading_kind(line) and not _LIST_MARKER.match(line)
                and (line[:1].islower() or line[:1] in "(&," or len(previous) >= 60)):
            result[-1] = previous + " " + line
        else:
            result.append(line)
    return result


def _job_statements(jd):
    statements, focused = {}, {}
    active = False
    for line in _jd_lines(jd):
        kind = _heading_kind(line)
        if kind:
            active = active if kind == "neutral" else kind == "technical"
            continue
        line = _LIST_MARKER.sub("", line)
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

    An entry too long for one card is split into several cards with the SAME entry id. Their
    bullet ids are pooled per entry and several rankings of one entry are merged (stronger
    card first); keying cards by id used to keep only the last card's bullets, so most of a
    long job's facts could never be selected.
    """
    supplied: dict[str, list[str]] = {}
    for entry in batch:
        supplied.setdefault(entry["id"], []).extend(fact["id"] for fact in entry["bullets"])
    kept: dict[str, RankedEntry] = {}
    for item in ranked:
        if item.entry_id not in supplied:
            continue
        ids = [key for key in dict.fromkeys(item.bullet_ids) if key in supplied[item.entry_id]]
        if not ids:
            continue
        prior = kept.get(item.entry_id)
        if prior is None:
            kept[item.entry_id] = item.model_copy(update={"bullet_ids": ids[:MAX_RANKED_BULLETS],
                                                          "requirement_indices": []})
            continue
        # Another card of the same entry: the stronger card's picks lead.
        lead, follow = (prior.bullet_ids, ids) if prior.score >= item.score else (ids, prior.bullet_ids)
        kept[item.entry_id] = prior.model_copy(update={
            "bullet_ids": list(dict.fromkeys([*lead, *follow]))[:MAX_RANKED_BULLETS],
            "score": max(prior.score, item.score)})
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
    # A small local model reads 6 facts per card reliably; a cloud model must see a whole job
    # at once to compare its bullets (a job documented in several notes can have 25+).
    small = bool(budget and budget < SMALL_MODEL_BUDGET)
    facts_per_card = 6 if small else 60
    units = []
    for entry in catalog["entries"]:
        card = {**entry, "bullets": []}
        for fact in entry["bullets"]:
            trial = {**card, "bullets": [*card["bullets"], fact]}
            if (len(_json(trial)) > room or len(card["bullets"]) >= facts_per_card) and card["bullets"]:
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
        entry_ids = list(dict.fromkeys(entry["id"] for entry in batch))
        schema["properties"]["ranked"].update({"minItems": len(entry_ids), "maxItems": len(batch)})
        properties = schema["$defs"]["RankedEntry"]["properties"]
        schema["$defs"]["RankedEntry"]["properties"] = {key: properties[key] for key in ("entry_id", "bullet_ids", "score")}
        properties["entry_id"]["enum"] = entry_ids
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
        choices[entry_id] = RankedEntry(entry_id=entry_id,
                                        bullet_ids=sorted(facts, key=lambda key: -facts[key])[:MAX_RANKED_BULLETS],
                                        requirement_indices=requirement_map[entry_id], reason=reasons[entry_id], score=entry_scores[entry_id])
    return choices, calls


def _jd_terms(inventory: TailoringInventory, jd: str) -> list[str]:
    """The candidate's documented technologies that the JD names (string match on both sides)."""
    names = [item for group in inventory.skills for item in group.items]
    names += [tech for entry in inventory.entries for tech in getattr(entry.data, "tech", []) or []]
    terms = {re.sub(r"\s+v?\d+(?:\.\d+)*[a-z]?$", "", name.split(" (")[0].strip()) for name in names}
    return sorted(term for term in terms if 1 < len(term) <= 40 and contains_skill(term, jd))


def _allocate_bullets(entries, ranked, budget: int, jd_terms: list[str] | tuple = (),
                      same_work: frozenset[frozenset[str]] | set[frozenset[str]] = frozenset()) -> dict[str, list[str]]:
    """Spend one page's bullet budget across the chosen entries, best evidence first.

    Each job gets its most relevant bullet and each project two; the rest goes round-robin in
    score order, so the strongest entry fills up first and a candidate with one job gets 5-6
    bullets for it, not 2. Caps depend on how many entries share the page, and weak entries
    stay short. A bullet that restates one already chosen for the same entry (notes often
    hold several phrasings of one contribution) is skipped, as is one the model found to be the
    same work (`same_work`, pairs of bullet ids). Jobs draw only on bullets the
    model ranked relevant; projects may top up from their own facts, since all of a chosen
    project's bullets describe the relevant work. The PDF is measured afterwards and trimmed
    from the least relevant end if this overshoots the page.
    """
    jobs = sum(entry.section == "experience" for entry in entries)
    projects = len(entries) - jobs
    texts = {fact.id: fact.text for entry in entries for fact in entry.bullets}
    queues, caps, floors = {}, {}, {}
    for entry in entries:
        rank = ranked[entry.id]
        queue = [key for key in rank.bullet_ids if key in texts]
        if entry.section == "projects":
            queue += [fact.id for fact in entry.bullets if fact.id not in queue]
            # A project opens with what it is; details of its internals mean little before that.
            queue.sort(key=lambda key: not introduces(entry.name, texts[key]))
            cap, floor = (4 if projects <= 2 else 3), 2
        else:
            cap, floor = (6 if jobs == 1 else 5 if jobs == 2 else 4), 1
        if rank.score < 30:
            cap = floor
        elif rank.score < 50:
            cap = min(cap, floor + 1)
        queues[entry.id], caps[entry.id], floors[entry.id] = queue, cap, floor
    chosen: dict[str, list[str]] = {entry.id: [] for entry in entries}

    def take(entry_id: str) -> bool:
        while queues[entry_id]:
            key = queues[entry_id].pop(0)
            if not any(frozenset((key, other)) in same_work or restates(texts[key], texts[other])
                       for other in chosen[entry_id]):
                chosen[entry_id].append(key)
                return True
        return False

    for entry in entries:
        for _ in range(floors[entry.id]):
            take(entry.id)
    total = sum(len(ids) for ids in chosen.values())
    order = sorted(entries, key=lambda entry: -ranked[entry.id].score)

    def fill() -> None:
        nonlocal total
        grew = True
        while grew and total < budget:
            grew = False
            for entry in order:
                if total >= budget:
                    break
                if len(chosen[entry.id]) < caps[entry.id] and take(entry.id):
                    total += 1
                    grew = True

    fill()
    if total < budget - 4 and jd_terms:
        # A stingy ranking (seen live: 3 bullets for the one relevant job, a third of the page
        # empty) leaves room. A relevant job may then add its other bullets that use a
        # technology the JD itself names (grounded relevance, not padding), in source order:
        # the uploaded resume's own bullets first, then the notes.
        for entry in order:
            if entry.section == "experience" and ranked[entry.id].score >= 60:
                queues[entry.id] += [fact.id for fact in entry.bullets
                                     if fact.id not in chosen[entry.id] and fact.id not in queues[entry.id]
                                     and any(contains_skill(term, fact.text) for term in jd_terms)]
        fill()
    if total < budget - 4:
        # Still room: a job shown with a single line looks abandoned, so even a weakly related
        # one gets a second: what the model ranked next, or a bullet that uses a technology the
        # JD names. Nothing unrelated is added, and on a full page it stays at one.
        for entry in order:
            if entry.section == "experience" and len(chosen[entry.id]) == 1:
                queues[entry.id] += [fact.id for fact in entry.bullets if fact.id not in chosen[entry.id]
                                     and any(contains_skill(term, fact.text) for term in jd_terms)]
                total += take(entry.id)
    return chosen


async def _same_work(llm, pairs: list[tuple[str, str]], texts: dict[str, str]) -> set[frozenset[str]]:
    """The pairs of bullets that tell one achievement twice, in the model's judgement.

    An extra check: if the call fails, the selection is used as it is.
    """
    ids = {f"R{index}": pair for index, pair in enumerate(pairs, 1)}
    schema = SameWork.model_json_schema()
    schema["properties"]["same"]["items"]["enum"] = list(ids)
    try:
        data = await _complete(llm, prompts.SAME_WORK_SYSTEM, {"pairs": [
            {"id": key, "a": texts[a], "b": texts[b]} for key, (a, b) in ids.items()]}, max_tokens=300, schema=schema)
        same = SameWork.model_validate(data).same
    except (LLMError, RolePlanError, ValidationError) as exc:
        log.warning("repeat_check_skipped %s", str(exc)[:200])
        return set()
    return {frozenset(ids[key]) for key in same if key in ids}


async def _allocate_distinct(llm, entries, ranked, budget: int, jd_terms) -> tuple[dict[str, list[str]], int]:
    """Allocate the page, then replace any bullet that repeats another one's achievement.

    The model is asked only when two chosen bullets of one entry look alike, so most builds make
    no extra call.
    """
    texts = {fact.id: fact.text for entry in entries for fact in entry.bullets}
    same: set[frozenset[str]] = set()
    compared: set[frozenset[str]] = set()
    allocation = _allocate_bullets(entries, ranked, budget, jd_terms)
    calls = 0
    for _ in range(REPEAT_CHECKS):
        pairs = [(a, b) for ids in allocation.values() for a, b in itertools.combinations(ids, 2)
                 if frozenset((a, b)) not in compared and may_repeat(texts[a], texts[b])]
        if not pairs:
            break
        compared.update(map(frozenset, pairs))
        found = await _same_work(llm, pairs, texts)
        calls += 1
        if not found:
            break
        log.info("repeated_work pairs=%s", sorted(sorted(pair) for pair in found))
        same |= found
        allocation = _allocate_bullets(entries, ranked, budget, jd_terms, same)
    return allocation, calls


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
    project_count = priorities.project_count
    if not _EXPLICIT_PROJECT_COUNT.search(request):
        # The user didn't name a number: a model's "0 projects" or "1 project" just leaves the
        # page empty. Show at least two documented projects that are at least transferable
        # (score >= 40); never pad the page with unrelated ones.
        useful = sum(ranked[entry.id].score >= 40 for entry in projects)
        project_count = max(project_count, min(2, useful))
    projects = projects[:project_count]
    experience = [entry for entry in inventory.entries if entry.section == "experience"]
    # All actual employment remains, with the most relevant source bullets; do not turn
    # one employer's client work into fabricated standalone jobs or personal projects.
    def employment_order(entry):
        dates = normalized(entry.data.dates)
        years = [int(value) for value in re.findall(r"\b(?:19|20)\d{2}\b", dates)]
        return (bool(re.search(r"\b(?:present|current|ongoing)\b", dates)), max(years, default=0))
    experience.sort(key=employment_order, reverse=True)

    allocation, repeat_calls = await _allocate_distinct(
        llm, [*experience, *projects], ranked, BULLETS_PER_PAGE * (target_pages or 1), _jd_terms(inventory, jd))
    calls += repeat_calls

    def choice(entry):
        rank = ranked[entry.id]
        return EntryChoice(entry_id=entry.id, bullet_ids=allocation[entry.id],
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
    small = bool(budget and budget < SMALL_MODEL_BUDGET)
    allowed_ids = None
    if small:
        # A small model gets a short, pre-filtered list (a 3B model given 60 skills copies them all).
        skill_payload["skills"] = _skills_for_evidence(catalog, skill_payload["selected_evidence"], jd)
    allowed_ids = [item["id"] for group in skill_payload["skills"] for item in group["items"]]
    own_labels = [group.label for group in inventory.skills if normalized(group.label) != "additional technologies"]
    # The candidate's own wording wins over a standard label that means the same.
    taken = {label_key(label) for label in own_labels}
    labels = list(dict.fromkeys([*own_labels, *(label for label in SKILL_CATEGORIES if label_key(label) not in taken)]))[:24]
    skill_schema = SkillSelection.model_json_schema()
    achievement_ids = [item["id"] for item in catalog["achievements"]]
    if achievement_ids:
        skill_schema["properties"]["achievement_ids"]["items"]["enum"] = achievement_ids
    else:
        skill_schema["properties"]["achievement_ids"]["maxItems"] = 0
    if small:
        skill_schema["properties"].pop("skill_groups")
        skill_schema.pop("$defs", None)
        if allowed_ids:
            skill_schema["properties"]["skill_ids"]["items"]["enum"] = allowed_ids
        else:
            skill_schema["properties"]["skill_ids"]["maxItems"] = 0
    else:
        # The whole documented catalogue: relevance is judged by the model, not by whether a
        # skill's name happens to appear in the JD or the chosen bullets (that dropped
        # TypeScript/Jest/React Native for a React job).
        skill_payload["labels"] = labels
        skill_schema["properties"].pop("skill_ids")
        group_schema = skill_schema["$defs"]["SkillGroupChoice"]["properties"]
        group_schema["label"]["enum"] = labels
        if allowed_ids:
            group_schema["skill_ids"]["items"]["enum"] = allowed_ids
        else:
            skill_schema["properties"]["skill_groups"]["maxItems"] = 0
    for attempt in range(2):
        try:
            data = await _complete(llm, prompts.ROLE_SKILLS_SYSTEM, skill_payload, max_tokens=900, schema=skill_schema)
            calls += 1
            skills = SkillSelection.model_validate(data)
            # A repeated or made-up id is dropped, not a reason to lose the whole build.
            plan.achievement_ids = [key for key in dict.fromkeys(skills.achievement_ids) if key in achievement_ids]
            if skills.skill_groups:
                ids: list[str] = []
                plan.skill_labels = {}
                for group in skills.skill_groups:
                    for key in group.skill_ids:
                        if key not in ids:
                            ids.append(key)
                            if group.label in labels:
                                plan.skill_labels[key] = group.label
                plan.skill_ids = ids[:MAX_SKILLS]
            else:
                plan.skill_ids = [key for key in dict.fromkeys(skills.skill_ids) if key in allowed_ids][:MAX_SKILLS]
            if not small:
                # Grounded safety net (a fallback model dropped React Native while two chosen
                # bullets were React Native work): a skill from the candidate's own labelled
                # skills list that the selected bullets literally use is always listed, under
                # its own label. Notes-only "Additional technologies" are left to the model.
                chosen_text = "\n".join(fact.text for entry in [*experience, *projects] for fact in entry.bullets
                                        if fact.id in allocation[entry.id])
                # A chosen project's own stated stack counts too ("CP2077 | Python, discord.py"):
                # a live build listed C++ but not Python next to two Python projects.
                chosen_text += "\n" + "\n".join(", ".join(entry.data.tech) for entry in projects)
                skill_text = {f"S{i}.I{j}": item for i, group in enumerate(inventory.skills, 1)
                              for j, item in enumerate(group.items, 1)}
                listed = {normalized(skill_text[key]) for key in plan.skill_ids if key in skill_text}
                for i, group in enumerate(inventory.skills, 1):
                    if normalized(group.label) in {"additional technologies", "coursework"}:
                        continue
                    for j, item in enumerate(group.items, 1):
                        name = re.sub(r"\s+\d+(?:\.\d+)*$", "", item.split(" (")[0].strip())
                        # Widely known technologies only: a niche library (discord.py) the model
                        # left out is already named beside its project.
                        if (len(plan.skill_ids) < MAX_SKILLS and normalized(item) not in listed
                                and (known_technology(name) or contains_skill(name, jd))
                                and contains_skill(name, chosen_text)):
                            plan.skill_ids.append(f"S{i}.I{j}")
                            listed.add(normalized(item))
            if small:
                # Selected stacks are explicit candidate evidence. Include their known skills
                # even if a tiny model accidentally omits the main language.
                known_skills = {normalized(item): f"S{i}.I{j}" for i, group in enumerate(inventory.skills, 1)
                                for j, item in enumerate(group.items, 1)}
                selected_work = "\n".join(fact.text for entry in experience for fact in entry.bullets
                                           if fact.id in allocation[entry.id])
                for group in skill_payload["skills"]:
                    for item in group["items"]:
                        name = re.sub(r"\s+\d+(?:\.\d+)*$", "", item["text"].split(" (")[0].strip())
                        if contains_skill(name, selected_work) and item["id"] not in plan.skill_ids and len(plan.skill_ids) < 20:
                            plan.skill_ids.append(item["id"])
                for entry in projects:
                    for technology in entry.data.tech:
                        key = known_skills.get(normalized(technology))
                        # Well-known ones only: a project's whole package list is not a skills section.
                        if (key and key not in plan.skill_ids and len(plan.skill_ids) < MAX_SKILLS
                                and (known_technology(technology) or contains_skill(technology, jd))):
                            plan.skill_ids.append(key)
            validate_plan(plan, inventory, jd)
            if inventory.skills and not plan.skill_ids:
                raise RolePlanError("Select at least one documented skill relevant to the job.")
            break
        except (ValidationError, RolePlanError) as exc:
            log.warning("skill_selection_invalid attempt=%d error=%s", attempt + 1, str(exc)[:200])
            if attempt:
                # The evidence is chosen and checked; only the skills line is missing. List the
                # documented skills that the evidence or the job names.
                plan.skill_labels, plan.achievement_ids = {}, []
                plan.skill_ids = [item["id"] for group in _skills_for_evidence(
                    catalog, skill_payload["selected_evidence"], jd) for item in group["items"]
                    if known_technology(item["text"]) or contains_skill(item["text"], jd)][:MAX_SKILLS]
                validate_plan(plan, inventory, jd)
                break
            skill_payload["correction"] = str(exc)[:250]
    chosen = list(dict.fromkeys(plan.achievement_ids))
    plan.achievement_ids = [*chosen, *(key for key in (f"A{i}" for i in range(1, len(inventory.achievements) + 1))
                                       if key not in chosen)][:MAX_ACHIEVEMENTS]
    result = compose_resume(plan, inventory)
    if not any(entry.bullets for entry in [*result.experience, *result.projects]):
        raise RolePlanError("No supported narrative content was selected.")
    log.info("role_selection entries=%d projects=%d bullets=%d calls=%d", len(inventory.entries), len(result.projects),
             sum(len(item.bullets) for item in [*result.experience, *result.projects]), calls)
    return TailoredSelection(result, plan, list(inventory.warnings), len(_json(catalog)), calls)
