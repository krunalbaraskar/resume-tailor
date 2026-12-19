"""Let the model reason about an edit over the real material; let code keep it honest.

A chat request ("keep the work experience as in my resume", "more about my internship", "fill
the page") is not matched to a list of commands. The model reads the request together with:

- the resume version being edited, line by line, and the state of its page;
- everything the candidate's own files document for each entry, marking what their uploaded
  resume says word for word;
- passages found by hybrid search (RAG) for this request;
- the job description and the recent conversation;

and decides what the resume should contain. The assistant (services/assistant.py) first works out
what the request means and which entries and material it needs (EditGoal); then, reading only
that material, the model decides what those entries should say (EditPlan). A small model shown
everything at once drifts into rewriting whatever it sees. Its answer names lines by id, so a
claim is always tied to the file it came from. Code then enforces what the model cannot be
trusted with:

- a line can only go to the entry it belongs to;
- reworded text is checked against its source line (services/claims.py), else the source is used;
- whatever the plan does not mention stays exactly as it was, so an edit to one job can never
  drop another section (regenerating the whole resume used to do that).
"""

import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from resumepilot_api.agent import prompts
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.domain.latex_render import (
    BOTTOM_MARGIN_PT,
    display_text,
    keeps_stacks,
)
from resumepilot_api.domain.resume import Layout, Resume
from resumepilot_api.ports.llm import LLMPort
from resumepilot_api.services.bullet_diversity import restates
from resumepilot_api.services.claims import (
    check_extracted,
    check_rewrite,
    present,
)
from resumepilot_api.services.grounding import (
    contains_skill,
    is_instruction,
    normalized,
    safe_source,
)
from resumepilot_api.services.intent import EditGoal
from resumepilot_api.services.removal_targets import tokens
from resumepilot_api.services.resume_edits import EditError
from resumepilot_api.services.structured import payload_size, structured_call
from resumepilot_api.services.tailoring_inventory import (
    LEFTOVER_SUFFIX,
    TailoringInventory,
)

log = logging.getLogger(__name__)

CLOUD_EDIT_CHARS = 60_000
MAX_EDIT_TOKENS = 1500  # ids are short; stays within the local adapter's output reserve
MAX_BULLETS = 10  # domain limit per entry
MAX_ADDED = 3  # "more" adds a few lines; "everything" adds all
MAX_OFFERED_SMALL = 10  # further lines of one entry a small model compares reliably
NARRATIVE = {"experience": ("W", "company"), "projects": ("P", "name")}


class EditLine(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(min_length=1, max_length=20)
    text: str = Field(default="", max_length=400)


class EntryEdit(BaseModel):
    """`lines` is a list of ids; text appears only in `reword`. Copying every line's text made a
    7B model overflow its reply on a job with 28 documented lines."""
    model_config = ConfigDict(extra="ignore")
    entry: str = Field(min_length=1, max_length=10)
    lines: list[EditLine] = Field(default_factory=list, max_length=40)

    @model_validator(mode="before")
    @classmethod
    def _ids_to_lines(cls, data):
        if not isinstance(data, dict) or not isinstance(data.get("lines"), list):
            return data
        reword = {row["id"]: row.get("text", "") for row in data.get("reword") or [] if isinstance(row, dict) and "id" in row}
        return {**data, "lines": [{"id": row, "text": reword.get(row, "")} if isinstance(row, str) else row
                                  for row in data["lines"]]}


def plan_schema(entries: list[str], ids: list[str]) -> dict:
    line = {"type": "string", "enum": ids or ["none"]}
    reword = {"type": "object", "required": ["id", "text"], "properties": {"id": line, "text": {"type": "string", "maxLength": 320}}}
    change = {"type": "object", "required": ["entry", "lines", "reword"], "properties": {
        "entry": {"type": "string", "enum": entries or ["none"]},
        "lines": {"type": "array", "items": line, "minItems": 1, "maxItems": 24},
        "reword": {"type": "array", "items": reword, "maxItems": 10}}}
    return {"type": "object", "required": ["changes", "order"], "properties": {
        "changes": {"type": "array", "items": change, "maxItems": max(len(entries), 1)},
        "order": {"type": "array", "items": {"type": "string", "enum": entries or ["none"]}, "maxItems": 24}}}


class EditPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")
    changes: list[EntryEdit] = Field(default_factory=list, max_length=14)
    order: list[str] = Field(default_factory=list, max_length=24)


@dataclass
class Line:
    text: str
    owner: str  # entry id; "SKILLS" may go to any skills group; "" is a retrieved passage
    value: Any = None  # the education / achievement object behind the line
    passage: str = ""
    where: str = ""


@dataclass
class Slot:
    """One thing the model may edit: a job, project, skills group, or a whole list section."""
    id: str
    section: str
    name: str
    data: Any
    on_resume: bool
    current: list[str] = field(default_factory=list)
    documented: list[str] = field(default_factory=list)
    original: set[str] = field(default_factory=set)  # lines the uploaded resume states
    source_order: dict[str, int] = field(default_factory=dict)


@dataclass
class Catalog:
    slots: dict[str, Slot]
    lines: dict[str, Line]
    pool: list[str]  # documented skills not on the resume yet


@dataclass
class EditResult:
    resume: Resume
    summary: list[str]
    goal: EditGoal
    plan: EditPlan
    reverted: int = 0  # rewordings that added something the source doesn't say
    text_size: str = "unchanged"
    fill_page: bool = False


def _alike(first: str, second: str) -> bool:
    """Same word, allowing the typos people make in a chat box ("experiece")."""
    return first == second or (min(len(first), len(second)) >= 5
                               and SequenceMatcher(None, first, second).ratio() >= 0.84)


# Words people use about the document itself. A project called "Resume Tailor" or "Page Builder"
# is not named by "fill the resume gap"; its full name still is.
_DOCUMENT_WORDS = {"resume", "cv", "page", "project", "projects", "experience", "work", "job", "skills", "section",
                   "the", "and", "for", "with", "app", "application", "system", "tool", "web", "data", "development",
                   "software", "engineering", "full", "stack", "open", "source"}


def mentioned(name: str, request: str) -> bool:
    """Does the request name this entry? Used to rank context and to permit a removal."""
    asked = tokens(request)
    compact = "".join(tokens(name))
    if len(compact) >= 5 and compact in "".join(asked):
        return True
    words = [word for word in tokens(name) if len(word) >= 3 and word not in _DOCUMENT_WORDS]
    if not words:
        return False
    return any(_alike(words[0], word) for word in asked) or sum(
        any(_alike(word, other) for other in asked) for word in words) * 2 > len(words)


def _award_text(item) -> str:
    return " ".join(part for part in (item.title, item.description, item.date) if part)


def _school_text(item) -> str:
    return ", ".join(part for part in (item.institution, item.degree, item.dates, item.location) if part)


def build_catalog(resume: Resume, inventory: TailoringInventory, evidence: list[Evidence]) -> Catalog:
    base = next((doc.source_id for doc in inventory.documents if doc.kind == "base"), None)
    slots: dict[str, Slot] = {}
    lines: dict[str, Line] = {}
    for section, (prefix, anchor) in NARRATIVE.items():
        documented = {normalized(entry.name): entry for entry in inventory.entries if entry.section == section}
        rows = [(item, True) for item in getattr(resume, section)]
        here = {normalized(getattr(item, anchor)) for item, _ in rows}
        rows += [(entry.data, False) for key, entry in documented.items() if key not in here]
        for index, (item, on_resume) in enumerate(rows, 1):
            slot = Slot(f"{prefix}{index}", section, getattr(item, anchor), item, on_resume)
            slots[slot.id] = slot
            if on_resume:
                for number, bullet in enumerate(item.bullets, 1):
                    key = f"{slot.id}.c{number}"
                    lines[key] = Line(bullet, slot.id)
                    slot.current.append(key)
            source = documented.get(normalized(slot.name))
            for fact in source.bullets if source else []:
                stated = bool(base and fact.source.removesuffix(LEFTOVER_SUFFIX) == base)
                text = display_text(fact.text)
                same = next((key for key in slot.current if normalized(lines[key].text.rstrip(".")) == normalized(text.rstrip("."))), None)
                key = same or f"{slot.id}.d{len(slot.documented) + 1}"
                if not same:
                    lines[key] = Line(text, slot.id)
                    slot.documented.append(key)
                if stated:
                    slot.original.add(key)
                    slot.source_order.setdefault(key, len(slot.source_order))
    for slot_id, section, prefix, text_of in (("EDU", "education", "E", _school_text), ("ACH", "achievements", "A", _award_text)):
        slot = Slot(slot_id, section, section, None, True)
        current = list(getattr(resume, section))
        extra = [item for item in getattr(inventory, section)
                 if not any(normalized(text_of(item)) == normalized(text_of(other)) for other in current)]
        stated = {normalized(text_of(item)) for item in getattr(inventory, section)}
        for index, item in enumerate([*current, *extra], 1):
            key = f"{prefix}{index}"
            lines[key] = Line(text_of(item), slot_id, value=item)
            (slot.current if index <= len(current) else slot.documented).append(key)
            if normalized(text_of(item)) in stated:
                slot.original.add(key)
        if slot.current or slot.documented:
            slots[slot_id] = slot
    listed = {normalized(item) for group in resume.skills for item in group.items}
    for index, group in enumerate(resume.skills, 1):
        slot = Slot(f"S{index}", "skills", group.label, group, True)
        for number, item in enumerate(group.items, 1):
            lines[f"S{index}.{number}"] = Line(item, slot.id)
            slot.current.append(f"S{index}.{number}")
        slots[slot.id] = slot
    pool = []
    for group in inventory.skills:
        for item in group.items:
            if normalized(item) not in listed:
                listed.add(normalized(item))
                pool.append(f"K{len(pool) + 1}")
                lines[pool[-1]] = Line(item, "SKILLS", where=group.label)
    for slot in slots.values():
        if slot.section == "skills":
            group = next((group for group in inventory.skills if normalized(group.label) == normalized(slot.name)), None)
            uploaded = {normalized(item) for item in group.items} if group else set()
            slot.documented = [key for key in pool if normalized(lines[key].text) in uploaded]
            slot.original = {key for key in [*slot.current, *slot.documented] if normalized(lines[key].text) in uploaded}
            order = [normalized(item) for item in group.items] if group else []
            slot.source_order = {key: order.index(normalized(lines[key].text)) for key in slot.original}
    for index, chunk in enumerate(evidence, 1):
        lines[f"R{index}"] = Line("", "", passage=safe_source(chunk.content),
                                  where=" · ".join(part for part in (chunk.filename, chunk.section_name) if part))
    return Catalog(slots, lines, pool)


def original_lines(slot: Slot) -> list[str]:
    """The uploaded resume's own lines for this entry, in the order the file states them."""
    number = {key: index for index, key in enumerate([*slot.documented, *slot.current])}
    return sorted(slot.original, key=lambda key: slot.source_order.get(key, number[key]))


def _slot_payload(catalog: Catalog, slot: Slot, documented: list[str]) -> dict:
    """What is shown, what the uploaded resume said, what else is documented."""
    def rows(keys: list[str]) -> list[dict]:
        return [{"id": key, "text": catalog.lines[key].text} for key in keys]

    meta = {name: value for name in ("title", "dates", "year") if (value := getattr(slot.data, name, ""))}
    lists = {"shown_now": rows(slot.current)}
    new = [key for key in documented if key in slot.original]
    lists |= {"uploaded_resume_lines": rows(new)} if new else {}
    rest = [key for key in documented if key not in slot.original]
    lists |= {"other_documented_lines": rows(rest)} if rest else {}
    return {"entry": slot.id, "section": slot.section, "name": slot.name, **meta, "on_resume": slot.on_resume, **lists}


SECTION_WORDS = {
    # Not "job" or "internship": those usually mean the role being applied for.
    "experience": ("experience", "employment"),
    "projects": ("project", "projects"), "education": ("education", "qualification", "qualifications"),
    "skills": ("skill", "skills"), "achievements": ("achievement", "achievements", "award", "awards"),
}


def named_sections(request: str) -> set[str]:
    words = tokens(request)
    return {section for section, names in SECTION_WORDS.items() if any(_alike(name, word) for name in names for word in words)}


def named_slots(catalog: Catalog, request: str) -> set[str]:
    """The parts of the resume the user's own words point at; an edit may touch nothing else."""
    sections = named_sections(request)
    by_name = {slot.id for slot in catalog.slots.values()
               if slot.section in (*NARRATIVE, "skills") and mentioned(slot.name, request)}
    if any(contains_skill(line.text, request) for line in catalog.lines.values()
           if line.owner == "SKILLS" or getattr(catalog.slots.get(line.owner), "section", "") == "skills"):
        sections.add("skills")  # a skill named on its own ("... and Matplotlib")
    covered = {catalog.slots[key].section for key in by_name if catalog.slots[key].section in NARRATIVE}
    # "the docpilot project" means docpilot, not every project.
    return by_name | {slot.id for slot in catalog.slots.values() if slot.section in sections - covered}


def edit_payload(catalog: Catalog, goal: EditGoal, request: str, jd: str, budget: int | None) -> dict:
    """The chosen entries with the material the goal asked for, inside the model's real window.

    What is shown today always fits; when space is short, the material least related to the
    request is left out, never an arbitrary tail.
    """
    room = (budget or CLOUD_EDIT_CHARS) - len(prompts.EDIT_SYSTEM) - 900
    small = room < 25_000
    chosen = [catalog.slots[key] for key in dict.fromkeys(goal.entries) if key in catalog.slots]
    asked, wanted = set(tokens(request)), {word for word in tokens(jd) if len(word) >= 4}
    payload: dict = {"request": request, "goal": goal.understanding, "job": safe_source(jd)[:1500 if small else 6000],
                     "entries": [_slot_payload(catalog, slot, []) for slot in chosen]}
    used = payload_size("", payload)
    kept: list[str] = []
    # Lines nobody asked to add are not loaded: shown ten extra lines, a small model uses them.
    available = [(slot, key) for slot in chosen for key in slot.documented
                 if goal.additions != "none" or not slot.on_resume]
    available.sort(key=lambda row: (row[1] not in row[0].original, -len(set(tokens(catalog.lines[row[1]].text)) & asked),
                                   -len(set(tokens(catalog.lines[row[1]].text)) & wanted)))
    for owner, key in available:
        cost = len(catalog.lines[key].text) + 70
        shown = sum(kept_key in owner.documented for kept_key in kept)
        if used + cost <= room and shown < (MAX_OFFERED_SMALL if small else 40):
            kept.append(key)
            used += cost
    payload["entries"] = [_slot_payload(catalog, slot, [key for key in slot.documented if key in kept])
                          for slot in chosen]
    if goal.additions == "none":
        return payload
    if any(slot.section == "skills" for slot in chosen):
        payload["skills_not_listed"] = []
        for key in catalog.pool[:40]:
            cost = len(catalog.lines[key].text) + 30
            if used + cost > room:
                break
            payload["skills_not_listed"].append({"id": key, "text": catalog.lines[key].text})
            used += cost
    passages = []
    for key, line in catalog.lines.items():
        # Retrieved prose is useful only for an entry it is about.
        if line.passage and any(slot.section in NARRATIVE and present(slot.name, f"{line.where}\n{line.passage}") for slot in chosen):
            text = line.passage[:700 if small else 1500]
            if used + len(text) + 120 > room:
                break
            passages.append({"id": key, "file": line.where, "text": text})
            used += len(text) + 120
    return payload | ({"passages": passages} if passages else {})


def _visible_ids(payload: dict) -> list[str]:
    ids = [row["id"] for slot in payload["entries"]
           for name in ("shown_now", "uploaded_resume_lines", "other_documented_lines") for row in slot.get(name, [])]
    return [*dict.fromkeys(ids), *(row["id"] for name in ("skills_not_listed", "passages") for row in payload.get(name, []))]


def _line_text(catalog: Catalog, slot: Slot, line: EditLine) -> tuple[str | None, bool]:
    """The text to print for one planned line, and whether a rewording was rejected."""
    source = catalog.lines[line.id]
    wanted = " ".join(line.text.split())
    if source.passage:
        # A passage is prose, so the model must quote it, and it must be about THIS entry.
        about = f"{source.where}\n{source.passage}"
        ok = (10 <= len(wanted) <= 400 and present(slot.name, about) and not is_instruction(wanted)
              and check_extracted(wanted, source.passage).ok)
        return (wanted, False) if ok else (None, True)
    if not wanted or normalized(wanted.rstrip(".")) == normalized(source.text.rstrip(".")):
        return source.text, False
    context = " ".join([slot.name, getattr(slot.data, "title", ""), ", ".join(getattr(slot.data, "tech", []) or [])])
    if not is_instruction(wanted) and check_rewrite(source.text, wanted, context).ok:
        return wanted.rstrip(".") if not source.text.endswith(".") else wanted, False
    return source.text, True


def _same_text(first: str, second: str) -> bool:
    a, b = normalized(first).rstrip("."), normalized(second).rstrip(".")
    return a == b or (min(len(a), len(b)) >= 30 and SequenceMatcher(None, a, b).ratio() >= 0.93)


def _repair_ids(catalog: Catalog, slot: Slot, planned: list[EditLine]) -> list[EditLine]:
    """A small model often copies the right line but repeats the previous id. When the text IS
    another line of the same entry, that line is what it chose; the print text stays the source's."""
    own = [*slot.current, *slot.documented, *(catalog.pool if slot.section == "skills" else [])]
    repaired = []
    for line in planned:
        source = catalog.lines.get(line.id)
        if line.text.strip() and not (source and (source.passage or _same_text(line.text, source.text))):
            match = next((key for key in own if _same_text(line.text, catalog.lines[key].text)), None)
            if match:
                line = EditLine(id=match)
        repaired.append(line)
    return repaired


def apply_plan(resume: Resume, catalog: Catalog, goal: EditGoal, plan: EditPlan) -> EditResult:
    """Materialise the plan. Anything it doesn't mention is copied unchanged, and a plan cannot
    delete an entry: a 7B model once answered "increase <job> content" with a deletion. Removing
    entries has its own path, verified against the user's words (removal_targets.py)."""
    result = resume.model_copy(deep=True)
    reverted = 0
    built: dict[str, Any] = {}
    # A new skill is listed once: in the group the candidate's own files put it in, if planned.
    home: dict[str, str] = {}
    for change in plan.changes:
        slot = catalog.slots.get(change.entry)
        if slot:
            change.lines = _repair_ids(catalog, slot, change.lines)
        for line in change.lines if slot and slot.section == "skills" else []:
            source = catalog.lines.get(line.id)
            if source and source.owner == "SKILLS" and (line.id not in home or normalized(source.where) == normalized(slot.name)):
                home[line.id] = slot.id
    for change in plan.changes:
        slot = catalog.slots.get(change.entry)
        if slot is None or slot.id in built:
            continue
        texts: list[str] = []
        values: list[Any] = []
        for line in change.lines:
            source = catalog.lines.get(line.id)
            allowed = source and (source.owner == slot.id or (source.owner == "SKILLS" and slot.section == "skills")
                                  or (source.passage and slot.section in NARRATIVE))
            if not source or not allowed:
                continue
            if slot.section in ("education", "achievements"):
                if source.value not in values:
                    values.append(source.value)
                continue
            if slot.section == "skills":
                if home.get(line.id, slot.id) != slot.id:
                    continue
                if normalized(source.text) not in {normalized(text) for text in texts}:
                    texts.append(source.text)
                continue
            text, rejected = _line_text(catalog, slot, line)
            reverted += rejected
            if text and not any(restates(text, other) or normalized(text) == normalized(other) for other in texts):
                texts.append(text)
        if slot.section in NARRATIVE and slot.on_resume and goal.additions == "some" and not goal.as_uploaded:
            texts = texts[:len(slot.current) + MAX_ADDED]
        if slot.section in ("education", "achievements"):
            if values:
                setattr(result, slot.section, values[:8 if slot.section == "education" else 12])
                built[slot.id] = values
        elif texts and slot.section == "skills":
            built[slot.id] = slot.data.model_copy(update={"items": texts[:40]}, deep=True)
        elif texts:
            built[slot.id] = slot.data.model_copy(update={"bullets": texts[:MAX_BULLETS]}, deep=True)

    order = plan.order if len(set(plan.order)) > 1 else []  # one id is not a sequence
    unchanged = all(slot.on_resume and slot.section in NARRATIVE and value.bullets == slot.data.bullets
                    for slot_id, value in built.items() for slot in [catalog.slots[slot_id]])
    if not order and unchanged and len(built) > 1:
        # Every line was kept, so the only thing the plan says is the sequence of entries.
        order = list(built)
    rank = {entry: index for index, entry in enumerate(dict.fromkeys(order))}
    for section, limit in (("experience", 12), ("projects", 12), ("skills", 10)):
        slots = [slot for slot in catalog.slots.values() if slot.section == section
                 and (slot.on_resume or slot.id in built)]
        if section != "experience" and any(slot.id in rank for slot in slots):  # jobs stay in date order
            slots.sort(key=lambda slot: rank.get(slot.id, len(rank)))
        setattr(result, section, [built.get(slot.id, slot.data) for slot in slots][:limit])
    result = Resume.model_validate(result.model_dump())

    return EditResult(result, describe_changes(resume, result), goal, plan, reverted, *_layout_of(goal))


def describe_changes(before: Resume, after: Resume) -> list[str]:
    """What actually differs, for the reply: read from the two versions, never from the model."""
    summary = []
    for section, (_, anchor) in NARRATIVE.items():
        old = {getattr(item, anchor): item.bullets for item in getattr(before, section)}
        for item in getattr(after, section):
            name, count = getattr(item, anchor), len(item.bullets)
            if name not in old:
                summary.append(f"added {name} with {count} bullet{'s' if count != 1 else ''}")
            elif item.bullets != old[name]:
                summary.append(f"{name}: {len(old[name])} → {count} bullets" if count != len(old[name])
                               else f"{name}: updated the bullets")
    listed = {group.label: group.items for group in before.skills}
    summary += [f"updated {group.label} skills" for group in after.skills if group.items != listed.get(group.label)]
    summary += [f"updated {name}" for name in ("education", "achievements") if getattr(before, name) != getattr(after, name)]
    if not summary and before.model_dump(exclude={"layout"}) != after.model_dump(exclude={"layout"}):
        summary.append("reordered entries")
    return summary


def _layout_of(goal: EditGoal) -> tuple[str, bool]:
    """A request about what the resume says never changes how it is typeset."""
    return ("unchanged", False) if goal.about == "content" else (goal.text_size, goal.fill_page)


async def plan_edit(llm: LLMPort, resume: Resume, inventory: TailoringInventory, evidence: list[Evidence],
                    request: str, jd: str, goal: EditGoal) -> EditResult:
    """Carry out a change the assistant decided on (services/assistant.py)."""
    catalog = build_catalog(resume, inventory, evidence)
    goal = goal.model_copy(deep=True)
    # Reading free-form notes may have revealed an entry the assistant could not list yet.
    goal.entries += [slot.id for slot in catalog.slots.values() if not slot.on_resume and goal.about != "layout"
                     and slot.id not in goal.entries and mentioned(slot.name, request)]
    if goal.about != "layout" and goal.additions == "none" and not goal.as_uploaded:
        # Shortening, rewording or deleting a line of an entry that isn't on this version would
        # ADD that entry ("delete the TinyKV bullet" put TinyKV on the resume). Say so instead.
        absent = [catalog.slots[key] for key in goal.entries if key in catalog.slots and not catalog.slots[key].on_resume]
        goal.entries = [key for key in goal.entries if key not in {slot.id for slot in absent}]
        if absent and not goal.entries:
            names = " and ".join(dict.fromkeys(slot.name for slot in absent))
            raise EditError(f"{names} isn't on this version of your resume, so there was nothing there to change. "
                            "Nothing was changed. Ask me to add it if you want it on the resume.")
    if goal.about == "layout":
        log.info("resume_edit about=layout size=%s fill=%s", goal.text_size, goal.fill_page)
        return EditResult(resume.model_copy(deep=True), [], goal, EditPlan(), 0, *_layout_of(goal))
    if goal.as_uploaded:
        # The assistant decided they want their own original lines: those are copied exactly, not
        # regenerated. Entries the upload doesn't have stay as they are.
        plan = EditPlan(changes=[EntryEdit(entry=slot.id, lines=[EditLine(id=key) for key in original_lines(slot)])
                                 for slot in (catalog.slots.get(key) for key in dict.fromkeys(goal.entries))
                                 if slot and slot.original])
        result = apply_plan(resume, catalog, goal, plan)
        log.info("resume_edit as_uploaded entries=%s changes=%s", goal.entries, result.summary)
        return result
    payload = edit_payload(catalog, goal, request, jd, getattr(llm, "input_char_budget", None))
    ids = _visible_ids(payload)
    entries = [slot["entry"] for slot in payload["entries"]]

    def check(plan: EditPlan) -> None:
        unknown = {change.entry for change in plan.changes} - set(entries)
        unknown |= {line.id for change in plan.changes for line in change.lines} - set(ids)
        if unknown:
            raise ValueError(f"unknown ids {sorted(unknown)[:6]}; use only ids from the input")

    plan = await structured_call(llm, system=prompts.EDIT_SYSTEM, payload=payload, model=EditPlan,
                                 max_tokens=MAX_EDIT_TOKENS, schema=plan_schema(entries, ids), check=check)
    result = apply_plan(resume, catalog, goal, plan)
    log.info("resume_edit about=%s entries=%s as_uploaded=%s changes=%s reverted=%d context_chars=%d", goal.about,
             goal.entries, goal.as_uploaded, result.summary, result.reverted, len(json.dumps(payload, ensure_ascii=False)))
    return result


def without_last_addition(before: Resume, after: Resume) -> Resume | None:
    """One added bullet fewer, taken from the entry that grew most; None when nothing was added.
    Used to keep "more content" on the page it was on."""
    old = {(section, getattr(item, anchor)): len(item.bullets) for section, (_, anchor) in NARRATIVE.items()
           for item in getattr(before, section)}
    result = after.model_copy(deep=True)
    grown = [(len(item.bullets) - old.get((section, getattr(item, anchor)), 1), item)
             for section, (_, anchor) in NARRATIVE.items() for item in getattr(result, section)]
    extra, item = max(grown, key=lambda row: row[0], default=(0, None))
    if extra <= 0 or item is None or len(item.bullets) < 2:
        return None
    item.bullets.pop()
    return result


def nothing_changed_reply(resume: Resume, inventory: TailoringInventory, request: str, goal: EditGoal, reverted: int = 0) -> str:
    """Why an edit had no effect, in terms of what the files actually document."""
    if reverted:
        return ("I didn't change anything: the new wording would have added details that aren't in your files. "
                "I only use what your files say, so upload notes with those details if they are true.")
    if goal.additions == "none" and not goal.as_uploaded:
        return ("I didn't change anything: I couldn't work out a safe edit from that. Tell me which line or entry you mean, "
                "for example by quoting a few of its words.")
    if goal.as_uploaded:
        return "That part already shows the content of the resume you uploaded, so nothing was changed."
    documented = {normalized(entry.name): len(entry.bullets) for entry in inventory.entries}
    facts = []
    for section, (_, anchor) in NARRATIVE.items():
        for item in getattr(resume, section):
            name = getattr(item, anchor)
            if mentioned(name, request):
                total = documented.get(normalized(name), 0)
                facts.append(f"your files document {total} bullet{'s' if total != 1 else ''} for {name}, and this "
                             f"version shows {len(item.bullets)}")
    detail = (" " + "; ".join(facts).capitalize() + ".") if facts else ""
    return ("I didn't change anything: I found no documented content in your files for that request." + detail
            + " I only use what your files say, so upload notes with more detail, or tell me which entry to change.")


# --- Page layout: measured on the real PDF, never guessed -------------------------------------

Measure = Callable[[Resume], Awaitable[int | None]]


def _with(resume: Resume, layout: Layout) -> Resume:
    return resume.model_copy(update={"layout": layout}, deep=True)


async def _largest(resume: Resume, options: list[Layout], measure: Measure, limit: int) -> Layout | None:
    """Binary search: options are ordered from smallest to largest on the page."""
    options = [option for option in options if keeps_stacks(resume, option)]  # size never drops content
    best, low, high = None, 0, len(options) - 1
    while low <= high:
        middle = (low + high) // 2
        pages = await measure(_with(resume, options[middle]))
        if pages is not None and pages <= limit:
            best, low = options[middle], middle + 1
        else:
            high = middle - 1
    return best


async def apply_layout(resume: Resume, text_size: str, fill_page: bool, measure: Measure, limit: int) -> Resume:
    """Change only how the resume is typeset, and never let it spill onto another page."""
    now = resume.layout
    if text_size == "smaller" and not fill_page:
        if now.spacing or now.scale > 100:
            return _with(resume, Layout(compact=now.compact, tall=now.tall, scale=max(100, now.scale - 6)))
        return _with(resume, Layout(compact=True, tall=now.tall))
    if fill_page:
        sizes = [Layout(compact=True, tall=True), *(Layout(tall=True, scale=value) for value in range(100, 121, 2))]
        best = await _largest(resume, sizes, measure, limit)
        if best is None:
            return resume
        loose = [best.model_copy(update={"spacing": value}) for value in range(1, 9)]
        best = await _largest(resume, loose, measure, limit) or best
        return _with(resume, best)
    if text_size == "larger":
        steps = [Layout(tall=True)] if now.compact else []
        steps += [Layout(tall=True, scale=value) for value in range(now.scale + 2, min(now.scale + 6, 120) + 1, 2)]
        best = await _largest(resume, steps, measure, limit)
        return _with(resume, best) if best else resume
    return resume


async def relax_layout(resume: Resume, measure: Measure) -> Resume:
    """The loosest one-page layout whose text still looks like an ordinary resume. A resume that
    needed the compact size keeps it: only the space that size left over is shared out."""
    sizes = [Layout(compact=resume.layout.compact, tall=True, scale=value) for value in range(100, 111, 2)]
    best = await _largest(resume, sizes, measure, 1)
    if best is None:
        return resume
    loose = [best.model_copy(update={"spacing": value}) for value in range(1, 6)]
    return _with(resume, await _largest(resume, loose, measure, 1) or best)


def page_fill(pdf: bytes | None) -> float | None:
    """How far down the last page the text reaches (0 to 1); None when it can't be read."""
    import io

    from pypdf import PdfReader

    if not pdf:
        return None
    try:
        page = PdfReader(io.BytesIO(pdf)).pages[-1]
        heights: list[float] = []

        def collect(text, cm, tm, font, size):
            if re.search(r"\w", text):
                heights.append(cm[1] * tm[4] + cm[3] * tm[5] + cm[5])

        page.extract_text(visitor_text=collect)
        top, bottom = float(page.mediabox.top), float(page.mediabox.bottom)
        return min(1.0, (top - min(heights)) / (top - bottom - BOTTOM_MARGIN_PT)) if heights else None
    except Exception:  # noqa: BLE001 - a layout hint must never break an edit
        return None
