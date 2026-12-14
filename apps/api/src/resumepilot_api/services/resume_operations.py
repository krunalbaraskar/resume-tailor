"""Any other change a person asks for in chat, as typed operations that code applies and checks.

The line editor (resume_editor.py) chooses and rewords bullet lines. Everything else people ask
for in a chat box lands here: section order and headings, entry order, names, titles, dates,
locations and links, skill groups, a summary, sections of their own (Certifications, Languages),
and facts they state about themselves ("my internship ended in Aug 2024").

The model proposes operations against ids it is shown; it never returns a whole resume. Code
applies them one at a time, and every piece of NEW text must be supported: its names, numbers
and ownership words ("led") must appear in the candidate's own material for that part of the
resume, or in what the candidate wrote in this chat. Text the model makes up fails that check and
is dropped with a reason. Text supported only by the chat is reported back as "stated in chat",
so the app can record it as a visible source (services/chat_facts.py).
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from resumepilot_api.agent import prompts
from resumepilot_api.domain.latex_render import display_text
from resumepilot_api.domain.resume import (
    DEFAULT_TITLES,
    SECTION_KEYS,
    Achievement,
    Education,
    Experience,
    ExtraItem,
    ExtraSection,
    Project,
    Resume,
    SkillGroup,
    extra_key,
)
from resumepilot_api.ports.llm import LLMPort
from resumepilot_api.services.claims import (
    inflated_words,
    unsupported_entities,
    unsupported_numbers,
    widened_words,
)
from resumepilot_api.services.grounding import is_instruction, normalized, safe_source
from resumepilot_api.services.resume_editor import mentioned
from resumepilot_api.services.structured import structured_call
from resumepilot_api.services.tailoring_inventory import TailoringInventory

log = logging.getLogger(__name__)

MAX_OPERATION_TOKENS = 2500
FILES_CHARS = 12_000

ENTRY_FIELDS = {
    "experience": ("company", "title", "location", "dates", "url"),
    "projects": ("name", "year", "url", "tech"),
    "education": ("institution", "location", "degree", "grade", "dates"),
    "achievements": ("title", "description", "date"),
}
FACT_FIELDS = {"company", "title", "location", "dates", "institution", "degree", "grade", "year", "date", "name",
               "description", "tech"}
HEADER_FIELDS = ("name", "email", "phone", "linkedin", "github")
PREFIX = {"experience": "W", "projects": "P", "education": "E", "achievements": "A", "skills": "S"}
_WORDS = re.compile(r"[\w+#]+(?:[.'][\w+#]+)*")
# Praise no file can support; a summary states what the work was, the reader judges it.
_PUFFERY = re.compile(r"\b(?:proven|track record|passionate|results[- ]driven|highly skilled|expert in|"
                      r"world[- ]class|exceptional|outstanding|seasoned|rockstar|ninja|guru)\b", re.IGNORECASE)
_QUOTED = re.compile(r"[\"'“‘]([^\"'”’]{2,60})[\"'”’]")
_FILLER = frozenset(["to", "and", "of", "the", "in", "at", "for", "a", "an", "on", "present", "current", "now", "till", "until"])


class ItemIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = Field(default="", max_length=200)
    detail: str = Field(default="", max_length=400)
    date: str = Field(default="", max_length=40)


class Operation(BaseModel):
    """One change. Which fields matter depends on `op` (see prompts.OPERATIONS_SYSTEM)."""
    model_config = ConfigDict(extra="ignore")
    op: Literal["set_field", "set_bullets", "add_entry", "order_entries", "rename_section", "order_sections",
                "remove_section", "set_summary", "add_section", "set_section_items", "rename_skill_group",
                "set_skill_items", "add_skill_group", "set_header"]
    target: str = Field(default="", max_length=80)
    field: str = Field(default="", max_length=20)
    value: str = Field(default="", max_length=700)
    values: list[str] = Field(default_factory=list, max_length=40)
    items: list[ItemIn] = Field(default_factory=list, max_length=12)


class OperationPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")
    operations: list[Operation] = Field(default_factory=list, max_length=20)


def plan_schema() -> dict:
    item = {"type": "object", "properties": {"title": {"type": "string"}, "detail": {"type": "string"},
                                             "date": {"type": "string"}}, "required": ["title", "detail", "date"]}
    operation = {"type": "object", "required": ["op", "target", "field", "value", "values", "items"], "properties": {
        "op": {"type": "string", "enum": list(Operation.model_fields["op"].annotation.__args__)},
        "target": {"type": "string"}, "field": {"type": "string"}, "value": {"type": "string"},
        "values": {"type": "array", "items": {"type": "string"}, "maxItems": 40},
        "items": {"type": "array", "items": item, "maxItems": 12}}}
    return {"type": "object", "required": ["operations"],
            "properties": {"operations": {"type": "array", "items": operation, "maxItems": 20}}}


@dataclass
class OperationResult:
    resume: Resume
    applied: list[str] = field(default_factory=list)  # what changed, for the reply
    rejected: list[str] = field(default_factory=list)  # what was not done, and why
    stated: list[str] = field(default_factory=list)  # new text only the chat supports
    already: list[str] = field(default_factory=list)  # asked for, but already that way


# --- what the model sees ----------------------------------------------------------------------

def section_keys(resume: Resume) -> list[str]:
    """Sections present on the resume, in the order they print."""
    present = [key for key in SECTION_KEYS if (resume.summary.strip() if key == "summary" else getattr(resume, key))]
    present += [extra_key(section) for section in resume.extra_sections if section.items]
    return [key for key in dict.fromkeys([*resume.section_order, *present]) if key in present]


def title_of(resume: Resume, key: str) -> str:
    if key.startswith("x:"):
        return next((s.title for s in resume.extra_sections if extra_key(s) == key), key[2:])
    return resume.section_titles.get(key) or DEFAULT_TITLES[key]


def resume_view(resume: Resume, inventory: TailoringInventory | None = None) -> dict:
    """The resume with an id on every entry, bullet and skill group."""
    view: dict = {"header": resume.header.model_dump(), "summary": resume.summary,
                  "sections_in_order": [{"key": key, "heading": title_of(resume, key)} for key in section_keys(resume)]}
    for section in ("experience", "projects", "education", "achievements"):
        rows = []
        for index, item in enumerate(getattr(resume, section), 1):
            row = {"id": f"{PREFIX[section]}{index}", **item.model_dump(exclude={"bullets"})}
            if hasattr(item, "bullets"):
                row["bullets"] = item.bullets
            rows.append(row)
        view[section] = rows
    view["skills"] = [{"id": f"S{index}", "label": group.label, "items": group.items}
                      for index, group in enumerate(resume.skills, 1)]
    view["extra_sections"] = [{"key": extra_key(section), **section.model_dump()} for section in resume.extra_sections]
    if inventory is not None:
        shown = {normalized(name) for name in _entry_names(resume, None)}
        view["in_files_not_on_resume"] = [name for name in _entry_names(resume, inventory) if normalized(name) not in shown]
    return view


def _entry_names(resume: Resume, inventory: TailoringInventory | None) -> list[str]:
    """Jobs and projects on the resume, then (with an inventory) the ones only the files have."""
    names = [x.company for x in resume.experience] + [p.name for p in resume.projects]
    if inventory is not None:
        names += [entry.name for entry in inventory.entries]
    return [name for name in dict.fromkeys(names) if name.strip()]


def files_text(inventory: TailoringInventory) -> str:
    """The candidate's own documents, with instruction-like lines (prompt injection) removed."""
    return "\n\n".join(f"[{doc.filename}]\n{safe_source(doc.text)}" for doc in inventory.documents)


# --- support: where new text may come from -----------------------------------------------------

def _entry_material(resume: Resume, inventory: TailoringInventory, section: str, item) -> str:
    """Everything known about ONE job or project: a fact may not move from one entry to another."""
    anchor = "company" if section == "experience" else "name"
    name = normalized(getattr(item, anchor, "") or "")
    documented = [entry for entry in inventory.entries if entry.section == section and normalized(entry.name) == name]
    parts = [item.model_dump_json()]
    parts += [display_text(fact.text) for entry in documented for fact in entry.bullets]
    parts += [entry.data.model_dump_json() for entry in documented]
    return "\n".join(parts)


@dataclass
class Support:
    files: str
    resume: str
    chat: str  # the candidate's own messages: the request and the ones just before it
    request: str = ""  # this message alone

    def __post_init__(self) -> None:
        self.request = self.request or self.chat.rsplit("\n", 1)[-1]

    def check(self, text: str, local: str | None = None) -> tuple[bool, bool, list[str]]:
        """(ok, needs_chat, reasons). `local` narrows the file support to one entry's material."""
        base = (local if local is not None else self.files + "\n" + self.resume)
        if is_instruction(text):
            return False, False, ["reads like an instruction, not resume text"]
        if not (problems := _unsupported(text, base)):
            return True, False, []
        if not _unsupported(text, base + "\n" + self.chat):
            return True, True, []
        return False, False, problems


def _unsupported(text: str, support: str) -> list[str]:
    problems = []
    if bad := unsupported_numbers(text, support):
        problems.append(f"numbers {bad}")
    if bad := unsupported_entities(text, support):
        problems.append(f"names {bad}")
    if bad := inflated_words(text, support):
        problems.append(f"claims {bad}")
    if bad := widened_words(text, support):
        problems.append(f"scope {bad}")
    if _PUFFERY.search(text):
        problems.append("self-praise")
    return problems


# --- applying ------------------------------------------------------------------------------------

def _find(resume: Resume, target: str) -> tuple[str, int] | None:
    """'W2' -> ('experience', 1)."""
    for section, prefix in PREFIX.items():
        if target.upper().startswith(prefix) and target[len(prefix):].isdigit():
            index = int(target[len(prefix):]) - 1
            items = resume.skills if section == "skills" else getattr(resume, section)
            if 0 <= index < len(items):
                return section, index
    return None


def _known_section(resume: Resume, key: str) -> str | None:
    key = key.strip()
    if key in SECTION_KEYS:
        return key
    folded = " ".join(key.split()).casefold()
    for section in resume.extra_sections:
        if folded in (extra_key(section), extra_key(section)[2:]):
            return extra_key(section)
    for name, title in {**DEFAULT_TITLES, **resume.section_titles}.items():
        if folded == title.casefold():
            return name
    return None


class _Editor:
    def __init__(self, resume: Resume, inventory: TailoringInventory, support: Support):
        self.resume = resume.model_copy(deep=True)
        self.original = resume
        self.inventory = inventory
        self.support = support
        self.result = OperationResult(self.resume)

    def text_ok(self, text: str, what: str, local: str | None = None) -> bool:
        text = " ".join(text.split())
        if not text:
            return True
        ok, chat, reasons = self.support.check(text, local)
        if not ok:
            self.result.rejected.append(f"{what.strip()} would have added {'; '.join(reasons)}, which neither your files "
                                        "nor your messages state")
        elif chat:
            self.result.stated.append(f"{what}: {text}")
        return ok

    def short_ok(self, value: str, old: str, what: str, local: str) -> bool:
        """A name, title, date or place: every word it gains must be in that entry's own material
        or in the candidate's messages. Shapes alone would pass "Aug 2024" or another entry's name."""
        if is_instruction(value):
            self.result.rejected.append(f"{what.strip()} read like an instruction, not resume text")
            return False
        new = [word for word in _WORDS.findall(normalized(value)) if word not in set(_WORDS.findall(normalized(old)))
               and word not in _FILLER]
        missing = [word for word in new if word not in set(_WORDS.findall(normalized(local)))]
        if not missing:
            return True
        if all(word in set(_WORDS.findall(normalized(self.support.chat))) for word in missing):
            self.result.stated.append(f"{what.strip()}: {value}")
            return True
        self.result.rejected.append(f"{what.strip()} would have added {', '.join(missing[:5])}, which neither your "
                                    "files nor your messages state")
        return False

    def aimed(self, section: str, item) -> bool:
        """When the request names jobs or projects, a change must be to one of them: "add this link to
        PaperTrail" once put the link on TinyKV, because PaperTrail wasn't on the resume."""
        if section not in ("experience", "projects"):
            return True
        anchor = "company" if section == "experience" else "name"
        own = getattr(item, anchor, "") or ""
        named = [name for name in _entry_names(self.original, self.inventory) if mentioned(name, self.support.request)]
        if not named or mentioned(own, self.support.request) or any(normalized(name) == normalized(own) for name in named):
            return True
        shown = {normalized(n) for n in _entry_names(self.original, None)}
        absent = [name for name in named if normalized(name) not in shown]
        self.result.rejected.append(f"{' and '.join(absent)} isn't on this version of your resume; ask me to add it first"
                                    if absent else f"you named {' and '.join(named)}, not {own}")
        return False

    def group_aimed(self, current: str, new: str) -> bool:
        """"Rename the 'Data & Infra' group" on a resume without that group once renamed another."""
        request = self.support.request
        labels = [g.label for g in self.original.skills]
        quoted = [q.strip() for q in _QUOTED.findall(request) if normalized(q) != normalized(new)]
        if quoted:  # a quoted old label must be exactly one of the groups
            if any(normalized(q) == normalized(current) for q in quoted):
                return True
            known = [q for q in quoted if normalized(q) in {normalized(label) for label in labels}]
            self.result.rejected.append(f"you named the {known[0]} skills, not {current}" if known else
                                        f"there's no “{quoted[0]}” skills group on this version (it has {', '.join(labels)})")
            return False
        said = set(_WORDS.findall(normalized(request)))
        named = [label for label in labels
                 if (words := [w for w in _WORDS.findall(normalized(label)) if w not in _FILLER]) and set(words) <= said]
        if named and current not in named:
            self.result.rejected.append(f"you named the {' and '.join(named)} skills, not {current}")
            return False
        return True

    def apply(self, op: Operation) -> None:
        handler = getattr(self, f"_{op.op}", None)
        if handler is None:
            return
        try:
            handler(op)
        except (ValueError, KeyError, IndexError) as exc:
            self.result.rejected.append(f"{op.op} {op.target}: {exc}")

    # entries -----------------------------------------------------------------------------------

    def _set_field(self, op: Operation) -> None:
        found = _find(self.resume, op.target)
        if not found or found[0] == "skills":
            raise ValueError("unknown entry")
        section, index = found
        item = getattr(self.resume, section)[index]
        name = op.field.strip().lower()
        if name not in ENTRY_FIELDS[section]:
            raise ValueError(f"{name} can't be set on {section}")
        if not self.aimed(section, item):
            return
        label = f"{getattr(item, 'company', '') or getattr(item, 'name', '') or getattr(item, 'institution', '') or getattr(item, 'title', '')} {name}"
        if name == "tech":
            values = [" ".join(v.split()) for v in op.values or op.value.split(",") if v.strip()]
            local = _entry_material(self.original, self.inventory, section, item) + "\n" + self.support.resume
            if all(self.text_ok(v, label, local) for v in values):
                setattr(item, name, values[:25])
                self.result.applied.append(f"set {label}")
            return
        value = " ".join(op.value.split())
        if name == "url":
            if value and not value.lower().startswith(("http://", "https://")):
                value = "https://" + value
            if value and value.split("//", 1)[-1].casefold() not in self.support.chat.casefold() + self.support.files.casefold():
                self.result.rejected.append(f"{label}: links must come from your message or files")
                return
            if value and value.split("//", 1)[-1].casefold() not in self.support.files.casefold():
                self.result.stated.append(f"{label}: {value}")
        elif name in FACT_FIELDS:
            local = (self.support.files + "\n" + item.model_dump_json() if section in ("education", "achievements")
                     else _entry_material(self.original, self.inventory, section, item))
            if not self.short_ok(value, str(getattr(item, name) or ""), label, local):
                return
        if not value and name in ("company", "name", "institution", "title") and section != "experience":
            raise ValueError("a name can't be empty")
        setattr(item, name, value)
        self.result.applied.append(f"set {label.strip()} to “{value}”" if value else f"cleared {label.strip()}")

    def _set_bullets(self, op: Operation) -> None:
        found = _find(self.resume, op.target)
        if not found or found[0] not in ("experience", "projects"):
            raise ValueError("bullets belong to a job or project")
        section, index = found
        item = getattr(self.resume, section)[index]
        if not self.aimed(section, item):
            return
        local = _entry_material(self.original, self.inventory, section, item)
        existing = {normalized(b) for b in item.bullets}
        kept = []
        for bullet in op.values:
            bullet = " ".join(bullet.split())
            if bullet and (normalized(bullet) in existing or self.text_ok(bullet, f"{getattr(item, 'company', '') or item.name} bullet", local)):
                kept.append(bullet)
        if not kept and op.values:
            return
        item.bullets = kept[:10]
        self.result.applied.append(f"updated the {getattr(item, 'company', '') or item.name} bullets")

    def _add_entry(self, op: Operation) -> None:
        section = op.target.strip().lower()
        if section not in ("experience", "projects", "education", "achievements"):
            raise ValueError("entries can be added to experience, projects, education or achievements")
        fields = {name: " ".join(value.split()) for name, value in
                  (row.split("=", 1) for row in op.values if "=" in row)}
        fields = {name: value for name, value in fields.items() if name in ENTRY_FIELDS[section]}
        bullets = [" ".join(row.split()) for row in op.values if "=" not in row and row.strip()]
        anchor = {"experience": "company", "projects": "name", "education": "institution", "achievements": "title"}[section]
        fields.setdefault(anchor, " ".join(op.value.split()))
        if not fields.get(anchor):
            raise ValueError(f"a new entry needs a {anchor}")
        what = f"new {section[:-1] if section != 'education' else 'school'} {fields[anchor]}"
        if not all(self.text_ok(value, what) for key, value in fields.items() if key != "url"):
            return
        if not all(self.text_ok(bullet, what) for bullet in bullets):
            return
        model = {"experience": Experience, "projects": Project, "education": Education, "achievements": Achievement}[section]
        if section == "projects" and "tech" in fields:
            fields["tech"] = [t.strip() for t in fields["tech"].split(",") if t.strip()]  # type: ignore[assignment]
        entry = model(**fields, **({"bullets": bullets[:10]} if section in ("experience", "projects") else {}))
        items = getattr(self.resume, section)
        if any(normalized(getattr(other, anchor)) == normalized(fields[anchor]) for other in items):
            raise ValueError(f"{fields[anchor]} is already on the resume")
        items.insert(0, entry) if section in ("experience", "projects") else items.append(entry)
        self.result.applied.append(f"added {fields[anchor]}")

    def _order_entries(self, op: Operation) -> None:
        section = op.target.strip().lower()
        if section not in ("experience", "projects", "education", "achievements", "skills"):
            raise ValueError("unknown section")
        items = self.resume.skills if section == "skills" else getattr(self.resume, section)
        picked = [_find(self.resume, key) for key in op.values]
        order = list(dict.fromkeys(index for found in picked if found and found[0] == section for _, index in [found]))
        if not order:
            raise ValueError("no entries of that section were named")
        order += [index for index in range(len(items)) if index not in order]
        reordered = [items[index] for index in order]
        if reordered == items:
            self.result.already.append(f"the {section if section != 'skills' else 'skill groups'} are already in that order")
            return
        setattr(self.resume, section, reordered)
        self.result.applied.append(f"reordered {title_of(self.resume, section) if section != 'skills' else 'skill groups'}")

    # sections ----------------------------------------------------------------------------------

    def _rename_section(self, op: Operation) -> None:
        key = _known_section(self.resume, op.target)
        title = " ".join(op.value.split())[:60]
        if not key or not title or is_instruction(title):
            raise ValueError("unknown section or empty heading")
        if key.startswith("x:"):
            section = next(s for s in self.resume.extra_sections if extra_key(s) == key)
            section.title = title
            self.resume.section_order = [extra_key(title) if k == key else k for k in self.resume.section_order]
        elif title == DEFAULT_TITLES[key]:
            self.resume.section_titles.pop(key, None)
        else:
            self.resume.section_titles[key] = title
        self.result.applied.append(f"renamed the {DEFAULT_TITLES.get(key, key[2:])} heading to “{title}”")

    def _order_sections(self, op: Operation) -> None:
        keys = [k for k in (_known_section(self.resume, value) for value in op.values) if k]
        if not keys:
            raise ValueError("no known sections were named")
        current = section_keys(self.resume)
        if len(keys) < len(current):
            # "projects above experience": keep every other section where it was, and only move the named ones.
            slots = [index for index, key in enumerate(current) if key in keys]
            moved = list(current)
            for slot, key in zip(slots, [k for k in keys if k in current], strict=False):
                moved[slot] = key
            keys = moved
        order = list(dict.fromkeys([*keys, *current]))
        if order == current:
            self.result.already.append("the sections are already in that order")
            return
        self.resume.section_order = order[:16]
        self.result.applied.append("reordered the sections: " + ", ".join(title_of(self.resume, k) for k in order if k in current))

    def _remove_section(self, op: Operation) -> None:
        key = _known_section(self.resume, op.target)
        if not key:
            raise ValueError("unknown section")
        name = title_of(self.resume, key)
        if key == "summary":
            self.resume.summary = ""
        elif key.startswith("x:"):
            self.resume.extra_sections = [s for s in self.resume.extra_sections if extra_key(s) != key]
        else:
            setattr(self.resume, key, [])
        self.resume.section_order = [k for k in self.resume.section_order if k != key]
        self.result.applied.append(f"removed the {name} section")

    def _set_summary(self, op: Operation) -> None:
        text = " ".join(op.value.split())
        if len(text) > 600:
            raise ValueError("a summary should be a few lines")
        if text and not self.text_ok(text, "summary"):
            return
        self.resume.summary = text
        self.result.applied.append("added a summary" if text and not self.original.summary else
                                   "updated the summary" if text else "removed the summary")

    def _items(self, op: Operation, what: str) -> list[ExtraItem]:
        items = []
        for item in op.items:
            title, detail, date = (" ".join(item.title.split()), " ".join(item.detail.split()), " ".join(item.date.split()))
            if title and all(self.text_ok(part, what) for part in (title, detail, date)):
                items.append(ExtraItem(title=title, detail=detail, date=date))
        return items

    def _add_section(self, op: Operation) -> None:
        title = " ".join(op.value.split() or op.target.split())[:60]
        if not title or is_instruction(title):
            raise ValueError("a new section needs a heading")
        if _known_section(self.resume, title) and not _known_section(self.resume, title).startswith("x:"):
            raise ValueError(f"{title} is already a section")
        items = self._items(op, title)
        if not items:
            return
        existing = next((s for s in self.resume.extra_sections if extra_key(s) == extra_key(title)), None)
        if existing:
            existing.items = [*existing.items, *items][:12]
        else:
            self.resume.extra_sections.append(ExtraSection(title=title, items=items))
        self.result.applied.append(f"added {len(items)} item{'s' if len(items) != 1 else ''} under {title}")

    def _set_section_items(self, op: Operation) -> None:
        key = _known_section(self.resume, op.target)
        if not key or not key.startswith("x:"):
            raise ValueError("only sections you added can be rewritten item by item")
        section = next(s for s in self.resume.extra_sections if extra_key(s) == key)
        items = self._items(op, section.title)
        if not items and op.items:
            return
        section.items = items
        self.result.applied.append(f"updated {section.title}")

    # skills --------------------------------------------------------------------------------------

    def _group(self, target: str) -> SkillGroup:
        found = _find(self.resume, target)
        if found and found[0] == "skills":
            return self.resume.skills[found[1]]
        folded = target.strip().casefold()
        group = next((g for g in self.resume.skills if g.label.casefold() == folded), None)
        if group is None:
            raise ValueError("unknown skills group")
        return group

    def _rename_skill_group(self, op: Operation) -> None:
        group = self._group(op.target)
        label = " ".join(op.value.split())[:60]
        if not label or is_instruction(label):
            raise ValueError("empty label")
        if not self.group_aimed(group.label, label):
            return
        old, group.label = group.label, label
        self.resume.ordered_skill_groups = [label if g == old else g for g in self.resume.ordered_skill_groups]
        self.result.applied.append(f"renamed the {old} skills to “{label}”")

    def _skill_values(self, values: list[str], what: str) -> list[str] | None:
        cleaned = list(dict.fromkeys(" ".join(v.split()) for v in values if v.strip()))
        known = {normalized(item) for group in self.original.skills for item in group.items}
        fresh = [v for v in cleaned if normalized(v) not in known]
        return cleaned if all(self.text_ok(v, what) for v in fresh) else None

    def _set_skill_items(self, op: Operation) -> None:
        group = self._group(op.target)
        items = self._skill_values(op.values, f"{group.label} skills")
        if not items:
            return
        moved_from = {normalized(i) for i in items}
        for other in self.resume.skills:  # a skill is listed once
            if other is not group:
                other.items = [i for i in other.items if normalized(i) not in moved_from]
        group.items = items[:40]
        if group.label not in self.resume.ordered_skill_groups:
            self.resume.ordered_skill_groups.append(group.label)
        self.resume.skills = [g for g in self.resume.skills if g.items]
        self.result.applied.append(f"updated the {group.label} skills")

    def _add_skill_group(self, op: Operation) -> None:
        label = " ".join(op.value.split())[:60]
        if not label or any(g.label.casefold() == label.casefold() for g in self.resume.skills):
            raise ValueError("the group needs a new label")
        items = self._skill_values(op.values, f"{label} skills")
        if not items:
            return
        self.resume.skills.append(SkillGroup(label=label, items=[]))
        self._set_skill_items(Operation(op="set_skill_items", target=label, values=items))

    # header --------------------------------------------------------------------------------------

    def _set_header(self, op: Operation) -> None:
        name = op.target.strip().lower() or op.field.strip().lower()
        if name not in HEADER_FIELDS:
            raise ValueError("unknown header field")
        value = " ".join(op.value.split())
        if value and value.casefold().split("//", 1)[-1] not in (self.support.chat + self.support.files).casefold():
            self.result.rejected.append(f"your {name}: “{value[:60]}” must be written in your message")
            return
        setattr(self.resume.header, name, value)
        self.result.applied.append(f"set your {name}" if value else f"removed your {name}")


def apply_operations(resume: Resume, plan: OperationPlan, inventory: TailoringInventory, support: Support) -> OperationResult:
    editor = _Editor(resume, inventory, support)
    for op in plan.operations:
        editor.apply(op)
    editor.result.resume = Resume.model_validate(editor.resume.model_dump())
    editor.result.stated = list(dict.fromkeys(editor.result.stated))
    return editor.result


async def plan_operations(llm: LLMPort, resume: Resume, inventory: TailoringInventory, request: str,
                          chat: list[str], jd: str) -> OperationResult:
    """Ask the model for operations, then apply what checks out."""
    files = files_text(inventory)
    payload = {"resume": resume_view(resume, inventory), "files": files[:FILES_CHARS], "job": safe_source(jd)[:2500],
               "earlier_messages": [text[:400] for text in chat[:-1]][-4:], "request": request}
    plan = await structured_call(llm, system=prompts.OPERATIONS_SYSTEM, payload=payload, model=OperationPlan,
                                 max_tokens=MAX_OPERATION_TOKENS, schema=plan_schema())
    support = Support(files=files, resume=resume.model_dump_json(), chat="\n".join(chat), request=request)
    result = apply_operations(resume, plan, inventory, support)
    if any("neither your files" in reason for reason in result.rejected):
        # One more try, told exactly what was unsupported ("a summary that says microservices").
        # The retry is checked the same way; the better of the two is kept.
        payload["correction"] = ("These parts were rejected because neither the files nor the candidate's messages "
                                 "state them: " + "; ".join(result.rejected[:6]) + ". Return the operations again "
                                 "without those words, numbers or claims.")
        # The job's own words ("microservices", "scalable") are what a model most often borrows;
        # the retry works from the candidate's material alone.
        retry_payload = {key: value for key, value in payload.items() if key != "job"}
        retry = apply_operations(resume, await structured_call(
            llm, system=prompts.OPERATIONS_SYSTEM, payload=retry_payload, model=OperationPlan,
            max_tokens=MAX_OPERATION_TOKENS, schema=plan_schema()), inventory, support)
        if len(retry.applied) > len(result.applied) or (len(retry.applied) == len(result.applied)
                                                         and len(retry.rejected) < len(result.rejected)):
            result = retry
    if not (result.applied or result.rejected or result.already):
        shown = {normalized(name) for name in _entry_names(resume, None)}
        absent = [name for name in _entry_names(resume, inventory)
                  if normalized(name) not in shown and mentioned(name, request)]
        if absent:
            result.rejected.append(f"{' and '.join(absent)} isn't on this version of your resume; ask me to add it first")
    log.info("resume_operations ops=%s applied=%s rejected=%s stated=%d", [op.op for op in plan.operations],
             result.applied, result.rejected, len(result.stated))
    return result
