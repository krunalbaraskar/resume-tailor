"""Tailor task: model -> structured Resume -> fact check -> LaTeX -> PDF.

The model only returns JSON. Everything after that is our own deterministic code.
"""

import io
import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from resumepilot_api.agent import prompts
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.domain.resume import Experience, Resume
from resumepilot_api.ports.llm import LLMMessage, LLMPort
from resumepilot_api.services.grounding import (
    contains_phrase,
    entry_source,
    explicit_candidate_name,
    explicit_employment,
    original_excerpts,
    safe_source,
    supported_excerpt,
)

MAX_TAILOR_TOKENS = 8000  # a full resume as JSON; never the limiting factor


class TailorError(Exception):
    """The model did not return a usable resume."""


@dataclass
class Checked:
    resume: Resume
    warnings: list[str] = field(default_factory=list)


def parse_resume(text: str) -> Resume:
    """Find the JSON object in the reply (tolerating ```json fences) and validate it."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise TailorError("no JSON object found")
    try:
        parsed = Resume.model_validate_json(text[start : end + 1])
    except (ValidationError, json.JSONDecodeError) as exc:
        raise TailorError(str(exc)) from exc
    # A summary, custom sections and headings are only ever set by the verified chat editor
    # (services/resume_operations.py), never taken unchecked from a whole generated resume.
    return parsed.model_copy(update={"summary": "", "extra_sections": [], "section_order": [], "section_titles": {},
                                     "ordered_skill_groups": []})


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w+#.@/:%-]+", " ", text.lower()).split())


_STOPWORDS = {"and", "of", "the", "for", "in", "to", "with", "a", "an", "on", "at", "by", "or"}
_TOKEN = re.compile(r"[a-z0-9+#]+(?:[./-][a-z0-9+#]+)*")


def _stem(word: str) -> str:
    """Very light stemming so 'APIs' matches 'API' and 'RESTful' matches 'REST'."""
    if word.endswith("ful") and len(word) > 5:
        word = word[:-3]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        word = word[:-1]
    return word


def _stems(text: str) -> frozenset[str]:
    return frozenset(
        _stem(t) for t in _TOKEN.findall(_norm(text)) if t not in _STOPWORDS
    )


class _Corpus:
    """Everything the user has written, for checking what the model claims.

    `supported(value)` is true when the value appears as a whole phrase ('Java' does NOT match
    inside 'JavaScript'), or, for a skill or technology name, when all of its words (lightly
    stemmed) appear together in one paragraph ('RESTful APIs' matches 'built REST APIs').
    `loose=False` demands the exact phrase: used for contact details and links."""

    def __init__(self, source_text: str) -> None:
        self.text = _norm(source_text)
        self._paragraphs = [
            _stems(p) for p in re.split(r"\n\s*\n", source_text) if p.strip()
        ]

    def supported(self, value: str, *, loose: bool = True) -> bool:
        v = _norm(value)
        if not v:
            return True
        if re.search(rf"(?<![a-z0-9+#]){re.escape(v)}(?![a-z0-9+#])", self.text):
            return True
        if not loose:
            return False
        words = _stems(value)
        return bool(words) and any(words <= paragraph for paragraph in self._paragraphs)


def check_facts(resume: Resume, source_text: str) -> Checked:
    """Remove unsupported fields and claims before rendering, without trusting a model judge.

    Entry metadata must occur near its named source entry. Narrative claims must be exact
    source excerpts; unsupported paraphrases and metrics are removed, not merely flagged.
    The JD, chat requests and previous generated resumes are never candidate evidence.
    """
    source_text = safe_source(source_text)
    corpus = _Corpus(source_text)
    warnings: list[str] = []
    r = resume.model_copy(deep=True)

    def remove_field(item, field_name, context, owner):
        value = getattr(item, field_name)
        if value and not contains_phrase(value, context):
            setattr(item, field_name, "")
            warnings.append(f"Removed {field_name} '{value}' from '{owner}': not found in your files for this entry.")

    for field_name in ("name", "phone", "email", "linkedin", "github"):
        remove_field(r.header, field_name, source_text, "header")

    anchors = [*(e.company for e in r.experience), *(p.name for p in r.projects),
               *(e.institution for e in r.education), *(a.title for a in r.achievements)]
    for section, anchor_field, fields in (
        ("experience", "company", ("title", "location", "dates", "url")),
        ("projects", "name", ("year", "url")),
        ("education", "institution", ("location", "degree", "dates")),
        ("achievements", "title", ("date",)),
    ):
        kept = []
        for item in getattr(r, section):
            anchor = getattr(item, anchor_field)
            context = entry_source(anchor, source_text, anchors) if anchor.strip() else ""
            if not context:
                warnings.append(f"Removed {section} entry '{anchor}': not found in your files.")
                continue
            for field_name in fields:
                remove_field(item, field_name, context, anchor)
            # A project name occurring in the source cannot establish employment or education.
            if section == "experience" and not item.title.strip():
                warnings.append(f"Removed experience entry '{anchor}': no supported employment title.")
                continue
            if section == "education" and not item.degree.strip():
                warnings.append(f"Removed education entry '{anchor}': no supported degree.")
                continue
            if hasattr(item, "bullets"):
                bullets = []
                for bullet in item.bullets:
                    if supported_excerpt(bullet, context):
                        bullets.append(bullet)
                    else:
                        warnings.append(f"Removed unsupported bullet from '{anchor}': {bullet}")
                if not bullets:
                    # If rewriting lost every claim, restore complete original action lines.
                    # This repair never uses model text or the JD as a factual source.
                    originals = [line for line in original_excerpts(context)
                                 if re.match(r"^(?:built|developed|reduced|wrote|designed|implemented|"
                                             r"managed|led|maintained|created|deployed|analyzed|cut)\b", line, re.IGNORECASE)]
                    if originals:
                        bullets = [originals[0]]
                        warnings.append(f"Restored an original source bullet for '{anchor}' after a missing or unsupported rewrite.")
                item.bullets = bullets
            if hasattr(item, "description") and item.description and not supported_excerpt(item.description, context):
                warnings.append(f"Removed unsupported description from '{anchor}': {item.description}")
                item.description = ""
            if hasattr(item, "tech"):
                tech = []
                for value in item.tech:
                    if _Corpus(context).supported(value):
                        tech.append(value)
                    else:
                        warnings.append(f"Removed technology '{value}' from '{anchor}': not in your files for this entry.")
                item.tech = tech
            kept.append(item)
        setattr(r, section, kept)

    for group in r.skills:
        kept = [s for s in group.items if corpus.supported(s)]
        for value in group.items:
            if value not in kept:
                warnings.append(f"Removed skill '{value}': not found in your files.")
        group.items = kept
    r.skills = [g for g in r.skills if g.items]
    return Checked(r, list(dict.fromkeys(warnings)))


_LINK = re.compile(r"https?://[^\s{}\\<>\"']+|mailto:[^\s{}\\]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def extract_links(raw_tex: str | None) -> list[str]:
    """URLs and emails written in the user's raw .tex (chunk text drops \\href targets)."""
    found = (m.group(0).removeprefix("mailto:") for m in _LINK.finditer(raw_tex or ""))
    return list(dict.fromkeys(found))[:30]


_NUMBER_WORDS = {"one": 1, "1": 1, "single": 1, "two": 2, "2": 2, "three": 3, "3": 3}
_PAGES = re.compile(r"\b(one|1|single|two|2|three|3)[- ]?pages?\b", re.IGNORECASE)
_SHORTEN = re.compile(
    r"\b(?:compress|condense|shorten|shorter|trim|tighten|squeeze|concise|too\s+long)\b", re.IGNORECASE
)


def parse_target_pages(request: str) -> int | None:
    """The page limit the user asked for: 'to 1 page' -> 1, 'two pages' -> 2. A plain request to
    shorten or compress means one page. No such request -> None (no limit)."""
    match = _PAGES.search(request)
    if match:
        return _NUMBER_WORDS[match.group(1).lower()]
    return 1 if _SHORTEN.search(request) else None


def count_pages(pdf: bytes) -> int | None:
    """Pages in the PDF, or None if it can't be read. A page limit is a nicety: it must never be
    able to break building the resume."""
    from pypdf import PdfReader

    try:
        return len(PdfReader(io.BytesIO(pdf)).pages)
    except Exception:  # noqa: BLE001 - pypdf raises many different errors for damaged files
        return None


def trim_one_step(resume: Resume) -> tuple[Resume, str] | None:
    """Remove the least valuable piece of content: the closing bullet of the fullest role or
    project first (the model puts the most relevant first), then last projects and achievements.
    Returns the smaller resume and what was removed, or None when nothing is left to trim."""
    r = resume.model_copy(deep=True)
    entries = [*((e.company, e) for e in r.experience), *((p.name, p) for p in r.projects)]

    def fullest(minimum: int):
        best = None
        for name, entry in entries:  # on a tie the later (less important) entry loses
            if len(entry.bullets) >= minimum and (best is None or len(entry.bullets) >= len(best[1].bullets)):
                best = (name, entry)
        return best

    for minimum in (4, 3):  # first bring every entry down to 2-3 bullets
        if target := fullest(minimum):
            name, entry = target
            entry.bullets.pop()
            return r, f"a bullet from '{name}'"
    if len(r.projects) > 1:
        dropped = r.projects.pop()
        return r, f"the project '{dropped.name}'"
    if len(r.achievements) > 1:
        dropped = r.achievements.pop()
        return r, f"the achievement '{dropped.title}'"
    if target := fullest(2):
        name, entry = target
        entry.bullets.pop()
        return r, f"a bullet from '{name}'"
    return None


async def generate_resume(
    llm: LLMPort,
    jd: str | None,
    evidence: list[Evidence],
    request: str,
    links: list[str] | None = None,
    base_text: str | None = None,
    current_resume: dict | None = None,
    target_pages: int | None = None,
    grounding_text: str | None = None,
) -> Resume:
    """Ask the model for the resume JSON; one corrective retry if it comes back malformed."""
    original = grounding_text or "\n\n".join([base_text or "", *(e.content for e in evidence)])
    inventory = explicit_employment(original)
    identity = explicit_candidate_name(original)
    # The inventory guides generation; it must not veto intentional edits or a page limit.
    preserve_jobs = inventory if not current_resume else []
    current_json = json.dumps(current_resume, ensure_ascii=False) if current_resume else None
    messages: list[LLMMessage] = [
        {
            "role": "user",
            "content": prompts.tailor_prompt(
                jd, evidence, request, links, base_text, current_json, target_pages
            ),
        }
    ]
    if identity:
        messages[0]["content"] += "\nCopy this original candidate name exactly into header.name: " + identity
    if preserve_jobs:
        messages[0]["content"] += (
            "\nThese exact employment records are present in the original source. Preserve each "
            "in experience (not education or projects), including these exact metadata values:\n"
            + json.dumps(preserve_jobs)
        )
    # Models that support a JSON mode (Gemini, local models) are told to answer in pure JSON,
    # which removes most "almost valid" replies. Others are simply asked in the prompt.
    extra = {"json_mode": True} if getattr(llm, "supports_json", False) else {}
    reply = await llm.complete(
        system=prompts.TAILOR_SYSTEM_PROMPT, messages=messages, max_tokens=MAX_TAILOR_TOKENS,
        effort="high", **extra,
    )
    def validate(reply_text):
        parsed = parse_resume(reply_text)
        if identity:
            parsed.header.name = identity  # exact original identity, never a model invention
        # Preserve explicit original employment on first creation without rejecting an otherwise
        # usable resume. Subsequent edits never restore entries the user removed. The PDF fitter
        # decides how much fits; it can still remove entries if the physical page limit requires it.
        for source_job in preserve_jobs:
            match = next((entry for entry in parsed.experience if entry.company == source_job["company"]), None)
            if match is None:
                parsed.experience = [Experience(**source_job), *parsed.experience][:12]
            else:
                match.title, match.dates = source_job["title"], source_job["dates"]
        return parsed

    try:
        return validate(reply)
    except TailorError as first:
        messages += [
            {"role": "assistant", "content": reply[:4000]},
            {"role": "user", "content": prompts.tailor_retry_prompt(str(first))},
        ]
        retry = await llm.complete(
            system=prompts.TAILOR_SYSTEM_PROMPT, messages=messages, max_tokens=MAX_TAILOR_TOKENS,
            effort="high", **extra,
        )
        return validate(retry)
