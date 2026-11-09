"""Tailor task: model -> structured Resume -> fact check -> LaTeX -> PDF.

The model only returns JSON. Everything after that is our own deterministic code.
"""

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from resumepilot_api.agent import prompts
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.domain.resume import Resume
from resumepilot_api.ports.llm import LLMMessage, LLMPort

MAX_TAILOR_TOKENS = 6000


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
        return Resume.model_validate_json(text[start : end + 1])
    except (ValidationError, json.JSONDecodeError) as exc:
        raise TailorError(str(exc)) from exc


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w+#.@/:%-]+", " ", text.lower()).split())


def _supported(value: str, corpus: str) -> bool:
    v = _norm(value)
    return not v or v in corpus


_NUMBER = re.compile(r"\d[\d,.]*\+?%?")


def check_facts(resume: Resume, source_text: str) -> Checked:
    """Drop what the user's files don't back up; flag the rest.

    - skills, project technologies and contact details must appear in the user's files
    - numbers inside bullets that don't appear in the files are flagged (not removed)
    """
    corpus = _norm(source_text)
    warnings: list[str] = []
    r = resume.model_copy(deep=True)

    for field_name in ("phone", "email", "linkedin", "github"):
        value = getattr(r.header, field_name)
        if value and not _supported(value, corpus):
            setattr(r.header, field_name, "")
            warnings.append(f"Removed {field_name} '{value}': not found in your files.")

    for owner, item in [*((x.company, x) for x in r.experience), *((p.name, p) for p in r.projects)]:
        if item.url and not _supported(item.url, corpus):
            warnings.append(f"Removed link '{item.url}' for '{owner}': not found in your files.")
            item.url = ""

    for group in r.skills:
        kept = [s for s in group.items if _supported(s, corpus)]
        for s in group.items:
            if s not in kept:
                warnings.append(f"Removed skill '{s}': not found in your files.")
        group.items = kept

    for p in r.projects:
        kept = [t for t in p.tech if _supported(t, corpus)]
        for t in p.tech:
            if t not in kept:
                warnings.append(f"Removed technology '{t}' from '{p.name}': not in your files.")
        p.tech = kept

    for title, bullets in [
        *((x.company, x.bullets) for x in r.experience),
        *((p.name, p.bullets) for p in r.projects),
    ]:
        for bullet in bullets:
            for num in _NUMBER.findall(bullet):
                if num.rstrip(".,") and _norm(num.rstrip(".,")) not in corpus:
                    warnings.append(
                        f"Check '{num}' in a bullet under '{title}': not found in your files."
                    )

    r.skills = [g for g in r.skills if g.items]
    return Checked(r, list(dict.fromkeys(warnings)))


_LINK = re.compile(r"https?://[^\s{}\\<>\"']+|mailto:[^\s{}\\]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def extract_links(raw_tex: str | None) -> list[str]:
    """URLs and emails written in the user's raw .tex (chunk text drops \\href targets)."""
    found = (m.group(0).removeprefix("mailto:") for m in _LINK.finditer(raw_tex or ""))
    return list(dict.fromkeys(found))[:30]


async def generate_resume(
    llm: LLMPort,
    jd: str | None,
    evidence: list[Evidence],
    request: str,
    links: list[str] | None = None,
) -> Resume:
    """Ask the model for the resume JSON; one corrective retry if it comes back malformed."""
    messages: list[LLMMessage] = [
        {"role": "user", "content": prompts.tailor_prompt(jd, evidence, request, links)}
    ]
    reply = await llm.complete(
        system=prompts.SYSTEM_PROMPT, messages=messages, max_tokens=MAX_TAILOR_TOKENS,
        effort="high",
    )
    try:
        return parse_resume(reply)
    except TailorError as first:
        messages += [
            {"role": "assistant", "content": reply[:4000]},
            {"role": "user", "content": prompts.tailor_retry_prompt(str(first))},
        ]
        retry = await llm.complete(
            system=prompts.SYSTEM_PROMPT, messages=messages, max_tokens=MAX_TAILOR_TOKENS,
            effort="high",
        )
        return parse_resume(retry)
