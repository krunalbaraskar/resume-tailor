"""Reword selected resume bullets toward the JD, with every rewrite checked against its source.

Selection (role_tailoring.py) decides WHICH facts appear. This step decides how they read:
the job-relevant technology or result moves to the front of the bullet. It is one model call
for the whole resume, and each returned bullet is checked deterministically against the
original bullet it replaces (services/claims.check_rewrite):

    same numbers · no new technologies or names · no ownership inflation · negations kept ·
    no more than a few new words

A rewrite that fails any check is discarded and the original bullet is kept, so the worst
case is the untailored wording, never an invented claim. The result reports how many bullets
were reworded and how many were kept as written, which the chat shows to the user.
"""

import logging
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from resumepilot_api.agent import prompts
from resumepilot_api.domain.latex_render import display_text
from resumepilot_api.domain.resume import Resume
from resumepilot_api.ports.llm import LLMError, LLMPort
from resumepilot_api.services.claims import check_rewrite
from resumepilot_api.services.structured import StructuredOutputError, structured_call

log = logging.getLogger(__name__)


class RewrittenBullet(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    text: str = Field(max_length=600)


class RewriteResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    bullets: list[RewrittenBullet]


@dataclass
class RewriteReport:
    resume: Resume
    reworded: int = 0
    kept_original: int = 0
    rejected: list[tuple[str, str, list[str]]] = field(default_factory=list)  # (original, rewrite, reasons)


def _items(resume: Resume):
    """(id, entry, index, context) for every bullet in experience and projects."""
    for section, prefix in (("experience", "X"), ("projects", "P")):
        for e_index, entry in enumerate(getattr(resume, section)):
            name = entry.company if section == "experience" else entry.name
            stack = ", ".join(getattr(entry, "tech", []) or [])
            context = f"{name}{' - ' + entry.title if getattr(entry, 'title', '') else ''}" + (f" | stack: {stack}" if stack else "")
            for b_index, _ in enumerate(entry.bullets):
                yield f"{prefix}{e_index + 1}.{b_index + 1}", entry, b_index, context


async def rewrite_bullets(llm: LLMPort, resume: Resume, requirements: list[str]) -> RewriteReport:
    resume = resume.model_copy(deep=True)
    items = list(_items(resume))
    report = RewriteReport(resume)
    if not items:
        return report
    # Repair PDF spacing artifacts ("serving500+ userswith") first: they are extraction noise,
    # not facts, and the checks below compare words and numbers against this text.
    for _, entry, index, _ in items:
        entry.bullets[index] = display_text(entry.bullets[index])
    originals = {key: entry.bullets[index] for key, entry, index, _ in items}
    schema = RewriteResult.model_json_schema()
    schema["$defs"]["RewrittenBullet"]["properties"]["id"]["enum"] = list(originals)
    try:
        result = await structured_call(
            llm, system=prompts.REWRITE_SYSTEM, model=RewriteResult, max_tokens=3000, schema=schema,
            payload={"requirements": requirements,
                     "bullets": [{"id": key, "text": originals[key], "context": context}
                                 for key, _, _, context in items]},
        )
    except (StructuredOutputError, LLMError) as exc:
        # Rewording is an enhancement: if it fails, the selected original bullets are used as-is.
        log.warning("bullet_rewrite_skipped %s", exc)
        report.kept_original = len(items)
        return report
    proposed = {b.id: b.text.strip().rstrip(".") for b in result.bullets if b.id in originals}
    for key, entry, index, context in items:
        original = originals[key]
        candidate = proposed.get(key, "")
        if not candidate or candidate == original.rstrip("."):
            report.kept_original += 1
            continue
        verdict = check_rewrite(original, candidate, context)
        if verdict.ok:
            entry.bullets[index] = candidate
            report.reworded += 1
        else:
            report.kept_original += 1
            report.rejected.append((original, candidate, verdict.reasons))
            log.info("bullet_rewrite_rejected reasons=%s", verdict.reasons)
    return report
