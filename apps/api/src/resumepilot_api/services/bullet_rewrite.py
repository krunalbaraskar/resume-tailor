"""Reword selected resume bullets toward the JD, with every rewrite checked against its source.

Selection (role_tailoring.py) decides WHICH facts appear. This step decides how they read:
the job-relevant technology or result moves to the front of the bullet. It is one model call
for the whole resume, and each returned bullet is checked deterministically against the
original bullet it replaces (services/claims.check_rewrite):

    same numbers · no new technologies or names · none lost · no ownership inflation ·
    negations kept · no more than a few new words

When several fail, the model gets one more try at just those, told what was wrong with each. A
rewrite that still fails any check is discarded and the original bullet is kept, so the worst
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
from resumepilot_api.services.claims import (
    added_technologies,
    changed_figures,
    check_rewrite,
    dropped_specifics,
    invented_means,
)
from resumepilot_api.services.structured import StructuredOutputError, structured_call

log = logging.getLogger(__name__)


class RewrittenBullet(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    text: str = Field(max_length=600)


RETRY_FROM = 3  # rejected rewrites worth one more model call


class RewriteResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    bullets: list[RewrittenBullet]


@dataclass
class RewriteReport:
    resume: Resume
    reworded: int = 0
    kept_original: int = 0
    failed: bool = False  # the model call itself failed: every bullet is the original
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

    async def ask(payload: dict) -> dict[str, str]:
        schema = RewriteResult.model_json_schema()
        schema["$defs"]["RewrittenBullet"]["properties"]["id"]["enum"] = [b["id"] for b in payload["bullets"]]
        result = await structured_call(llm, system=prompts.REWRITE_SYSTEM, model=RewriteResult, max_tokens=3000,
                                       schema=schema, payload=payload)
        return {b.id: b.text.strip().rstrip(".") for b in result.bullets if b.id in originals}

    contexts = {key: context for key, _, _, context in items}
    try:
        proposed = await ask({"requirements": requirements, "bullets": [
            {"id": key, "text": originals[key], "context": contexts[key]} for key in originals]})
    except (StructuredOutputError, LLMError) as exc:
        # Rewording is an enhancement: if it fails, the selected original bullets are used as-is.
        log.warning("bullet_rewrite_skipped %s", exc)
        report.kept_original = len(items)
        report.failed = True
        return report
    accepted, rejected = _judge(items, originals, proposed)
    if len(rejected) >= RETRY_FROM:
        try:
            second = await ask({"requirements": requirements, "bullets": [
                {"id": key, "text": originals[key], "context": contexts[key],
                 "your_last_version": proposed[key], "problem": "; ".join(reasons)}
                for key, reasons in rejected.items()]})
            proposed = {**{key: text for key, text in proposed.items() if key in accepted}, **second}
            accepted, rejected = _judge(items, originals, proposed)
        except (StructuredOutputError, LLMError) as exc:
            log.warning("bullet_rewrite_retry_skipped %s", exc)
    for key, entry, index, _ in items:
        if key in accepted:
            entry.bullets[index] = accepted[key]
            report.reworded += 1
        else:
            report.kept_original += 1
            if key in rejected:
                report.rejected.append((originals[key], proposed[key], rejected[key]))
                log.info("bullet_rewrite_rejected reasons=%s", rejected[key])
    return report


def _judge(items, originals: dict[str, str], proposed: dict[str, str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """(bullets to use, bullets refused with the reasons). A bullet left as it was is in neither."""
    accepted: dict[str, str] = {}
    rejected: dict[str, list[str]] = {}
    # The stack printed beside a project's name already lists its technologies. Naming one of
    # them inside a bullet that didn't is fine once; a live build wrote "using Python" into four
    # bullets of one project, which reads as keyword stuffing.
    repeated: dict[int, set[str]] = {}
    for key, entry, _, context in items:
        original, candidate = originals[key], proposed.get(key, "")
        if not candidate or candidate == original.rstrip("."):
            continue
        reasons = list(check_rewrite(original, candidate, context).reasons)
        if lost := dropped_specifics(original, candidate):
            reasons.append(f"left out of the source: {lost}")
        if changed := changed_figures(original, candidate):
            reasons.append(f"reworded these figures, copy them exactly: {changed}")
        if means := invented_means(original, candidate):
            reasons.append(f"says one thing was done by {means}; the source lists them as separate facts, so join them with 'and'")
        added = added_technologies(original, candidate)
        if len(added) > 1:
            reasons.append(f"a list of technologies the bullet doesn't mention: {sorted(added)}")
        elif added & repeated.get(id(entry), set()):
            reasons.append(f"keyword repeated: {sorted(added)}")
        if reasons:
            rejected[key] = reasons
            continue
        repeated.setdefault(id(entry), set()).update(added)
        # How their bullets end is the candidate's style, not the model's.
        accepted[key] = candidate + "." if original.endswith(".") else candidate
    return accepted, rejected
