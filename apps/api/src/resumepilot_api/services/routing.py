"""Decide which kind of request a message is.

Hybrid router: cheap keyword rules first. If exactly one task matches (or none, meaning a
plain question), that's the answer and no model call is made. Only when a message matches
SEVERAL tasks ("what am I missing and what should I study?") do we ask the model to pick.
"""

import logging
import re
from typing import Literal

from resumepilot_api.agent import prompts
from resumepilot_api.ports.llm import LLMError, LLMPort

log = logging.getLogger(__name__)

TaskType = Literal["tailor", "gap", "prep", "qa"]
ALL_TASKS: tuple[TaskType, ...] = ("tailor", "gap", "prep", "qa")

_TAILOR = re.compile(
    r"\btailor\b|\b(?:rewrite|customi[sz]e|optimi[sz]e|adapt|update|improve)\b.{0,40}\b(?:resume|cv)\b",
    re.IGNORECASE,
)
_GAP = re.compile(
    r"\b(?:gaps?|missing|lack(?:ing)?|weak(?:ness(?:es)?)?|compare|how\s+well|match(?:ing)?|qualif\w+)\b",
    re.IGNORECASE,
)
_PREP = re.compile(
    r"\b(?:prepare|prep|study|interview|topics?|behaviou?ral|system\s+design)\b", re.IGNORECASE
)
_RULES: tuple[tuple[TaskType, re.Pattern[str]], ...] = (
    ("tailor", _TAILOR),
    ("gap", _GAP),
    ("prep", _PREP),
)


def candidate_tasks(text: str) -> list[TaskType]:
    """Every task whose keywords appear in the text, in priority order."""
    return [task for task, pattern in _RULES if pattern.search(text)]


def classify_task(text: str) -> TaskType:
    """Pure rule-based answer: the highest-priority match, or a plain question."""
    return (candidate_tasks(text) or ["qa"])[0]


async def route_task(text: str, llm: LLMPort) -> TaskType:
    """Rules when they're clear; the model only to break a tie between several matches."""
    candidates = candidate_tasks(text)
    if len(candidates) <= 1:
        return candidates[0] if candidates else "qa"
    options = [*candidates, "qa"]
    try:
        reply = await llm.complete(
            system=prompts.ROUTER_SYSTEM,
            messages=[{"role": "user", "content": prompts.router_user_prompt(text, options)}],
            max_tokens=16,
            effort="low",
        )
    except LLMError:
        log.warning("Router model call failed; using rule-based priority", exc_info=True)
        return candidates[0]
    answer = reply.strip().lower()
    for task in options:
        if task in answer:
            return task  # type: ignore[return-value]
    return candidates[0]  # unusable reply: fall back to the rules
