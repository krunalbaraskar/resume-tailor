"""Decide which kind of request a message is. Rule-based for now (free and predictable);
Week 4 can replace this with an LLM router inside the LangGraph graph."""

import re
from typing import Literal

TaskType = Literal["tailor", "gap", "prep", "qa"]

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


def classify_task(text: str) -> TaskType:
    if _TAILOR.search(text):
        return "tailor"
    if _GAP.search(text):
        return "gap"
    if _PREP.search(text):
        return "prep"
    return "qa"
