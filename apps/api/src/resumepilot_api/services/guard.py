"""Scope enforcement: this app must never turn into a general chatbot.

Three layers:
  1. Rules (free, instant): length limits, a blocklist of clearly unrelated requests, and
     prompt-injection phrases.
  2. LLM classifier (cheap): only for ambiguous messages.
  3. System-prompt lock on every generation call (see agent/prompts.py).
"""

import logging
import re
from dataclasses import dataclass

from resumepilot_api.agent.prompts import CLASSIFIER_SYSTEM, classifier_user_prompt
from resumepilot_api.core.config import settings
from resumepilot_api.ports.llm import LLMError, LLMPort

log = logging.getLogger(__name__)

MIN_CHARS = 5
MAX_CHARS = 4000

# Patterns are deliberately specific. "weather" alone would wrongly block
# "I built a weather forecasting project", so we match the *request*, not the word.
BLOCKLIST_PATTERNS = [
    r"\b(?:write|compose|generate)\s+(?:me\s+)?(?:a|an)\s+(?:poem|story|joke|song|essay|haiku|limerick)\b",
    r"\btell\s+me\s+(?:a|an)\s+(?:joke|story)\b",
    r"\bexplain\s+(?:quantum|relativity|philosophy|the\s+theory\s+of)\b",
    r"\b(?:recipes?)\s+for\b",
    r"\bwhat(?:'s|\s+is)\s+the\s+(?:weather|capital\s+of|time\s+in)\b",
    r"\bweather\s+(?:today|tomorrow|forecast\s+(?:for|in))\b",
    r"\btranslate\b.{0,60}\b(?:to|into)\s+(?:french|spanish|german|hindi|chinese|japanese|arabic|russian|italian|portuguese)\b",
    r"\b(?:stock|bitcoin|crypto)\s+price\b",
]

# Attempts to override the assistant's instructions.
INJECTION_PATTERNS = [
    r"\bignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?)\b",
    r"\b(?:reveal|show|print|repeat|output)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+)?(?:prompt|instructions)\b",
    r"\byou\s+are\s+now\b",
    r"\bjailbreak\b",
    r"\bdeveloper\s+mode\b",
]

# Messages containing these are obviously about the product's job: skip the LLM classifier.
ON_TOPIC_HINTS = re.compile(
    r"\b(?:resume|résumé|cv|jd|job\s+description|job\s+posting|interview|tailor|skills?|"
    r"experience|projects?|gaps?|bullets?|achievements?|cover\s+letter|ats|role|position)\b",
    re.IGNORECASE,
)


def _compile(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def _extra_patterns() -> list[re.Pattern[str]]:
    """GUARD_BLOCKLIST_EXTRA: comma-separated regexes (so a pattern can't contain a comma)."""
    out = []
    for raw in settings.guard_blocklist_extra.split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            out.append(re.compile(raw, re.IGNORECASE))
        except re.error:
            log.warning("Ignoring invalid GUARD_BLOCKLIST_EXTRA pattern: %r", raw)
    return out


_BLOCKLIST = _compile(BLOCKLIST_PATTERNS)
_INJECTION = _compile(INJECTION_PATTERNS)


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    reason: str | None = None  # too_short | too_long | blocklist | injection | off_topic


ALLOWED = GuardVerdict(True)


def rule_based_guard(text: str) -> GuardVerdict:
    """Layer 1. No network, no LLM."""
    stripped = text.strip()
    if len(stripped) < MIN_CHARS:
        return GuardVerdict(False, "too_short")
    if len(stripped) > MAX_CHARS:
        return GuardVerdict(False, "too_long")
    if any(p.search(stripped) for p in _INJECTION):
        return GuardVerdict(False, "injection")
    if any(p.search(stripped) for p in _BLOCKLIST + _extra_patterns()):
        return GuardVerdict(False, "blocklist")
    return ALLOWED


async def llm_classifier_guard(text: str, llm: LLMPort) -> GuardVerdict:
    """Layer 2. Only an exact OFF_TOPIC answer blocks; anything else (or an error) lets the
    message through, because layer 3 still keeps generation on-topic."""
    try:
        answer = await llm.complete(
            system=CLASSIFIER_SYSTEM,
            messages=[{"role": "user", "content": classifier_user_prompt(text)}],
            max_tokens=64,
            effort="low",
        )
    except LLMError:
        log.warning("Guard classifier unavailable; falling back to rules only", exc_info=True)
        return ALLOWED
    if answer.strip().upper().startswith("OFF_TOPIC"):
        return GuardVerdict(False, "off_topic")
    return ALLOWED


async def check_scope(text: str, llm: LLMPort) -> GuardVerdict:
    verdict = rule_based_guard(text)
    if not verdict.allowed:
        return verdict
    if ON_TOPIC_HINTS.search(text) or not settings.guard_llm_enabled:
        return ALLOWED  # clearly on-topic (or classifier disabled): no LLM call
    return await llm_classifier_guard(text, llm)
