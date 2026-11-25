"""One way to ask a model for structured output, used by every LLM decision in the app.

    payload (JSON) ──► model (JSON-Schema constrained when the adapter supports it)
                   ──► parse ──► Pydantic validation ──► caller's semantic checks
                         └── on failure: one corrective retry that names the exact error

Why one helper: the guard, retrieval answers, gap analysis, ranking and bullet rewriting all
need the same thing (a typed object, never free text), and the same failure handling. Keeping
it in one place means a provider change (say, adding schema support to a new adapter) improves
every feature at once, and the retry/repair policy can be tested once.

Untrusted text (resumes, JDs, user questions) always travels inside the JSON payload, never
inside the system prompt, so it is data to the model rather than instructions.
"""

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from resumepilot_api.ports.llm import LLMPort

log = logging.getLogger(__name__)

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


class StructuredOutputError(ValueError):
    """The model did not produce a valid object, even after the corrective retry."""


class ContextTooLarge(StructuredOutputError):
    """The request does not fit the selected model's context window."""


def extract_json(text: str) -> Any:
    """Parse a JSON object from a reply, tolerating ```json fences and leading chatter."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except ValueError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def _error_summary(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = [f"{'.'.join(map(str, e['loc'])) or 'root'}: {e['msg']}" for e in exc.errors()[:6]]
        return "; ".join(parts)
    return str(exc)[:400]


def payload_size(system: str, payload: Any) -> int:
    return len(system) + len(json.dumps(payload, ensure_ascii=False))


async def structured_call[T: BaseModel](
    llm: LLMPort,
    *,
    system: str,
    payload: dict,
    model: type[T],
    max_tokens: int,
    schema: dict | None = None,
    check: Callable[[T], None] | None = None,
    retries: int = 1,
) -> T:
    """Ask for one `model` instance. `check` may raise ValueError for semantic problems
    (unknown IDs, unsupported claims); the retry tells the model exactly what was wrong."""
    budget = getattr(llm, "input_char_budget", None)
    if budget and payload_size(system, payload) + 200 > budget:
        raise ContextTooLarge("This request is larger than the selected model's context window.")
    extra: dict[str, Any] = {}
    if getattr(llm, "supports_json_schema", False):
        extra["json_schema"] = schema or model.model_json_schema()
    elif getattr(llm, "supports_json", False):
        extra["json_mode"] = True
    request = dict(payload)
    last: Exception | None = None
    for attempt in range(retries + 1):
        reply = await llm.complete(
            system=system,
            messages=[{"role": "user", "content": json.dumps(request, ensure_ascii=False)}],
            max_tokens=max_tokens, effort="low", **extra,
        )
        try:
            result = model.model_validate(extract_json(reply))
            if check:
                check(result)
            return result
        except (ValueError, ValidationError) as exc:  # JSONDecodeError is a ValueError
            last = exc
            log.info("structured_output_invalid model=%s attempt=%d error=%s",
                     model.__name__, attempt + 1, _error_summary(exc))
            request["correction"] = (
                "Your previous reply was rejected: " + _error_summary(exc)
                + ". Return a corrected JSON object for the same input."
            )
    raise StructuredOutputError(f"{model.__name__}: {_error_summary(last)}") from last
