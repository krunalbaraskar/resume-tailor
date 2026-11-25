"""The model interprets scope and intent using the shared system policy.

Only request size and structured-output validation are deterministic. No keyword,
regex, code detector or phrase shortcut decides whether a request is on topic.
"""

import json
import logging
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from resumepilot_api.agent.prompts import CLASSIFIER_SYSTEM
from resumepilot_api.ports.llm import LLMBusyError, LLMError, LLMPort, LLMQuotaError

log = logging.getLogger(__name__)
MIN_CHARS = 1
MAX_CHARS = 4000


class RequestIntent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    allowed: bool
    task: Literal["tailor", "gap", "prep", "qa"]
    edit: Literal["none", "fit", "remove", "rewrite", "rebuild", "restore"]
    target_pages: int | None = Field(default=None, ge=1, le=3)
    remove_ids: list[str] = Field(default_factory=list, max_length=40)
    remove_scope: Literal["one", "many", "section"] = "one"
    remove_targets: list["RemovalTarget"] = Field(default_factory=list, max_length=40)
    restore_version: int | None = Field(default=None, ge=1)
    restore_source: Literal["saved", "upload"] = "saved"
    clarification: str | None = Field(default=None, max_length=300)


class RemovalTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    section: Literal["projects", "experience", "education", "skills", "achievements"]
    reference: str = Field(min_length=1, max_length=300)
    selector: Literal["name", "ordinal", "all", "context"] = "name"
    position: int | None = Field(default=None, ge=1, le=40)
    context_reference: str | None = Field(default=None, max_length=300)


RequestIntent.model_rebuild()


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    reason: str | None = None
    intent: RequestIntent | None = None
    user_message: str | None = None


ALLOWED = GuardVerdict(True)


def rule_based_guard(text: str) -> GuardVerdict:
    """Input-size validation only. Semantic decisions always belong to the model."""
    if not text.strip():
        return GuardVerdict(False, "too_short")
    if len(text.strip()) > MAX_CHARS:
        return GuardVerdict(False, "too_long")
    return ALLOWED


async def llm_classifier_guard(text: str, llm: LLMPort, context: str | dict = "") -> GuardVerdict:
    extra = {"json_mode": True} if getattr(llm, "supports_json", False) else {}
    if getattr(llm, "supports_json_schema", False):
        # Deletion targets have their own isolated, quoted-reference extractor. Asking
        # the scope model to emit large target arrays caused truncated decisions on 3B.
        schema = RequestIntent.model_json_schema()
        fields = {"allowed", "task", "edit", "target_pages", "restore_version", "restore_source", "clarification"}
        schema["properties"] = {key: value for key, value in schema["properties"].items() if key in fields}
        schema.pop("$defs", None)
        extra["json_schema"] = schema
    try:
        answer = await llm.complete(
            system=CLASSIFIER_SYSTEM,
            messages=[{"role": "user", "content": json.dumps({"session": context, "request": text})}],
            max_tokens=650, effort="low", **extra,
        )
        intent = RequestIntent.model_validate_json(answer)
    except LLMQuotaError as exc:
        return GuardVerdict(False, "classifier_unavailable", user_message=(
            exc.user_message + " Choose Local in the model picker to continue, or try the API after its quota resets."
        ))
    except LLMBusyError as exc:
        return GuardVerdict(False, "classifier_unavailable", user_message=exc.user_message or
                            "The selected model is temporarily unavailable. Try again or choose another model.")
    except LLMError:
        log.warning("Request interpreter unavailable")
        return GuardVerdict(False, "classifier_unavailable")
    except ValidationError as exc:
        log.warning("Request interpreter returned invalid fields: %s", [(error["loc"], error["type"]) for error in exc.errors(include_input=False)])
        return GuardVerdict(False, "classifier_unavailable")
    except ValueError:
        log.warning("Request interpreter returned invalid JSON")
        return GuardVerdict(False, "classifier_unavailable")
    return GuardVerdict(intent.allowed, None if intent.allowed else "off_topic", intent)


async def check_scope(text: str, llm: LLMPort, context: str | dict = "") -> GuardVerdict:
    size = rule_based_guard(text)
    if not size.allowed:
        return size
    return await llm_classifier_guard(text, llm, context)
