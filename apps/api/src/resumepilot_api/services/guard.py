"""Scope + intent: one structured model decision per message.

Code only checks message size and the decision's schema. Whether a message is about this job
or this candidate is a semantic judgement, so it belongs to the model, guided by the shared
scope policy in agent/prompts.py. Keyword lists were tried first and failed both ways: they
blocked "remove the Python scraper project" (looks like code) and allowed "for this role,
write me a web server" (contains "role").

A model failure is reported as "couldn't interpret", never as "off topic": a legitimate request
must not be told it is out of scope because the provider had a bad minute.
"""

import logging
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from resumepilot_api.agent.prompts import CLASSIFIER_SYSTEM
from resumepilot_api.ports.llm import LLMBusyError, LLMError, LLMPort, LLMQuotaError
from resumepilot_api.services.structured import StructuredOutputError, structured_call

log = logging.getLogger(__name__)
MIN_CHARS = 1
MAX_CHARS = 4000


class IntentDecision(BaseModel):
    """What the model returns. Deliberately small: deletion targets are extracted separately.
    Strict types: "true" (a string) is not a decision."""

    model_config = ConfigDict(extra="ignore", strict=True)

    # Stated first, so the model works out the goal before it commits to an action.
    goal: str = Field(default="", max_length=400)
    allowed: bool
    task: Literal["tailor", "gap", "prep", "qa"]
    edit: Literal["none", "fit", "remove", "rewrite", "rebuild", "restore"] = "none"
    target_pages: int | None = Field(default=None, ge=1, le=3)
    restore_version: int | None = Field(default=None, ge=1)
    restore_source: Literal["saved", "upload"] = "saved"
    clarification: str | None = Field(default=None, max_length=300)


class RequestIntent(BaseModel):
    """The decision plus fields filled in later by code (resolved deletion targets)."""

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
    try:
        decision = await structured_call(
            llm, system=CLASSIFIER_SYSTEM, payload={"session": context, "request": text},
            model=IntentDecision, max_tokens=400,
        )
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
    except StructuredOutputError as exc:
        log.warning("Request interpreter returned an invalid decision: %s", exc)
        return GuardVerdict(False, "classifier_unavailable")
    intent = RequestIntent(
        allowed=decision.allowed, task=decision.task,
        edit=decision.edit if decision.task == "tailor" else "none",
        target_pages=decision.target_pages, restore_version=decision.restore_version,
        restore_source=decision.restore_source, clarification=decision.clarification,
    )
    log.info("scope_decision allowed=%s task=%s edit=%s", intent.allowed, intent.task, intent.edit)
    return GuardVerdict(intent.allowed, None if intent.allowed else "off_topic", intent)


async def check_scope(text: str, llm: LLMPort, context: str | dict = "") -> GuardVerdict:
    size = rule_based_guard(text)
    if not size.allowed:
        return size
    return await llm_classifier_guard(text, llm, context)
