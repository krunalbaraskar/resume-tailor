"""Try several models in order: for example the cloud API first, the local model second.

A model is skipped only when it is out of quota, overloaded or not reachable. A real error (a
bad request, a refusal) is passed on as it is, because another model wouldn't change it.

Prompts are sized for the FIRST (primary) model. A later member with a smaller context window
is only used when the prompt actually fits it: silently truncating a prompt is how a small model
"forgets" the job description, so it is better to say plainly that the fallback can't take it.
"""

import logging
from collections.abc import AsyncIterator, Sequence
from typing import Any

from resumepilot_api.ports.llm import (
    LLMBusyError,
    LLMError,
    LLMMessage,
    LLMPort,
    LLMQuotaError,
)

log = logging.getLogger(__name__)

SKIPPABLE = (LLMQuotaError, LLMBusyError)


def _combined(errors: list[LLMError]) -> LLMError:
    """Every model failed. Say why the first one failed and what then happened to the rest."""
    first = errors[0]
    if len(errors) == 1:
        return first
    base = getattr(first, "user_message", None) or "The first AI model is unavailable."
    later = " ".join(
        f"Then the fallback model failed too: {m}"
        for e in errors[1:]
        if (m := getattr(e, "user_message", None))
    )
    message = f"{base} {later}".strip()
    if isinstance(first, LLMQuotaError):
        return LLMQuotaError(message, first.retry_after)
    return LLMBusyError(str(first), user_message=message)


def _prompt_chars(system: str, messages: list[LLMMessage]) -> int:
    return len(system) + sum(len(m["content"]) for m in messages)


class FallbackLLM:
    def __init__(self, members: Sequence[LLMPort]) -> None:
        self._members = list(members)

    @property
    def supports_json(self) -> bool:
        return any(getattr(m, "supports_json", False) for m in self._members)

    @property
    def supports_json_schema(self) -> bool:
        return any(getattr(m, "supports_json_schema", False) for m in self._members)

    @property
    def input_char_budget(self) -> int | None:
        """Prompts are built for the primary model's window (see the module docstring)."""
        return getattr(self._members[0], "input_char_budget", None)

    @staticmethod
    def _kwargs(member: LLMPort, json_mode: bool, json_schema: dict | None) -> dict[str, Any]:
        # Each member gets the strongest structured-output mode it understands.
        if json_schema is not None and getattr(member, "supports_json_schema", False):
            return {"json_schema": json_schema}
        if (json_mode or json_schema is not None) and getattr(member, "supports_json", False):
            return {"json_mode": True}
        return {}

    @staticmethod
    def _too_large(member: LLMPort, size: int) -> LLMBusyError | None:
        budget = getattr(member, "input_char_budget", None)
        if budget and size > budget:
            return LLMBusyError(
                f"prompt of {size} chars exceeds {type(member).__name__} budget {budget}",
                user_message=("This request is too large for the local model's context window. "
                              "Try again when the cloud model is available."),
            )
        return None

    async def complete(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int,
        effort: str = "low",
        json_mode: bool = False,
        json_schema: dict | None = None,
    ) -> str:
        errors: list[LLMError] = []
        size = _prompt_chars(system, messages)
        for index, member in enumerate(self._members):
            if index and (too_large := self._too_large(member, size)):
                errors.append(too_large)
                continue
            try:
                return await member.complete(
                    system=system, messages=messages, max_tokens=max_tokens, effort=effort,
                    **self._kwargs(member, json_mode, json_schema),
                )
            except SKIPPABLE as exc:
                log.warning("Model %s unavailable (%s); trying the next one", type(member).__name__, type(exc).__name__)
                errors.append(exc)
        raise _combined(errors)

    async def stream(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int,
        effort: str = "medium",
        json_mode: bool = False,
    ) -> AsyncIterator[str]:
        errors: list[LLMError] = []
        size = _prompt_chars(system, messages)
        for index, member in enumerate(self._members):
            if index and (too_large := self._too_large(member, size)):
                errors.append(too_large)
                continue
            started = False
            try:
                async for piece in member.stream(
                    system=system, messages=messages, max_tokens=max_tokens, effort=effort,
                    **self._kwargs(member, json_mode, None),
                ):
                    started = True
                    yield piece
                return
            except SKIPPABLE as exc:
                if started:
                    raise  # text already reached the user; switching models would garble it
                log.warning("Model %s unavailable (%s); trying the next one", type(member).__name__, type(exc).__name__)
                errors.append(exc)
        raise _combined(errors)
