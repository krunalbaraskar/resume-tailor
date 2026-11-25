"""Try several models in order: for example the cloud API first, the local model second.

A model is skipped only when it is out of quota, overloaded or not reachable. A real error (a
bad request, a refusal) is passed on as it is, because another model wouldn't change it.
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


class FallbackLLM:
    def __init__(self, members: Sequence[LLMPort]) -> None:
        self._members = list(members)

    @property
    def supports_json(self) -> bool:
        return any(getattr(m, "supports_json", False) for m in self._members)

    @property
    def input_char_budget(self) -> int | None:
        """The prompt has to fit the SMALLEST context window in the chain, because any member
        might be the one that ends up answering."""
        budgets = [b for m in self._members if (b := getattr(m, "input_char_budget", None))]
        return min(budgets) if budgets else None

    @staticmethod
    def _kwargs(member: LLMPort, json_mode: bool) -> dict[str, Any]:
        # Only models that understand JSON mode are told about it.
        return {"json_mode": True} if json_mode and getattr(member, "supports_json", False) else {}

    async def complete(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int,
        effort: str = "low",
        json_mode: bool = False,
    ) -> str:
        errors: list[LLMError] = []
        for member in self._members:
            try:
                return await member.complete(
                    system=system, messages=messages, max_tokens=max_tokens, effort=effort,
                    **self._kwargs(member, json_mode),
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
        for member in self._members:
            started = False
            try:
                async for piece in member.stream(
                    system=system, messages=messages, max_tokens=max_tokens, effort=effort,
                    **self._kwargs(member, json_mode),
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
