from collections.abc import AsyncIterator
from typing import Literal, Protocol, TypedDict


class LLMMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class LLMError(Exception):
    """The provider failed (network, rate limit, outage...). Safe to retry later."""


class LLMRefusedError(LLMError):
    """The model declined to answer for safety reasons."""


class LLMPort(Protocol):
    """Anything that can complete or stream a chat. Swappable (Anthropic, fake for tests)."""

    async def complete(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "low"
    ) -> str:
        """One-shot call returning the full text. Used for small jobs like classification."""
        ...

    def stream(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "medium"
    ) -> AsyncIterator[str]:
        """Yields text pieces as they are generated."""
        ...
