from collections.abc import AsyncIterator
from contextvars import ContextVar
from typing import Literal, Protocol, TypedDict

# Which model produced the latest answer in this request, e.g. 'Gemini · gemini-3.6-flash' or
# 'Local · qwen2.5:7b'. Adapters set it after a successful call; the chat shows it to the user.
# (A context variable, so concurrent requests never see each other's value.)
used_model: ContextVar[str | None] = ContextVar("used_model", default=None)


class LLMMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class LLMError(Exception):
    """The provider failed (network, rate limit, outage...). Safe to retry later."""


class LLMBusyError(LLMError):
    """The provider is overloaded, rate-limiting us (HTTP 429 / 5xx) or not reachable at all.
    Retrying later, or using another model, should work.

    `user_message`, when set, is a plain-language explanation that is safe to show to the person
    using the app (for example "your local model is not running")."""

    def __init__(self, message: str = "", user_message: str | None = None) -> None:
        super().__init__(message)
        self.user_message = user_message


class LLMQuotaError(LLMError):
    """The account's quota is used up (for example the free tier's requests per day).

    Retrying soon cannot help, so callers fail fast. `user_message` says what happened and when
    it resets, in words that are safe to show to the person using the app."""

    def __init__(self, user_message: str, retry_after: float | None = None) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.retry_after = retry_after  # seconds until the quota resets, if the provider said


class LLMRefusedError(LLMError):
    """The model declined to answer for safety reasons."""


class LLMPort(Protocol):
    """Anything that can complete or stream a chat (Gemini, Claude, a local model, a test fake).

    Optional capabilities, read with getattr() so simple fakes don't need them:
    - supports_json: `complete(json_mode=True)` forces a JSON reply.
    - supports_json_schema: `complete(json_schema={...})` constrains the reply to a JSON Schema
      (constrained decoding). Adapters run schema calls at temperature 0 for repeatability.
    - input_char_budget: the prompt size (characters) the model can actually read; None = large.
    """

    async def complete(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "low"
    ) -> str:
        """One-shot call returning the full text. Used for every structured decision."""
        ...

    def stream(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "medium"
    ) -> AsyncIterator[str]:
        """Yields text pieces as they are generated."""
        ...
