from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import errors, types

from resumepilot_api.ports.llm import LLMError, LLMMessage, LLMRefusedError

# Finish reasons that mean "the model declined", as opposed to "ran out of room" etc.
_REFUSAL_REASONS = {
    types.FinishReason.SAFETY,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.SPII,
}


class GeminiLLM:
    """Gemini via the official `google-genai` SDK.

    - Gemini calls the assistant role "model", so we translate our messages.
    - Thinking tokens count against `max_output_tokens` on Gemini, so by default thinking
      is kept at a minimal level: the tiny guard classifier would otherwise run out of room.
      Set `thinking_level=""` to leave the model's default alone.
    - `effort` is accepted for interface compatibility but not used.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        thinking_level: str = "minimal",
        client: genai.Client | None = None,
    ) -> None:
        self._client = client or genai.Client(api_key=api_key)
        self._model = model
        self._thinking_level = thinking_level.strip().upper()

    def _config(self, system: str, max_tokens: int) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {"system_instruction": system, "max_output_tokens": max_tokens}
        if self._thinking_level:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(self._thinking_level)
            )
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _contents(messages: list[LLMMessage]) -> list[types.Content]:
        return [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part(text=m["content"])],
            )
            for m in messages
        ]

    @staticmethod
    def _check_refusal(response: types.GenerateContentResponse) -> None:
        feedback = response.prompt_feedback
        if feedback is not None and feedback.block_reason is not None:
            raise LLMRefusedError("The model declined this request.")
        for candidate in response.candidates or []:
            if candidate.finish_reason in _REFUSAL_REASONS:
                raise LLMRefusedError("The model declined this request.")

    async def complete(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "low"
    ) -> str:
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=self._contents(messages),
                config=self._config(system, max_tokens),
            )
        except errors.APIError as exc:
            raise LLMError(str(exc)) from exc
        self._check_refusal(response)
        return response.text or ""

    async def stream(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "medium"
    ) -> AsyncIterator[str]:
        try:
            chunks = await self._client.aio.models.generate_content_stream(
                model=self._model,
                contents=self._contents(messages),
                config=self._config(system, max_tokens),
            )
            async for chunk in chunks:
                self._check_refusal(chunk)
                if chunk.text:
                    yield chunk.text
        except errors.APIError as exc:
            raise LLMError(str(exc)) from exc
