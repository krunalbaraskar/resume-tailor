from collections.abc import AsyncIterator
from typing import Any

import anthropic

from resumepilot_api.ports.llm import LLMError, LLMMessage, LLMRefusedError, used_model


class AnthropicLLM:
    """Claude via the official SDK.

    - Thinking is switched off (`between_tools`): chat answers and the tiny guard
      classifier should start immediately, and thinking tokens would eat the classifier's
      small output budget. Quality here comes from the evidence in the prompt.
    - `effort` controls how much work the model puts in (low/medium/high).
    - Optional server-side fallback: if the model declines a request, the API retries it
      on a substitute model within the same call.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        use_fallbacks: bool = True,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        self._client = client or anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model
        self._use_fallbacks = use_fallbacks

    def _request(
        self, system: str, messages: list[LLMMessage], max_tokens: int, effort: str
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "thinking": {"type": "between_tools"},
            "output_config": {"effort": effort},
        }
        if self._use_fallbacks:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        return kwargs

    def _api(self) -> Any:
        # Fallbacks are a beta feature, so they live on the beta endpoint.
        return self._client.beta.messages if self._use_fallbacks else self._client.messages

    async def complete(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "low"
    ) -> str:
        try:
            response = await self._api().create(**self._request(system, messages, max_tokens, effort))
        except anthropic.APIError as exc:
            raise LLMError(str(exc)) from exc
        if response.stop_reason == "refusal":
            raise LLMRefusedError("The model declined this request.")
        used_model.set(f"Claude · {self._model}")
        return "".join(b.text for b in response.content if b.type == "text")

    async def stream(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "medium"
    ) -> AsyncIterator[str]:
        try:
            async with self._api().stream(
                **self._request(system, messages, max_tokens, effort)
            ) as stream:
                async for text in stream.text_stream:
                    used_model.set(f"Claude · {self._model}")
                    yield text
                final = await stream.get_final_message()
        except anthropic.APIError as exc:
            raise LLMError(str(exc)) from exc
        if final.stop_reason == "refusal":  # always check before trusting the output
            raise LLMRefusedError("The model declined this request.")
