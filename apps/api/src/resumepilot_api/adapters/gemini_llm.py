import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import errors, types

from resumepilot_api.ports.llm import (
    LLMBusyError,
    LLMError,
    LLMMessage,
    LLMQuotaError,
    LLMRefusedError,
    used_model,
)

log = logging.getLogger(__name__)

# HTTP codes meaning "the service is overloaded / rate-limiting; trying again soon works".
TRANSIENT_CODES = {429, 500, 502, 503, 504}
DEFAULT_RETRY_DELAYS = (2.0, 5.0, 10.0)  # seconds to wait before each retry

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
    - Temporary overloads (HTTP 429 per minute, 5xx) are retried after a short wait.
    - A used-up DAILY quota can't be fixed by waiting a few seconds: it fails at once with a
      clear message, and the model is not asked again until its quota resets.
    - Quotas are per model, so `fallback_models` are tried (in order) when the first model is
      out of quota or overloaded.
    """

    supports_json = True  # accepts json_mode=True
    supports_json_schema = True  # accepts json_schema={...}: constrained decoding, temperature 0

    def __init__(
        self,
        api_key: str,
        model: str,
        thinking_level: str = "minimal",
        client: genai.Client | None = None,
        retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
        fallback_models: tuple[str, ...] = (),
    ) -> None:
        self._client = client or genai.Client(api_key=api_key)
        self._models = (model, *[m for m in fallback_models if m and m != model])
        self._thinking_level = thinking_level.strip().upper()
        self._retry_delays = retry_delays
        # model -> (monotonic time its daily quota resets, the error to repeat until then)
        self._quota_blocked: dict[str, tuple[float, LLMQuotaError]] = {}

    # --- errors ---------------------------------------------------------------------------

    def _check_quota_block(self, model: str) -> None:
        blocked = self._quota_blocked.get(model)
        if blocked is None:
            return
        until, error = blocked
        if time.monotonic() >= until:
            del self._quota_blocked[model]
            return
        raise error

    def _classify(self, exc: errors.APIError, model: str) -> LLMError:
        text = str(exc)
        code = getattr(exc, "code", None)
        if code == 429 and re.search(r"PerDay|per day", text, re.IGNORECASE):
            retry_after = _retry_seconds(text)
            error = LLMQuotaError(_quota_message(text, model, retry_after), retry_after)
            wait = min(retry_after or MAX_BLOCK_SECONDS, MAX_BLOCK_SECONDS)
            self._quota_blocked[model] = (time.monotonic() + wait, error)
            return error
        if code in TRANSIENT_CODES:
            return LLMBusyError(text)
        return LLMError(text)

    def _wait_before_retry(self, exc: errors.APIError, attempt: int) -> float:
        """How long to wait: Google's own hint when it is short, otherwise our schedule."""
        hint = _retry_seconds(str(exc))
        scheduled = self._retry_delays[attempt]
        return min(hint, MAX_HINT_WAIT) if hint is not None and hint <= MAX_HINT_WAIT else scheduled

    # --- building requests ----------------------------------------------------------------

    def _config(
        self, system: str, max_tokens: int, json_mode: bool = False, json_schema: dict | None = None
    ) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {"system_instruction": system, "max_output_tokens": max_tokens}
        if json_mode or json_schema is not None:
            kwargs["response_mime_type"] = "application/json"
        if json_schema is not None:
            # Structured decisions must be repeatable: the same JD and files should give the
            # same gap analysis or ranking every time, so sampling is turned off.
            kwargs["response_json_schema"] = json_schema
            kwargs["temperature"] = 0.0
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

    # --- one model at a time --------------------------------------------------------------

    async def _complete_with(
        self, model: str, system: str, messages: list[LLMMessage], max_tokens: int,
        json_mode: bool = False, json_schema: dict | None = None,
    ) -> str:
        self._check_quota_block(model)
        for attempt in range(len(self._retry_delays) + 1):
            try:
                response = await self._client.aio.models.generate_content(
                    model=model,
                    contents=self._contents(messages),
                    config=self._config(system, max_tokens, json_mode, json_schema),
                )
                break
            except errors.APIError as exc:
                if json_schema is not None and getattr(exc, "code", None) == 400:
                    # A schema feature this model doesn't accept: fall back to plain JSON mode.
                    # The caller still validates the reply against the same Pydantic model.
                    log.warning("Gemini rejected the response schema (%s); retrying in JSON mode", model)
                    return await self._complete_with(model, system, messages, max_tokens, True, None)
                error = self._classify(exc, model)
                if isinstance(error, LLMBusyError) and attempt < len(self._retry_delays):
                    delay = self._wait_before_retry(exc, attempt)
                    log.warning("Gemini busy (%s, %s); retrying in %.0fs", getattr(exc, "code", "?"), model, delay)
                    await asyncio.sleep(delay)
                    continue
                raise error from exc
        self._check_refusal(response)
        used_model.set(f"Gemini · {model}")
        return response.text or ""

    async def _stream_with(
        self, model: str, system: str, messages: list[LLMMessage], max_tokens: int
    ) -> AsyncIterator[str]:
        self._check_quota_block(model)
        attempt = 0
        while True:
            started = False  # once text has reached the user we can't safely start over
            try:
                chunks = await self._client.aio.models.generate_content_stream(
                    model=model,
                    contents=self._contents(messages),
                    config=self._config(system, max_tokens),
                )
                async for chunk in chunks:
                    self._check_refusal(chunk)
                    if chunk.text:
                        started = True
                        used_model.set(f"Gemini · {model}")
                        yield chunk.text
                return
            except errors.APIError as exc:
                error = self._classify(exc, model)
                if not started and isinstance(error, LLMBusyError) and attempt < len(self._retry_delays):
                    delay = self._wait_before_retry(exc, attempt)
                    attempt += 1
                    log.warning("Gemini busy (%s, %s); retrying in %.0fs", getattr(exc, "code", "?"), model, delay)
                    await asyncio.sleep(delay)
                    continue
                raise error from exc

    # --- the public interface: try each model in turn --------------------------------------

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
        last: LLMError | None = None
        for model in self._models:
            try:
                return await self._complete_with(model, system, messages, max_tokens, json_mode, json_schema)
            except (LLMQuotaError, LLMBusyError) as exc:
                log.warning("Gemini model %s unavailable (%s)", model, type(exc).__name__)
                last = exc  # out of quota or overloaded: try the next model, if there is one
        assert last is not None
        raise last

    async def stream(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "medium"
    ) -> AsyncIterator[str]:
        last: LLMError | None = None
        for model in self._models:
            started = False
            try:
                async for piece in self._stream_with(model, system, messages, max_tokens):
                    started = True
                    yield piece
                return
            except (LLMQuotaError, LLMBusyError) as exc:
                if started:
                    raise  # text already reached the user; switching models would garble it
                log.warning("Gemini model %s unavailable (%s)", model, type(exc).__name__)
                last = exc
        assert last is not None
        raise last


# --- helpers for reading Google's error text ------------------------------------------------

MAX_HINT_WAIT = 30.0  # never wait longer than this on a "retry in N seconds" hint
MAX_BLOCK_SECONDS = 24 * 3600


def _retry_seconds(text: str) -> float | None:
    """Seconds Google says to wait: "retryDelay': '42480s'" or "retry in 11h48m0.79s"."""
    match = re.search(r"retryDelay'?\"?:\s*'?\"?(\d+(?:\.\d+)?)s", text)
    if match:
        return float(match.group(1))
    match = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", text)
    if match and any(match.groups()):
        hours, minutes, seconds = (float(g) if g else 0.0 for g in match.groups())
        return hours * 3600 + minutes * 60 + seconds
    return None


def _format_wait(seconds: float | None) -> str:
    if seconds is None:
        return "later"
    minutes = round(seconds / 60)
    if minutes < 1:
        return "in under a minute"
    hours, minutes = divmod(minutes, 60)
    return f"in about {hours}h {minutes:02d}m" if hours else f"in about {minutes} min"


def _quota_message(text: str, model: str, retry_after: float | None) -> str:
    limit = re.search(r"limit:\s*(\d+)", text)
    named = re.search(r"model:\s*([\w.\-]+)", text)
    tier = " on the free tier" if "Free Tier" in text or "free_tier" in text else ""
    what = f"{limit.group(1)} requests per day" if limit else "requests per day"
    return (
        f"Your Gemini API daily limit is used up ({what} for {named.group(1) if named else model}"
        f"{tier}). It resets {_format_wait(retry_after)}."
    )
