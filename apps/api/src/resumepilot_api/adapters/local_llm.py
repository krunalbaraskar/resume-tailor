"""A model running on your own computer (or network).

Two kinds of local server are supported:
- Ollama (the default): `POST /api/chat`. Lets us set the context window per request.
- OpenAI-compatible servers (LM Studio, llama.cpp's llama-server, vLLM): `POST /chat/completions`.
  Put the server's /v1 address in LOCAL_LLM_BASE_URL.

Local models have much smaller context windows than cloud models, so this adapter reports an
`input_char_budget` that the prompts are fitted to.
"""

import json
import logging
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from urllib.parse import urlparse, urlunparse

import httpx

from resumepilot_api.ports.llm import LLMBusyError, LLMError, LLMMessage, used_model

log = logging.getLogger(__name__)

CHARS_PER_TOKEN = 3  # a cautious estimate for English text
OUTPUT_RESERVE_TOKENS = 1500  # room kept free in the context window for the answer


@dataclass(frozen=True)
class LocalStatus:
    """Is the local model usable right now? (for the model picker in the web app)"""

    reachable: bool
    model_ready: bool
    detail: str  # a short sentence for the person using the app


def resolve_base_url(url: str) -> str:
    """Inside a Docker container "localhost" is the container itself, not your computer, so a
    localhost address is pointed at the host instead. The same .env then works both ways."""
    url = url.rstrip("/")
    parts = urlparse(url)
    if os.path.exists("/.dockerenv") and parts.hostname in ("localhost", "127.0.0.1", "::1"):
        netloc = "host.docker.internal" + (f":{parts.port}" if parts.port else "")
        return urlunparse(parts._replace(netloc=netloc))
    return url


class _ThinkFilter:
    """Reasoning models (Qwen3, DeepSeek-R1...) wrap their thinking in <think>...</think>. That is
    not part of the answer, so it is dropped, even when a tag is split across two chunks."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False

    @staticmethod
    def _partial_suffix(text: str, tag: str) -> int:
        """Length of the longest end of `text` that could be the start of `tag`."""
        for size in range(min(len(tag) - 1, len(text)), 0, -1):
            if text.endswith(tag[:size]):
                return size
        return 0

    def feed(self, piece: str) -> str:
        self._buffer += piece
        out: list[str] = []
        while True:
            if self._inside:
                end = self._buffer.find(self.CLOSE)
                if end == -1:
                    self._buffer = self._buffer[len(self._buffer) - self._partial_suffix(self._buffer, self.CLOSE):]
                    break
                self._buffer = self._buffer[end + len(self.CLOSE):]
                self._inside = False
            else:
                start = self._buffer.find(self.OPEN)
                if start == -1:
                    keep = self._partial_suffix(self._buffer, self.OPEN)
                    out.append(self._buffer[: len(self._buffer) - keep])
                    self._buffer = self._buffer[len(self._buffer) - keep:]
                    break
                out.append(self._buffer[:start])
                self._buffer = self._buffer[start + len(self.OPEN):]
                self._inside = True
        return "".join(out)

    def flush(self) -> str:
        rest, self._buffer = ("" if self._inside else self._buffer), ""
        return rest


class LocalLLM:
    supports_json = True  # accepts json_mode=True (the resume builder asks for JSON)

    def __init__(
        self,
        base_url: str,
        model: str,
        api: str = "ollama",
        num_ctx: int = 8192,
        timeout: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base = resolve_base_url(base_url)
        self._model = model
        self._api = api
        self.supports_json_schema = api == "ollama"
        self._num_ctx = num_ctx
        self._timeout = timeout
        self._transport = transport  # tests pass a mock transport here
        self.label = f"Local · {model}"
        self.input_char_budget = max((num_ctx - OUTPUT_RESERVE_TOKENS) * CHARS_PER_TOKEN, 4000)

    # --- plumbing ---------------------------------------------------------------------------

    def _client(self, timeout: float | None = None) -> httpx.AsyncClient:
        # One short-lived client per call: nothing is shared between event loops or requests.
        return httpx.AsyncClient(
            transport=self._transport,
            timeout=httpx.Timeout(timeout or self._timeout, connect=5.0),
        )

    def _request(
        self, system: str, messages: list[LLMMessage], max_tokens: int, json_mode: bool, stream: bool,
        json_schema: dict | None = None,
    ) -> tuple[str, dict]:
        if json_schema is not None and not self.supports_json_schema:
            raise LLMError("This local server does not advertise JSON Schema support.")
        chat = [{"role": "system", "content": system}, *messages]
        if self._api == "openai":
            body: dict = {
                "model": self._model, "messages": chat, "max_tokens": max_tokens,
                "stream": stream, "temperature": 0.3,
            }
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            return f"{self._base}/chat/completions", body
        body = {
            "model": self._model, "messages": chat, "stream": stream, "keep_alive": "15m",
            "options": {"num_ctx": self._num_ctx, "num_predict": max_tokens, "temperature": 0.3},
        }
        if json_schema is not None:
            body["format"] = json_schema
        elif json_mode:
            body["format"] = "json"
        return f"{self._base}/api/chat", body

    def _unavailable(self, exc: Exception) -> LLMBusyError:
        """A failure to reach the local server, in words the person can act on."""
        if isinstance(exc, httpx.ReadTimeout):
            return LLMBusyError(
                "local model timed out",
                user_message=(
                    f"The local model took too long to answer (over {int(self._timeout)} seconds). "
                    "Try a smaller model or a shorter request."
                ),
            )
        return LLMBusyError(
            f"local model not reachable: {exc}",
            user_message=(
                f"The local model isn't running (nothing answered at {self._base}). "
                "Start Ollama, then try again."
            ),
        )

    def _http_error(self, status: int, body: str) -> LLMError:
        if status == 404:  # Ollama: "model 'x' not found, try pulling it first"
            return LLMBusyError(
                f"local model not found: {body[:200]}",
                user_message=f"The local model '{self._model}' isn't downloaded yet. Run: ollama pull {self._model}",
            )
        return LLMError(f"local model returned HTTP {status}: {body[:300]}")

    def _text_of(self, data: dict) -> str:
        if self._api == "openai":
            return data["choices"][0]["message"]["content"] or ""
        return data.get("message", {}).get("content", "") or ""

    def _piece_of(self, line: str) -> tuple[str, bool]:
        """One streamed line -> (text, finished)."""
        line = line.strip()
        if not line:
            return "", False
        if self._api == "openai":
            if not line.startswith("data:"):
                return "", False
            payload = line[5:].strip()
            if payload == "[DONE]":
                return "", True
            choice = json.loads(payload)["choices"][0]
            return choice.get("delta", {}).get("content") or "", choice.get("finish_reason") is not None
        obj = json.loads(line)
        return obj.get("message", {}).get("content", "") or "", bool(obj.get("done"))

    # --- the model interface ------------------------------------------------------------------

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
        url, body = self._request(system, messages, max_tokens, json_mode, stream=False, json_schema=json_schema)
        if json_schema is not None or (json_mode and effort == "low"):
            # Schema-constrained interpretation/ranking should be stable at every effort.
            if self._api == "openai":
                body["temperature"] = 0.0
            else:
                body["options"]["temperature"] = 0.0
        try:
            async with self._client() as client:
                response = await client.post(url, json=body)
        except httpx.HTTPError as exc:
            raise self._unavailable(exc) from exc
        if response.status_code >= 400:
            raise self._http_error(response.status_code, response.text)
        try:
            text = self._text_of(response.json())
        except (ValueError, KeyError, IndexError) as exc:
            raise LLMError(f"unexpected reply from the local model: {response.text[:200]}") from exc
        filt = _ThinkFilter()
        used_model.set(self.label)
        return (filt.feed(text) + filt.flush()).strip()

    async def stream(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int,
        effort: str = "medium",
        json_mode: bool = False,
    ) -> AsyncIterator[str]:
        url, body = self._request(system, messages, max_tokens, json_mode, stream=True)
        filt = _ThinkFilter()
        try:
            async with self._client() as client, client.stream("POST", url, json=body) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise self._http_error(response.status_code, response.text)
                async for line in response.aiter_lines():
                    try:
                        piece, finished = self._piece_of(line)
                    except (ValueError, KeyError, IndexError):
                        continue  # a malformed line is skipped, not fatal
                    if text := filt.feed(piece):
                        used_model.set(self.label)
                        yield text
                    if finished:
                        break
        except httpx.HTTPError as exc:
            raise self._unavailable(exc) from exc
        if tail := filt.flush():
            yield tail

    # --- is it usable? (for the web app's model picker) -------------------------------------

    async def probe(self) -> LocalStatus:
        url = f"{self._base}/models" if self._api == "openai" else f"{self._base}/api/tags"
        try:
            async with self._client(timeout=2.0) as client:
                response = await client.get(url)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError):
            return LocalStatus(False, False, "Not running. Start Ollama.")
        names = (
            [m.get("id", "") for m in data.get("data", [])]
            if self._api == "openai"
            else [m.get("name", "") for m in data.get("models", [])]
        )
        if self._model in names or f"{self._model}:latest" in names:
            return LocalStatus(True, True, f"{self._model} is ready")
        return LocalStatus(True, False, f"Not downloaded. Run: ollama pull {self._model}")
