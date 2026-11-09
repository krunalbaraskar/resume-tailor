"""Checks what our Gemini adapter sends and how it reads replies, with a stand-in client.
No network, no API key, no cost."""

from types import SimpleNamespace

import pytest
from google.genai import errors, types

from resumepilot_api.adapters.gemini_llm import GeminiLLM
from resumepilot_api.ports.llm import LLMError, LLMRefusedError


def reply(text="", finish=types.FinishReason.STOP, block=None):
    """Build a real GenerateContentResponse so `.text` behaves like the real thing."""
    candidate = types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        finish_reason=finish,
    )
    feedback = types.GenerateContentResponsePromptFeedback(block_reason=block) if block else None
    return types.GenerateContentResponse(candidates=[candidate], prompt_feedback=feedback)


class FakeModels:
    def __init__(self, responses=None, error=None):
        self.responses, self.error, self.calls = responses or [], error, []

    async def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.responses[0]

    async def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error

        async def gen():
            for r in self.responses:
                yield r

        return gen()


def make_llm(models: FakeModels, **kwargs) -> GeminiLLM:
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return GeminiLLM("k", "gemini-3.6-flash", client=client, **kwargs)


MSGS = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "again"},
]


async def test_complete_sends_system_roles_and_limits():
    models = FakeModels([reply("ON_TOPIC")])
    text = await make_llm(models).complete(system="SYS", messages=MSGS, max_tokens=64)

    assert text == "ON_TOPIC"
    call = models.calls[0]
    assert call["model"] == "gemini-3.6-flash"
    assert [c.role for c in call["contents"]] == ["user", "model", "user"]  # assistant -> model
    assert call["contents"][1].parts[0].text == "hello"
    cfg = call["config"]
    assert cfg.system_instruction == "SYS" and cfg.max_output_tokens == 64
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL


async def test_thinking_level_can_be_left_to_the_model():
    models = FakeModels([reply("ok")])
    await make_llm(models, thinking_level="").complete(system="S", messages=MSGS[:1], max_tokens=9)
    assert models.calls[0]["config"].thinking_config is None


async def test_stream_yields_text_pieces_in_order():
    models = FakeModels([reply("Hel"), reply("lo "), reply("world")])
    pieces = [p async for p in make_llm(models).stream(system="S", messages=MSGS, max_tokens=50)]
    assert pieces == ["Hel", "lo ", "world"]


async def test_refusals_are_reported():
    blocked = FakeModels([reply("", finish=types.FinishReason.SAFETY)])
    with pytest.raises(LLMRefusedError):
        await make_llm(blocked).complete(system="S", messages=MSGS, max_tokens=9)

    prompt_blocked = FakeModels([reply("", block=types.BlockedReason.SAFETY)])
    with pytest.raises(LLMRefusedError):
        _ = [p async for p in make_llm(prompt_blocked).stream(system="S", messages=MSGS, max_tokens=9)]


async def test_api_errors_become_llm_errors():
    err = errors.APIError(503, {"error": {"message": "busy"}})
    with pytest.raises(LLMError):
        await make_llm(FakeModels(error=err)).complete(system="S", messages=MSGS, max_tokens=9)
    with pytest.raises(LLMError):
        _ = [p async for p in make_llm(FakeModels(error=err)).stream(system="S", messages=MSGS, max_tokens=9)]
