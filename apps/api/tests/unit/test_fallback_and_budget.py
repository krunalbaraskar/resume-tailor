"""Model chains (API first, local second), the person's choice, and fitting prompts to a window."""

import pytest

from resumepilot_api.adapters.fallback_llm import FallbackLLM
from resumepilot_api.core.providers import LocalNotConfigured, select_llm
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.ports.llm import LLMBusyError, LLMError, LLMQuotaError
from resumepilot_api.services.context_budget import fit_evidence

MSGS = [{"role": "user", "content": "hi"}]


class Member:
    def __init__(self, text="ok", error=None, budget=None, json=False):
        self.text, self.error, self.calls, self.kwargs = text, error, 0, []
        if budget:
            self.input_char_budget = budget
        if json:
            self.supports_json = True

    async def complete(self, *, system, messages, max_tokens, effort="low", **extra):
        self.calls += 1
        self.kwargs.append(extra)
        if self.error:
            raise self.error
        return self.text

    async def stream(self, *, system, messages, max_tokens, effort="medium", **extra):
        self.calls += 1
        self.kwargs.append(extra)
        if self.error:
            raise self.error
        for piece in self.text.split():
            yield piece


QUOTA = LLMQuotaError("Your Gemini API daily limit is used up (20 requests per day).", 3600)
DOWN = LLMBusyError("refused", user_message="The local model isn't running. Start Ollama.")


async def test_the_second_model_answers_when_the_first_is_out_of_quota():
    api, local = Member(error=QUOTA), Member("from local")
    chain = FallbackLLM([api, local])
    assert await chain.complete(system="S", messages=MSGS, max_tokens=9) == "from local"
    assert [p async for p in chain.stream(system="S", messages=MSGS, max_tokens=9)] == ["from", "local"]
    assert api.calls == 2 and local.calls == 2


async def test_a_working_first_model_means_the_second_is_never_used():
    api, local = Member("from api"), Member("from local")
    assert await FallbackLLM([api, local]).complete(system="S", messages=MSGS, max_tokens=9) == "from api"
    assert local.calls == 0


async def test_a_real_error_is_not_hidden_by_trying_another_model():
    api, local = Member(error=LLMError("bad request")), Member("from local")
    with pytest.raises(LLMError, match="bad request"):
        await FallbackLLM([api, local]).complete(system="S", messages=MSGS, max_tokens=9)
    assert local.calls == 0


async def test_when_every_model_fails_the_message_explains_both():
    chain = FallbackLLM([Member(error=QUOTA), Member(error=DOWN)])
    with pytest.raises(LLMQuotaError) as info:
        await chain.complete(system="S", messages=MSGS, max_tokens=9)
    said = info.value.user_message
    assert "daily limit is used up" in said and "Then the fallback model failed too" in said
    assert "isn't running" in said and info.value.retry_after == 3600

    # ...and for a first model that is merely busy
    second = LLMBusyError("x", user_message="Second one is down too.")
    chain = FallbackLLM([Member(error=DOWN), Member(error=second)])
    with pytest.raises(LLMBusyError) as info:
        await chain.complete(system="S", messages=MSGS, max_tokens=9)
    assert "isn't running" in info.value.user_message and "Second one is down too" in info.value.user_message


async def test_a_stream_is_not_restarted_on_another_model_once_text_was_sent():
    class DropsMidway(Member):
        async def stream(self, **kwargs):
            yield "partial"
            raise DOWN

    local = Member("other")
    chain = FallbackLLM([DropsMidway(), local])
    got = []
    with pytest.raises(LLMBusyError):
        async for piece in chain.stream(system="S", messages=MSGS, max_tokens=9):
            got.append(piece)
    assert got == ["partial"] and local.calls == 0


async def test_json_mode_reaches_only_the_models_that_understand_it():
    plain, smart = Member(error=QUOTA), Member("{}", json=True)
    chain = FallbackLLM([plain, smart])
    assert chain.supports_json
    await chain.complete(system="S", messages=MSGS, max_tokens=9, json_mode=True)
    assert plain.kwargs == [{}] and smart.kwargs == [{"json_mode": True}]


def test_prompts_are_sized_for_the_primary_model():
    # A cloud primary should not be throttled to a local fallback's 8k window...
    assert FallbackLLM([Member(), Member(budget=20_000)]).input_char_budget is None
    assert FallbackLLM([Member(budget=90_000), Member(budget=20_000)]).input_char_budget == 90_000


async def test_a_fallback_too_small_for_the_prompt_is_skipped_with_a_clear_reason():
    # ...so a fallback only takes a prompt that actually fits it, never a silently truncated one.
    api = Member("api", error=LLMQuotaError("Daily limit used up."))
    small = Member("local", budget=50)
    with pytest.raises(LLMQuotaError) as caught:
        await FallbackLLM([api, small]).complete(system="s" * 40, messages=[{"role": "user", "content": "x" * 40}], max_tokens=5)
    assert small.calls == 0 and "too large for the local model" in caught.value.user_message


# --- the person's choice ---------------------------------------------------------------------


def test_choosing_between_api_local_and_auto():
    api, local = Member("api"), Member("local")
    assert select_llm("api", api, local) is api
    assert select_llm("local", api, local) is local
    assert isinstance(select_llm("auto", api, local), FallbackLLM)
    assert select_llm("auto", api, None) is api  # nothing to fall back to
    assert select_llm("api", api, None) is api
    with pytest.raises(LocalNotConfigured):
        select_llm("local", api, None)


def test_no_choice_uses_the_servers_default(monkeypatch):
    from resumepilot_api.core.config import settings

    api, local = Member(), Member()
    monkeypatch.setattr(settings, "llm_mode", "local")
    assert select_llm(None, api, local) is local
    monkeypatch.setattr(settings, "llm_mode", "api")
    assert select_llm(None, api, local) is api


# --- fitting evidence to a small context window --------------------------------------------------


def ev(n, size=2000):
    return Evidence(f"c{n}", "x" * size, "notes.txt")


def test_a_model_with_a_huge_window_gets_everything():
    chunks = [ev(i) for i in range(30)]
    assert fit_evidence(chunks, None, 10_000) == chunks


def test_a_small_window_keeps_the_best_ranked_chunks_that_fit():
    chunks = [ev(i) for i in range(10)]
    kept = fit_evidence(chunks, budget_chars=20_000, fixed_chars=12_000)  # 8,000 chars of room
    assert kept == chunks[: len(kept)] and 2 <= len(kept) <= 4  # the best ones, in order
    assert sum(len(c.content) + 120 for c in kept) <= 8_000


def test_there_is_always_room_for_some_evidence_even_when_the_rest_is_huge():
    chunks = [ev(i) for i in range(10)]
    assert len(fit_evidence(chunks, budget_chars=10_000, fixed_chars=50_000)) >= 1
    assert fit_evidence([ev(0, size=9_000)], 10_000, 50_000) != []  # one oversized chunk is still kept
