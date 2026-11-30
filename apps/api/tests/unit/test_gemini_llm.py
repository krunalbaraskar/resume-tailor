"""Checks what our Gemini adapter sends and how it reads replies, with a stand-in client.
No network, no API key, no cost."""

from types import SimpleNamespace

import pytest
from google.genai import errors, types

from resumepilot_api.adapters.gemini_llm import GeminiLLM
from resumepilot_api.ports.llm import (
    LLMBusyError,
    LLMError,
    LLMQuotaError,
    LLMRefusedError,
)


def reply(text="", finish=types.FinishReason.STOP, block=None):
    """Build a real GenerateContentResponse so `.text` behaves like the real thing."""
    candidate = types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        finish_reason=finish,
    )
    feedback = types.GenerateContentResponsePromptFeedback(block_reason=block) if block else None
    return types.GenerateContentResponse(candidates=[candidate], prompt_feedback=feedback)


class FakeModels:
    """`error` is raised on every call, or only on the first `fail_times` calls when that is set."""

    def __init__(self, responses=None, error=None, fail_times=None):
        self.responses, self.error, self.calls = responses or [], error, []
        self.fail_times = fail_times

    def _maybe_fail(self):
        if self.error and (self.fail_times is None or len(self.calls) <= self.fail_times):
            raise self.error

    async def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        self._maybe_fail()
        return self.responses[0]

    async def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        self._maybe_fail()

        async def gen():
            for r in self.responses:
                yield r

        return gen()


def make_llm(models: FakeModels, **kwargs) -> GeminiLLM:
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    kwargs.setdefault("retry_delays", (0, 0, 0))  # tests must not really wait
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


BUSY = errors.APIError(503, {"error": {"message": "This model is currently experiencing high demand."}})


async def test_a_temporary_overload_is_retried_until_it_succeeds():
    models = FakeModels([reply("OK")], error=BUSY, fail_times=2)
    assert await make_llm(models).complete(system="S", messages=MSGS, max_tokens=9) == "OK"
    assert len(models.calls) == 3  # two overloaded answers, then success

    models = FakeModels([reply("Hel"), reply("lo")], error=BUSY, fail_times=1)
    pieces = [p async for p in make_llm(models).stream(system="S", messages=MSGS, max_tokens=9)]
    assert pieces == ["Hel", "lo"] and len(models.calls) == 2


async def test_a_lasting_overload_becomes_a_busy_error_after_the_retries():
    models = FakeModels(error=BUSY)
    with pytest.raises(LLMBusyError):
        await make_llm(models).complete(system="S", messages=MSGS, max_tokens=9)
    assert len(models.calls) == 4  # the first try plus three retries
    with pytest.raises(LLMBusyError):
        _ = [p async for p in make_llm(FakeModels(error=BUSY)).stream(system="S", messages=MSGS, max_tokens=9)]


async def test_real_errors_are_not_retried():
    bad_request = errors.APIError(400, {"error": {"message": "invalid argument"}})
    models = FakeModels(error=bad_request)
    with pytest.raises(LLMError) as info:
        await make_llm(models).complete(system="S", messages=MSGS, max_tokens=9)
    assert not isinstance(info.value, LLMBusyError) and len(models.calls) == 1


async def test_a_stream_is_not_restarted_once_text_has_reached_the_user():
    class DropsMidway(FakeModels):
        async def generate_content_stream(self, **kwargs):
            self.calls.append(kwargs)

            async def gen():
                yield reply("partial ")
                raise BUSY

            return gen()

    models = DropsMidway()
    got = []
    with pytest.raises(LLMBusyError):
        async for piece in make_llm(models).stream(system="S", messages=MSGS, max_tokens=9):
            got.append(piece)
    assert got == ["partial "] and len(models.calls) == 1  # no duplicate text from a restart


# --- a used-up daily quota (the free tier's "requests per day") ------------------------------

DAILY_QUOTA = errors.APIError(
    429,
    {
        "error": {
            "code": 429,
            "message": (
                "You exceeded your current quota.\n* Quota exceeded for metric: "
                "generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20, "
                "model: gemini-3.6-flash, description: Generate content requests per day limit "
                "exceeded on Free Tier.\nPlease retry in 11h48m0.79s."
            ),
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
                {"retryDelay": "42480s"},
            ],
        }
    },
)
PER_MINUTE = errors.APIError(
    429,
    {"error": {"code": 429, "message": "Quota exceeded: requests per minute. Please retry in 3s.",
               "details": [{"retryDelay": "3s"}]}},
)


async def test_a_daily_quota_fails_at_once_with_a_clear_message_and_is_not_retried():
    models = FakeModels(error=DAILY_QUOTA)
    with pytest.raises(LLMQuotaError) as info:
        await make_llm(models).complete(system="S", messages=MSGS, max_tokens=9)
    assert len(models.calls) == 1  # waiting seconds cannot fix a daily limit
    message = info.value.user_message
    assert "20 requests per day" in message and "gemini-3.6-flash" in message
    assert "free tier" in message and "11h 48m" in message
    assert info.value.retry_after == pytest.approx(42480, abs=1)


async def test_once_the_quota_is_known_to_be_used_up_google_is_not_asked_again():
    models = FakeModels(error=DAILY_QUOTA)
    llm = make_llm(models)
    for _ in range(3):
        with pytest.raises(LLMQuotaError):
            await llm.complete(system="S", messages=MSGS, max_tokens=9)
    assert len(models.calls) == 1  # the later two failed instantly, without a request
    with pytest.raises(LLMQuotaError):
        _ = [p async for p in llm.stream(system="S", messages=MSGS, max_tokens=9)]
    assert len(models.calls) == 1


async def test_a_per_minute_limit_is_retried_but_a_daily_one_is_not():
    models = FakeModels([reply("OK")], error=PER_MINUTE, fail_times=1)
    assert await make_llm(models).complete(system="S", messages=MSGS, max_tokens=9) == "OK"
    assert len(models.calls) == 2


class PerModelModels(FakeModels):
    """Fails for the models in `broken`, works for the others."""

    def __init__(self, broken, error, responses):
        super().__init__(responses)
        self.broken, self.err, self.models_used = broken, error, []

    def _maybe_fail(self):
        if self.calls[-1]["model"] in self.broken:
            raise self.err


async def test_a_fallback_model_is_used_when_the_main_model_is_out_of_quota():
    models = PerModelModels({"gemini-3.6-flash"}, DAILY_QUOTA, [reply("from the fallback")])
    llm = make_llm(models, fallback_models=("gemini-other-flash",))
    assert await llm.complete(system="S", messages=MSGS, max_tokens=9) == "from the fallback"
    assert [c["model"] for c in models.calls] == ["gemini-3.6-flash", "gemini-other-flash"]
    # the next request goes straight to the model that works
    assert await llm.complete(system="S", messages=MSGS, max_tokens=9) == "from the fallback"
    assert [c["model"] for c in models.calls][2:] == ["gemini-other-flash"]
    # ...and streaming falls back the same way
    pieces = [p async for p in llm.stream(system="S", messages=MSGS, max_tokens=9)]
    assert pieces == ["from the fallback"]


async def test_when_every_model_is_out_of_quota_the_error_says_so():
    models = PerModelModels({"gemini-3.6-flash", "gemini-other-flash"}, DAILY_QUOTA, [reply("x")])
    llm = make_llm(models, fallback_models=("gemini-other-flash",))
    with pytest.raises(LLMQuotaError):
        await llm.complete(system="S", messages=MSGS, max_tokens=9)


def test_google_error_text_is_read_correctly():
    from resumepilot_api.adapters.gemini_llm import _format_wait, _retry_seconds

    assert _retry_seconds("... 'retryDelay': '42480s'}") == 42480
    assert _retry_seconds("Please retry in 11h48m0.79s.") == pytest.approx(42480.79)
    assert _retry_seconds("Please retry in 37s") == 37
    assert _retry_seconds("no hint here") is None
    assert _format_wait(42480) == "in about 11h 48m" and _format_wait(90) == "in about 2 min"
    assert _format_wait(20) == "in under a minute" and _format_wait(None) == "later"


async def test_api_errors_become_llm_errors():
    err = errors.APIError(503, {"error": {"message": "busy"}})
    with pytest.raises(LLMError):
        await make_llm(FakeModels(error=err)).complete(system="S", messages=MSGS, max_tokens=9)
    with pytest.raises(LLMError):
        _ = [p async for p in make_llm(FakeModels(error=err)).stream(system="S", messages=MSGS, max_tokens=9)]


# --- structured output and model-specific settings ---------------------------------------------


async def test_a_json_schema_is_sent_natively_at_temperature_zero():
    models = FakeModels([reply('{"ok": true}')])
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    await make_llm(models).complete(system="S", messages=MSGS, max_tokens=9, json_schema=schema)
    cfg = models.calls[0]["config"]
    assert cfg.response_json_schema == schema and cfg.temperature == 0.0
    assert cfg.response_mime_type == "application/json"


async def test_a_model_that_rejects_minimal_thinking_steps_down_to_low_not_its_slow_default():
    unsupported = errors.ClientError(400, {"error": {"code": 400, "message": "Thinking level MINIMAL is not supported for this model."}})
    models = FakeModels([reply("ok")], error=unsupported, fail_times=1)
    llm = make_llm(models)
    assert await llm.complete(system="S", messages=MSGS, max_tokens=9) == "ok"
    assert models.calls[0]["config"].thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    assert models.calls[1]["config"].thinking_config.thinking_level == types.ThinkingLevel.LOW
    await llm.complete(system="S", messages=MSGS, max_tokens=9)
    assert models.calls[2]["config"].thinking_config.thinking_level == types.ThinkingLevel.LOW  # remembered


async def test_a_model_that_rejects_every_level_is_retried_with_its_default():
    unsupported = errors.ClientError(400, {"error": {"code": 400, "message": "Thinking level is not supported."}})
    models = FakeModels([reply("ok")], error=unsupported, fail_times=2)
    assert await make_llm(models).complete(system="S", messages=MSGS, max_tokens=9) == "ok"
    assert models.calls[2]["config"].thinking_config is None


async def test_a_call_that_hangs_moves_on_to_the_next_model():
    import asyncio

    class Hanging(FakeModels):
        async def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["model"] == "gemini-3.6-flash":
                await asyncio.sleep(5)
            return reply("from fallback")

    models = Hanging()
    llm = make_llm(models, fallback_models=("gemini-backup",), call_timeout=0.05)
    assert await llm.complete(system="S", messages=MSGS, max_tokens=9) == "from fallback"
    await llm.complete(system="S", messages=MSGS, max_tokens=9)
    # The stuck model is skipped by the circuit breaker on the next call, not waited on again.
    assert [call["model"] for call in models.calls] == ["gemini-3.6-flash", "gemini-backup", "gemini-backup"]


async def test_a_retired_model_is_skipped_for_the_next_fallback():
    class PerModel(FakeModels):
        async def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["model"] == "gemini-old":
                raise errors.ClientError(404, {"error": {"code": 404, "message": "no longer available"}})
            return reply("from fallback")

    models = PerModel()
    llm = GeminiLLM("k", "gemini-old", client=SimpleNamespace(aio=SimpleNamespace(models=models)),
                    retry_delays=(0,), fallback_models=("gemini-new",))
    assert await llm.complete(system="S", messages=MSGS, max_tokens=9) == "from fallback"
    assert [c["model"] for c in models.calls] == ["gemini-old", "gemini-new"]  # no retries on a 404


async def test_an_exhausted_quota_without_a_per_day_hint_moves_on_immediately():
    exhausted = errors.ClientError(429, {"error": {"code": 429, "message": "You exceeded your current quota, please check your plan."}})
    with pytest.raises(LLMQuotaError):
        await make_llm(FakeModels(error=exhausted)).complete(system="S", messages=MSGS, max_tokens=9)


async def test_an_overloaded_model_is_skipped_for_a_while_after_its_retries_run_out():
    class Overloaded(FakeModels):
        async def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["model"] == "gemini-busy":
                raise errors.ServerError(503, {"error": {"code": 503, "message": "high demand"}})
            return reply("ok")

    models = Overloaded()
    llm = GeminiLLM("k", "gemini-busy", client=SimpleNamespace(aio=SimpleNamespace(models=models)),
                    retry_delays=(0,), fallback_models=("gemini-ok",))
    assert await llm.complete(system="S", messages=MSGS, max_tokens=9) == "ok"
    first = [c["model"] for c in models.calls]
    assert first == ["gemini-busy", "gemini-busy", "gemini-ok"]  # one retry, then the fallback
    await llm.complete(system="S", messages=MSGS, max_tokens=9)
    assert [c["model"] for c in models.calls[len(first):]] == ["gemini-ok"]  # breaker open: no waiting
