import pytest
from pydantic import ValidationError

from resumepilot_api.core.config import DEFAULT_JWT_SECRET, Settings


def make(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)  # ignore any local .env


def test_production_refuses_the_default_or_a_short_secret():
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        make(environment="production")
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        make(environment="production", jwt_secret="too-short")
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        make(environment="production", jwt_secret=DEFAULT_JWT_SECRET)


def test_production_accepts_a_long_random_secret():
    assert make(environment="production", jwt_secret="x" * 40, embedder_provider="local",
                compiler_provider="none", llm_provider="auto", gemini_api_key="test-key",
                rate_limit_enabled=True, guard_llm_enabled=True).environment == "production"


def test_development_keeps_the_easy_defaults():
    s = make()
    assert s.environment == "development" and s.jwt_secret == DEFAULT_JWT_SECRET


def production(**overrides):
    values = {
        "environment": "production", "jwt_secret": "x" * 48, "embedder_provider": "local",
        "compiler_provider": "pdflatex", "llm_provider": "auto", "gemini_api_key": "test-key",
        "rate_limit_enabled": True, "guard_llm_enabled": True, "llm_mode": "auto", "local_llm_model": "",
    }
    return make(**(values | overrides))


@pytest.mark.parametrize("overrides", [
    {"guard_llm_enabled": False}, {"rate_limit_enabled": False},
    {"embedder_provider": "hash"}, {"compiler_provider": "fake"}, {"llm_provider": "fake"},
    {"llm_mode": "local", "local_llm_model": ""},
    {"llm_mode": "api", "gemini_api_key": "", "anthropic_api_key": ""},
    {"llm_mode": "auto", "gemini_api_key": "", "anthropic_api_key": ""},
])
def test_production_refuses_disabled_controls_fakes_and_missing_models(overrides):
    with pytest.raises(ValidationError):
        production(**overrides)


def test_production_accepts_explicit_local_only_configuration():
    assert production(llm_mode="local", local_llm_model="qwen2.5:3b", gemini_api_key="").llm_mode == "local"


@pytest.mark.parametrize("overrides", [
    {"llm_mode": "typo"}, {"local_llm_api": "typo"}, {"llm_provider": "typo"},
    {"local_llm_num_ctx": 100}, {"local_llm_timeout_seconds": -1},
    {"generation_timeout_seconds": 0}, {"max_concurrent_generations": 0},
])
def test_invalid_runtime_configuration_is_rejected(overrides):
    with pytest.raises(ValidationError):
        make(**overrides)
