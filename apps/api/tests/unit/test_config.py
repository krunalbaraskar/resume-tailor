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
    assert make(environment="production", jwt_secret="x" * 40).environment == "production"


def test_development_keeps_the_easy_defaults():
    s = make()
    assert s.environment == "development" and s.jwt_secret == DEFAULT_JWT_SECRET
