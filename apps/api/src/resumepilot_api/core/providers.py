"""Wiring: picks which concrete adapter to use for each port, based on settings."""

from functools import lru_cache
from typing import TYPE_CHECKING

from resumepilot_api.core.config import settings
from resumepilot_api.ports.compiler import CompilerPort
from resumepilot_api.ports.embedder import EmbedderPort
from resumepilot_api.ports.llm import LLMPort

if TYPE_CHECKING:
    from resumepilot_api.adapters.local_llm import LocalLLM


@lru_cache
def get_embedder() -> EmbedderPort:
    if settings.embedder_provider == "hash":
        from resumepilot_api.adapters.hash_embedder import HashEmbedder

        return HashEmbedder()
    from resumepilot_api.adapters.local_embedder import LocalEmbedder

    return LocalEmbedder()


@lru_cache
def get_compiler() -> CompilerPort | None:
    """None means 'no LaTeX engine available': tailoring still works, without a PDF."""
    provider = settings.compiler_provider
    if provider == "fake":
        from resumepilot_api.adapters.fake_compiler import FakeCompiler

        return FakeCompiler()
    if provider == "none":
        return None
    from resumepilot_api.adapters.pdflatex_compiler import PdflatexCompiler
    from resumepilot_api.adapters.tectonic_compiler import TectonicCompiler

    # auto prefers pdflatex (the engine resume templates are written for), then tectonic.
    if provider in ("auto", "pdflatex"):
        if binary := PdflatexCompiler.find(settings.pdflatex_path):
            return PdflatexCompiler(binary)
        if provider == "pdflatex":
            raise RuntimeError("COMPILER_PROVIDER=pdflatex but pdflatex was not found")
    if provider in ("auto", "tectonic"):
        if binary := TectonicCompiler.find(settings.tectonic_path):
            return TectonicCompiler(binary)
        if provider == "tectonic":
            raise RuntimeError("COMPILER_PROVIDER=tectonic but tectonic was not found")
    return None


@lru_cache
def get_llm() -> LLMPort:
    """auto = a real model when an API key is configured, otherwise the fake (offline dev)."""
    provider = settings.llm_provider
    if provider == "auto":
        if settings.gemini_api_key:
            provider = "gemini"
        elif settings.anthropic_api_key:
            provider = "anthropic"
        else:
            provider = "fake"
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set")
        from resumepilot_api.adapters.gemini_llm import GeminiLLM

        return GeminiLLM(
            settings.gemini_api_key,
            settings.gemini_model,
            thinking_level=settings.gemini_thinking_level,
            fallback_models=tuple(
                m.strip() for m in settings.gemini_fallback_models.split(",") if m.strip()
            ),
        )
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise RuntimeError("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set")
        from resumepilot_api.adapters.anthropic_llm import AnthropicLLM

        return AnthropicLLM(
            settings.anthropic_api_key,
            settings.anthropic_model,
            use_fallbacks=settings.anthropic_use_fallbacks,
        )
    from resumepilot_api.adapters.fake_llm import FakeLLM

    return FakeLLM()


def api_provider_name() -> str:
    """Which cloud model get_llm() uses: gemini | anthropic | fake (no key set)."""
    provider = settings.llm_provider
    if provider == "auto":
        provider = "gemini" if settings.gemini_api_key else "anthropic" if settings.anthropic_api_key else "fake"
    return provider


@lru_cache
def get_local_llm() -> "LocalLLM | None":
    """The model on your own computer, or None when LOCAL_LLM_MODEL isn't set."""
    if not settings.local_llm_model.strip():
        return None
    from resumepilot_api.adapters.local_llm import LocalLLM

    return LocalLLM(
        settings.local_llm_base_url,
        settings.local_llm_model.strip(),
        api=settings.local_llm_api,
        num_ctx=settings.local_llm_num_ctx,
        timeout=settings.local_llm_timeout_seconds,
    )


LLM_CHOICES = ("auto", "api", "local")


class ApiNotConfigured(Exception):
    """Production must never answer using the development fake."""


class LocalNotConfigured(Exception):
    """The person picked the local model but none is set up."""


def select_llm(choice: str | None, api: LLMPort, local: LLMPort | None) -> LLMPort:
    """Turn the person's choice into the model to use for this request.

    auto  = the API first, the local model if the API is out of quota, overloaded or down
    api   = the API only
    local = the local model only
    """
    choice = choice or settings.llm_mode
    if settings.environment == "production" and api_provider_name() == "fake":
        if choice == "api":
            raise ApiNotConfigured("No cloud model is configured.")
        if local is not None:
            return local
        raise LocalNotConfigured("No local model is configured.")
    if choice == "api":
        return api
    if choice == "local":
        if local is None:
            raise LocalNotConfigured("No local model is configured.")
        return local
    if local is None:
        return api  # auto with nothing to fall back to
    from resumepilot_api.adapters.fallback_llm import FallbackLLM

    return FallbackLLM([api, local])
