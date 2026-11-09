"""Wiring: picks which concrete adapter to use for each port, based on settings."""

from functools import lru_cache

from resumepilot_api.core.config import settings
from resumepilot_api.ports.compiler import CompilerPort
from resumepilot_api.ports.embedder import EmbedderPort
from resumepilot_api.ports.llm import LLMPort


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
