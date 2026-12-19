from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_JWT_SECRET = "change-me-in-production"


class Settings(BaseSettings):
    """All configuration comes from environment variables (or a .env file).

    Field `database_url` is read from env var DATABASE_URL, and so on.
    Nothing secret is hard-coded; these defaults are for local dev only.
    """

    model_config = SettingsConfigDict(env_file=(".env", ".env.clerk"), extra="ignore")

    # Database (localhost because the API runs on your machine, DB in Docker)
    database_url: str = (
        "postgresql+psycopg://resumepilot:resumepilot@localhost:5432/resumepilot"
    )

    # "production" turns on strict startup checks (see the validator at the bottom).
    environment: Literal["development", "test", "production"] = "development"

    # Browser origins allowed to call the API (comma-separated). Not needed when the web app
    # and the API share one address behind the reverse proxy.
    cors_origins: str = "http://localhost:3000"

    # Auth
    auth_provider: Literal["legacy", "clerk"] = "legacy"
    jwt_secret: str = DEFAULT_JWT_SECRET
    jwt_expire_minutes: int = 10080  # 7 days
    clerk_issuer: str = ""
    clerk_secret_key: str = ""
    clerk_authorized_parties: str = "http://localhost:3000"

    # Rate limits (per minute). Login/register per IP; chat and uploads per user.
    rate_limit_enabled: bool = True
    rate_limit_auth: str = "10/minute"
    rate_limit_chat: str = "20/minute"
    rate_limit_upload: str = "30/minute"
    trust_proxy_headers: bool = False  # true only behind our own reverse proxy

    # Storage for uploaded files
    storage_dir: str = "./storage"
    max_file_bytes: int = 10 * 1024 * 1024  # 10 MB per file
    max_session_bytes: int = 50 * 1024 * 1024  # 50 MB total per session

    # Embeddings: "local" = sentence-transformers model, "hash" = fast fake for tests
    embedder_provider: Literal["local", "hash"] = "local"

    # LLM (used from Week 2)
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    # auto = gemini if its key is set, else anthropic if its key is set, else fake
    llm_provider: Literal["auto", "gemini", "anthropic", "fake"] = "auto"  # auto | gemini | anthropic | fake
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.6-flash"
    gemini_thinking_level: str = "minimal"  # minimal | low | medium | high | "" (model default)
    # Which model answers by default: auto = the API first and the local model if the API is out
    # of quota or overloaded, api = the API only, local = the local model only. (The web app lets
    # each person switch.)
    llm_mode: Literal["auto", "api", "local"] = "auto"

    # A model on your own computer. Leave LOCAL_LLM_MODEL empty to switch the feature off.
    local_llm_base_url: str = "http://localhost:11434"  # Ollama; for LM Studio use http://localhost:1234/v1
    local_llm_model: str = ""  # e.g. qwen2.5:7b-instruct (it must already be downloaded)
    local_llm_api: Literal["ollama", "openai"] = "ollama"  # ollama | openai (LM Studio, llama.cpp server, vLLM)
    local_llm_num_ctx: int = Field(default=8192, ge=2048, le=131072)  # context window in tokens; 8192 suits a 7B model in 6 GB of video memory
    local_llm_timeout_seconds: float = Field(default=300.0, gt=0, le=600)

    # Free-tier quotas are PER MODEL (for example 20 requests a day each). Models listed here
    # (comma-separated, in order) are tried when the main model is out of quota or overloaded.
    gemini_fallback_models: str = ""
    # If the model declines a request, let the API retry it on a fallback model.
    anthropic_use_fallbacks: bool = True

    # LaTeX -> PDF. auto = pdflatex if installed, else tectonic, else no PDF (.tex still saved).
    compiler_provider: Literal["auto", "pdflatex", "tectonic", "fake", "none"] = "auto"  # auto | pdflatex | tectonic | fake | none
    pdflatex_path: str = ""  # leave empty to find "pdflatex" on PATH
    tectonic_path: str = ""  # leave empty to find "tectonic" on PATH
    # The LaTeX style for sessions without a .tex resume of their own. Empty = the bundled
    # assets/default_template.tex. Only the preamble is read: never anyone's resume content.
    default_template_path: str = ""

    # A question is answered only if some chunk of the user's files is at least this close in
    # meaning (cosine distance, 0 to 2; lower = closer) or shares the question's words.
    qa_max_distance: float = 0.65

    generation_timeout_seconds: float = Field(default=360.0, gt=0, le=900)
    max_concurrent_generations: int = Field(default=4, ge=1, le=64)

    # Scope guard
    guard_llm_enabled: bool = True  # legacy setting; request interpretation always uses the model

    @model_validator(mode="after")
    def _production_must_be_safe(self) -> "Settings":
        """Require complete Clerk settings and enforce production settings."""
        if self.auth_provider == "clerk":
            issuer = urlsplit(self.clerk_issuer)
            if (issuer.scheme != "https" or not issuer.hostname or issuer.username is not None
                    # "/__clerk": Clerk served through this site's own domain (see deploy/AWS.md).
                    or issuer.path not in ("", "/__clerk") or issuer.query or issuer.fragment or not self.clerk_secret_key
                    or not self.clerk_origins):
                raise ValueError("Clerk auth requires an HTTPS CLERK_ISSUER, CLERK_SECRET_KEY and CLERK_AUTHORIZED_PARTIES")
        if self.environment == "production" and self.auth_provider == "legacy" and (
            self.jwt_secret == DEFAULT_JWT_SECRET or len(self.jwt_secret) < 32
        ):
            raise ValueError(
                "JWT_SECRET must be a random string of at least 32 characters in production. "
                'Generate one: python -c "import secrets; print(secrets.token_urlsafe(48))"'
            )
        if self.environment == "production":
            if not self.guard_llm_enabled or not self.rate_limit_enabled:
                raise ValueError("Production requires scope classification and rate limits")
            if self.embedder_provider == "hash" or self.compiler_provider == "fake" or self.llm_provider == "fake":
                raise ValueError("Production cannot use fake model, embedding or compiler adapters")
            if ((self.llm_provider == "gemini" and not self.gemini_api_key)
                    or (self.llm_provider == "anthropic" and not self.anthropic_api_key)):
                raise ValueError("The selected cloud provider requires its API key")
            cloud = (
                self.llm_provider in ("auto", "gemini") and bool(self.gemini_api_key)
            ) or (
                self.llm_provider in ("auto", "anthropic") and bool(self.anthropic_api_key)
            )
            local = bool(self.local_llm_model.strip())
            if self.llm_mode == "local" and not local:
                raise ValueError("LLM_MODE=local requires LOCAL_LLM_MODEL")
            if self.llm_mode == "api" and not cloud:
                raise ValueError("Production API mode requires a configured cloud provider")
            if self.llm_mode == "auto" and not (cloud or local):
                raise ValueError("Production requires a configured cloud or local model")
        return self

    @property
    def clerk_origins(self) -> set[str]:
        return {origin.strip() for origin in self.clerk_authorized_parties.split(",") if origin.strip()}


settings = Settings()
