from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_JWT_SECRET = "change-me-in-production"


class Settings(BaseSettings):
    """All configuration comes from environment variables (or a .env file).

    Field `database_url` is read from env var DATABASE_URL, and so on.
    Nothing secret is hard-coded; these defaults are for local dev only.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database (localhost because the API runs on your machine, DB in Docker)
    database_url: str = (
        "postgresql+psycopg://resumepilot:resumepilot@localhost:5432/resumepilot"
    )

    # "production" turns on strict startup checks (see the validator at the bottom).
    environment: str = "development"

    # Browser origins allowed to call the API (comma-separated). Not needed when the web app
    # and the API share one address behind the reverse proxy.
    cors_origins: str = "http://localhost:3000"

    # Auth
    jwt_secret: str = DEFAULT_JWT_SECRET
    jwt_expire_minutes: int = 10080  # 7 days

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
    embedder_provider: str = "local"

    # LLM (used from Week 2)
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    # auto = gemini if its key is set, else anthropic if its key is set, else fake
    llm_provider: str = "auto"  # auto | gemini | anthropic | fake
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.6-flash"
    gemini_thinking_level: str = "minimal"  # minimal | low | medium | high | "" (model default)
    # If the model declines a request, let the API retry it on a fallback model.
    anthropic_use_fallbacks: bool = True

    # LaTeX -> PDF. auto = pdflatex if installed, else tectonic, else no PDF (.tex still saved).
    compiler_provider: str = "auto"  # auto | pdflatex | tectonic | fake | none
    pdflatex_path: str = ""  # leave empty to find "pdflatex" on PATH
    tectonic_path: str = ""  # leave empty to find "tectonic" on PATH

    # Scope guard
    guard_llm_enabled: bool = True  # False = rule-based checks only (no classifier call)
    guard_blocklist_extra: str = ""  # comma-separated extra regex patterns

    @model_validator(mode="after")
    def _production_must_be_safe(self) -> "Settings":
        """Refuse to start in production with a guessable token secret."""
        if self.environment == "production" and (
            self.jwt_secret == DEFAULT_JWT_SECRET or len(self.jwt_secret) < 32
        ):
            raise ValueError(
                "JWT_SECRET must be a random string of at least 32 characters in production. "
                'Generate one: python -c "import secrets; print(secrets.token_urlsafe(48))"'
            )
        return self


settings = Settings()
