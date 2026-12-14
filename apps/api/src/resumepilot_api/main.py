import asyncio
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded

from resumepilot_api.core.config import settings
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.core.providers import api_provider_name, get_local_llm
from resumepilot_api.core.ratelimit import limiter, rate_limit_handler
from resumepilot_api.domain.latex_render import set_default_template
from resumepilot_api.http.routers import (
    auth,
    chat,
    files,
    llm,
    outputs,
    profile,
    sessions,
)

# Our own INFO logs (scope decisions, context mode, rejected claims, rewrite reverts) are the
# operational record of what the LLM pipeline did; uvicorn only configures its own loggers.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpcore", "google_genai", "sentence_transformers"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

if settings.default_template_path.strip():
    # The style used for sessions without a LaTeX resume of their own (only its preamble).
    set_default_template(settings.default_template_path.strip())

app = FastAPI(title="Resume Tailor API")

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_handler)  # type: ignore[arg-type]

# Lets the Next.js frontend call this API from the browser (origins come from settings).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(profile.router)
app.include_router(sessions.router)
app.include_router(files.router)
app.include_router(chat.router)
app.include_router(outputs.router)
app.include_router(llm.router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    """Readiness checks dependencies; /health remains a cheap process liveness check."""
    from sqlalchemy import text

    try:
        async with asyncio.timeout(5), SessionLocal() as db:
            await db.execute(text("SELECT 1"))
    except Exception:
        logging.getLogger(__name__).warning("Database readiness failed", exc_info=True)
        return JSONResponse({"status": "unavailable", "dependency": "database"}, status_code=503)
    if settings.llm_mode == "local" or api_provider_name() == "fake":
        local = get_local_llm()
        if (local is None and settings.llm_mode == "local") or (local is not None and not (await local.probe()).model_ready):
            return JSONResponse({"status": "unavailable", "dependency": "local_model"}, status_code=503)
    return {"status": "ready"}
