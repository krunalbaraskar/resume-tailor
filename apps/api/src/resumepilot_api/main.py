from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded

from resumepilot_api.core.config import settings
from resumepilot_api.core.ratelimit import limiter, rate_limit_handler
from resumepilot_api.http.routers import auth, chat, files, outputs, sessions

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
app.include_router(sessions.router)
app.include_router(files.router)
app.include_router(chat.router)
app.include_router(outputs.router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
