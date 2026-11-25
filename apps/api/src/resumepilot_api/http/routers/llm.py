"""Which models can answer? The web app shows this in its model picker."""

import time

from fastapi import APIRouter
from pydantic import BaseModel

from resumepilot_api.adapters.local_llm import LocalStatus
from resumepilot_api.core.config import settings
from resumepilot_api.core.providers import api_provider_name, get_local_llm
from resumepilot_api.http.dependencies import CurrentUser

router = APIRouter(prefix="/llm", tags=["llm"])

PROBE_TTL_SECONDS = 15.0
_probe_cache: dict[str, tuple[float, LocalStatus]] = {}


class LlmOption(BaseModel):
    id: str  # auto | api | local
    label: str
    detail: str  # one short sentence
    available: bool


class LlmOptions(BaseModel):
    default: str
    options: list[LlmOption]


async def _local_status() -> LocalStatus | None:
    """Is the local model usable? Checked at most every few seconds, with a short timeout."""
    local = get_local_llm()
    if local is None:
        return None
    cached = _probe_cache.get("local")
    if cached and time.monotonic() - cached[0] < PROBE_TTL_SECONDS:
        return cached[1]
    status = await local.probe()
    _probe_cache["local"] = (time.monotonic(), status)
    return status


def _api_label() -> tuple[str, str]:
    name = api_provider_name()
    if name == "gemini":
        return "API (Gemini)", settings.gemini_model
    if name == "anthropic":
        return "API (Claude)", settings.anthropic_model
    return "API (test model)", "Built-in test model: no API key is set"


@router.get("/options", response_model=LlmOptions)
async def options(user: CurrentUser) -> LlmOptions:
    api_label, api_detail = _api_label()
    api_ready = not (settings.environment == "production" and api_provider_name() == "fake")
    api = LlmOption(id="api", label=api_label, detail=api_detail, available=api_ready)

    status = await _local_status()
    if status is None:  # no local model configured: nothing to choose between
        return LlmOptions(default="api", options=[api])

    local = LlmOption(
        id="local",
        label=f"Local ({settings.local_llm_model})",
        detail=status.detail,
        available=status.reachable and status.model_ready,
    )
    auto = LlmOption(
        id="auto",
        label="Auto",
        detail="The API first; the local model if the API is out of quota or down",
        available=True,
    )
    wanted = settings.llm_mode if settings.llm_mode in ("auto", "api", "local") else "auto"
    default = wanted if wanted != "local" or local.available else "auto"
    return LlmOptions(default=default, options=[auto, api, local])
