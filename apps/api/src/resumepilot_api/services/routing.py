"""Compatibility entry point: all semantic routing is performed by the LLM interpreter."""

from resumepilot_api.ports.llm import LLMError, LLMPort
from resumepilot_api.services.guard import check_scope


async def route_task(text: str, llm: LLMPort) -> str:
    verdict = await check_scope(text, llm)
    if not verdict.allowed or verdict.intent is None:
        raise LLMError("The model could not approve and route this request")
    return verdict.intent.task
