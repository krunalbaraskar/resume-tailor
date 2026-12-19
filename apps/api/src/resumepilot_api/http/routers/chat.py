import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from resumepilot_api.adapters.orm import Message
from resumepilot_api.agent.graph import stream_chat
from resumepilot_api.core.config import settings
from resumepilot_api.core.providers import (
    ApiNotConfigured,
    LocalNotConfigured,
    get_compiler,
    get_embedder,
    get_llm,
    get_local_llm,
    select_llm,
)
from resumepilot_api.core.ratelimit import limiter, user_key
from resumepilot_api.http.dependencies import (
    CurrentUser,
    DbDep,
    OwnedSession,
    get_owned_session,
)
from resumepilot_api.http.schemas import MessageIn, MessageOut
from resumepilot_api.http.sse import SSE_HEADERS, to_sse
from resumepilot_api.services.capacity import generation_capacity

router = APIRouter(prefix="/messages", tags=["chat"])


@router.post("")
@limiter.limit(settings.rate_limit_chat, key_func=user_key)
async def send_message(
    request: Request, body: MessageIn, user: CurrentUser, db: DbDep
) -> StreamingResponse:
    """Send a chat message; the reply streams back as Server-Sent Events."""
    # Ownership is checked up front so a wrong session is a real 404, not a stream error.
    session = await get_owned_session(db, user, body.session_id)
    try:
        # The person's choice: auto (API, then local), api, or local.
        llm = select_llm(body.llm, get_llm(), get_local_llm())
    except ApiNotConfigured:
        raise HTTPException(400, "No cloud model is configured. Choose Local.") from None
    except LocalNotConfigured:
        raise HTTPException(
            400,
            "No local model is set up. Set LOCAL_LLM_MODEL in apps/api/.env (for example "
            "qwen2.5:7b-instruct), start Ollama, and restart the API.",
        ) from None
    events = stream_chat(
        user_id=user.id,
        session_id=session.id,
        content=body.content,
        llm=llm,
        embedder=get_embedder(),
        compiler=get_compiler(),
        base_output_id=body.base_output_id,
    )
    async def bounded_events():
        with generation_capacity.reserve(settings.max_concurrent_generations) as admitted:
            if not admitted:
                yield "error", {"message": "The AI service is busy. Please try again shortly."}
                return
            # The deadline covers waiting for the next event, never the yield: expiring while an
            # event is being sent would cancel the response itself and end it without an error.
            deadline = asyncio.get_running_loop().time() + settings.generation_timeout_seconds
            try:
                while True:
                    async with asyncio.timeout_at(deadline):
                        event = await anext(events, None)
                    if event is None:
                        break
                    yield event
            except TimeoutError:
                yield "error", {"message": "The request took too long. Please try a shorter request."}
            finally:
                await events.aclose()

    return StreamingResponse(to_sse(bounded_events()), media_type="text/event-stream", headers=SSE_HEADERS)


@router.get("", response_model=list[MessageOut])
async def list_messages(session: OwnedSession, user: CurrentUser, db: DbDep) -> list[Message]:
    """Chat history for one session (GET /messages?session_id=...)."""
    result = await db.execute(
        select(Message)
        .where(Message.session_id == session.id, Message.user_id == user.id)
        .order_by(Message.created_at)
    )
    return list(result.scalars())
