from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from resumepilot_api.adapters.orm import Message
from resumepilot_api.agent.graph import stream_chat
from resumepilot_api.core.config import settings
from resumepilot_api.core.providers import get_compiler, get_embedder, get_llm
from resumepilot_api.core.ratelimit import limiter, user_key
from resumepilot_api.http.dependencies import (
    CurrentUser,
    DbDep,
    OwnedSession,
    get_owned_session,
)
from resumepilot_api.http.schemas import MessageIn, MessageOut
from resumepilot_api.http.sse import SSE_HEADERS, to_sse

router = APIRouter(prefix="/messages", tags=["chat"])


@router.post("")
@limiter.limit(settings.rate_limit_chat, key_func=user_key)
async def send_message(
    request: Request, body: MessageIn, user: CurrentUser, db: DbDep
) -> StreamingResponse:
    """Send a chat message; the reply streams back as Server-Sent Events."""
    # Ownership is checked up front so a wrong session is a real 404, not a stream error.
    session = await get_owned_session(db, user, body.session_id)
    events = stream_chat(
        user_id=user.id,
        session_id=session.id,
        content=body.content,
        llm=get_llm(),
        embedder=get_embedder(),
        compiler=get_compiler(),
    )
    return StreamingResponse(to_sse(events), media_type="text/event-stream", headers=SSE_HEADERS)


@router.get("", response_model=list[MessageOut])
async def list_messages(session: OwnedSession, user: CurrentUser, db: DbDep) -> list[Message]:
    """Chat history for one session (GET /messages?session_id=...)."""
    result = await db.execute(
        select(Message)
        .where(Message.session_id == session.id, Message.user_id == user.id)
        .order_by(Message.created_at)
    )
    return list(result.scalars())
