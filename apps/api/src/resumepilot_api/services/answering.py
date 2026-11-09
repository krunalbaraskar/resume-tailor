"""One chat turn: guard -> route -> retrieve -> generate -> save.

`stream_chat` is an async generator of (event_name, data) pairs, which the HTTP layer
turns into Server-Sent Events. It opens its own short-lived DB sessions (never one held
open for the whole stream), because the model can take many seconds to answer.
"""

import logging
import uuid
from collections.abc import AsyncIterator

from sqlalchemy import select

from resumepilot_api.adapters.orm import Message, ResumeSession
from resumepilot_api.agent import prompts
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.ports.embedder import EmbedderPort
from resumepilot_api.ports.llm import LLMError, LLMMessage, LLMPort, LLMRefusedError
from resumepilot_api.services.guard import check_scope
from resumepilot_api.services.retrieval import retrieve
from resumepilot_api.services.routing import classify_task

log = logging.getLogger(__name__)

ChatEvent = tuple[str, dict]

HISTORY_MESSAGES = 6
REFUSAL_BY_REASON = {
    "too_short": prompts.REFUSAL_TOO_SHORT,
    "too_long": prompts.REFUSAL_TOO_LONG,
}


async def _save_exchange(
    user_id: uuid.UUID,
    session_id: uuid.UUID,
    question: str,
    answer: str,
    task_type: str,
) -> uuid.UUID:
    """Store the user's message and the reply together. Returns the reply's id."""
    async with SessionLocal() as db:
        db.add(Message(session_id=session_id, user_id=user_id, role="user",
                       content=question, task_type=task_type))
        reply = Message(session_id=session_id, user_id=user_id, role="assistant",
                        content=answer, task_type=task_type)
        db.add(reply)
        await db.commit()
        return reply.id


async def _canned(
    user_id: uuid.UUID, session_id: uuid.UUID, question: str, answer: str, task_type: str
) -> AsyncIterator[ChatEvent]:
    """Reply with fixed text (no retrieval, no LLM call)."""
    message_id = await _save_exchange(user_id, session_id, question, answer, task_type)
    yield "token", {"text": answer}
    yield "done", {"message_id": str(message_id), "task_type": task_type}


async def _recent_history(db, user_id: uuid.UUID, session_id: uuid.UUID) -> list[LLMMessage]:
    rows = (
        await db.scalars(
            select(Message)
            .where(
                Message.session_id == session_id,
                Message.user_id == user_id,
                Message.task_type != "refused",  # off-topic exchanges aren't context
            )
            .order_by(Message.created_at.desc())
            .limit(HISTORY_MESSAGES)
        )
    ).all()
    return [{"role": m.role, "content": m.content} for m in reversed(rows)]  # type: ignore[misc]


def _build_prompt(task: str, question: str, jd: str | None, evidence) -> tuple[str, int]:
    """Returns (user prompt, max output tokens)."""
    if task == "gap":
        return prompts.gap_prompt(jd, evidence), 3000
    if task == "prep":
        return prompts.prep_prompt(jd, evidence), 5000
    return prompts.qa_prompt(question, jd, evidence), 2500


async def stream_chat(
    *,
    user_id: uuid.UUID,
    session_id: uuid.UUID,
    content: str,
    llm: LLMPort,
    embedder: EmbedderPort,
) -> AsyncIterator[ChatEvent]:
    question = content.strip()

    # 1. Guard: is this about the resume / job at all?
    yield "status", {"stage": "guard"}
    verdict = await check_scope(question, llm)
    if not verdict.allowed:
        reply = REFUSAL_BY_REASON.get(verdict.reason or "", prompts.REFUSAL_OFF_TOPIC)
        async for event in _canned(user_id, session_id, question, reply, "refused"):
            yield event
        return

    # 2. Route: what kind of request?
    task = classify_task(question)
    yield "status", {"stage": "route", "task_type": task}

    async with SessionLocal() as db:
        session = await db.get(ResumeSession, session_id)
        if session is None or session.user_id != user_id:
            yield "error", {"message": "Session not found."}
            return
        jd = session.jd_text
        history = await _recent_history(db, user_id, session_id) if task == "qa" else []

    if task == "tailor":
        async for event in _canned(user_id, session_id, question, prompts.TAILOR_NOT_READY, task):
            yield event
        return
    if task in ("gap", "prep") and not (jd and jd.strip()):
        async for event in _canned(user_id, session_id, question, prompts.NEEDS_JD, task):
            yield event
        return

    # 3. Retrieve evidence from the user's own files.
    yield "status", {"stage": "retrieve"}
    search_text = question if task == "qa" else (jd or question)[:1000]
    async with SessionLocal() as db:
        evidence = await retrieve(
            db, embedder, search_text, session_id=session_id, user_id=user_id
        )
    if not evidence:
        async for event in _canned(user_id, session_id, question, prompts.NO_EVIDENCE, task):
            yield event
        return
    yield "sources", {
        "sources": [
            {"label": f"E{i}", "filename": e.filename, "section": e.section_name, "page": e.page_num}
            for i, e in enumerate(evidence, start=1)
        ]
    }

    # 4. Generate, streaming tokens to the browser as they arrive.
    yield "status", {"stage": "generate"}
    user_prompt, max_tokens = _build_prompt(task, question, jd, evidence)
    messages: list[LLMMessage] = [*history, {"role": "user", "content": user_prompt}]
    pieces: list[str] = []
    try:
        async for piece in llm.stream(
            system=prompts.SYSTEM_PROMPT, messages=messages, max_tokens=max_tokens, effort="medium"
        ):
            pieces.append(piece)
            yield "token", {"text": piece}
    except LLMRefusedError:
        async for event in _canned(user_id, session_id, question, prompts.MODEL_DECLINED, "refused"):
            yield event
        return
    except LLMError:
        log.exception("LLM call failed")
        yield "error", {"message": "The AI service had a problem. Please try again."}
        return

    answer = "".join(pieces).strip()
    message_id = await _save_exchange(user_id, session_id, question, answer, task)
    yield "done", {"message_id": str(message_id), "task_type": task}
