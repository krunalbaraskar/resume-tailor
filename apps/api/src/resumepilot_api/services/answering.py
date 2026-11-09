"""One chat turn: guard -> route -> retrieve -> generate -> save.

`stream_chat` is an async generator of (event_name, data) pairs, which the HTTP layer
turns into Server-Sent Events. It opens its own short-lived DB sessions (never one held
open for the whole stream), because the model can take many seconds to answer.
"""

import logging
import uuid
from collections.abc import AsyncIterator

from sqlalchemy import func, select

from resumepilot_api.adapters.orm import Chunk, Message, Output, ResumeSession
from resumepilot_api.agent import prompts
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.domain.latex_render import (
    DEFAULT_PREAMBLE,
    render_tex,
    split_preamble,
)
from resumepilot_api.ports.compiler import CompileError, CompilerPort
from resumepilot_api.ports.embedder import EmbedderPort
from resumepilot_api.ports.llm import LLMError, LLMMessage, LLMPort, LLMRefusedError
from resumepilot_api.services.guard import check_scope
from resumepilot_api.services.retrieval import retrieve
from resumepilot_api.services.routing import classify_task
from resumepilot_api.services.tailoring import (
    TailorError,
    check_facts,
    extract_links,
    generate_resume,
)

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


TAILOR_EVIDENCE_CHUNKS = 24


async def _tailor(
    *,
    user_id: uuid.UUID,
    session_id: uuid.UUID,
    question: str,
    jd: str,
    base_tex: str | None,
    llm: LLMPort,
    embedder: EmbedderPort,
    compiler: CompilerPort | None,
) -> AsyncIterator[ChatEvent]:
    """Tailor flow: retrieve -> model JSON -> fact check -> LaTeX -> PDF -> save version."""
    yield "status", {"stage": "retrieve"}
    async with SessionLocal() as db:
        evidence = await retrieve(
            db, embedder, jd[:1000], session_id=session_id, user_id=user_id,
            top_k=TAILOR_EVIDENCE_CHUNKS,
        )
        # Everything the user has written, used only to fact-check the model's output.
        source_chunks = (
            await db.scalars(
                select(Chunk.content)
                .where(Chunk.session_id == session_id, Chunk.user_id == user_id)
                .limit(5000)
            )
        ).all()
    if not evidence:
        async for event in _canned(user_id, session_id, question, prompts.NO_EVIDENCE, "tailor"):
            yield event
        return
    yield "sources", {
        "sources": [
            {"label": f"E{i}", "filename": e.filename, "section": e.section_name, "page": e.page_num}
            for i, e in enumerate(evidence, start=1)
        ]
    }

    yield "status", {"stage": "generate"}
    links = extract_links(base_tex)
    try:
        resume = await generate_resume(llm, jd, evidence, question, links)
    except LLMRefusedError:
        async for event in _canned(user_id, session_id, question, prompts.MODEL_DECLINED, "refused"):
            yield event
        return
    except LLMError:
        log.exception("LLM call failed")
        yield "error", {"message": "The AI service had a problem. Please try again."}
        return
    except TailorError:
        log.exception("Model returned an unusable resume")
        async for event in _canned(user_id, session_id, question, prompts.TAILOR_BAD_OUTPUT, "tailor"):
            yield event
        return

    yield "status", {"stage": "verify"}
    checked = check_facts(resume, "\n".join([*source_chunks, *links]))
    warnings = list(checked.warnings)

    tex = render_tex(checked.resume, base_tex)
    pdf: bytes | None = None
    if compiler is None:
        warnings.append("No PDF: the server has no LaTeX engine installed. The .tex was saved.")
    else:
        yield "status", {"stage": "compile"}
        try:
            pdf = await compiler.compile(tex)
        except CompileError:
            log.exception("LaTeX compile failed")
            if split_preamble(base_tex) is not DEFAULT_PREAMBLE:
                # The user's own template may be the problem: retry with the built-in style.
                try:
                    tex = render_tex(checked.resume, None)
                    pdf = await compiler.compile(tex)
                    warnings.append("Your template failed to compile, so the default style was used.")
                except CompileError:
                    log.exception("LaTeX compile failed with default template too")
            if pdf is None:
                warnings.append("The PDF could not be built. The .tex source was saved.")

    async with SessionLocal() as db:
        last = await db.scalar(
            select(func.max(Output.version)).where(
                Output.session_id == session_id, Output.user_id == user_id
            )
        )
        output = Output(
            session_id=session_id, user_id=user_id, version=(last or 0) + 1,
            tex=tex, pdf=pdf, warnings=warnings,
        )
        db.add(output)
        await db.commit()
        output_id, version = output.id, output.version

    answer = f"Your tailored resume (version {version}) is ready."
    if pdf is None:
        answer += " The PDF isn't available, but the LaTeX source is saved."
    if warnings:
        answer += "\n\nPlease review:\n" + "\n".join(f"• {w}" for w in warnings)
    message_id = await _save_exchange(user_id, session_id, question, answer, "tailor")
    yield "output", {
        "output_id": str(output_id), "version": version,
        "has_pdf": pdf is not None, "warnings": warnings,
    }
    yield "token", {"text": answer}
    yield "done", {"message_id": str(message_id), "task_type": "tailor"}


async def stream_chat(
    *,
    user_id: uuid.UUID,
    session_id: uuid.UUID,
    content: str,
    llm: LLMPort,
    embedder: EmbedderPort,
    compiler: CompilerPort | None = None,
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
        base_tex = session.base_tex
        history = await _recent_history(db, user_id, session_id) if task == "qa" else []

    if task in ("tailor", "gap", "prep") and not (jd and jd.strip()):
        async for event in _canned(user_id, session_id, question, prompts.NEEDS_JD, task):
            yield event
        return
    if task == "tailor":
        async for event in _tailor(
            user_id=user_id, session_id=session_id, question=question, jd=jd or "",
            base_tex=base_tex, llm=llm, embedder=embedder, compiler=compiler,
        ):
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
