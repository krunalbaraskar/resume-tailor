"""Building blocks for a chat turn: saving replies, fixed replies, prompt choice, tailoring.

The order of steps (guard -> route -> retrieve -> generate) lives in `agent/graph.py`.
Everything here yields (event_name, data) pairs, which the HTTP layer turns into
Server-Sent Events. Each function opens its own short-lived DB sessions (never one held
open for the whole stream), because the model can take many seconds to answer.
"""

import logging
import uuid
from collections.abc import AsyncIterator

from sqlalchemy import func, select

from resumepilot_api.adapters.orm import Chunk, Message, Output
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
from resumepilot_api.services.retrieval import retrieve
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


async def save_exchange(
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


async def canned_events(
    user_id: uuid.UUID, session_id: uuid.UUID, question: str, answer: str, task_type: str
) -> AsyncIterator[ChatEvent]:
    """Reply with fixed text (no retrieval, no LLM call)."""
    message_id = await save_exchange(user_id, session_id, question, answer, task_type)
    yield "token", {"text": answer}
    yield "done", {"message_id": str(message_id), "task_type": task_type}


async def recent_history(db, user_id: uuid.UUID, session_id: uuid.UUID) -> list[LLMMessage]:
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


def build_prompt(task: str, question: str, jd: str | None, evidence) -> tuple[str, int]:
    """Returns (user prompt, max output tokens)."""
    if task == "gap":
        return prompts.gap_prompt(jd, evidence), 3000
    if task == "prep":
        return prompts.prep_prompt(jd, evidence), 5000
    return prompts.qa_prompt(question, jd, evidence), 2500


TAILOR_EVIDENCE_CHUNKS = 24


async def tailor_events(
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
        async for event in canned_events(user_id, session_id, question, prompts.NO_EVIDENCE, "tailor"):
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
        async for event in canned_events(user_id, session_id, question, prompts.MODEL_DECLINED, "refused"):
            yield event
        return
    except LLMError:
        log.exception("LLM call failed")
        yield "error", {"message": "The AI service had a problem. Please try again."}
        return
    except TailorError:
        log.exception("Model returned an unusable resume")
        async for event in canned_events(user_id, session_id, question, prompts.TAILOR_BAD_OUTPUT, "tailor"):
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
        answer += "\n\nPlease review:\n" + "\n".join(f"â€¢ {w}" for w in warnings)
    message_id = await save_exchange(user_id, session_id, question, answer, "tailor")
    yield "output", {
        "output_id": str(output_id), "version": version,
        "has_pdf": pdf is not None, "warnings": warnings,
    }
    yield "token", {"text": answer}
    yield "done", {"message_id": str(message_id), "task_type": "tailor"}

