"""The chat turn as a LangGraph graph.

    START -> assistant -> route -> tailor --------------------> END
                 \\            \\-> retrieve -> generate ------> END
                  \\-----------\\-----------\\-------> canned --> END

- assistant: reads the message with the resume, page, files and job in view and decides what to do,
             including to decline or ask (services/assistant.py). There is no gatekeeper before it.
- route:    loads the session and checks the JD for the chosen task.
- retrieve: pull evidence from the user's own files (gap / prep / qa).
- generate: stream the answer.
- tailor:   build the resume JSON -> LaTeX -> PDF.
- canned:   a fixed reply (refusals, "paste the JD first", "no files yet"), no model call.

Nodes don't return their output; they push events (status, sources, token, ...) to the
graph's custom stream, which `stream_chat` hands to the HTTP layer as it arrives. Per-request
objects (user, session, model, embedder, compiler) travel in the run config, not in state.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from resumepilot_api.adapters.orm import Message, Output, ResumeSession, UploadedFile
from resumepilot_api.agent import prompts
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.domain.resume import Resume
from resumepilot_api.domain.saved_resume import SavedResumeError, output_resume
from resumepilot_api.ports.compiler import CompilerPort
from resumepilot_api.ports.embedder import EmbedderPort
from resumepilot_api.ports.llm import (
    LLMBusyError,
    LLMError,
    LLMMessage,
    LLMPort,
    LLMQuotaError,
    LLMRefusedError,
    used_model,
)
from resumepilot_api.services.answering import (
    canned_events,
    recent_history,
    save_exchange,
    tailor_events,
)
from resumepilot_api.services.assistant import (
    MAX_MESSAGE_CHARS,
    decide,
    is_not_a_posting,
    needs_job,
    question_back,
    refusal,
    situation,
    to_intent,
)
from resumepilot_api.services.context import gather_context
from resumepilot_api.services.context_budget import CHAT_PROMPT_OVERHEAD
from resumepilot_api.services.draft_quality import incomplete_reason
from resumepilot_api.services.grounded_answer import answer_question
from resumepilot_api.services.intent import RequestIntent
from resumepilot_api.services.parsing import ParseError
from resumepilot_api.services.removal_targets import tokens
from resumepilot_api.services.resume_editor import (
    build_catalog,
    page_fill,
)
from resumepilot_api.services.resume_import import import_uploaded_resume
from resumepilot_api.services.retrieval import retrieve
from resumepilot_api.services.skill_gaps import GapError, compare_requirements
from resumepilot_api.services.source_extraction import enrich_inventory
from resumepilot_api.services.structured import StructuredOutputError
from resumepilot_api.services.tailoring import count_pages
from resumepilot_api.services.tailoring_inventory import (
    TailoringInventory,
    base_resume_material,
    build_inventory,
    load_source_documents,
)

log = logging.getLogger(__name__)

ChatEvent = tuple[str, dict]

class ChatState(TypedDict, total=False):
    question: str
    intent: RequestIntent
    based_on_output_id: str | None
    use_uploaded_source: bool
    edit_history: list[dict]
    task: str
    jd: str | None
    base_tex: str | None
    history: list[LLMMessage]
    evidence: list[Evidence]
    canned: tuple[str, str]  # (reply text, task type to record) -> goes to the canned node
    stop: bool  # an error was already reported; just end


@dataclass
class Ctx:
    """Per-request dependencies, passed through the run config."""

    user_id: uuid.UUID
    session_id: uuid.UUID
    llm: LLMPort
    embedder: EmbedderPort
    compiler: CompilerPort | None


def _ctx(config: RunnableConfig) -> Ctx:
    return config["configurable"]["ctx"]


def _emit(name: str, data: dict) -> None:
    get_stream_writer()((name, data))


# --- nodes --------------------------------------------------------------------------------


async def _owned_material(files) -> TailoringInventory:
    """Everything the candidate's files document, read without a model call."""
    base = next((file for file in files if file.kind == "base"), None)
    try:
        imported = await import_uploaded_resume(base) if base else None
        base_resume, documents, _ = base_resume_material(imported, await load_source_documents(files))
        return build_inventory(base_resume, documents)
    except (OSError, ParseError, ValueError):
        # Only what the assistant can see gets poorer; the action itself reports unreadable files.
        log.exception("Could not read the candidate's files for context")
        return build_inventory(None, [])


async def assistant(state: ChatState, config: RunnableConfig) -> ChatState:
    """One decision with the whole situation in view (services/assistant.py)."""
    ctx = _ctx(config)
    question = state["question"]
    _emit("status", {"stage": "guard"})
    if not question.strip():
        return {"canned": (prompts.REFUSAL_TOO_SHORT, "refused")}
    if len(question) > MAX_MESSAGE_CHARS:
        return {"canned": (prompts.REFUSAL_TOO_LONG, "refused")}
    async with SessionLocal() as db:
        session = await db.get(ResumeSession, ctx.session_id)
        if session is None or session.user_id != ctx.user_id:
            _emit("error", {"message": "Session not found."})
            return {"stop": True}
        jd = session.jd_text or ""
        files = (await db.scalars(select(UploadedFile).where(
            UploadedFile.session_id == ctx.session_id, UploadedFile.user_id == ctx.user_id,
            UploadedFile.status == "ready",
        ))).all()
        base_upload = next((file for file in files if file.kind == "base"), None)
        latest = await db.scalar(select(Output).where(
            Output.session_id == ctx.session_id, Output.user_id == ctx.user_id,
            *([Output.id == uuid.UUID(state["based_on_output_id"])] if state.get("based_on_output_id") else []),
        ).order_by(Output.version.desc()).limit(1))
        history = await recent_history(db, ctx.user_id, ctx.session_id)
        # Refused messages count too: a rephrasing only makes sense next to what was asked before.
        recent = (await db.scalars(select(Message.content).where(
            Message.session_id == ctx.session_id, Message.user_id == ctx.user_id, Message.role == "user",
        ).order_by(Message.created_at.desc()).limit(2))).all()
        if state.get("based_on_output_id") and latest is None:
            _emit("error", {"message": "That resume version was not found in this session."})
            return {"stop": True}
        try:
            current = output_resume(latest) if latest else None
        except (SavedResumeError, ValueError):
            if not base_upload:
                _emit("error", {"message": "I couldn't safely read that saved resume version. Select another version; the existing file is unchanged."})
                return {"stop": True}
            current = None
        selected_incomplete = bool(latest and (current is None or incomplete_reason(current)))
        saved = (await db.scalars(select(Output).where(
            Output.session_id == ctx.session_id, Output.user_id == ctx.user_id,
        ).order_by(Output.version.desc()).limit(30))).all()
        complete = []
        for draft in saved:
            try:
                if not incomplete_reason(output_resume(draft)):
                    complete.append(draft)
            except (SavedResumeError, ValueError):
                continue
        evidence = await retrieve(db, ctx.embedder, question, session_id=ctx.session_id, user_id=ctx.user_id,
                                  top_k=6) if files else []
    inventory = await _owned_material(files)
    catalog = build_catalog(current or Resume(), inventory, evidence)
    filled = await asyncio.to_thread(page_fill, latest.pdf) if latest and latest.pdf else None
    payload = situation(
        catalog, request=question, jd=jd,
        page={"pages": count_pages(latest.pdf), "percent_filled": round(filled * 100),
              "text_size_pt": 10 if current is None else round(10 * current.layout.scale / 100, 1)}
        if filled is not None else None,
        versions=[draft.version for draft in complete], uploaded=base_upload.filename if base_upload else None,
        recent=[],
        budget=getattr(ctx.llm, "input_char_budget", None),
    )
    try:
        # Each message is read on its own first: shown the previous one, a small model repeats it
        # ("fill the gap" after "build my resume" rebuilt it). Earlier messages are loaded only
        # when it can't tell what this one means.
        decision = await decide(ctx.llm, catalog, payload)
        if decision.action == "ask" and recent:
            payload = {**payload, "recent_messages": [text[:200] for text in reversed(recent)], "request": payload.pop("request")}
            decision = await decide(ctx.llm, catalog, payload)
    except LLMQuotaError as exc:
        _emit("error", {"message": f"{exc.user_message} Choose Local in the model picker to continue, or try the API "
                                   "after its quota resets."})
        return {"stop": True}
    except LLMBusyError as exc:
        _emit("error", {"message": exc.user_message or "The selected model is temporarily unavailable. Try again or "
                                                       "choose another model."})
        return {"stop": True}
    except (LLMError, StructuredOutputError) as exc:
        log.warning("The assistant could not decide: %s", exc)
        return {"canned": (prompts.SCOPE_UNAVAILABLE, "refused")}
    intent = to_intent(decision, catalog, question)
    if intent is None:
        if decision.action == "ask" and decision.output != "something_else" and decision.relevance != "unrelated":
            return {"canned": (question_back(decision, payload, prompts.ASK_AGAIN), "clarify")}
        return {"canned": (refusal(decision), "refused")}
    if (jd.strip() and decision.job_text == "not_a_job_posting" and needs_job(intent)
            and await is_not_a_posting(ctx.llm, jd)):
        # The model read the saved text and judged it isn't a job posting (a recipe, an article):
        # tailoring to it or comparing against it would produce confident nonsense.
        return {"canned": (prompts.NOT_A_JOB_POSTING, "clarify")}
    use_uploaded_source = False
    if intent.edit == "restore":
        # A model may nominate any visible version number. Honor it only when the user
        # actually requested that version; a generic restore always uses the newest complete one.
        words = tokens(question)
        stated_versions = {int(word[1:]) for word in words if word.startswith("v") and word[1:].isdigit()}
        stated_versions.update(int(words[i + 1]) for i, word in enumerate(words[:-1])
                               if word == "version" and words[i + 1].isdigit())
        if len(stated_versions) > 1:
            return {"canned": ("Which one of those saved versions should I restore? Nothing was changed.", "clarify")}
        requested_version = next(iter(stated_versions), None)
        explicit_version = requested_version is not None
        if intent.restore_source == "upload" and explicit_version:
            return {"canned": ("Choose either the original upload or a saved version to restore. Nothing was changed.", "clarify")}
        # "Undo" / "go back" with no version: the one before the version on screen. Restoring the
        # version on screen itself would change nothing.
        on_screen = latest.version if latest is not None and any(draft.id == latest.id for draft in complete) else None
        source = (None if intent.restore_source == "upload" else
                  next((draft for draft in complete if draft.version == requested_version), None) if explicit_version else
                  next((draft for draft in complete if on_screen is None or draft.version < on_screen), None))
        if source is None:
            if base_upload and not explicit_version:
                use_uploaded_source = True
            else:
                return {"canned": ("I couldn't find a complete saved resume to restore. Your saved versions are unchanged.", "clarify")}
        latest = source
        intent = intent.model_copy(update={"restore_version": source.version if source else None, "target_pages": None,
                                          "remove_ids": [], "remove_targets": []})
    elif intent.task == "tailor" and intent.edit == "rebuild":
        # An uploaded original is independent of generated drafts, including broken ones.
        use_uploaded_source = True
        latest = None
    elif intent.task == "tailor" and selected_incomplete:
        if base_upload:
            use_uploaded_source = True
            latest = None
        else:
            hint = f" Version {complete[0].version} is available to restore." if complete else ""
            return {"canned": ("This selected draft is incomplete, so I won't continue editing it." + hint + " Ask to restore the latest complete resume.", "clarify")}
    logging.getLogger("uvicorn.error").info("resume_intent session=%s base_version=%s operation=%s target_pages=%s",
                                          ctx.session_id, latest.version if latest else None, intent.edit, intent.target_pages)
    return {"intent": intent, "based_on_output_id": str(latest.id) if latest else None,
            "use_uploaded_source": use_uploaded_source,
            "edit_history": history}


async def route(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    task = state["intent"].task

    async with SessionLocal() as db:
        session = await db.get(ResumeSession, ctx.session_id)
        if session is None or session.user_id != ctx.user_id:
            _emit("status", {"stage": "route", "task_type": task})
            _emit("error", {"message": "Session not found."})
            return {"stop": True}
        jd, base_tex = session.jd_text, session.base_tex
        history = await recent_history(db, ctx.user_id, ctx.session_id) if task in ("qa", "prep") else []
    _emit("status", {"stage": "route", "task_type": task})

    if task in ("tailor", "gap", "prep") and not (jd and jd.strip()):
        return {"task": task, "canned": (prompts.NEEDS_JD, task)}
    return {"task": task, "jd": jd, "base_tex": base_tex, "history": history}


async def retrieve_evidence(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    _emit("status", {"stage": "retrieve"})
    task, jd = state["task"], state.get("jd")
    if task == "gap":
        # A gap is a comparison across the complete owned source set (see skill_gaps.py).
        # A missed retrieval window must never read as "the candidate lacks this".
        return {"evidence": []}
    query = state["question"] if task == "qa" else f"{state['question']}\n{(jd or '')[:1500]}"
    history_chars = sum(len(m["content"]) for m in state.get("history", []))
    budget = getattr(ctx.llm, "input_char_budget", None)  # small for local models
    async with SessionLocal() as db:
        gathered = await gather_context(
            db, ctx.embedder, user_id=ctx.user_id, session_id=ctx.session_id, query=query,
            budget_chars=budget,
            reserved_chars=len(prompts.truncate_jd(jd, prompts.jd_limit(budget))) + CHAT_PROMPT_OVERHEAD + history_chars,
        )
    evidence = gathered.evidence
    log.info("context mode=%s chunks=%d/%d", gathered.mode, len(evidence), gathered.total_chunks)
    if not evidence and not (task == "qa" and jd and jd.strip()):
        return {"canned": (prompts.NO_EVIDENCE, task)}
    if evidence:
        _emit(
            "sources",
            {
                "sources": [
                    {"label": f"E{i}", "filename": e.filename, "section": e.section_name,
                     "page": e.page_num}
                    for i, e in enumerate(evidence, start=1)
                ]
            },
        )
    return {"evidence": evidence}


async def generate(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    task, question = state["task"], state["question"]
    _emit("status", {"stage": "generate"})
    used_model.set(None)
    try:
        if task == "gap":
            async with SessionLocal() as db:
                files = (await db.scalars(select(UploadedFile).where(
                    UploadedFile.session_id == ctx.session_id, UploadedFile.user_id == ctx.user_id,
                    UploadedFile.status == "ready",
                ))).all()
            if not files:
                return {"canned": (prompts.NO_EVIDENCE, "gap")}
            base = next((file for file in files if file.kind == "base"), None)
            imported = await import_uploaded_resume(base) if base else None
            base_resume, documents, _ = base_resume_material(imported, await load_source_documents(files))
            inventory = build_inventory(base_resume, documents)
            await enrich_inventory(ctx.llm, inventory)
            comparison = await compare_requirements(ctx.llm, inventory, state.get("jd") or "", question, embedder=ctx.embedder)
            answer = comparison.answer
            _emit("sources", {"sources": comparison.sources})
        else:
            # Model output is buffered and verified before anything reaches the browser.
            result = await answer_question(
                ctx.llm, task=task, question=question, jd=state.get("jd"),
                evidence=state["evidence"], history=state.get("history", []),
            )
            _emit("status", {"stage": "verify"})
            log.info("answer task=%s status=%s kept=%d rejected=%d", task, result.status,
                     len(result.kept), len(result.rejected))
            if result.status in ("unverified", "out_of_scope"):
                # Saved as "refused" so a withheld answer never becomes context for later turns.
                return {"canned": (result.text, "refused")}
            answer = result.text
    except GapError as exc:
        _emit("error", {"message": str(exc)})
        return {"stop": True}
    except (OSError, ParseError, ValueError):
        log.exception("Could not read original source evidence for comparison")
        _emit("error", {"message": "Your files are uploaded, but I couldn't read enough original evidence for a reliable comparison."})
        return {"stop": True}
    except LLMRefusedError:
        return {"canned": (prompts.MODEL_DECLINED, "refused")}
    except LLMQuotaError as exc:
        log.warning("AI quota used up: %s", exc.user_message)
        _emit("error", {"message": prompts.quota_message(exc.user_message)})
        return {"stop": True}
    except LLMBusyError as exc:
        log.warning("AI model unavailable: %s", exc)
        _emit("error", {"message": exc.user_message or prompts.MODEL_BUSY})
        return {"stop": True}
    except LLMError:
        log.exception("LLM call failed")
        _emit("error", {"message": "The AI service had a problem. Please try again."})
        return {"stop": True}

    _emit("token", {"text": answer})
    message_id = await save_exchange(ctx.user_id, ctx.session_id, question, answer, task)
    if label := used_model.get():  # which model actually answered (API or local)
        _emit("model", {"label": label})
    _emit("done", {"message_id": str(message_id), "task_type": task})
    return {}


async def tailor(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    async for name, data in tailor_events(
        user_id=ctx.user_id, session_id=ctx.session_id, question=state["question"],
        jd=state.get("jd") or "", base_tex=state.get("base_tex"), llm=ctx.llm,
        embedder=ctx.embedder, compiler=ctx.compiler, intent=state["intent"],
        based_on_output_id=state.get("based_on_output_id"),
        edit_history=state.get("edit_history", []),
        use_uploaded_source=state.get("use_uploaded_source", False),
    ):
        _emit(name, data)
    return {}


async def canned(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    text, task_type = state["canned"]
    async for name, data in canned_events(
        ctx.user_id, ctx.session_id, state["question"], text, task_type
    ):
        _emit(name, data)
    return {}


# --- wiring -------------------------------------------------------------------------------


def _after_assistant(state: ChatState) -> str:
    if state.get("stop"):
        return END
    return "canned" if state.get("canned") else "route"


def _after_route(state: ChatState) -> str:
    if state.get("stop"):
        return END
    if state.get("canned"):
        return "canned"
    return "tailor" if state["task"] == "tailor" else "retrieve"


def _after_retrieve(state: ChatState) -> str:
    return "canned" if state.get("canned") else "generate"


def _after_generate(state: ChatState) -> str:
    return "canned" if state.get("canned") else END


@lru_cache
def build_graph() -> Any:
    g = StateGraph(ChatState)
    g.add_node("assistant", assistant)
    g.add_node("route", route)
    g.add_node("retrieve", retrieve_evidence)
    g.add_node("generate", generate)
    g.add_node("tailor", tailor)
    g.add_node("canned", canned)

    g.add_edge(START, "assistant")
    g.add_conditional_edges("assistant", _after_assistant, ["canned", "route", END])
    g.add_conditional_edges("route", _after_route, ["canned", "tailor", "retrieve", END])
    g.add_conditional_edges("retrieve", _after_retrieve, ["canned", "generate"])
    g.add_conditional_edges("generate", _after_generate, ["canned", END])
    g.add_edge("tailor", END)
    g.add_edge("canned", END)
    return g.compile()


async def stream_chat(
    *,
    user_id: uuid.UUID,
    session_id: uuid.UUID,
    content: str,
    llm: LLMPort,
    embedder: EmbedderPort,
    compiler: CompilerPort | None = None,
    base_output_id: uuid.UUID | None = None,
) -> AsyncIterator[ChatEvent]:
    """Run one chat turn, yielding (event_name, data) pairs as the graph produces them."""
    ctx = Ctx(user_id, session_id, llm, embedder, compiler)
    async for event in build_graph().astream(
        {"question": content.strip(), "based_on_output_id": str(base_output_id) if base_output_id else None},
        {"configurable": {"ctx": ctx}},
        stream_mode="custom",
    ):
        yield event
