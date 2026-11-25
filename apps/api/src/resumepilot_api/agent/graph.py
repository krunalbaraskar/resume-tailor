"""The chat turn as a LangGraph graph.

    START -> guard -> route -> tailor ------------------------> END
                 \\        \\-> retrieve -> generate ----------> END
                  \\-------\\-----------\\-----------> canned --> END

- guard:    is this about the resume / job at all?
- route:    which task (tailor | gap | prep | qa)? Also loads the session and checks the JD.
- retrieve: pull evidence from the user's own files (gap / prep / qa).
- generate: stream the answer.
- tailor:   build the resume JSON -> LaTeX -> PDF.
- canned:   a fixed reply (refusals, "paste the JD first", "no files yet"), no model call.

Nodes don't return their output; they push events (status, sources, token, ...) to the
graph's custom stream, which `stream_chat` hands to the HTTP layer as it arrives. Per-request
objects (user, session, model, embedder, compiler) travel in the run config, not in state.
"""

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

from resumepilot_api.adapters.orm import Chunk, Output, ResumeSession, UploadedFile
from resumepilot_api.agent import prompts
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.domain.entities import Evidence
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
    build_prompt,
    canned_events,
    recent_history,
    save_exchange,
    tailor_events,
)
from resumepilot_api.services.context_budget import CHAT_PROMPT_OVERHEAD, fit_evidence
from resumepilot_api.services.draft_quality import incomplete_reason
from resumepilot_api.services.grounding import (
    ABSTENTIONS,
    answer_is_grounded,
    safe_source,
)
from resumepilot_api.services.guard import RequestIntent, check_scope
from resumepilot_api.services.parsing import ParseError
from resumepilot_api.services.quote_selection import select_quotes
from resumepilot_api.services.removal_targets import tokens
from resumepilot_api.services.resume_edits import resume_entries
from resumepilot_api.services.resume_import import import_uploaded_resume
from resumepilot_api.services.retrieval import retrieve
from resumepilot_api.services.skill_gaps import GapError, compare_requirements
from resumepilot_api.services.tailoring_inventory import (
    build_inventory,
    load_source_documents,
)

log = logging.getLogger(__name__)

ChatEvent = tuple[str, dict]

REFUSAL_BY_REASON = {
    "too_short": prompts.REFUSAL_TOO_SHORT,
    "too_long": prompts.REFUSAL_TOO_LONG,
    "classifier_unavailable": prompts.SCOPE_UNAVAILABLE,
}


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


async def guard(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    _emit("status", {"stage": "guard"})
    async with SessionLocal() as db:
        session = await db.get(ResumeSession, ctx.session_id)
        if session is None or session.user_id != ctx.user_id:
            _emit("error", {"message": "Session not found."})
            return {"stop": True}
        chunks = (await db.scalars(
            select(Chunk.content).where(
                Chunk.session_id == ctx.session_id, Chunk.user_id == ctx.user_id
            ).order_by(Chunk.chunk_index).limit(8)
        )).all()
        base_upload = await db.scalar(select(UploadedFile).where(
            UploadedFile.session_id == ctx.session_id, UploadedFile.user_id == ctx.user_id,
            UploadedFile.kind == "base", UploadedFile.status == "ready",
        ).limit(1))
        latest = await db.scalar(select(Output).where(
            Output.session_id == ctx.session_id, Output.user_id == ctx.user_id,
            *([Output.id == uuid.UUID(state["based_on_output_id"])] if state.get("based_on_output_id") else []),
        ).order_by(Output.version.desc()).limit(1))
        history = await recent_history(db, ctx.user_id, ctx.session_id)
        requested_id = state.get("based_on_output_id")
        if requested_id and latest is None:
            _emit("error", {"message": "That resume version was not found in this session."})
            return {"stop": True}
        try:
            current = output_resume(latest).model_dump() if latest else None
        except (SavedResumeError, ValueError):
            if not base_upload:
                _emit("error", {"message": "I couldn't safely read that saved resume version. Select another version; the existing file is unchanged."})
                return {"stop": True}
            current = None
        selected_incomplete = bool(latest and (current is None or incomplete_reason(output_resume(latest))))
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
        context = {
            "selected_version_incomplete": selected_incomplete,
            "complete_resume_versions": [{"version": draft.version} for draft in complete[:10]],
            "current_version": latest.version if latest else None,
            "current_resume_entries": resume_entries(current) if current else [],
            "job_description": safe_source(session.jd_text or "")[:2000],
            "uploaded_resume_available": base_upload is not None,
            "uploaded_resume_filename": base_upload.filename if base_upload else None,
            "source_excerpt": safe_source("\n\n".join(chunks))[:2000] if not current or selected_incomplete else "",
        }
    verdict = await check_scope(state["question"], ctx.llm, context)
    if verdict.allowed and verdict.intent:
        intent = verdict.intent
        use_uploaded_source = False
        if intent.clarification:
            return {"canned": (intent.clarification, "clarify")}
        if intent.edit == "restore":
            # A model may nominate any visible version number. Honor it only when the user
            # actually requested that version; a generic restore always uses the newest complete one.
            words = tokens(state["question"])
            stated_versions = {int(word[1:]) for word in words if word.startswith("v") and word[1:].isdigit()}
            stated_versions.update(int(words[i + 1]) for i, word in enumerate(words[:-1])
                                   if word == "version" and words[i + 1].isdigit())
            if len(stated_versions) > 1:
                return {"canned": ("Which one of those saved versions should I restore? Nothing was changed.", "clarify")}
            requested_version = next(iter(stated_versions), None)
            explicit_version = requested_version is not None
            if intent.restore_source == "upload" and explicit_version:
                return {"canned": ("Choose either the original upload or a saved version to restore. Nothing was changed.", "clarify")}
            source = (None if intent.restore_source == "upload" else
                      next((draft for draft in complete if not explicit_version or draft.version == requested_version), None))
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
    if verdict.user_message:
        _emit("error", {"message": verdict.user_message})
        return {"stop": True}
    reply = REFUSAL_BY_REASON.get(verdict.reason or "", prompts.REFUSAL_OFF_TOPIC)
    return {"canned": (reply, "refused")}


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
        history = await recent_history(db, ctx.user_id, ctx.session_id) if task == "qa" else []
    _emit("status", {"stage": "route", "task_type": task})

    if task in ("tailor", "gap", "prep") and not (jd and jd.strip()):
        return {"task": task, "canned": (prompts.NEEDS_JD, task)}
    return {"task": task, "jd": jd, "base_tex": base_tex, "history": history}


async def retrieve_evidence(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    _emit("status", {"stage": "retrieve"})
    task, jd = state["task"], state.get("jd")
    if task == "gap":
        # A gap is a comparison across the complete owned source set. Missing a
        # retrieval window cannot establish that the candidate has no evidence.
        return {"evidence": []}
    search_text = state["question"] if task == "qa" else (jd or state["question"])[:1000]
    async with SessionLocal() as db:
        evidence = await retrieve(
            db, ctx.embedder, search_text, session_id=ctx.session_id, user_id=ctx.user_id
        )
    # Scope and intent were already decided by the model. Do not veto contextual
    # questions with a second lexical test. The answer prompt and source verifier handle
    # whether the supplied material actually contains an answer.
    if not evidence and (task != "qa" or not (jd and jd.strip())):
        return {"canned": (prompts.NO_EVIDENCE, task)}
    budget = getattr(ctx.llm, "input_char_budget", None)  # a small local model has a small window
    if evidence and budget:
        history_chars = sum(len(m["content"]) for m in state.get("history", []))
        evidence = fit_evidence(
            evidence, budget, len(prompts.truncate_jd(jd)) + CHAT_PROMPT_OVERHEAD + history_chars
        )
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
    user_prompt, max_tokens = build_prompt(task, question, state.get("jd"), state["evidence"])
    messages: list[LLMMessage] = [*state.get("history", []), {"role": "user", "content": user_prompt}]
    pieces: list[str] = []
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
            inventory = build_inventory(imported.resume if imported else None, await load_source_documents(files))
            comparison = await compare_requirements(ctx.llm, inventory, state.get("jd") or "", question, embedder=ctx.embedder)
            pieces = [comparison.answer]
            _emit("sources", {"sources": comparison.sources})
        else:
            async for piece in ctx.llm.stream(
                system=prompts.SYSTEM_PROMPT, messages=messages, max_tokens=max_tokens, effort="medium"
            ):
                pieces.append(piece)
                if sum(map(len, pieces)) > 8000:
                    return {"canned": (prompts.UNVERIFIED_ANSWER, "refused")}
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

    answer = "".join(pieces).strip()
    _emit("status", {"stage": "verify"})
    sources = {f"[E{i}]": e.content for i, e in enumerate(state["evidence"], 1)}
    if state.get("jd"):
        sources["[JD]"] = state["jd"]
    if task != "gap" and (not answer_is_grounded(answer, sources) or answer in ABSTENTIONS):
        try:
            replacement = await select_quotes(ctx.llm, question, task, sources)
        except LLMError:
            replacement = None
        if replacement and answer_is_grounded(replacement, sources):
            answer = replacement
            pieces = [answer]
    if task != "gap" and not answer_is_grounded(answer, sources):
        log.info("Withheld ungrounded model reply (task=%s)", task)
        return {"canned": (prompts.UNVERIFIED_ANSWER, "refused")}
    for piece in pieces:
        _emit("token", {"text": piece})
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


def _after_guard(state: ChatState) -> str:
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
    g.add_node("guard", guard)
    g.add_node("route", route)
    g.add_node("retrieve", retrieve_evidence)
    g.add_node("generate", generate)
    g.add_node("tailor", tailor)
    g.add_node("canned", canned)

    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", _after_guard, ["canned", "route", END])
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
