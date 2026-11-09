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

from resumepilot_api.adapters.orm import ResumeSession
from resumepilot_api.agent import prompts
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.ports.compiler import CompilerPort
from resumepilot_api.ports.embedder import EmbedderPort
from resumepilot_api.ports.llm import LLMError, LLMMessage, LLMPort, LLMRefusedError
from resumepilot_api.services.answering import (
    build_prompt,
    canned_events,
    recent_history,
    save_exchange,
    tailor_events,
)
from resumepilot_api.services.guard import check_scope
from resumepilot_api.services.retrieval import retrieve
from resumepilot_api.services.routing import route_task

log = logging.getLogger(__name__)

ChatEvent = tuple[str, dict]

REFUSAL_BY_REASON = {
    "too_short": prompts.REFUSAL_TOO_SHORT,
    "too_long": prompts.REFUSAL_TOO_LONG,
}


class ChatState(TypedDict, total=False):
    question: str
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
    verdict = await check_scope(state["question"], ctx.llm)
    if verdict.allowed:
        return {}
    reply = REFUSAL_BY_REASON.get(verdict.reason or "", prompts.REFUSAL_OFF_TOPIC)
    return {"canned": (reply, "refused")}


async def route(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    task = await route_task(state["question"], ctx.llm)
    _emit("status", {"stage": "route", "task_type": task})

    async with SessionLocal() as db:
        session = await db.get(ResumeSession, ctx.session_id)
        if session is None or session.user_id != ctx.user_id:
            _emit("error", {"message": "Session not found."})
            return {"stop": True}
        jd, base_tex = session.jd_text, session.base_tex
        history = await recent_history(db, ctx.user_id, ctx.session_id) if task == "qa" else []

    if task in ("tailor", "gap", "prep") and not (jd and jd.strip()):
        return {"task": task, "canned": (prompts.NEEDS_JD, task)}
    return {"task": task, "jd": jd, "base_tex": base_tex, "history": history}


async def retrieve_evidence(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    _emit("status", {"stage": "retrieve"})
    task, jd = state["task"], state.get("jd")
    search_text = state["question"] if task == "qa" else (jd or state["question"])[:1000]
    async with SessionLocal() as db:
        evidence = await retrieve(
            db, ctx.embedder, search_text, session_id=ctx.session_id, user_id=ctx.user_id
        )
    if not evidence:
        return {"canned": (prompts.NO_EVIDENCE, task)}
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
    try:
        async for piece in ctx.llm.stream(
            system=prompts.SYSTEM_PROMPT, messages=messages, max_tokens=max_tokens, effort="medium"
        ):
            pieces.append(piece)
            _emit("token", {"text": piece})
    except LLMRefusedError:
        return {"canned": (prompts.MODEL_DECLINED, "refused")}
    except LLMError:
        log.exception("LLM call failed")
        _emit("error", {"message": "The AI service had a problem. Please try again."})
        return {"stop": True}

    answer = "".join(pieces).strip()
    message_id = await save_exchange(ctx.user_id, ctx.session_id, question, answer, task)
    _emit("done", {"message_id": str(message_id), "task_type": task})
    return {}


async def tailor(state: ChatState, config: RunnableConfig) -> ChatState:
    ctx = _ctx(config)
    async for name, data in tailor_events(
        user_id=ctx.user_id, session_id=ctx.session_id, question=state["question"],
        jd=state.get("jd") or "", base_tex=state.get("base_tex"), llm=ctx.llm,
        embedder=ctx.embedder, compiler=ctx.compiler,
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
    g.add_conditional_edges("guard", _after_guard, ["canned", "route"])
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
) -> AsyncIterator[ChatEvent]:
    """Run one chat turn, yielding (event_name, data) pairs as the graph produces them."""
    ctx = Ctx(user_id, session_id, llm, embedder, compiler)
    async for event in build_graph().astream(
        {"question": content.strip()},
        {"configurable": {"ctx": ctx}},
        stream_mode="custom",
    ):
        yield event
