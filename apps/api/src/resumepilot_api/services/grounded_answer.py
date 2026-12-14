"""Chat answers (questions and interview prep) as cited, verified points.

    sources (JD + candidate chunks) ─► model ─► {"status", "points": [{text, citations, kind}]}
                                              ─► every point checked against ITS cited sources
                                              ─► unverifiable points dropped, the rest rendered

The model writes natural sentences (an earlier design demanded verbatim copies of source lines,
which small models couldn't do and which made answers read like search results). Hallucination
control moved from "copy exactly" to "prove each specific": numbers and names in a point must
appear in the sources that point cites (services/claims.py). The browser only ever receives
verified text; removed points are counted in the reply and logged for the eval suite.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from resumepilot_api.agent import prompts
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.ports.llm import LLMMessage, LLMPort
from resumepilot_api.services.claims import check_answer_point, strip_citations
from resumepilot_api.services.grounding import safe_source
from resumepilot_api.services.structured import structured_call

log = logging.getLogger(__name__)

MAX_POINTS = 6
HISTORY_TURNS = 4
HISTORY_CHARS = 600


class AnswerPoint(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str = Field(min_length=1, max_length=600)
    citations: list[str] = Field(default_factory=list, max_length=6)
    kind: Literal["fact", "advice"] = "fact"

    @field_validator("citations", mode="before")
    @classmethod
    def _normalize(cls, value):
        # "[E1]", "e1", "E1" all mean source E1.
        return [re.sub(r"[\[\]\s]", "", str(v)).upper() for v in (value or [])]


class GroundedAnswer(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal["answered", "not_in_sources", "out_of_scope"]
    points: list[AnswerPoint] = Field(default_factory=list, max_length=10)


@dataclass
class VerifiedAnswer:
    text: str
    status: str  # answered | not_in_sources | unverified | out_of_scope
    kept: list[AnswerPoint] = field(default_factory=list)
    rejected: list[tuple[AnswerPoint, list[str]]] = field(default_factory=list)


def source_map(jd: str | None, evidence: list[Evidence], jd_chars: int = prompts.MAX_JD_PROMPT_CHARS) -> dict[str, str]:
    sources = {f"E{i}": safe_source(e.content) for i, e in enumerate(evidence, 1)}
    if jd and jd.strip():
        sources["JD"] = prompts.truncate_jd(jd, jd_chars)
    return sources


def verify(answer: GroundedAnswer, sources: dict[str, str], question: str):
    kept, rejected = [], []
    for point in answer.points[:MAX_POINTS]:
        point.text = strip_citations(point.text)
        verdict = check_answer_point(point.text, point.kind, point.citations, sources, question)
        if verdict.ok:
            kept.append(point)
        else:
            rejected.append((point, verdict.reasons))
    return kept, rejected


def render(task: str, kept: list[AnswerPoint], rejected_count: int) -> str:
    def line(point: AnswerPoint) -> str:
        cites = " ".join(f"[{c}]" for c in dict.fromkeys(point.citations))
        return f"{point.text.rstrip()} {cites}"

    if task == "qa" and len(kept) == 1:
        body = line(kept[0])
    elif task == "prep":
        groups = (
            ("What to prepare", [p for p in kept if p.kind == "advice"]),
            ("What the job asks for", [p for p in kept if p.kind == "fact" and p.citations == ["JD"]]),
            ("From your background", [p for p in kept if p.kind == "fact" and p.citations != ["JD"]]),
        )
        parts: list[str] = []
        for title, points in groups:
            if points:
                parts += ([""] if parts else []) + [f"**{title}**", *(f"- {line(p)}" for p in points)]
        body = "\n".join(parts)
    else:
        body = "\n".join([line(kept[0]), *(f"- {line(p)}" for p in kept[1:])]) if kept else ""
    if rejected_count:
        plural = "s" if rejected_count != 1 else ""
        body += (f"\n\n(I left out {rejected_count} statement{plural} I couldn't verify "
                 "against your files.)")
    return body


async def answer_question(
    llm: LLMPort, *, task: str, question: str, jd: str | None,
    evidence: list[Evidence], history: list[LLMMessage] | None = None,
) -> VerifiedAnswer:
    sources = source_map(jd, evidence, prompts.jd_limit(getattr(llm, "input_char_budget", None)))
    payload = {
        "task": task,
        "question": question,
        "sources": (
            ([{"id": "JD", "file": "Job description", "text": sources["JD"]}] if "JD" in sources else [])
            + [{"id": f"E{i}", "file": e.filename, "section": e.section_name, "text": sources[f"E{i}"]}
               for i, e in enumerate(evidence, 1)]
        ),
        "conversation": [
            {"role": m["role"], "text": m["content"][:HISTORY_CHARS]}
            for m in (history or [])[-HISTORY_TURNS:]
        ],
    }

    def check(result: GroundedAnswer) -> None:
        # Give the model one chance to fix an answer whose every point failed verification;
        # partial failures are simply dropped.
        if result.status == "answered":
            kept, rejected = verify(result.model_copy(deep=True), sources, question)
            if not kept and rejected:
                reasons = "; ".join(f"'{p.text[:60]}': {', '.join(r)}" for p, r in rejected[:3])
                raise ValueError("no point could be verified against its citations: " + reasons)

    try:
        result = await structured_call(
            llm, system=prompts.ANSWER_SYSTEM, payload=payload, model=GroundedAnswer,
            max_tokens=1200, check=check,
        )
    except ValueError:  # StructuredOutputError: nothing verifiable even after the retry
        log.info("answer_withheld task=%s reason=unverifiable", task)
        return VerifiedAnswer(prompts.UNVERIFIED_ANSWER, "unverified")
    if result.status == "out_of_scope":
        # The second model to read the request also judged it outside the app's purpose.
        log.info("answer_out_of_scope task=%s", task)
        return VerifiedAnswer(prompts.REFUSAL_OFF_TOPIC, "out_of_scope")
    if result.status == "not_in_sources" or not result.points:
        return VerifiedAnswer(prompts.NOT_IN_SOURCES, "not_in_sources")
    kept, rejected = verify(result, sources, question)
    for point, reasons in rejected:
        log.info("answer_point_rejected task=%s reasons=%s", task, reasons)
    if not kept:
        return VerifiedAnswer(prompts.UNVERIFIED_ANSWER, "unverified", [], rejected)
    return VerifiedAnswer(render(task, kept, len(rejected)), "answered", kept, rejected)
