"""The assistant: every message reaches one model call that sees the whole situation and decides.

There is no gatekeeper in front of it. A separate "is this allowed?" call used to judge messages
without seeing the resume, the page or the files; it refused "increase the font size" and sent
"fill the resume gap" to a skills analysis, and nothing downstream could correct it. Now the
model reads the resume on screen, the state of its page, what the files still hold, passages
retrieved for this message, the job and the recent messages, and chooses what to do, including
to decline. Scope lives in its system prompt.

Safety does not depend on this decision being right. Every action it can choose only produces
output that code verifies: resume lines traced to the candidate's files (resume_editor.py),
answers checked against their citations (grounded_answer.py), and layouts measured on the PDF.
"""

import logging
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from resumepilot_api.agent import prompts
from resumepilot_api.ports.llm import LLMError, LLMPort
from resumepilot_api.services.claims import unsupported_entities, unsupported_numbers
from resumepilot_api.services.grounding import safe_source
from resumepilot_api.services.intent import EditGoal, RequestIntent
from resumepilot_api.services.resume_editor import (
    NARRATIVE,
    Catalog,
    mentioned,
    named_slots,
)
from resumepilot_api.services.structured import (
    StructuredOutputError,
    payload_size,
    structured_call,
)
from resumepilot_api.services.tailoring import parse_target_pages

log = logging.getLogger(__name__)
MAX_MESSAGE_CHARS = 4000
CLOUD_CONTEXT_CHARS = 60_000


class Decision(BaseModel):
    """Filled in this order, so the model works out the meaning before it commits to an action."""
    model_config = ConfigDict(extra="ignore")

    understanding: str = ""
    # The scope decision, made by the model before anything else: which part of the app's purpose
    # the WHOLE request serves. "unrelated" is declined, whatever the later fields say.
    relevance: Literal["the_job", "candidate_background", "fit", "the_resume", "interview_for_this_job",
                       "unrelated"] = "the_resume"
    # Is the saved "job" text a job posting at all? A pasted recipe or article can't be tailored to.
    job_text: Literal["job_posting", "not_a_job_posting", "missing"] = "job_posting"
    output: Literal["resume", "information", "something_else"]
    action: Literal["change_resume", "build_resume", "restore_resume", "answer", "ask", "decline"]
    change: Literal["none", "layout", "content", "details", "both", "length", "remove"] = "none"
    text_size: Literal["unchanged", "larger", "smaller"] = "unchanged"
    fill_page: bool = False
    as_uploaded: bool = False
    additions: Literal["none", "some", "all"] = "none"
    new_claim: bool = False
    entries: list[str] = Field(default_factory=list, max_length=40)
    target_pages: int | None = Field(default=None, ge=1, le=3)
    restore_version: int | None = Field(default=None, ge=1)
    restore_from: Literal["saved", "upload"] = "saved"
    topic: Literal["none", "question", "skills_gap", "interview"] = "none"
    reply: str = ""


# Words that say what a paragraph of a posting is about. Used only to choose which paragraphs a
# small context shows; whether the text is a job posting is always the model's call.
_POSTING_CUES = re.compile(
    r"\b(?:requirements?|qualifications?|responsibilit\w*|experience|degree|role|position|candidates?|"
    r"you(?:'ll| will| are| have)|we(?:'re| are) looking|apply|skills?|years?|hiring|team|salary|pay|"
    r"internship|full[- ]time|part[- ]time|remote|on-?site|benefits)\b", re.IGNORECASE)


def job_excerpt(jd: str, limit: int) -> str:
    """The job text in `limit` characters, as a whole: its opening and then the paragraphs that
    say most about the role, in their original order. The first 600 characters of a long posting
    are often only the company's pitch ("About Stripe ..."), which a small model then judged not
    to be a job posting at all."""
    text = safe_source(jd)
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    # A short line ("Minimum requirements", "Who we are") heads the text after it, not a paragraph.
    paragraphs, heading = [], ""
    for line in (" ".join(line.split()) for line in text.splitlines()):
        if not line:
            continue
        if len(line) <= 40 and not line.endswith((".", ";", ",")):
            heading = f"{heading} / {line}" if heading else line
            continue
        paragraphs.append(f"{heading}: {line}" if heading else line)
        heading = ""
    if not paragraphs:
        return flat[:limit]
    opening = paragraphs[0][:min(160, limit // 4)]
    room = limit - len(opening)
    ranked = sorted(range(1, len(paragraphs)), key=lambda i: (-len(_POSTING_CUES.findall(paragraphs[i])), i))
    chosen: dict[int, str] = {}
    for index in ranked:
        piece = paragraphs[index][:240]
        if len(piece) + 3 > room:
            continue
        chosen[index] = piece
        room -= len(piece) + 3
    return " … ".join([opening, *(chosen[i] for i in sorted(chosen))])


def situation(
    catalog: Catalog, *, request: str, jd: str, page: dict | None, versions: list[int], uploaded: str | None,
    recent: list[str], excerpt: str = "", budget: int | None = None,
) -> dict:
    """What a person helping with this resume would have in front of them, request last.

    The resume comes first in line for space; passages and the job text take what is left.
    """
    room = (budget or CLOUD_CONTEXT_CHARS) - len(prompts.ASSISTANT_SYSTEM) - 1200
    small = room < 25_000
    resume = []
    for slot in catalog.slots.values():
        extra = len(slot.documented)
        row = {"id": slot.id, "section": slot.section, "name": slot.name}
        if slot.on_resume:
            row["shows"] = [catalog.lines[key].text[:90 if small else 300] for key in slot.current]
            if extra:
                row["more_lines_in_files"] = extra
        else:
            row["not_on_resume_yet"] = True
            row["lines_in_files"] = extra
        resume.append(row)
    result: dict = {
        "resume": resume, "page": page, "saved_versions": versions[:10], "uploaded_resume": uploaded,
        # Enough to know which job it is and whether it is a job posting at all: the full text is
        # read by the step that needs it, and a long one here makes a small model see every
        # message as being about the job.
        "job": job_excerpt(jd, 600),
    }
    if excerpt and not any(slot.on_resume for slot in catalog.slots.values()):
        result["files_excerpt"] = safe_source(excerpt)[:1500]
    used = payload_size("", result)
    passages = []
    for line in catalog.lines.values():
        if line.passage and used + 420 < room and len(passages) < (3 if small else 8):
            passages.append({"file": line.where, "text": line.passage[:350]})
            used += 420
    if passages:
        result["passages"] = passages
    if recent:
        result["recent_messages"] = [text[:200] for text in recent[-3:]]
    result["request"] = request
    return result


def _about(decision: Decision, named: set[str], request: str) -> str:
    """layout | content | both | length | remove: the change its own answers add up to.

    Text size and fill_page are concrete answers; the label is a summary a small model gets wrong.
    A request that sets them and points at no part of the resume is about the page.
    """
    layout = decision.fill_page or decision.text_size != "unchanged"
    if decision.change == "length" and (not layout or parse_target_pages(request)):
        return "length"  # "make it one page" states a length; "fill the page" does not
    if decision.change == "layout" or (layout and not named and (decision.change != "both" or not decision.entries)):
        return "layout"
    if decision.change in ("both", "remove"):
        return decision.change
    return "content"


async def decide(llm: LLMPort, catalog: Catalog, payload: dict) -> Decision:
    request = payload["request"]
    on_resume = [slot.id for slot in catalog.slots.values() if slot.on_resume]
    schema = Decision.model_json_schema()
    schema["properties"]["entries"]["items"]["enum"] = list(catalog.slots) or ["none"]
    for name, limit in (("understanding", 300), ("reply", 250)):  # guides the model; a longer text isn't an error
        schema["properties"][name]["maxLength"] = limit
    schema["required"] = list(schema["properties"])  # an optional field is skipped by a small model
    named = {slot.id: slot.name for slot in catalog.slots.values()
             if slot.section in NARRATIVE and mentioned(slot.name, request)}
    pointed = named_slots(catalog, request)

    def check(decision: Decision) -> None:
        if (decision.action != "change_resume" or decision.change == "details" or decision.new_claim
                or _about(decision, pointed, request) not in ("content", "both")):
            return  # "details" works on the whole resume; its operations name their own targets
        if unknown := set(decision.entries) - set(catalog.slots):
            raise ValueError(f"unknown entries {sorted(unknown)[:6]}; use only ids from the resume list")
        if named and not set(decision.entries) & set(named):
            raise ValueError(f"the request names {', '.join(f'{name} ({key})' for key, name in named.items())}, "
                             "but entries does not include it")
        if not decision.entries and on_resume and not decision.new_claim:
            raise ValueError("a content change needs the ids of the entries it changes")

    decision = await structured_call(llm, system=prompts.ASSISTANT_SYSTEM, payload=payload, model=Decision,
                                     max_tokens=600, schema=schema, check=check)
    log.info("assistant relevance=%s job_text=%s action=%s change=%s topic=%s entries=%s", decision.relevance,
             decision.job_text, decision.action, decision.change, decision.topic, decision.entries)
    return decision


class JobCheck(BaseModel):
    model_config = ConfigDict(extra="ignore")
    reason: str = ""
    kind: Literal["job_description", "resume", "recipe", "article", "code", "story", "other"]


async def is_not_a_posting(llm: LLMPort, jd: str) -> bool:
    """A second look before telling someone their job text isn't a job posting.

    The assistant answers that alongside a dozen other fields from a short excerpt; a small local
    model said a Stripe posting that opens with a page about the company was "not a job posting"
    every time. This asks only that question, about a longer excerpt. If it can't be asked, the
    text is treated as a posting: tailoring to an odd text is better than refusing a real one.
    """
    room = getattr(llm, "input_char_budget", None) or CLOUD_CONTEXT_CHARS
    try:
        check = await structured_call(llm, system=prompts.JOB_CHECK_SYSTEM,
                                      payload={"text": job_excerpt(jd, max(600, min(3000, room - 2000)))},
                                      model=JobCheck, max_tokens=150)
    except (LLMError, StructuredOutputError) as exc:
        log.warning("job text check failed, treating it as a posting: %s", exc)
        return False
    log.info("job_text_check kind=%s reason=%s", check.kind, check.reason[:160])
    return check.kind != "job_description"


def needs_job(intent: RequestIntent) -> bool:
    """Does carrying out this intent depend on the job description?"""
    return intent.task in ("gap", "prep") or (intent.task == "tailor" and intent.edit == "rebuild")


def to_intent(decision: Decision, catalog: Catalog, request: str) -> RequestIntent | None:
    """The chosen action as the app's own instruction; None when nothing is to be done (ask/decline)."""
    if (decision.relevance == "unrelated" or decision.action in ("ask", "decline")
            or decision.output == "something_else"):
        return None
    # "answer" with a resume as the output contradicts itself; the output is the concrete part.
    if decision.action == "answer" and not (decision.output == "resume" and decision.entries):
        return RequestIntent(task={"skills_gap": "gap", "interview": "prep"}.get(decision.topic, "qa"))
    if decision.action == "build_resume":
        return RequestIntent(task="tailor", edit="rebuild", target_pages=decision.target_pages)
    named = named_slots(catalog, request)
    version_stated = decision.restore_version is not None and str(decision.restore_version) in request
    if decision.action == "restore_resume" and (version_stated or not named):
        return RequestIntent(task="tailor", edit="restore", restore_version=decision.restore_version,
                             restore_source=decision.restore_from)
    if decision.action == "restore_resume":
        # They named one part, so restoring everything would throw away the other parts.
        return RequestIntent(task="tailor", edit="rewrite", goal=EditGoal(
            understanding=decision.understanding[:600], about="content", as_uploaded=True, entries=sorted(named)))
    if decision.action == "change_resume" and (decision.change == "details" or decision.new_claim):
        # Headings, order, names, dates, links, skill groups, a summary, their own sections, or a
        # fact they state about themselves: typed operations, each checked (resume_operations.py).
        return RequestIntent(task="tailor", edit="restructure", goal=EditGoal(
            understanding=decision.understanding[:600], about="content", claim=decision.new_claim,
            entries=decision.entries))
    about = _about(decision, named, request)
    if about == "length":
        return RequestIntent(task="tailor", edit="fit", target_pages=decision.target_pages or 1)
    if about == "remove":
        return RequestIntent(task="tailor", edit="remove", target_pages=decision.target_pages)
    # An edit may touch only the parts the user's own words point at, when they point at any.
    entries = [key for key in decision.entries if key in named] if named else decision.entries
    return RequestIntent(task="tailor", edit="rewrite", target_pages=decision.target_pages, goal=EditGoal(
        understanding=decision.understanding[:600], about=about, text_size=decision.text_size, fill_page=decision.fill_page,
        as_uploaded=decision.as_uploaded, additions=decision.additions,
        claim=decision.new_claim, entries=(entries or decision.entries) if about != "layout" else []))


_CODE = re.compile(r"```|\bdef \w+\(|\bfunction\b|=>|[{};]|</?\w+>")


def refusal(decision: Decision) -> str:
    """Why it won't: fixed wording, so a refusal can never carry the thing being refused."""
    claim = decision.new_claim and decision.output != "something_else" and decision.relevance != "unrelated"
    return prompts.REFUSAL_NEW_CLAIM if claim else prompts.REFUSAL_OFF_TOPIC


def question_back(decision: Decision, payload: dict, fallback: str) -> str:
    """The assistant's clarifying question, unless it smuggles in content.

    This is the only free text it can send, so it stays short and may only mention names and
    numbers that are in the request or on screen.
    """
    reply = " ".join(decision.reply.split())
    seen = str(payload) + " Resume Tailor JD PDF AI"
    if (not reply or len(reply) > 300 or _CODE.search(reply)
            or unsupported_numbers(reply, seen) or unsupported_entities(reply, seen)):
        return fallback
    return reply
