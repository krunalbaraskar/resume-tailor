"""Building blocks for a chat turn: saving replies, fixed replies, prompt choice, tailoring.

The order of steps (guard -> route -> retrieve -> generate) lives in `agent/graph.py`.
Everything here yields (event_name, data) pairs, which the HTTP layer turns into
Server-Sent Events. Each function opens its own short-lived DB sessions (never one held
open for the whole stream), because the model can take many seconds to answer.
"""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator

from sqlalchemy import func, select

from resumepilot_api.adapters.orm import (
    Chunk,
    Message,
    Output,
    ResumeSession,
    UploadedFile,
)
from resumepilot_api.agent import prompts
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.domain.latex_render import (
    render_tex,
    template_fallbacks,
)
from resumepilot_api.domain.profile import apply_profile
from resumepilot_api.domain.resume import Layout, Resume, SkillGroup
from resumepilot_api.domain.saved_resume import SavedResumeError, output_resume
from resumepilot_api.ports.compiler import CompileError, CompilerPort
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
from resumepilot_api.services import chat_facts
from resumepilot_api.services.bullet_rewrite import rewrite_bullets
from resumepilot_api.services.context_budget import TAILOR_PROMPT_OVERHEAD, fit_evidence
from resumepilot_api.services.draft_quality import incomplete_reason
from resumepilot_api.services.grounding import contains_skill
from resumepilot_api.services.intent import RequestIntent
from resumepilot_api.services.parsing import ParseError
from resumepilot_api.services.polish import (
    label_key,
    missing_contact,
    polish,
    review,
    skill_key,
)
from resumepilot_api.services.profiles import load_profile
from resumepilot_api.services.removal_targets import extract_targets, resolve_targets
from resumepilot_api.services.resume_editor import (
    apply_layout,
    describe_changes,
    nothing_changed_reply,
    page_fill,
    plan_edit,
    relax_layout,
    without_last_addition,
)
from resumepilot_api.services.resume_edits import (
    EditError,
    apply_selection_edit,
    assert_fit_preserves_entries,
    trim_to_limit_step,
)
from resumepilot_api.services.resume_import import (
    import_uploaded_resume,
)
from resumepilot_api.services.resume_operations import OperationResult, plan_operations
from resumepilot_api.services.retrieval import retrieve
from resumepilot_api.services.role_tailoring import RolePlanError, select_for_role
from resumepilot_api.services.source_documents import original_source_text
from resumepilot_api.services.source_extraction import enrich_inventory
from resumepilot_api.services.structured import StructuredOutputError
from resumepilot_api.services.tailoring import (
    TailorError,
    check_facts,
    count_pages,
    extract_links,
    generate_resume,
)
from resumepilot_api.services.tailoring_inventory import (
    LEFTOVER_SUFFIX,
    base_resume_material,
    build_inventory,
    load_source_documents,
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


def keep_essentials(resume: Resume, base: Resume | None) -> Resume:
    """Name, contact details, education and achievements always come from the candidate's own
    resume: a generated draft that dropped or altered them gets the source copies back."""
    if base is None:
        return resume
    result = resume.model_copy(deep=True)
    if base.header.name:
        result.header = base.header.model_copy(deep=True)
    if base.education and not result.education:
        result.education = [item.model_copy(deep=True) for item in base.education]
    if base.achievements and not result.achievements:
        result.achievements = [item.model_copy(deep=True) for item in base.achievements]
    return Resume.model_validate(result.model_dump())


def ensure_listed(resume, inventory, skills: list[str]) -> None:
    """A documented skill the JD explicitly asks for is always in the Skills section, under
    the same label it has in the candidate's files (the model's skill pick can drop one)."""
    key = skill_key
    listed = {key(item) for group in resume.skills for item in group.items}
    for skill in skills:
        if key(skill) in listed:
            continue
        label = next((g.label for g in inventory.skills if key(skill) in {key(i) for i in g.items}),
                     "Technologies")
        if label.casefold() == "additional technologies":
            label = "Technologies"
        group = next((g for g in resume.skills if label_key(g.label) == label_key(label)), None)
        if group is None and label == "Technologies":  # not a line of its own for one tool
            group = next((g for g in resume.skills if label_key(g.label) in ("cloud", "tools")), None)
        if group is None and len(resume.skills) < 10:
            group = SkillGroup(label=label, items=[])
            resume.skills.insert(0, group)
        if group is not None and len(group.items) < 40:
            group.items.insert(0, skill)
            listed.add(key(skill))


def jd_skill_matches(inventory, jd: str, limit: int = 12) -> list[str]:
    """The candidate's documented skills that the JD names, in the JD's order of mention.
    Pure string matching on both sides: the model never decides what is highlighted."""
    names: dict[str, str] = {}
    for group in inventory.skills:
        for item in group.items:
            names.setdefault(item.casefold(), item)
    for entry in inventory.entries:
        for item in getattr(entry.data, "tech", []) or []:
            names.setdefault(item.casefold(), item)
    found = []
    for name in names.values():
        clean = name.split(" (")[0].strip()
        if 1 < len(clean) <= 40 and contains_skill(clean, jd):
            found.append((jd.casefold().find(clean.casefold()), clean))
    return list(dict.fromkeys(name for _, name in sorted(found)))[:limit]


def used_sources(inventory, plan, source_files) -> list[dict]:
    """The uploaded files the composed resume actually draws on, for the "sources used" list.

    The role builder reads whole files (not retrieved chunks), so the honest provenance is
    the files whose facts were selected, plus the uploaded resume for header and education.
    """
    names = {str(file.id): file.filename for file in source_files}
    chosen = {choice.entry_id: set(choice.bullet_ids) for choice in [*plan.experience, *plan.projects]}
    used: dict[str, list[str]] = {}
    base = next((str(file.id) for file in source_files if file.kind == "base"), None)
    if base:
        used[base] = []
    for entry in inventory.entries:
        for fact in entry.bullets:
            if fact.id in chosen.get(entry.id, ()):
                file_id = fact.source.removesuffix(LEFTOVER_SUFFIX)
                if file_id in names:
                    sections = used.setdefault(file_id, [])
                    if entry.name not in sections:
                        sections.append(entry.name)
    return [{"label": f"E{i}", "filename": names[file_id], "section": ", ".join(sections)[:200] or None,
             "page": None} for i, (file_id, sections) in enumerate(used.items(), start=1) if file_id in names]


TAILOR_EVIDENCE_CHUNKS = 40  # lots of source material, so nothing relevant is missed
MAX_BASE_RESUME_CHARS = 14_000  # a resume is a few pages; this is far more than it needs
SPARSE_PAGE = 0.97  # a built page filled less than this gets a slightly larger layout
MAX_TRIM_STEPS = 300  # each step is one rebuild of the PDF (a second or two)


def unchanged_reply(operated: OperationResult) -> str:
    """Why a change asked for in chat left the resume as it was."""
    if operated.already and not operated.rejected:
        return "Nothing needed to change: " + "; ".join(operated.already[:3]) + "."
    if operated.rejected:
        unsupported = any("neither your files" in reason for reason in operated.rejected)
        return ("I didn't change anything: " + "; ".join(operated.rejected[:3]) + "."
                + (" If it's true, tell me the exact wording to use, or upload a note that shows it." if unsupported else ""))
    return ("I didn't change anything: I couldn't tell what to change from that. Name the section, entry or "
            "line, and what it should say or where it should go.")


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
    intent: RequestIntent | None = None,
    based_on_output_id: str | None = None,
    edit_history: list[dict] | None = None,
    use_uploaded_source: bool = False,
) -> AsyncIterator[ChatEvent]:
    """Tailor flow: retrieve -> model JSON -> fact check -> LaTeX -> PDF -> save version."""
    complete_jd = jd
    evidence = []  # retrieved chunks: only the free-form fallback builder (generate_resume) uses them
    yield "status", {"stage": "retrieve"}
    async with SessionLocal() as db:
        # Original documents retain entry boundaries, even for older flattened chunks.
        source_files = (await db.scalars(select(UploadedFile).where(
            UploadedFile.session_id == session_id, UploadedFile.user_id == user_id,
            UploadedFile.status == "ready",
        ))).all()
        # The person's own resume (if they uploaded one) is the starting point for the new one.
        base_chunks = (
            await db.scalars(
                select(Chunk.content)
                .join(UploadedFile, UploadedFile.id == Chunk.file_id)
                .where(
                    Chunk.session_id == session_id,
                    Chunk.user_id == user_id,
                    UploadedFile.kind == "base",
                )
                .order_by(Chunk.chunk_index)
            )
        ).all()
        # The latest version's structured resume: "make it shorter" is applied on top of it.
        previous_output = None if use_uploaded_source else await db.scalar(
            select(Output)
            .where(
                Output.session_id == session_id,
                Output.user_id == user_id,
                *([Output.id == uuid.UUID(based_on_output_id)] if based_on_output_id else []),
            )
            .order_by(Output.version.desc())
            .limit(1)
        )
        # Name, contact details and education the candidate entered once, at sign-up.
        profile = await load_profile(db, user_id)
    try:
        previous = output_resume(previous_output).model_dump() if previous_output else None
    except (SavedResumeError, ValueError):
        yield "error", {"message": "I couldn't safely read the saved resume. Your existing versions are unchanged."}
        return
    # A complete, source-derived baseline is separate from model-produced history.
    # Fresh builds and recovery start here; ordinary edits keep their selected snapshot.
    imported = None
    base_file = next((file for file in source_files if file.kind == "base"), None)
    # A change to the current version is reasoned about over ALL the material: the uploaded
    # resume, every documented fact and retrieved passages (see services/resume_editor.py).
    editing = bool(previous and intent and intent.edit in ("rewrite", "restructure") and intent.goal
                   and not use_uploaded_source)
    restructuring = bool(editing and intent.edit == "restructure")
    if intent and intent.edit == "restructure" and not previous and not use_uploaded_source:
        answer = ("There's no resume in this session yet, so there's nothing to change. Ask me to build it first "
                  "(for example \"build my resume for this job\"), then tell me what to change.")
        async for event in canned_events(user_id, session_id, question, answer, "clarify"):
            yield event
        return
    if base_file and (use_uploaded_source or editing or not previous):
        try:
            imported = await import_uploaded_resume(base_file)
        except (OSError, ParseError, ValueError):
            log.exception("Could not import the uploaded original")
            yield "error", {"message": "Your resume is uploaded, but I couldn't read its original file. Your saved versions are unchanged."}
            return
    uploaded_restore = bool(use_uploaded_source and intent and intent.edit == "restore")
    # Editing or restoring "the original" needs a COMPLETE import: a partial one would drop
    # whatever the layout parser couldn't place. Building from it is fine (see below).
    lossless = imported if imported and imported.complete else None
    if uploaded_restore and lossless is None:
        yield "error", {"message": "Your resume is uploaded, but I couldn't safely reconstruct this PDF layout for editing. Your original file and saved versions are unchanged. Try Build resume or upload the LaTeX source."}
        return
    uploaded_edit = bool(lossless and intent and intent.edit in ("fit", "remove", "restore"))
    if uploaded_edit:
        previous = imported.resume.model_dump()
    if intent and intent.edit != "remove" and intent.remove_ids:
        intent = intent.model_copy(update={"remove_ids": []})
    if previous and intent and intent.target_pages is not None and intent.edit not in ("remove", "rebuild", "rewrite", "restore"):
        intent = intent.model_copy(update={"edit": "fit"})
    notices = []
    if previous and intent and intent.edit == "remove":
        try:
            targets = await extract_targets(llm, question)
            if not targets and intent.target_pages:
                intent = intent.model_copy(update={"edit": "fit", "remove_ids": [], "remove_targets": []})
                resolved, absent = [], False
            else:
                intent = intent.model_copy(update={"remove_targets": targets})
                resolved, absent = resolve_targets(previous, intent, question, edit_history)
        except EditError as exc:
            async for event in canned_events(user_id, session_id, question, str(exc), "clarify"):
                yield event
            return
        except LLMError as exc:
            yield "error", {"message": getattr(exc, "user_message", None) or "The model couldn't verify the deletion right now. No resume was changed."}
            return
        intent = intent.model_copy(update={"remove_ids": resolved, "remove_scope": "many" if len(resolved) > 1 else "one"})
        if absent:
            notices.append("The named entry is already absent from the selected version; nothing else was removed.")
        if not resolved:
            if intent.target_pages:
                intent = intent.model_copy(update={"edit": "fit"})
            else:
                async for event in canned_events(user_id, session_id, question, notices[0], "tailor"):
                    yield event
                return
    restoring = bool(previous_output and previous and intent and intent.edit == "restore")
    selection_edit = bool(previous and intent and intent.edit in ("fit", "remove", "restore"))
    target_pages = (intent.target_pages or (1 if intent.edit == "fit" else None)) if intent else None
    # A fresh build always fits one page by design and intentionally offers a little more than
    # fits; layout/trim notes are only worth showing when the user asked for the limit.
    page_limit_requested = target_pages is not None
    source_text = ""
    inventory = None
    if not selection_edit:
        try:
            source_text = await original_source_text(source_files)
            if not previous or editing:
                documents = await load_source_documents(source_files)
                # The uploaded resume is never silently dropped: what the layout parser can't
                # place (or a whole unreadable upload) is read by the verified extractor.
                base_resume, documents, base_notice = base_resume_material(imported, documents)
                if base_notice:
                    notices.append(base_notice)
                inventory = build_inventory(base_resume, documents)
        except (OSError, ParseError):
            log.exception("Could not load original evidence for verification")
            yield "error", {"message": "I couldn't verify the original uploads. Please upload your files again."}
            return
        if inventory is not None:
            # Notes the fast parser couldn't place (free-form write-ups) are read by the model,
            # copy-only and verified, so every uploaded project can compete for a place.
            yield "status", {"stage": "read_sources"}
            try:
                notices += await enrich_inventory(llm, inventory)
            except LLMQuotaError as exc:
                log.warning("AI quota used up: %s", exc.user_message)
                yield "error", {"message": prompts.quota_message(exc.user_message)}
                return
    role_path = bool(not selection_edit and not editing and inventory and inventory.entries)
    if editing:
        async with SessionLocal() as db:
            evidence = await retrieve(db, embedder, question, session_id=session_id, user_id=user_id, top_k=6)
    elif not selection_edit and not role_path:
        # Free-form fallback (no structured entries, or a rewrite of an existing version):
        # this is the only builder that reads retrieved chunks.
        async with SessionLocal() as db:
            evidence = await retrieve(
                db, embedder, jd[:1000], session_id=session_id, user_id=user_id,
                top_k=TAILOR_EVIDENCE_CHUNKS,
            )
    # Old retrieval chunks may contain lossy PDF text. Prefer the imported original.
    base_text = (json.dumps(imported.resume.model_dump(), ensure_ascii=False) if imported
                 else "\n\n".join(base_chunks)[:MAX_BASE_RESUME_CHARS]) or None

    # A model with a small context window (a local one) gets a prompt that fits it. Without this
    # it would silently ignore whatever doesn't fit, which is how it loses the job description.
    budget = getattr(llm, "input_char_budget", None)
    if budget and not editing:
        room = max(budget - TAILOR_PROMPT_OVERHEAD, 6_000)
        previous_chars = len(json.dumps(previous)) if previous else 0
        if previous and not selection_edit:
            base_text = None  # the previous version already carries the base resume's content
        elif base_text:
            base_text = base_text[: int(room * 0.45)]
        jd = jd[: int(room * 0.25)]
        evidence = fit_evidence(
            evidence, budget, TAILOR_PROMPT_OVERHEAD + len(jd) + len(base_text or "") + previous_chars
        )
    if not evidence and not selection_edit and not role_path and not editing and imported is None:
        async for event in canned_events(user_id, session_id, question, prompts.NO_EVIDENCE, "tailor"):
            yield event
        return
    if evidence:
        yield "sources", {
            "sources": [
                {"label": f"E{i}", "filename": e.filename, "section": e.section_name, "page": e.page_num}
                for i, e in enumerate(evidence, start=1)
            ]
        }

    yield "status", {"stage": "edit" if selection_edit or editing else "generate"}
    if not selection_edit:
        used_model.set(None)
    links = extract_links(base_tex)
    role_selection = None
    rewrite = None
    edited = None
    operated = None
    stated_saved = True
    page_limit = 1
    edit_template = base_tex
    measured = False  # did any candidate layout produce a readable PDF?

    async def measure(candidate: Resume) -> int | None:
        """Pages of a candidate layout, on the same template the saved version will use."""
        nonlocal edit_template, measured
        if compiler is None:
            return None
        try:
            pages = count_pages(await compiler.compile(render_tex(candidate, edit_template)))
            measured = measured or pages is not None
            return pages
        except CompileError:
            log.warning("A candidate layout did not compile", exc_info=True)
            chain = template_fallbacks(base_tex)
            position = chain.index(edit_template) if edit_template in chain else len(chain) - 1
            if position + 1 >= len(chain):
                return None
            edit_template = chain[position + 1]
            return await measure(candidate)

    try:
        if restructuring:
            current = Resume.model_validate(previous)
            said = [row["content"] for row in edit_history or [] if row["role"] == "user"][-2:]
            operated = await plan_operations(llm, current, inventory, question, [*said, question], complete_jd)
            resume = operated.resume
            if resume.model_dump() == previous:
                async for event in canned_events(user_id, session_id, question, unchanged_reply(operated), "tailor"):
                    yield event
                return
        elif editing:
            current = Resume.model_validate(previous)
            page_limit = count_pages(previous_output.pdf) or 1 if previous_output.pdf else 1
            edited = await plan_edit(llm, current, inventory, evidence, question, complete_jd, intent.goal)
            resume = edited.resume
            no_room = False
            # Extra content stays on the page it was on: the compact layout first, then fewer lines.
            if resume.model_dump() != previous and not target_pages and ((await measure(resume)) or 0) > page_limit:
                if current.layout.tall:  # they asked for a full page: refit the text to the new content
                    resume = await apply_layout(resume, "unchanged", True, measure, page_limit)
                elif not resume.layout.compact:
                    resume = resume.model_copy(update={"layout": Layout(compact=True)}, deep=True)
                if ((await measure(resume)) or 0) > page_limit:
                    resume = resume.model_copy(update={"layout": Layout(compact=True, tall=current.layout.tall)}, deep=True)
                # Their own original content is never trimmed: they asked for exactly that.
                while not edited.goal.as_uploaded and ((await measure(resume)) or 0) > page_limit:
                    fewer = without_last_addition(current, resume)
                    if fewer is None:
                        break
                    resume = fewer
                edited.summary = describe_changes(current, resume)
                no_room = not edited.summary
                if no_room:
                    resume = current
            if edited.fill_page or edited.text_size != "unchanged":
                resume = await apply_layout(resume, edited.text_size, edited.fill_page, measure, page_limit)
                if resume.layout != current.layout:
                    edited.summary.append("adjusted the text size and spacing")
            if resume.model_dump() == previous:
                pages = f"{page_limit} page{'s' if page_limit != 1 else ''}"
                if no_room:
                    answer = (f"There's no room for more on {pages}, even in the most compact layout, so nothing was changed. "
                              "Remove or shorten something first, or tell me to allow another page.")
                elif edited.goal.about == "layout" or edited.fill_page or edited.text_size != "unchanged":
                    answer = ("I couldn't measure the page because the PDF couldn't be built, so nothing was changed."
                              if not measured and (edited.fill_page or edited.text_size == "larger") else
                              "The text is already at the smallest readable size, so nothing was changed."
                              if edited.text_size == "smaller" and not edited.fill_page else
                              f"Larger text or spacing would push this version past {pages}, so nothing was changed. "
                              "Remove or shorten something first, or tell me to allow another page.")
                else:
                    answer = nothing_changed_reply(current, inventory, question, edited.goal, edited.reverted)
                async for event in canned_events(user_id, session_id, question, answer, "tailor"):
                    yield event
                return
        elif selection_edit:
            resume = apply_selection_edit(previous, intent)
        elif role_path:
            role_selection = await select_for_role(llm, inventory, complete_jd, question, target_pages=target_pages)
            target_pages = role_selection.plan.target_pages
            yield "sources", {"sources": used_sources(inventory, role_selection.plan, source_files)}
            yield "status", {"stage": "rewrite"}
            rewrite = await rewrite_bullets(llm, role_selection.resume, role_selection.plan.requirements)
            resume = rewrite.resume
            resume.emphasis = jd_skill_matches(inventory, complete_jd)
            ensure_listed(resume, inventory, resume.emphasis)
        else:
            resume = await generate_resume(
                llm, jd, evidence, question, links, base_text, None, target_pages, grounding_text=source_text
            )
    except EditError as exc:
        async for event in canned_events(user_id, session_id, question, str(exc), "clarify"):
            yield event
        return
    except StructuredOutputError as exc:
        log.warning("Resume edit could not be planned: %s", exc)
        yield "error", {"message": "I couldn't work out a reliable edit for that request. Nothing was changed. Please try again or rephrase it."}
        return
    except RolePlanError as exc:
        log.warning("Role-specific selection was not publishable: %s", exc)
        yield "error", {"message": str(exc)}
        return
    except LLMRefusedError:
        async for event in canned_events(user_id, session_id, question, prompts.MODEL_DECLINED, "refused"):
            yield event
        return
    except LLMQuotaError as exc:
        log.warning("AI quota used up: %s", exc.user_message)
        yield "error", {"message": prompts.quota_message(exc.user_message)}
        return
    except LLMBusyError as exc:
        log.warning("AI model unavailable: %s", exc)
        yield "error", {"message": exc.user_message or prompts.MODEL_BUSY}
        return
    except LLMError:
        log.exception("LLM call failed")
        yield "error", {"message": "The AI service had a problem. Please try again."}
        return
    except TailorError:
        log.warning("Model returned an unusable resume after the corrective retry")
        async for event in canned_events(user_id, session_id, question, prompts.TAILOR_BAD_OUTPUT, "tailor"):
            yield event
        return

    yield "status", {"stage": "verify"}
    # Blank lines between chunks: the fact check matches multi-word skills within one paragraph.
    # Selection-only edits cannot add facts. Preserve the existing version's content;
    # don't re-extract or restore source bullets that the user deliberately removed.
    # Source-ID selection already materializes exact, locally owned facts. A second
    # full-text rewrite/check would erase valid editorial choices or duplicate the base.
    checked = None if selection_edit or editing or role_selection else check_facts(resume, "\n\n".join([source_text, *links]))
    warnings = [*notices, *(role_selection.warnings if role_selection else []), *(list(checked.warnings) if checked else [])]
    if selection_edit and previous_output and not previous_output.resume:
        warnings.append(f"Recovered the saved resume content from version {previous_output.version}.")
    final = checked.resume if checked else resume
    if not selection_edit and not editing and not role_selection:
        # The free-form builder writes the whole resume; it must not lose the essentials.
        final = keep_essentials(final, imported.resume if imported else None)
    if not previous and not uploaded_restore:
        # The profile is the candidate's own statement of who they are: it fills the header and
        # education of every build, whether or not a resume was uploaded. Edits keep what the
        # version had (including details changed in chat); restores stay exactly as saved.
        final = polish(apply_profile(final, profile))
    elif missing_contact(final) and not restoring and not uploaded_restore:
        # The version was built before the profile was filled in: the next change completes it.
        final = apply_profile(final, profile)
    if not final.header.name.strip() and not selection_edit:
        warnings.append(
            "Your name and contact details are missing: no resume was uploaded to this session. Fill in your "
            "profile (or upload your resume) so your header and education are included." if base_file is None else
            f"Your name and contact details couldn't be read from {base_file.filename}. Fill in your profile, or "
            "make sure your name is the first line of the resume, followed by your contact line.")
    if operated and operated.stated:
        warnings.append("From the chat, not your files: " + "; ".join(fact.rstrip(". ") for fact in operated.stated[:6]) + ".")
    if incomplete_reason(final):
        async for event in canned_events(user_id, session_id, question, "The model returned an incomplete draft, so no new resume was saved. Your existing versions are unchanged.", "tailor"):
            yield event
        return
    before_fit = final.model_dump()
    template = base_tex  # the user's own LaTeX style, or None for the built-in one
    tex = previous_output.tex if restoring else render_tex(final, template)
    pdf: bytes | None = previous_output.pdf if restoring else imported.pdf if uploaded_restore else None
    if uploaded_restore:
        warnings.append("Restored the original uploaded resume. The PDF is an unchanged copy of your upload.")
    if uploaded_restore and pdf is not None:
        pass
    elif restoring and pdf is not None:
        warnings.append(f"Restored the complete saved resume from version {previous_output.version}.")
    elif compiler is None:
        warnings.append(
            "No PDF: this API copy has no LaTeX engine installed, so only the .tex was saved. "
            "Run the API in Docker to build PDFs: cd deploy, then "
            "docker compose --profile app up -d --build (and stop any other copy of the API)."
        )
    else:
        yield "status", {"stage": "compile"}
        try:
            pdf = await compiler.compile(tex)
        except CompileError:
            log.exception("LaTeX compile failed")
            # The template may be the problem: their own, then the default style, then built-in.
            for fallback in template_fallbacks(base_tex)[1:]:
                try:
                    template = fallback
                    tex = render_tex(final, template)
                    pdf = await compiler.compile(tex)
                    warnings.append("Your template failed to compile, so the default style was used." if base_tex
                                    else "The default style failed to compile, so a basic style was used.")
                    break
                except CompileError:
                    log.exception("LaTeX compile failed with a fallback template too")
            if pdf is None:
                warnings.append("The PDF could not be built. The .tex source was saved.")

    if editing and pdf is not None and not target_pages and (count_pages(pdf) or 0) > page_limit:
        warnings.append(f"This version now runs past {page_limit} page{'s' if page_limit != 1 else ''}. "
                        "Ask to make it fit if you need the shorter length.")

    # A requested page limit is checked on the real PDF, not trusted to the model: if the resume
    # is still too long, the least valuable content is removed one piece at a time and rebuilt.
    pages = count_pages(pdf) if pdf is not None and target_pages else None
    compact_layout = False
    if pages is not None and target_pages and pages > target_pages and compiler is not None:
        try:
            compact_tex = render_tex(final, template, compact=True)
            compact_pdf = await compiler.compile(compact_tex)
            compact_pages = count_pages(compact_pdf)
            if compact_pages is not None and compact_pages <= pages:
                tex, pdf, pages, compact_layout = compact_tex, compact_pdf, compact_pages, True
                final.layout = Layout(compact=True)
                if page_limit_requested:
                    warnings.append("Used compact spacing and 10pt body text for the page limit.")
            if compact_layout and pages is not None and pages > target_pages:
                # Templates keep a deep bottom margin. Using it costs the candidate nothing;
                # the alternative is dropping one or two more of their bullets.
                tall = final.model_copy(update={"layout": Layout(compact=True, tall=True)}, deep=True)
                tall_tex = render_tex(tall, template)
                tall_pdf = await compiler.compile(tall_tex)
                if (tall_pages := count_pages(tall_pdf)) is not None:
                    final, tex, pdf, pages = tall, tall_tex, tall_pdf, tall_pages
        except CompileError:
            log.warning("Compact layout compilation failed; retaining the original layout")
    if target_pages and pages is None:
        if compiler is not None and page_limit_requested:
            yield "error", {"message": "I couldn't build and measure a PDF for the requested page limit. "
                                      "Your previous version is unchanged. Please check the PDF compiler and try again."}
            return
        # No LaTeX engine (or a build's own one-page default that couldn't be measured): the .tex
        # is still saved, with the warning already added above, rather than losing the whole build.
        if page_limit_requested:
            warnings.append("The page count couldn't be checked because no PDF was built.")
    if pages is not None and compiler is not None and target_pages:
        removed: list[str] = []
        if pages > target_pages:
            yield "status", {"stage": "fit"}
        while pages is not None and pages > target_pages and len(removed) < MAX_TRIM_STEPS:
            step = trim_to_limit_step(final)
            if step is None:
                break
            candidate, what = step
            try:
                candidate_tex = render_tex(candidate, template, compact=compact_layout)
                candidate_pdf = await compiler.compile(candidate_tex)
            except CompileError:
                log.exception("LaTeX compile failed while fitting to the page limit")
                break
            final, tex, pdf = candidate, candidate_tex, candidate_pdf
            pages = count_pages(pdf)
            if pages is None:
                yield "error", {"message": "I couldn't measure the revised PDF. Your previous version is unchanged."}
                return
            removed.append(what)
        if removed and page_limit_requested:
            shown = ", ".join(removed[:3]) + (" and more" if len(removed) > 3 else "")
            warnings.append(
                f"Trimmed to fit {target_pages} page{'s' if target_pages != 1 else ''}: "
                f"removed {len(removed)} {'piece' if len(removed) == 1 else 'pieces'} of "
                f"content ({shown})."
            )
        if pages is not None and pages > target_pages:
            yield "error", {"message": f"I couldn't fit this template within {target_pages} page(s). "
                                      "Your previous version is unchanged. Try the default template or remove a section."}
            return

    if role_selection and not page_limit_requested and pages == target_pages == 1 and compiler is not None \
            and (page_fill(pdf) or 1.0) < SPARSE_PAGE:
        # Everything relevant is on the page and some of it is still blank: slightly larger
        # text and looser spacing read better than a gap, up to a size that isn't conspicuous.
        edit_template = template
        looser = await relax_layout(final, measure)
        if looser.layout != final.layout:
            try:
                looser_tex = render_tex(looser, template)
                looser_pdf = await compiler.compile(looser_tex)
                if count_pages(looser_pdf) == 1:
                    final, tex, pdf = looser, looser_tex, looser_pdf
            except CompileError:
                log.warning("Looser layout did not compile; keeping the normal one")

    if selection_edit and previous_output and not restoring and previous_output.pdf is not None and final.model_dump() == previous and tex == previous_output.tex:
        answer = " ".join(notices + [(f"Version {previous_output.version} already fits that length. No new version was needed. "
                                      "To change its content, text size or spacing, tell me what you want different.")])
        async for event in canned_events(user_id, session_id, question, answer, "tailor"):
            yield event
        return
    if target_pages:
        try:
            assert_fit_preserves_entries(before_fit, final)
        except EditError as exc:
            yield "error", {"message": str(exc)}
            return
    if not restoring and not uploaded_restore:
        warnings += await asyncio.to_thread(review, final, pdf)
    async with SessionLocal() as db:
        # Serialize version allocation for this session across processes, after model work.
        owner = await db.scalar(select(ResumeSession.id).where(
            ResumeSession.id == session_id, ResumeSession.user_id == user_id,
        ).with_for_update())
        if owner is None:
            yield "error", {"message": "Session not found."}
            return
        last = await db.scalar(
            select(func.max(Output.version)).where(
                Output.session_id == session_id, Output.user_id == user_id
            )
        )
        logging.getLogger("uvicorn.error").info("resume_saved session=%s parent_version=%s operation=%s version=%s counts=%s",
                                              session_id, previous_output.version if previous_output else None,
                                              intent.edit if intent else "create", (last or 0) + 1,
                                              {key: len(getattr(final, key)) for key in ("experience", "projects", "education", "skills", "achievements")})
        output = Output(
            session_id=session_id, user_id=user_id, version=(last or 0) + 1,
            tex=tex, pdf=pdf, warnings=warnings, resume=final.model_dump(),
        )
        db.add(output)
        await db.commit()
        output_id, version = output.id, output.version

    if operated and operated.stated:
        stated_saved = await chat_facts.record_stated(user_id, session_id, operated.stated)
    # The full list of notes lives in the resume panel (in a compact bar), not in the chat.
    answer = (f"Restored your original uploaded resume as version {version}." if uploaded_restore else
              f"Restored the complete resume from version {previous_output.version} as version {version}."
              if restoring else f"Your tailored resume (version {version}) is ready.")
    if (missing := missing_contact(final)) and not uploaded_restore and not restoring and not edited and not operated:
        answer = (f"I built version {version}, but don't send it yet: it has no {' or '.join(missing)}. "
                  "Fill in your profile, then ask me to build it again.")
    if edited:
        answer = f"Version {version} is ready: " + "; ".join(edited.summary or ["updated as you asked"]) + "."
        if edited.reverted:
            answer += (f" Kept the original wording of {edited.reverted} line{'s' if edited.reverted != 1 else ''} "
                       "because the new wording added details not in your files.")
        if edited.goal.claim:
            answer += " I only used what your files say; anything else you mentioned needs a document that shows it."
        reached = page_fill(pdf) if edited.fill_page else None
        if reached is not None and reached < 0.9:
            answer += (f" The text is as large as it should go, and about {round((1 - reached) * 100)}% of the page is "
                       "still free. Adding more of your documented content would fill it.")
    if role_selection:
        available_projects = sum(entry.section == "projects" for entry in inventory.entries)
        if available_projects:
            answer += f" Selected {len(final.projects)} of {available_projects} documented projects for this role."
        if final.emphasis:
            shown = ", ".join(final.emphasis[:6]) + (" and more" if len(final.emphasis) > 6 else "")
            answer += f" Highlighted the skills this job asks for: {shown}."
    if operated:
        answer = f"Version {version} is ready: " + "; ".join(operated.applied) + "."
        if operated.rejected:
            answer += " Not changed: " + "; ".join(operated.rejected[:4]) + "."
        if operated.stated:
            them = "it" if len(operated.stated) == 1 else "them"
            answer += (" Taken from what you told me, not from your files: "
                       + "; ".join(fact.rstrip(". ") for fact in operated.stated[:4])
                       + (f". I saved {them} to {chat_facts.FILENAME} in your files, where you can check or delete {them}."
                          if stated_saved else ". I couldn't save this to your files, so a new build won't include it."))
    if rewrite and rewrite.reworded:
        answer += (f" Reworded {rewrite.reworded} bullet{'s' if rewrite.reworded != 1 else ''} to lead with "
                   "what this job needs")
        answer += (f"; kept {len(rewrite.rejected)} in your original wording because the rewrite "
                   "changed what they say." if rewrite.rejected else ".")
    elif rewrite and rewrite.failed:
        answer += (" The AI model couldn't reword your bullets for this job just now, so they are in your original "
                   "wording. Ask me to build it again in a few minutes.")
    if pdf is None:
        answer += " The PDF isn't available, but the LaTeX source is saved."
    if warnings:
        count = len(warnings)
        answer += f" {count} {'item needs' if count == 1 else 'items need'} review: see the bar above the preview."
    message_id = await save_exchange(user_id, session_id, question, answer, "tailor")
    if label := used_model.get():  # which model actually built it (API or local)
        yield "model", {"label": label}
    yield "output", {
        "output_id": str(output_id), "version": version,
        "has_pdf": pdf is not None, "warnings": warnings,
    }
    yield "token", {"text": answer}
    yield "done", {"message_id": str(message_id), "task_type": "tailor"}

