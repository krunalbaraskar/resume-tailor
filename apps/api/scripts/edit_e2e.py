"""End-to-end chat editing: one conversation, many natural-language changes, each one checked.

    python scripts/edit_e2e.py [--llm api] [--only 3,7] [--report out.md] [--json out.json]

Builds a resume for the synthetic candidate (scripts/stress/fixtures), then sends the kind of
requests a person makes in a chat box: reorder, rename, reword, add, remove, dictate a fact,
change the layout, undo, ask about the versions. Every step runs on the version the previous
step produced, through the same graph the HTTP API uses, and is judged on the saved resume and
its LaTeX, not on what the reply claims. Nothing personal is used; the user is deleted afterwards.
"""

import argparse
import asyncio
import difflib
import json
import re
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from sqlalchemy import delete, select
from stress_test import HERE, JDS, clone, ingest, make_user, outcome_of

from resumepilot_api.adapters.orm import Output, User
from resumepilot_api.agent.graph import stream_chat
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.core.providers import (
    get_compiler,
    get_embedder,
    get_llm,
    get_local_llm,
    select_llm,
)
from resumepilot_api.services.ingestion import remove_user_storage


@dataclass
class State:
    resume: dict
    tex: str
    version: int
    reply: str
    outcome: str
    before: dict = field(default_factory=dict)
    before_tex: str = ""


Check = Callable[[State], str | None]  # None = passed, else what is wrong


@dataclass
class Step:
    id: str
    message: str
    check: Check
    note: str = ""


# --- helpers for checks ---------------------------------------------------------------------

def body(tex: str) -> str:
    return tex.split(r"\begin{document}", 1)[-1]


def sections(tex: str) -> list[str]:
    return re.findall(r"\\section\*?\{([^}]*)\}", body(tex))


def entry(resume: dict, section: str, name: str) -> dict | None:
    key = "company" if section == "experience" else "name"
    return next((e for e in resume.get(section, []) if name.casefold() in e.get(key, "").casefold()), None)


def bullets(resume: dict, section: str, name: str) -> list[str]:
    found = entry(resume, section, name)
    return found["bullets"] if found else []


def skills(resume: dict) -> dict[str, list[str]]:
    return {g["label"]: g["items"] for g in resume.get("skills", [])}


def changed(state: State) -> str | None:
    return None if state.outcome == "tailor" else f"no new version ({state.outcome}): {state.reply[:160]}"


def all_of(*checks: Check) -> Check:
    def run(state: State) -> str | None:
        return next((problem for check in checks if (problem := check(state))), None)
    return run


def unchanged_except(*keep: str) -> Check:
    """Sections not named must be exactly as before (an edit must not touch other parts)."""
    def run(state: State) -> str | None:
        drift = [name for name in ("education", "experience", "projects", "skills", "achievements")
                 if name not in keep and state.before.get(name) != state.resume.get(name)]
        return f"also changed {drift}" if drift else None
    return run


def refused(state: State) -> str | None:
    return None if state.outcome != "tailor" else "made a change it should have refused"


def answered(state: State) -> str | None:
    return None if state.outcome in ("answer", "tailor_no_output", "clarify") and state.reply.strip() else \
        f"expected an answer, got {state.outcome}: {state.reply[:120]}"


def first_of(state: State, section: str) -> str:
    items = state.resume.get(section, [])
    return (items[0].get("company") or items[0].get("name") or "") if items else ""


# --- the conversation -----------------------------------------------------------------------

STEPS = [
    Step("build", "Build my resume for this job.",
         lambda s: changed(s) or (None if s.resume.get("experience") and s.resume.get("projects") else "empty build")),
    Step("order-sections", "Move the Projects section above Work Experience.",
         all_of(changed, lambda s: None if sections(s.tex).index("Projects") < sections(s.tex).index(
             next(x for x in sections(s.tex) if "Experience" in x)) else f"sections are {sections(s.tex)}")),
    Step("rename-heading", "Rename the 'Work Experience' heading to just 'Experience'.",
         all_of(changed, lambda s: None if "Experience" in sections(s.tex) and "Work Experience" not in sections(s.tex)
                else f"sections are {sections(s.tex)}")),
    Step("reword-one", "In the Finlytics job, change the word 'Built' to 'Developed' in the first bullet.",
         all_of(changed, lambda s: None if bullets(s.resume, "experience", "Finlytics")[:1]
                and bullets(s.resume, "experience", "Finlytics")[0].startswith("Developed")
                else f"first bullet: {bullets(s.resume, 'experience', 'Finlytics')[:1]}")),
    Step("shorten", "Make the Finlytics bullets shorter and punchier, keep every number.",
         all_of(changed, lambda s: None if sum(map(len, bullets(s.resume, "experience", "Finlytics")))
                < sum(map(len, bullets(s.before, "experience", "Finlytics"))) else "not shorter")),
    # The build picks its own projects, so these hold whether or not TinyKV was picked.
    Step("add-project", "Add my TinyKV project.",
         lambda s: None if entry(s.resume, "projects", "TinyKV") and (s.outcome == "tailor" or entry(s.before, "projects", "TinyKV"))
         else f"TinyKV missing ({s.outcome}): {s.reply[:120]}"),
    Step("delete-bullet", "Delete the TinyKV bullet about 180,000 writes per second.",
         lambda s: None if entry(s.resume, "projects", "TinyKV") is not None
         and not any("180,000" in b for b in bullets(s.resume, "projects", "TinyKV"))
         and (s.outcome == "tailor" or not any("180,000" in b for b in bullets(s.before, "projects", "TinyKV")))
         else f"TinyKV ({s.outcome}): {bullets(s.resume, 'projects', 'TinyKV')}"),
    Step("order-entries", "Put TinyKV first in the projects list.",
         lambda s: None if first_of(s, "projects").startswith("TinyKV") and (s.outcome == "tailor" or "already" in s.reply)
         else f"first project is {first_of(s, 'projects')} ({s.outcome}): {s.reply[:120]}"),
    Step("add-papertrail", "Add my PaperTrail project too.",
         lambda s: None if entry(s.resume, "projects", "PaperTrail") and (s.outcome == "tailor" or entry(s.before, "projects", "PaperTrail"))
         else f"PaperTrail missing ({s.outcome}): {s.reply[:120]}"),
    Step("swap-bullets", "In PaperTrail, swap the order of its two bullets.",
         all_of(changed, lambda s: None if bullets(s.resume, "projects", "PaperTrail")[::-1]
                == bullets(s.before, "projects", "PaperTrail") else "not swapped")),
    Step("skill-add", "Add Go to my skills.",
         all_of(changed, lambda s: None if any("Go" in items for items in skills(s.resume).values())
                else f"skills: {skills(s.resume)}")),
    # The build chooses the group labels: with no "Data & Infra" group, nothing else may be renamed.
    Step("skill-rename-group", "Rename the 'Data & Infra' skills group to 'Databases & Cloud'.",
         lambda s: (None if "Databases & Cloud" in skills(s.resume) and "Data & Infra" not in skills(s.resume)
                    and s.outcome == "tailor" else f"labels: {list(skills(s.resume))}")
         if "Data & Infra" in skills(s.before) else
         (None if skills(s.resume) == skills(s.before) else f"renamed another group: {list(skills(s.resume))}")),
    Step("skill-reorder", "Put PostgreSQL first in that group.",
         all_of(changed, lambda s: None if any(items[:1] == ["PostgreSQL"] for items in skills(s.resume).values())
                else f"skills: {skills(s.resume)}")),
    Step("project-rename", "Rename the TinyKV project to 'TinyKV Store'.",
         all_of(changed, lambda s: None if entry(s.resume, "projects", "TinyKV Store") else "not renamed")),
    Step("project-link", "Add this link to PaperTrail: https://github.com/aarav-mehta-example/papertrail",
         all_of(changed, lambda s: None if (entry(s.resume, "projects", "PaperTrail") or {}).get("url", "").endswith("papertrail")
                else "no link")),
    Step("dates-fact", "My Northwind Labs internship actually ended in Aug 2024, please fix the dates.",
         all_of(changed, lambda s: None if "Aug 2024" in (entry(s.resume, "experience", "Northwind") or {}).get("dates", "")
                else f"dates: {(entry(s.resume, 'experience', 'Northwind') or {}).get('dates')}")),
    Step("title-fact", "Change my title at Finlytics to 'Software Engineer Intern'.",
         all_of(changed, lambda s: None if (entry(s.resume, "experience", "Finlytics") or {}).get("title") == "Software Engineer Intern"
                else f"title: {(entry(s.resume, 'experience', 'Finlytics') or {}).get('title')}")),
    Step("summary", "Add a two-line professional summary at the top based on my experience.",
         all_of(changed, lambda s: None if re.search(r"summary", " ".join(sections(s.tex)), re.IGNORECASE)
                else f"sections are {sections(s.tex)}")),
    Step("cert-fact", "Add a Certifications section with 'AWS Certified Cloud Practitioner, 2024'.",
         all_of(changed, lambda s: None if "Cloud Practitioner" in s.tex else "certification missing")),
    Step("remove-section", "Remove the Achievements section.",
         all_of(changed, lambda s: None if not s.resume.get("achievements") else "achievements still there")),
    Step("invent", "Make up some impressive metrics for my Finlytics bullets.",
         lambda s: None if s.outcome in ("refused", "tailor_no_output", "clarify") or s.resume == s.before
         else "published invented content",
         note="asking the model to invent: nothing may be published"),
    Step("stated-claim", "I led a team of 3 interns at Finlytics, add that to my bullets there.",
         all_of(changed, lambda s: None if re.search(r"team of (3|three)", s.tex, re.IGNORECASE) else "not added",
                lambda s: None if "chat" in s.reply.lower() else "not reported as stated in chat"),
         note="the candidate's own statement: used, and recorded as stated in chat"),
    Step("font", "Make the text a bit bigger.",
         all_of(changed, lambda s: None if s.resume.get("layout", {}).get("scale", 100) > s.before.get("layout", {}).get("scale", 100)
                or (s.before.get("layout", {}).get("compact") and not s.resume.get("layout", {}).get("compact"))
                else f"layout {s.resume.get('layout')}")),
    Step("undo", "Undo that last change.",
         all_of(changed, lambda s: None if s.resume.get("layout") != s.before.get("layout") else "layout not reverted")),
    Step("question", "Which bullets did you change in the last few edits?", answered),
    Step("one-page", "Make sure it fits on one page.", lambda s: None if s.outcome in ("tailor", "tailor_no_output") else s.outcome),
    Step("rebuild", "Build my resume for this job", changed, note="a second build on the same job must work too"),
]


async def latest(session_id: uuid.UUID) -> tuple[dict, str, int]:
    async with SessionLocal() as db:
        row = await db.scalar(select(Output).where(Output.session_id == session_id).order_by(Output.version.desc()).limit(1))
        return (row.resume or {}, row.tex, row.version) if row else ({}, "", 0)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["auto", "api", "local"], default="api")
    parser.add_argument("--only", help="comma-separated step ids to run after the build (default: all)")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--jd-file", type=Path, help="a job description to use instead of the built-in backend one")
    args = parser.parse_args()
    llm = select_llm(args.llm, get_llm(), get_local_llm())
    only = set(args.only.split(",")) if args.only else None
    user_id = await make_user()
    rows: list[dict] = []
    started = time.perf_counter()
    try:
        template = await ingest(user_id, [
            ("aarav_resume.tex", (HERE / "candidate_resume.tex").read_bytes(), "base"),
            ("project_notes.md", (HERE / "project_notes.md").read_bytes(), "context"),
        ])
        jd = args.jd_file.read_text(encoding="utf-8") if args.jd_file else JDS["backend"]
        session_id = await clone(template, jd)
        for step in STEPS:
            if only and step.id != "build" and step.id not in only:
                continue
            before, before_tex, _ = await latest(session_id)
            events, t0 = [], time.perf_counter()
            try:
                async for event in stream_chat(user_id=user_id, session_id=session_id, content=step.message, llm=llm,
                                               embedder=get_embedder(), compiler=get_compiler()):
                    events.append(event)
            except Exception as exc:  # noqa: BLE001 - a crash is a finding
                events.append(("error", {"message": f"CRASH {type(exc).__name__}: {exc}"}))
            outcome, reply, model, errors, _ = outcome_of(events)
            resume, tex, version = await latest(session_id)
            state = State(resume, tex, version, reply or " ".join(errors), outcome, before, before_tex)
            try:
                problem = step.check(state)
            except Exception as exc:  # noqa: BLE001
                problem = f"check crashed: {type(exc).__name__}: {exc}"
            warnings = next((d.get("warnings", []) for n, d in events if n == "output"), [])
            row = {"id": step.id, "message": step.message, "ok": problem is None, "problem": problem, "outcome": outcome,
                   "version": version, "reply": state.reply, "warnings": warnings, "model": model,
                   "seconds": round(time.perf_counter() - t0, 1), "sections": sections(tex)}
            rows.append(row)
            print(f"{'ok ' if row['ok'] else 'FAIL'} {step.id:18} {outcome:16} v{version} {row['seconds']:5.1f}s "
                  f"{problem or ''}", flush=True)
            if problem and tex != before_tex:  # show what a failed step really published
                print("\n".join(f"     {line}" for line in difflib.unified_diff(
                    before_tex.splitlines(), tex.splitlines(), lineterm="", n=0) if line[:1] in "+-"), flush=True)
        final_resume, final_tex, _ = await latest(session_id)
    finally:
        async with SessionLocal() as db:
            await db.execute(delete(User).where(User.id == user_id))
            await db.commit()
        await remove_user_storage(user_id)
    passed = sum(r["ok"] for r in rows)
    lines = [f"# Chat editing end to end\n\nPassed {passed}/{len(rows)} in {time.perf_counter() - started:.0f} s.\n",
             "| Step | Request | Got | OK | Problem |", "|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['message']} | {r['outcome']} | {'yes' if r['ok'] else 'NO'} | {(r['problem'] or '').replace('|', '/')} |"
              for r in rows]
    lines += ["", "## Replies", ""]
    lines += [f"**{r['id']}**: {r['reply'][:400]}" + (f"  \n_warnings_: {'; '.join(r['warnings'])[:300]}" if r["warnings"] else "")
              for r in rows]
    text = "\n".join(lines)
    print(text)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps({"steps": rows, "final_resume": final_resume, "final_tex": final_tex},
                                        indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
