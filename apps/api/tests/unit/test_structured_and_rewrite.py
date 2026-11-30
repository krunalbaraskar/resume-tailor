"""Structured calls, bullet rewriting, source extraction and JD skill emphasis."""

import json

import pytest
from pydantic import BaseModel

from resumepilot_api.domain.latex_render import render_body
from resumepilot_api.domain.resume import Experience, Project, Resume, SkillGroup
from resumepilot_api.ports.llm import LLMError
from resumepilot_api.services.bullet_rewrite import rewrite_bullets
from resumepilot_api.services.source_extraction import claimable_text, enrich_inventory
from resumepilot_api.services.structured import (
    ContextTooLarge,
    StructuredOutputError,
    extract_json,
    structured_call,
)
from resumepilot_api.services.tailoring_inventory import SourceDocument, build_inventory


class Replies:
    def __init__(self, *replies, **attrs):
        self.replies, self.seen = list(replies), []
        for key, value in attrs.items():
            setattr(self, key, value)

    async def complete(self, *, system, messages, max_tokens, effort="low", **extra):
        self.seen.append((json.loads(messages[-1]["content"]), extra))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


class Pick(BaseModel):
    choice: int


# --- structured_call ------------------------------------------------------------------------


def test_json_is_found_inside_fences_and_chatter():
    assert extract_json('```json\n{"choice": 1}\n```') == {"choice": 1}
    assert extract_json('Sure! {"choice": 2} hope that helps') == {"choice": 2}


async def test_a_schema_capable_model_gets_the_schema_and_one_corrective_retry():
    llm = Replies('{"choice": "x"}', '{"choice": 3}', supports_json_schema=True)
    result = await structured_call(llm, system="s", payload={"q": 1}, model=Pick, max_tokens=10)
    assert result.choice == 3
    assert "json_schema" in llm.seen[0][1] and "correction" in llm.seen[1][0]


async def test_semantic_checks_drive_the_retry_and_then_fail_loudly():
    def check(p):
        if p.choice > 5:
            raise ValueError("choice must be at most 5")

    llm = Replies('{"choice": 9}', '{"choice": 9}', supports_json=True)
    with pytest.raises(StructuredOutputError):
        await structured_call(llm, system="s", payload={}, model=Pick, max_tokens=10, check=check)
    assert "at most 5" in llm.seen[1][0]["correction"] and llm.seen[0][1] == {"json_mode": True}


async def test_a_prompt_too_big_for_the_window_is_refused_before_calling():
    llm = Replies(input_char_budget=100)
    with pytest.raises(ContextTooLarge):
        await structured_call(llm, system="s" * 200, payload={}, model=Pick, max_tokens=10)
    assert llm.seen == []


# --- bullet rewriting -------------------------------------------------------------------------


def resume():
    return Resume(experience=[Experience(company="Acme", title="Intern", bullets=[
        "Wrote unit tests for the billing service and cut flaky failures by 30%",
        "Built a Flask REST API backed by PostgreSQL"])])


async def test_verified_rewrites_are_applied_and_unverified_ones_revert():
    llm = Replies({"bullets": [
        {"id": "X1.1", "text": "Cut flaky failures by 30% by writing unit tests for the billing service"},
        {"id": "X1.2", "text": "Architected a Flask REST API on Kubernetes backed by PostgreSQL"},
    ]})
    report = await rewrite_bullets(llm, resume(), ["Write tests"])
    assert report.resume.experience[0].bullets == [
        "Cut flaky failures by 30% by writing unit tests for the billing service",
        "Built a Flask REST API backed by PostgreSQL"]
    assert report.reworded == 1 and len(report.rejected) == 1


async def test_a_failed_rewrite_call_keeps_the_selected_originals():
    report = await rewrite_bullets(Replies(LLMError("down")), resume(), ["x"])
    assert report.resume == resume() and report.kept_original == 2


# --- extraction of free-form notes --------------------------------------------------------------

NOTES = """# Amazon ML Challenge 2026: Entity Resolution
## Stack
Python, LightGBM, FAISS
## Resume bullets
- Built an 8-stage entity-resolution pipeline with FAISS candidate search and LightGBM ranking.
- Raised F1 from 0.61 to 0.83 across 3 days of iteration.
## Do not claim
- Deployed the model to production on AWS.
"""


def test_do_not_claim_sections_are_removed_before_validation():
    text = claimable_text(NOTES)
    assert "AWS" not in text and "FAISS candidate search" in text


async def test_unparsed_notes_become_a_verified_project():
    inv = build_inventory(None, [SourceDocument("n1", "amazon.md", NOTES)])
    assert inv.entries == []  # the fast parser can't place a document with no "Project:" line
    llm = Replies({"entries": [{
        "section": "projects", "name": "Amazon ML Challenge 2026", "tech": ["Python", "FAISS", "Rust"],
        "bullets": ["Built an 8-stage entity-resolution pipeline with FAISS candidate search and LightGBM ranking.",
                    "Raised F1 from 0.61 to 0.83 across 3 days of iteration.",
                    "Deployed the model to production on AWS."]}]})
    await enrich_inventory(llm, inv)
    [entry] = inv.entries
    assert entry.data.name == "Amazon ML Challenge 2026" and entry.data.tech == ["Python", "FAISS"]
    assert [f.text for f in entry.bullets][-1] == "Raised F1 from 0.61 to 0.83 across 3 days of iteration."
    assert all("AWS" not in f.text for f in entry.bullets)


# --- JD skill emphasis in the PDF -------------------------------------------------------------


def test_jd_skills_are_listed_first_and_bold_without_breaking_escaping():
    r = Resume(projects=[Project(name="P", bullets=["Built a C++ & Python_3 tool with Python"])],
               skills=[SkillGroup(label="Languages", items=["Java", "C++", "Python"])],
               emphasis=["Python", "C++"])
    body = render_body(r)
    assert r"\textbf{Languages:} \textbf{C++}, \textbf{Python}, Java" in body
    assert r"Built a \textbf{C++} \& Python\_3 tool with \textbf{Python}" in body


def test_a_long_project_stack_is_cut_to_one_heading_line_with_jd_skills_first():
    stack = ["Python", "FastAPI", "LangGraph", "PostgreSQL", "pgvector", "Pydantic", "Gemini API", "Ollama",
             "Next.js", "React", "TypeScript", "Docker", "GitHub Actions", "LaTeX"]
    r = Resume(projects=[Project(name="Resume Tailor", tech=stack, bullets=["Built it"])], emphasis=["Docker"])
    heading = next(line for line in render_body(r).splitlines() if "Resume Tailor" in line)
    shown = heading.split(r"\emph{")[1].split("}")[0]
    assert shown.startswith("Docker, Python") and "LaTeX" not in shown and len(shown) < 95


def test_skill_groups_with_the_same_label_print_as_one_line():
    from resumepilot_api.services.role_tailoring import RolePlan, compose_resume
    from resumepilot_api.services.tailoring_inventory import TailoringInventory

    inv = TailoringInventory(header=Resume().header, education=[], entries=[], achievements=[], documents=[],
                             skills=[SkillGroup(label="Additional technologies", items=["FastAPI"]),
                                     SkillGroup(label="Additional technologies", items=["Ollama"])])
    plan = RolePlan(requirements=["x"], skill_ids=["S1.I1", "S2.I1"])
    # The internal catch-all label prints as a normal resume label.
    assert [(g.label, g.items) for g in compose_resume(plan, inv).skills] == [("Technologies", ["FastAPI", "Ollama"])]


def test_model_chosen_skill_labels_group_the_skills_line_but_never_add_skills():
    from resumepilot_api.services.role_tailoring import RolePlan, compose_resume
    from resumepilot_api.services.tailoring_inventory import TailoringInventory

    inv = TailoringInventory(header=Resume().header, education=[], entries=[], achievements=[], documents=[],
                             skills=[SkillGroup(label="Languages", items=["Python", "TypeScript"]),
                                     SkillGroup(label="Additional technologies", items=["React", "Jest"])])
    plan = RolePlan(requirements=["x"], skill_ids=["S2.I1", "S1.I2", "S2.I2", "S1.I1"],
                    skill_labels={"S2.I1": "Frontend", "S1.I2": "Frontend", "S2.I2": "Testing & Tools"})
    assert [(g.label, g.items) for g in compose_resume(plan, inv).skills] == [
        ("Frontend", ["React", "TypeScript"]), ("Testing & Tools", ["Jest"]), ("Languages", ["Python"])]


def test_a_jd_skill_the_candidate_documents_is_always_listed():
    from resumepilot_api.services.answering import ensure_listed
    from resumepilot_api.services.tailoring_inventory import TailoringInventory

    inv = TailoringInventory(header=Resume().header, education=[], entries=[], achievements=[], documents=[],
                             skills=[SkillGroup(label="Languages", items=["Python", "SQL"])])
    resume = Resume(skills=[SkillGroup(label="Languages", items=["Python"])])
    ensure_listed(resume, inv, ["Python", "SQL"])
    assert [(g.label, g.items) for g in resume.skills] == [("Languages", ["SQL", "Python"])]
