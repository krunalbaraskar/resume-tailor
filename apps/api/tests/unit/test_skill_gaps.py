"""Skill-gap analysis: requirement selection, assessment validation, repair and rendering."""

import json

import pytest

from resumepilot_api.agent import prompts
from resumepilot_api.domain.resume import Experience, Project, Resume, SkillGroup
from resumepilot_api.services.skill_gaps import (
    GapAssessment,
    GapComparison,
    GapError,
    GapFact,
    Requirement,
    build_facts,
    compare_requirements,
    render,
    repair,
)
from resumepilot_api.services.tailoring_inventory import SourceDocument, build_inventory

JD = """Responsibilities
Build REST APIs in Python or Java.
Work with relational databases and SQL.
Write unit and integration tests.
Learn monitoring and alerting with tools such as Datadog.
"""


def inventory():
    base = Resume(
        experience=[Experience(company="Acme", title="Intern", dates="2025",
                               bullets=["Built a Flask REST API in Python and wrote unit tests."])],
        projects=[Project(name="Ledger", tech=["PostgreSQL"], bullets=["Designed a PostgreSQL schema for 2 million rows."])],
        skills=[SkillGroup(label="Languages", items=["Python", "SQL"])],
    )
    return build_inventory(base, [SourceDocument("s1", "resume.tex", "", "base")])


class Model:
    """Scripted requirement selection + assessment, recording calls."""

    def __init__(self, assess=None, select=None):
        self.assess_reply, self.select_reply, self.calls = assess, select, []

    async def complete(self, *, system, messages, **kwargs):
        payload = json.loads(messages[-1]["content"])
        self.calls.append((system, payload))
        if system == prompts.GAP_REQUIREMENTS_SYSTEM:
            return json.dumps(self.select_reply or {"requirements": [
                {"id": s["id"], "label": " ".join(s["text"].split()[:4]), "importance": "learn" if "Learn" in s["text"] else "must"}
                for s in payload["statements"]]})
        facts = {f["text"]: f["id"] for f in payload["facts"]}

        def fact(word):
            return next(i for t, i in facts.items() if word in t)

        rows = []
        for r in payload["requirements"]:
            text = r["text"]
            if "REST" in text:
                rows.append({"requirement_id": r["id"], "evidence_ids": [fact("Flask")], "status": "documented"})
            elif "SQL" in text:
                rows.append({"requirement_id": r["id"], "evidence_ids": [fact("PostgreSQL schema")], "status": "documented"})
            elif "tests" in text:
                rows.append({"requirement_id": r["id"], "evidence_ids": [fact("unit tests")], "status": "partial",
                             "missing": ["integration tests"], "advice": "Add integration tests to the Flask REST API."})
            else:
                rows.append({"requirement_id": r["id"], "evidence_ids": [], "status": "not_documented",
                             "missing": ["Datadog"], "advice": "Set up Kubernetes dashboards."})
        return json.dumps(self.assess_reply if self.assess_reply is not None else {"assessments": rows})


async def test_two_calls_cover_every_requirement_and_quote_the_files():
    llm = Model()
    result = await compare_requirements(llm, inventory(), JD, "What am I missing?")
    assert result.model_calls == 2 and [s for s, _ in llm.calls] == [prompts.GAP_REQUIREMENTS_SYSTEM, prompts.GAP_ASSESS_SYSTEM]
    assert "2 are documented in your files, 1 partly, 1 not shown" in result.answer
    assert "Designed a PostgreSQL schema for 2 million rows" in result.answer  # evidence text comes from the files
    assert "Not shown: integration tests." in result.answer
    assert "doesn't" not in result.answer.lower() or "not that you lack" in result.answer


async def test_advice_naming_a_technology_from_neither_jd_nor_files_is_dropped():
    result = await compare_requirements(Model(), inventory(), JD, "gaps?")
    assert "Kubernetes" not in result.answer  # the scripted advice invented it
    assert "Add integration tests to the Flask REST API." in result.answer


@pytest.mark.parametrize("reply", [
    {"assessments": []},                                                          # nothing assessed
    {"assessments": [{"requirement_id": "J2", "evidence_ids": ["F999"], "status": "documented"}]},  # invented id
])
async def test_an_invalid_assessment_fails_explicitly(reply):
    with pytest.raises(GapError):
        await compare_requirements(Model(assess=reply), inventory(), JD, "gaps?")


def test_repair_never_upgrades_and_keeps_statuses_consistent():
    reqs = [Requirement("J1", "Write unit and integration tests.", "Tests", "must"),
            Requirement("J2", "Use Kafka.", "Kafka", "must")]
    facts = {"F1": GapFact("F1", "Wrote unit tests.", "s1", "experience")}
    rows = repair(GapComparison(assessments=[
        GapAssessment(requirement_id="J1", evidence_ids=["F1"], status="documented", missing=["integration tests"]),
        GapAssessment(requirement_id="J2", evidence_ids=[], status="documented"),
    ]), reqs, facts, "context")
    assert [r.status for r in rows] == ["partial", "not_documented"]


def test_rendering_uses_the_users_words_not_a_verdict_on_ability():
    reqs = [Requirement("J1", "Use Kafka.", "Kafka streaming", "nice")]
    text = render([GapAssessment(requirement_id="J1", status="not_documented")], reqs, {}, {})
    assert "**Kafka streaming** (preferred)" in text and "not that you lack the skill" in text


def test_facts_include_project_stacks_and_skills_with_their_owner():
    facts = [f.text for f in build_facts(inventory()).values()]
    assert any(f.startswith("Project Ledger used: PostgreSQL") for f in facts)
    assert any("(Acme)" in f for f in facts) and "Languages: SQL" in facts
