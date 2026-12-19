"""Role tailoring selects source evidence; preservation belongs to narrow edit flows."""

import json

import pytest
from pydantic import ValidationError

from resumepilot_api.agent import prompts
from resumepilot_api.domain.resume import Project, Resume
from resumepilot_api.services.role_tailoring import (
    EntryChoice,
    RolePlan,
    RolePlanError,
    _job_statements,
    compose_resume,
    select_for_role,
    validate_plan,
)
from resumepilot_api.services.tailoring_inventory import build_inventory

JD = (
    "Backend Software Engineer. Build Python APIs with PostgreSQL and Docker. "
    "Prioritize input validation, test automation, and reliable deployments."
)
REQUIREMENTS = [
    "Build Python APIs with PostgreSQL and Docker.",
    "Prioritize input validation, test automation, and reliable deployments.",
]


@pytest.fixture
def inventory():
    return build_inventory(Resume.model_validate({
        "header": {"name": "Ada Example", "email": "ada@example.com", "phone": "+1 555 010 0200",
                   "github": "https://github.com/ada", "linkedin": "https://linkedin.com/in/ada"},
        "education": [{"institution": "Example University", "degree": "BSc Computer Science",
                       "dates": "2023-2027", "location": "Example City"}],
        "experience": [{"company": "Acme Labs", "title": "Software Engineer Intern",
                        "dates": "May 2025-Aug 2025", "location": "Remote", "bullets": [
                            "Built a Python API with PostgreSQL for internal data access.",
                            "Created dashboards for the customer support team.",
                        ]}],
        # The original order intentionally starts with an unrelated ML project.
        "projects": [
            {"name": "Vision Classifier", "year": "2025", "tech": ["PyTorch"], "bullets": [
                "Trained a PyTorch classifier on 10,662 medical images.",
                "Achieved 81.66% accuracy across 15 disease categories.",
            ]},
            {"name": "Task API", "year": "2025", "url": "https://github.com/ada/task-api",
             "tech": ["Python", "PostgreSQL", "Docker"], "bullets": [
                 "Built a REST API using Python and PostgreSQL.",
                 "Implemented input validation and rate limiting for 500 users.",
                 "Deployed the API using Docker and automated tests.",
             ]},
            {"name": "Warehouse Pipeline", "year": "2024", "tech": ["SQL", "dbt"], "bullets": [
                "Built dbt models for a reporting warehouse.",
                "Added SQL data quality checks for 2,000 daily records.",
            ]},
            {"name": "API Test Harness", "year": "2025", "tech": ["Python"], "bullets": [
                "Created automated integration tests for REST endpoints.",
                "Documented the local test setup.",
            ]},
        ],
        "skills": [
            {"label": "Languages", "items": ["Python", "SQL", "C++"]},
            {"label": "Tools", "items": ["Docker", "PostgreSQL", "PyTorch", "dbt"]},
        ],
        "achievements": [
            {"title": "Programming Prize", "description": "Placed second in a university contest.", "date": "2025"},
            {"title": "Community Award", "description": "Recognized for local volunteering.", "date": "2024"},
        ],
    }), [])


def backend_plan(**updates):
    fields = {
        "requirements": REQUIREMENTS,
        "experience": [EntryChoice(entry_id="W1", bullet_ids=["W1.B1"], requirement_indices=[1])],
        "projects": [
            EntryChoice(entry_id="P2", bullet_ids=["P2.B2", "P2.B3"], requirement_indices=[1, 2],
                        reason="Demonstrates backend API validation, deployment and testing."),
            EntryChoice(entry_id="P4", bullet_ids=["P4.B1"], requirement_indices=[2]),
        ],
        "skill_ids": ["S1.I1", "S2.I2", "S2.I1"],
        "achievement_ids": ["A1"],
        "target_pages": 1,
    }
    fields.update(updates)
    return RolePlan(**fields)


def test_role_plan_selects_and_orders_relevant_projects_without_restoring_omitted_originals(inventory):
    plan = backend_plan()
    validate_plan(plan, inventory, JD)
    result = compose_resume(plan, inventory)
    assert [project.name for project in result.projects] == ["Task API", "API Test Harness"]
    assert result.projects[0].bullets == [
        "Implemented input validation and rate limiting for 500 users.",
        "Deployed the API using Docker and automated tests.",
    ]
    assert result.projects[1].bullets == ["Created automated integration tests for REST endpoints."]
    assert all(project.name not in ("Vision Classifier", "Warehouse Pipeline") for project in result.projects)
    assert result.experience[0].bullets == ["Built a Python API with PostgreSQL for internal data access."]
    assert len(result.achievements) == 1 and result.achievements[0].title == "Programming Prize"
    assert {item for group in result.skills for item in group.items} == {"Python", "PostgreSQL", "Docker"}


def test_role_selection_preserves_identity_education_and_selected_entry_metadata(inventory):
    plan = backend_plan()
    result = compose_resume(plan, inventory)
    baseline = inventory.as_resume()
    assert result.header == baseline.header
    assert result.education == baseline.education
    assert result.experience[0].model_dump(exclude={"bullets"}) == baseline.experience[0].model_dump(exclude={"bullets"})
    assert result.projects[0].model_dump(exclude={"bullets"}) == baseline.projects[1].model_dump(exclude={"bullets"})
    # Role plans and materialization must not mutate the original evidence.
    assert len(baseline.projects) == 4 and len(baseline.projects[1].bullets) == 3


def test_different_role_plans_materialize_different_evidence_from_the_same_inventory(inventory):
    backend = compose_resume(backend_plan(), inventory)
    ml_jd = "Machine Learning Engineer. Train image classifiers using PyTorch and evaluate accuracy."
    ml_plan = backend_plan(
        requirements=["Train image classifiers using PyTorch and evaluate accuracy."],
        projects=[EntryChoice(entry_id="P1", bullet_ids=["P1.B2", "P1.B1"], requirement_indices=[1])],
        skill_ids=["S2.I3", "S1.I1"],
        achievement_ids=[],
    )
    validate_plan(ml_plan, inventory, ml_jd)
    machine_learning = compose_resume(ml_plan, inventory)
    assert [project.name for project in machine_learning.projects] == ["Vision Classifier"]
    assert machine_learning.projects[0].bullets[0] == "Achieved 81.66% accuracy across 15 disease categories."
    assert machine_learning.projects != backend.projects
    assert machine_learning.header == backend.header and machine_learning.education == backend.education
    assert machine_learning.achievements == []


@pytest.mark.parametrize("overrides", [
    {"projects": [EntryChoice(entry_id="P999", bullet_ids=["P999.B1"], requirement_indices=[1])]},
    {"projects": [EntryChoice(entry_id="W1", bullet_ids=["W1.B1"], requirement_indices=[1])]},
    {"projects": [EntryChoice(entry_id="P2", bullet_ids=["P1.B1"], requirement_indices=[1])]},
    {"projects": [EntryChoice(entry_id="P2", bullet_ids=["P2.B999"], requirement_indices=[1])]},
    {"experience": [EntryChoice(entry_id="W1", bullet_ids=["P2.B1"], requirement_indices=[1])]},
    {"projects": [EntryChoice(entry_id="P2", bullet_ids=["P2.B1"], requirement_indices=[1]),
                  EntryChoice(entry_id="P2", bullet_ids=["P2.B2"], requirement_indices=[2])]},
    {"projects": [EntryChoice(entry_id="P2", bullet_ids=["P2.B1", "P2.B1"], requirement_indices=[1])]},
    {"skill_ids": ["S99.I99"]},
    {"skill_ids": ["S1.I1", "S1.I1"]},
    {"achievement_ids": ["A99"]},
    {"achievement_ids": ["A1", "A1"]},
    {"projects": [EntryChoice(entry_id="P2", bullet_ids=["P2.B1"], requirement_indices=[3])]},
    {"requirements": ["The candidate must have Kubernetes experience."]},
    {"experience": [], "projects": []},
])
def test_invalid_selection_cannot_be_published_as_a_tailored_resume(inventory, overrides):
    with pytest.raises((RolePlanError, ValidationError)):
        validate_plan(backend_plan(**overrides), inventory, JD)


def test_selected_project_must_have_at_least_one_supported_bullet(inventory):
    with pytest.raises((RolePlanError, ValidationError)):
        plan = backend_plan(projects=[EntryChoice(entry_id="P2", bullet_ids=[], requirement_indices=[1])])
        validate_plan(plan, inventory, JD)


def test_jd_and_model_selection_reason_never_become_candidate_facts(inventory):
    # Even malicious/unsupported rationale cannot enter the rendered resume: only source IDs do.
    plan = backend_plan(projects=[EntryChoice(entry_id="P2", bullet_ids=["P2.B1"], requirement_indices=[1],
                                            reason="Led a 20-person Kubernetes team and saved $5M.")])
    validate_plan(plan, inventory, JD)
    result = compose_resume(plan, inventory)
    serialized = result.model_dump_json()
    assert "Kubernetes" not in serialized and "$5M" not in serialized and "20-person" not in serialized
    assert result.projects[0].bullets == ["Built a REST API using Python and PostgreSQL."]


def test_selection_can_omit_all_optional_skills_and_achievements_without_reintroducing_them(inventory):
    plan = backend_plan(skill_ids=[], achievement_ids=[])
    validate_plan(plan, inventory, JD)
    result = compose_resume(plan, inventory)
    assert result.skills == [] and result.achievements == []
    assert result.header.name == "Ada Example" and result.education


class BudgetedSelector:
    supports_json = True

    def __init__(self, plan, budget=20_076):
        self.plan = plan
        self.input_char_budget = budget
        self.calls = []
        self.seen_entry_ids = set()
        self.seen_bullet_ids = set()

    async def complete(self, *, system, messages, max_tokens, **kwargs):
        content = messages[0]["content"]
        assert len(system) + len(content) + 250 <= self.input_char_budget
        assert max_tokens <= 1500  # the local adapter reserves 1500 output tokens
        payload = json.loads(content)
        self.calls.append((system, payload))
        if system == prompts.ROLE_REQUIREMENTS_SYSTEM:
            return json.dumps({"requirements": self.plan.requirements, "project_count": len(self.plan.projects)})
        if system == prompts.ROLE_SKILLS_SYSTEM:
            return json.dumps({"skill_ids": self.plan.skill_ids, "achievement_ids": self.plan.achievement_ids})
        if system == prompts.ROLE_RANK_SYSTEM:
            for entry in payload["entries"]:
                self.seen_entry_ids.add(entry["id"])
                self.seen_bullet_ids.update(fact["id"] for fact in entry["bullets"])
            choices = {choice.entry_id: choice for choice in [*self.plan.experience, *self.plan.projects]}
            project_scores = {choice.entry_id: 100-index for index, choice in enumerate(self.plan.projects)}
            ranked = []
            for entry in payload["entries"]:
                source_ids = [fact["id"] for fact in entry["bullets"]]
                selected = choices.get(entry["id"])
                preferred = [key for key in selected.bullet_ids if key in source_ids] if selected else []
                ranked.append({"entry_id": entry["id"], "bullet_ids": preferred or source_ids[:4],
                               "score": project_scores.get(entry["id"], 50), "requirement_indices": [1]})
            # Let a test deliberately simulate invented IDs at the ranking stage.
            if "P999" in choices:
                ranked[0]["entry_id"] = "P999"
            return json.dumps({"ranked": ranked})
        raise AssertionError("Unexpected model stage")


async def test_server_page_limit_overrides_model_page_choice(inventory):
    llm = BudgetedSelector(backend_plan(target_pages=3))
    result = await select_for_role(llm, inventory, JD, "Build a resume for this job", target_pages=2)
    assert result.plan.target_pages == 2
    assert [entry.name for entry in result.resume.projects] == ["Task API", "API Test Harness"]


async def test_invalid_planner_output_never_silently_returns_the_unmodified_source_resume(inventory):
    invalid = backend_plan(projects=[EntryChoice(entry_id="P999", bullet_ids=["P999.B1"], requirement_indices=[1])])
    llm = BudgetedSelector(invalid)
    original = inventory.as_resume().model_dump()
    with pytest.raises(RolePlanError):
        await select_for_role(llm, inventory, JD, "Build a resume for this job")
    assert len(llm.calls) == 3  # requirements once, invalid evidence ranking and one retry
    assert inventory.as_resume().model_dump() == original


async def test_job_description_that_leaves_no_evidence_room_fails_before_any_model_call(inventory):
    llm = BudgetedSelector(backend_plan(), budget=5000)
    with pytest.raises(RolePlanError):
        await select_for_role(llm, inventory, JD * 50, "Build a resume for this job")
    assert llm.calls == []


def malformed(malformation):
    class MalformedRanking(BudgetedSelector):
        async def complete(self, *, system, **kwargs):
            value = await super().complete(system=system, **kwargs)
            if system == prompts.ROLE_RANK_SYSTEM:
                data = json.loads(value)
                data["ranked"].append("not an object" if malformation == "non_object" else data["ranked"][0])
                return json.dumps(data)
            return value
    return MalformedRanking(backend_plan())


async def test_malformed_ranking_is_rejected_without_uncaught_parser_errors(inventory):
    with pytest.raises(RolePlanError):
        await select_for_role(malformed("non_object"), inventory, JD, "Build a resume for this job")


async def test_a_build_survives_a_model_that_cannot_pick_skills(inventory):
    class NoSkills(BudgetedSelector):
        async def complete(self, *, system, **kwargs):
            value = await super().complete(system=system, **kwargs)
            return "skills: python etc" if system == prompts.ROLE_SKILLS_SYSTEM else value

    result = await select_for_role(NoSkills(backend_plan()), inventory, JD, "Build a resume for this job")
    listed = {item for group in result.resume.skills for item in group.items}
    assert listed == {"Python", "PostgreSQL", "Docker"}  # documented, and used in the evidence or the JD
    assert len(result.resume.achievements) == 2


async def test_a_duplicated_ranking_entry_is_ignored_not_fatal(inventory):
    result = await select_for_role(malformed("duplicate_entry"), inventory, JD, "Build a resume for this job")
    names = [p.name for p in result.resume.projects] + [e.company for e in result.resume.experience]
    assert len(names) == len(set(names))  # the duplicate never produces a repeated entry


async def test_hierarchical_ranking_visits_all_facts_and_keeps_late_best_projects_within_budget(inventory):
    baseline = inventory.as_resume()
    baseline.projects = []
    long_sentence = " with documented input validation, PostgreSQL access, Docker deployment and automated API integration tests"
    for index in range(1, 13):
        baseline.projects.append(Project(
            name=f"Source project {index}",
            bullets=[f"Built feature {bullet} for source project {index}" + long_sentence * 3 + "." for bullet in range(1, 7)],
        ))
    long_inventory = build_inventory(Resume.model_validate(baseline.model_dump()), [])
    plan = backend_plan(projects=[
        EntryChoice(entry_id="P12", bullet_ids=["P12.B1"], requirement_indices=[1]),
        EntryChoice(entry_id="P11", bullet_ids=["P11.B1"], requirement_indices=[1]),
    ])
    llm = BudgetedSelector(plan, budget=8500)
    result = await select_for_role(llm, long_inventory, JD, "Select the two strongest projects for this backend role")
    assert [project.name for project in result.resume.projects] == ["Source project 12", "Source project 11"]
    assert llm.seen_entry_ids == {entry.id for entry in long_inventory.entries}
    assert llm.seen_bullet_ids == {fact.id for entry in long_inventory.entries for fact in entry.bullets}
    assert result.model_calls > 1


def test_sectioned_job_posting_uses_duties_and_qualifications_instead_of_company_marketing():
    posting = """Job Title: Product Development Engineer I
About us
Our organization includes data scientists and machine-learning researchers.
Role Summary
Build backend APIs and frontend components.
What You'll Do
Write integration tests and deploy reliable services.
Benefits
Health coverage and community events.
Basic Qualifications
Python programming and SQL databases.
"""
    assert list(_job_statements(posting).values()) == [
        "Build backend APIs and frontend components.",
        "Write integration tests and deploy reliable services.",
        "Python programming and SQL databases.",
    ]


def test_unsectioned_job_description_retains_all_source_statements():
    assert list(_job_statements("Backend Engineer. Build Python APIs. Test services.").values()) == [
        "Backend Engineer.", "Build Python APIs.", "Test services.",
    ]


async def test_current_employment_comes_before_an_older_role_without_changing_its_metadata(inventory):
    from resumepilot_api.domain.resume import Experience

    original = inventory.as_resume()
    original.experience.append(Experience(company="Current Systems", title="Software Engineer Intern",
                                          dates="May 2026 - Present", bullets=["Built Python API integration tests."]))
    source = build_inventory(original, [])
    result = await select_for_role(BudgetedSelector(backend_plan()), source, JD, "Build a resume for this job")
    assert [entry.company for entry in result.resume.experience] == ["Current Systems", "Acme Labs"]
    assert result.resume.experience[0].dates == "May 2026 - Present"


async def test_an_entry_the_model_forgets_gets_its_own_ranking_call_not_a_silent_zero(inventory):
    from resumepilot_api.services.role_tailoring import _catalog, _rank_evidence

    class Forgetful:
        def __init__(self):
            self.batches = []

        async def complete(self, *, system, messages, **kwargs):
            entries = json.loads(messages[-1]["content"])["entries"]
            self.batches.append([e["id"] for e in entries])
            shown = entries if len(entries) == 1 else entries[:-1]  # forgets the last entry of a batch
            return json.dumps({"ranked": [{"entry_id": e["id"], "bullet_ids": [e["bullets"][0]["id"]], "score": 90}
                                          for e in shown]})

    llm = Forgetful()
    ranked, calls = await _rank_evidence(llm, _catalog(inventory), ["Python APIs"], {"primary_role": "backend"}, None)
    last = llm.batches[0][-1]
    assert llm.batches[1] == [last] and calls == 2
    assert ranked[last].score == 90  # ranked properly in the follow-up, not zeroed
