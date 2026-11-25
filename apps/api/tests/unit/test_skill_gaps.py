"""Cross-source comparison is a typed operation, not extractive question answering."""

import json

import pytest
from pydantic import ValidationError

from resumepilot_api.agent import prompts
from resumepilot_api.domain.resume import Resume
from resumepilot_api.services.skill_gaps import (
    GapAssessment,
    GapComparison,
    GapError,
    GapFact,
    _alternative_proof,
    _compare,
    _facts,
    _relevant_skill,
    _select_requirements,
    _similar_alternative,
    _source_category,
    compare_requirements,
    render_comparison,
    validate_comparison,
)
from resumepilot_api.services.tailoring_inventory import build_inventory

REQUIREMENTS = {
    "J1": "Programming in Python or Java.",
    "J2": "Write unit and integration tests.",
    "J3": "Learn monitoring and alerting with tools such as Datadog.",
}
FACTS = {
    "F1": GapFact("F1", "Built a Python REST API with PostgreSQL.", "resume-source"),
    "F2": GapFact("F2", "Wrote unit tests for the API.", "last-upload"),
}


def comparison():
    return GapComparison(assessments=[
        GapAssessment(requirement_id="J1", status="documented", evidence_ids=["F1"]),
        GapAssessment(requirement_id="J2", status="partial", evidence_ids=["F2"]),
        GapAssessment(requirement_id="J3", status="not_documented", evidence_ids=[], category="development"),
    ])


def test_gap_report_renders_a_real_comparison_with_separate_source_and_jd_citations():
    plan = comparison()
    validate_comparison(plan, REQUIREMENTS, FACTS)
    answer = render_comparison(plan, REQUIREMENTS, FACTS, {"resume-source": "E1", "last-upload": "E2"})
    assert "Datadog" in answer and "not documented" in answer.casefold()
    assert "Built a Python REST API with PostgreSQL." in answer and "[E1]" in answer
    assert "Wrote unit tests for the API." in answer and "[E2]" in answer
    assert "[JD]" in answer
    assert "partial" in answer.casefold()
    assert "You lack Datadog" not in answer
    assert "That isn't in your files or the job description." not in answer


@pytest.mark.parametrize("change", [
    lambda rows: rows.__setitem__(0, GapAssessment(requirement_id="J999", status="documented", evidence_ids=["F1"])),
    lambda rows: rows.__setitem__(0, GapAssessment(requirement_id="J1", status="documented", evidence_ids=["F999"])),
    lambda rows: rows.__setitem__(0, GapAssessment(requirement_id="J1", status="documented", evidence_ids=[])),
    lambda rows: rows.__setitem__(1, GapAssessment(requirement_id="J2", status="partial", evidence_ids=[])),
    lambda rows: rows.__setitem__(2, GapAssessment(requirement_id="J3", status="not_documented", evidence_ids=["F1"])),
    lambda rows: rows.pop(),
    lambda rows: rows.append(rows[0]),
    lambda rows: rows.clear(),
])
def test_invalid_comparisons_cannot_claim_coverage_or_launder_candidate_evidence(change):
    plan = comparison()
    change(plan.assessments)
    with pytest.raises(GapError):
        validate_comparison(plan, REQUIREMENTS, FACTS)


def test_a_gap_assessment_cannot_insert_unverified_resume_claims_or_prose():
    with pytest.raises(ValidationError):
        GapAssessment.model_validate({
            "requirement_id": "J3", "status": "documented", "evidence_ids": ["F1"],
            "explanation": "The candidate administered Datadog for five years.",
        })


def test_not_documented_is_scoped_to_reviewed_material_without_a_fake_candidate_citation():
    plan = GapComparison(assessments=[GapAssessment(requirement_id="J3", status="not_documented", evidence_ids=[])])
    requirements = {"J3": REQUIREMENTS["J3"]}
    validate_comparison(plan, requirements, FACTS)
    answer = render_comparison(plan, requirements, FACTS, {"resume-source": "E1", "last-upload": "E2"})
    assert "Datadog" in answer and "[JD]" in answer
    assert "not documented" in answer.casefold()
    assert "[E1]" not in answer and "[E2]" not in answer


async def test_local_decision_ids_preserve_sparse_source_provenance_after_comparison():
    facts = {
        "F2": GapFact("F2", "Wrote unit tests for API validation paths.", "first-upload", "experience"),
        "F6": GapFact("F6", "Added 25 unit tests for valid and malformed input.", "last-upload", "projects"),
    }

    class LocalDecisionModel:
        supports_json_schema = True

        async def complete(self, *, messages, json_schema, **kwargs):
            content = messages[0]["content"]
            payload = json.loads(content)
            assert payload == {"facts": [{"id": "F1", "text": facts["F2"].text}, {"id": "F2", "text": facts["F6"].text}],
                               "requirements": [{"id": "J1", "quote": "Write unit and integration tests."}]}
            assert ": " in content
            assert json_schema["$defs"]["GapAssessment"]["properties"]["evidence_ids"]["items"]["enum"] == ["F1", "F2"]
            return json.dumps({"assessments": [{"requirement_id": "J1", "evidence_ids": ["F1", "F2"],
                                                "status": "partial", "missing_terms": ["integration tests"]}]})

    result = await _compare(LocalDecisionModel(), {"J3": "Write unit and integration tests."}, facts, audit=False)
    row = result.assessments[0]
    assert row.requirement_id == "J3" and row.evidence_ids == ["F2", "F6"]
    answer = render_comparison(result, {"J3": "Write unit and integration tests."}, facts,
                               {"first-upload": "E1", "last-upload": "E2"})
    assert facts["F2"].text + " [E1]" in answer
    assert facts["F6"].text + " [E2]" in answer


@pytest.mark.parametrize(("requirement_id", "evidence_id"), [("J1", "F6"), ("J3", "F1")])
async def test_canonical_ids_cannot_bypass_local_reference_validation(requirement_id, evidence_id):
    class WrongNamespaceModel:
        async def complete(self, **kwargs):
            return json.dumps({"assessments": [{"requirement_id": requirement_id, "status": "documented", "evidence_ids": [evidence_id]}]})

    facts = {"F2": GapFact("F2", "Wrote unit tests.", "base"), "F6": GapFact("F6", "Added unit test cases.", "base")}
    with pytest.raises(GapError):
        await _compare(WrongNamespaceModel(), {"J3": "Write unit tests."}, facts, audit=False)


@pytest.mark.parametrize(("returned_id", "expected_id"), [("F1", "F6"), ("F6", None)])
async def test_alternative_evidence_maps_local_ids_without_accepting_canonical_namespace(returned_id, expected_id):
    class LocalAlternativeModel:
        supports_json_schema = True

        async def complete(self, *, messages, json_schema, **kwargs):
            assert json.loads(messages[0]["content"])["facts"] == [{"id": "F1", "text": "Built a FastAPI REST API."}]
            assert json_schema["properties"]["evidence_ids"]["items"]["enum"] == ["F1"]
            return json.dumps({"evidence_ids": [returned_id], "missing_terms": [], "status": "documented"})

    proof = await _similar_alternative(LocalAlternativeModel(), "Exposure to Spring Boot or a similar backend framework.",
                                       {"F6": GapFact("F6", "Built a FastAPI REST API.", "late-upload")})
    if expected_id:
        assert proof is not None and proof.evidence_ids == [expected_id]
    else:
        assert proof is None


async def test_absence_in_earlier_fact_batches_cannot_override_supporting_evidence_in_the_last_batch():
    class BatchedModel:
        supports_json = True
        supports_json_schema = True
        input_char_budget = 12000

        def __init__(self):
            self.calls = []

        async def complete(self, *, system, messages, **kwargs):
            assert system == prompts.SKILL_GAP_SYSTEM
            assert len(system) + len(messages[0]["content"]) + 250 <= self.input_char_budget
            payload = json.loads(messages[0]["content"])
            self.calls.append(payload)
            matches = [fact["id"] for fact in payload["facts"] if "PostgreSQL" in fact["text"]]
            return json.dumps({"assessments": [{
                "requirement_id": requirement["id"], "status": "documented" if matches else "not_documented",
                "evidence_ids": matches[:1], "category": "core",
            } for requirement in payload["requirements"]]})

    projects = [{"name": f"Legacy archive {index}", "bullets": [
        f"Documented archival screen {index}.{number} " + "and reviewed existing navigation behaviour " * 16 + "."
        for number in range(2)
    ]} for index in range(8)]
    projects.append({"name": "Latest reporting API", "bullets": ["Built a PostgreSQL reporting API."]})
    inventory = build_inventory(Resume.model_validate({"projects": projects}), [])
    llm = BatchedModel()
    result = await compare_requirements(llm, inventory, "Requirements\nWorking knowledge of PostgreSQL.", "What skills am I missing?")
    assert result.assessments[0].status == "documented"
    assert "PostgreSQL reporting API" in result.answer
    assert any(not any("PostgreSQL" in fact["text"] for fact in call["facts"]) for call in llm.calls)
    expected = {bullet for project in projects for bullet in project["bullets"]}
    assert expected <= {fact["text"] for call in llm.calls for fact in call["facts"]}
    assert result.model_calls >= 3  # several evidence batches followed by global reconciliation


def test_literal_language_and_database_alternatives_use_documented_skill_facts():
    facts = {
        "F1": GapFact("F1", "Python", "base", "skill"),
        "F2": GapFact("F2", "PostgreSQL", "base", "skill"),
        "F3": GapFact("F3", "SQL", "base", "skill"),
    }
    assert _alternative_proof("Proficiency in at least one of Java or Python.", facts) == ["F1"]
    assert set(_alternative_proof("Working knowledge of relational databases and SQL (MySQL or Postgres).", facts)) == {"F2", "F3"}


@pytest.mark.parametrize("requirement", [
    "Programming in C++, Python or Java.",
    "Basic knowledge of at least one backend programming language, such as Java or Python.",
    "Familiarity with Python or Java.",
])
def test_simple_language_familiarity_equivalents_keep_the_literal_or_proof(requirement):
    facts = {"F1": GapFact("F1", "Python", "base", "skill")}
    assert _alternative_proof(requirement, facts) == ["F1"]


@pytest.mark.parametrize("requirement", [
    "At least 3 years of Python or Java experience.",
    "Python or Java and Datadog monitoring.",
    "Python and Java.",
    "Working knowledge of relational databases and SQL (MySQL or Postgres), and Datadog monitoring.",
    "Working knowledge of relational databases and SQL (MySQL or Postgres and Datadog).",
    "Design scalable distributed systems using Python or Java.",
    "Expert in secure API design with Python or Java.",
    "Proficiency in Python or Java, including distributed tracing.",
    "Python or Java with production observability experience.",
])
def test_a_declared_skill_cannot_certify_years_or_an_additional_and_requirement(requirement):
    facts = {
        "F1": GapFact("F1", "Python", "base", "skill"),
        "F2": GapFact("F2", "PostgreSQL", "base", "skill"),
        "F3": GapFact("F3", "SQL", "base", "skill"),
    }
    assert _alternative_proof(requirement, facts) == []


@pytest.mark.parametrize(("status", "missing_terms"), [
    ("partial", ["distributed system design"]),
    ("documented", ["distributed system design"]),  # internally inconsistent proof is rejected
])
async def test_similar_framework_facet_cannot_upgrade_an_entire_compound_requirement(status, missing_terms):
    requirement = "Exposure to Spring Boot or a similar backend framework, including distributed system design."
    facts = {"F1": GapFact("F1", "Built REST APIs with Flask.", "base", "experience")}

    class AlternativeModel:
        async def complete(self, *, system, **kwargs):
            if system == prompts.SKILL_GAP_SYSTEM:
                return json.dumps({"assessments": [{"requirement_id": "J1", "status": "partial", "evidence_ids": ["F1"],
                                                    "missing_terms": ["distributed system design"]}]})
            assert system == prompts.SKILL_GAP_ALTERNATIVE_SYSTEM
            return json.dumps({"status": status, "evidence_ids": ["F1"], "missing_terms": missing_terms})

    result = await _compare(AlternativeModel(), {"J1": requirement}, facts, focus_map={"J1": ["F1"]})
    assert result.assessments[0].status == "partial"
    assert result.assessments[0].missing_terms == ["distributed system design"]


async def test_similar_framework_can_satisfy_a_whole_simple_framework_requirement():
    requirement = "Exposure to Spring Boot or a similar backend framework."
    facts = {"F1": GapFact("F1", "Built REST APIs with Flask.", "base", "experience")}

    class AlternativeModel:
        async def complete(self, *, system, **kwargs):
            if system == prompts.SKILL_GAP_SYSTEM:
                return json.dumps({"assessments": [{"requirement_id": "J1", "status": "partial", "evidence_ids": ["F1"]}]})
            assert system == prompts.SKILL_GAP_ALTERNATIVE_SYSTEM
            return json.dumps({"status": "documented", "evidence_ids": ["F1"], "missing_terms": []})

    result = await _compare(AlternativeModel(), {"J1": requirement}, facts, focus_map={"J1": ["F1"]})
    assert result.assessments[0].status == "documented"


@pytest.mark.parametrize(("status", "category"), [
    ("not_documented", "core"), ("partial", "core"), ("not_documented", "development"), ("documented", "core"),
])
def test_every_assessed_requirement_remains_visible_in_each_report_group(status, category):
    requirements = {f"J{i}": f"Requirement number {i}." for i in range(6)}
    rows = [GapAssessment(requirement_id=key, status=status, category=category,
                          evidence_ids=[] if status == "not_documented" else ["F1"]) for key in requirements]
    answer = render_comparison(GapComparison(assessments=rows), requirements, FACTS, {"resume-source": "E1"})
    assert all(quote in answer for quote in requirements.values())


async def test_a_focused_report_discloses_how_many_jd_requirements_were_reviewed():
    class FocusedModel:
        async def complete(self, *, system, messages, **kwargs):
            payload = json.loads(messages[0]["content"])
            if system == prompts.SKILL_GAP_REQUIREMENTS_SYSTEM:
                ids = [row["id"] for row in payload["requirements"][:6]]
                return json.dumps({"programming_language": ids[0], "sql_databases": ids[1], "backend_framework": ids[2],
                                   "monitoring_alerting": ids[3], "additional_quotes": ids[4:]})
            assert system == prompts.SKILL_GAP_SYSTEM
            return json.dumps({"assessments": [{"requirement_id": row["id"], "status": "not_documented", "evidence_ids": []}
                                               for row in payload["requirements"]]})

    inventory = build_inventory(Resume.model_validate({"skills": [{"label": "Languages", "items": ["Python"]}]}), [])
    jd = "Requirements\n" + "\n".join(f"Required tool {index}." for index in range(1, 10))
    result = await compare_requirements(FocusedModel(), inventory, jd, "What skills am I missing?")
    assert result.answer.startswith("Reviewed 6 of 9 JD requirements.")
    assert all(f"Required tool {index}." in result.answer for index in range(1, 7))


SELECTOR_REQUIREMENTS = {
    "J49": "Implement features.", "J51": "Attend stand-ups.", "J53": "Write documentation.", "J55": "Review code.",
    "J60": "Learn monitoring and alerting with tools such as Datadog.",
    "J75": "Hands-on proficiency in Java or Python.",
    "J77": "Working knowledge of relational databases and SQL (MySQL or Postgres).",
    "J84": "Exposure to Spring Boot or a similar backend framework.",
    "J85": "Basic understanding of REST APIs.",
}


@pytest.mark.parametrize("use_quotes", [False, True])
async def test_skill_category_selection_preserves_explicit_late_qualifications_and_original_quotes(use_quotes):
    class CategorySelector:
        async def complete(self, *, system, messages, **kwargs):
            assert system == prompts.SKILL_GAP_REQUIREMENTS_SYSTEM
            rows = json.loads(messages[0]["content"])["requirements"]
            assert [row["id"] for row in rows] == [f"J{i}" for i in range(1, 10)]
            def choice(index):
                return rows[index - 1]["quote" if use_quotes else "id"]
            return json.dumps({"programming_language": choice(6), "sql_databases": choice(7), "backend_framework": choice(8),
                               "monitoring_alerting": choice(5), "additional_quotes": [choice(9)]})

    selected = await _select_requirements(CategorySelector(), SELECTOR_REQUIREMENTS, "What skills am I missing?")
    assert list(selected) == ["J75", "J77", "J84", "J60", "J85"]
    assert all(quote == SELECTOR_REQUIREMENTS[key] for key, quote in selected.items())


@pytest.mark.parametrize("unsupported", ["J75", "Experience administering Datadog for ten years."])
async def test_selector_rejects_unknown_local_ids_and_invented_requirement_quotes(unsupported):
    class InvalidSelector:
        async def complete(self, **kwargs):
            return json.dumps({"programming_language": unsupported})

    with pytest.raises(GapError):
        await _select_requirements(InvalidSelector(), SELECTOR_REQUIREMENTS, "What skills am I missing?")


async def test_category_slots_can_remain_empty_for_an_explicitly_narrow_skill_review():
    class NarrowSelector:
        async def complete(self, **kwargs):
            return json.dumps({"monitoring_alerting": "J5"})

    selected = await _select_requirements(NarrowSelector(), SELECTOR_REQUIREMENTS, "Review only monitoring and alerting.")
    assert selected == {"J60": SELECTOR_REQUIREMENTS["J60"]}


async def test_a_real_but_unrelated_fact_id_is_checked_in_isolation_before_publication():
    requirement = "Participate in code reviews."
    facts = {
        "F1": GapFact("F1", "Ranked 29 in a programming competition.", "base", "achievement"),
        **{f"F{i}": GapFact(f"F{i}", f"Built Python service {i}.", "base", "experience") for i in range(2, 7)},
    }

    class DistractedModel:
        async def complete(self, *, system, messages, **kwargs):
            assert system == prompts.SKILL_GAP_SYSTEM
            payload = json.loads(messages[0]["content"])
            isolated = len(payload["facts"]) == 1
            return json.dumps({"assessments": [{"requirement_id": "J1",
                "status": "not_documented" if isolated else "partial",
                "evidence_ids": [] if isolated else ["F1"]}]})

    result = await _compare(DistractedModel(), {"J1": requirement}, facts)
    assert result.assessments[0].status == "not_documented"
    assert result.assessments[0].evidence_ids == []


async def test_rejected_evidence_is_not_published_as_a_positive_citation():
    class NegativeVerdictModel:
        async def complete(self, **kwargs):
            return json.dumps({"assessments": [{"requirement_id": "J1", "status": "not_documented", "evidence_ids": ["F1"]}]})

    result = await _compare(NegativeVerdictModel(), {"J1": "Participate in code reviews."}, FACTS)
    assert result.assessments[0].status == "not_documented"
    assert result.assessments[0].evidence_ids == []


async def test_reasoning_batches_stay_small_even_when_every_fact_fits_the_context_window():
    reviewed = set()

    class SmallBatchModel:
        input_char_budget = 45000

        async def complete(self, *, system, messages, **kwargs):
            assert system == prompts.SKILL_GAP_SYSTEM
            payload = json.loads(messages[0]["content"])
            assert len(payload["facts"]) <= 12
            reviewed.update(fact["text"] for fact in payload["facts"])
            return json.dumps({"assessments": [{"requirement_id": row["id"], "status": "not_documented", "evidence_ids": []}
                                               for row in payload["requirements"]]})

    bullets = [f"Implemented distinct workflow number {i}." for i in range(30)]
    inventory = build_inventory(Resume.model_validate({"projects": [
        {"name": f"Service {i}", "bullets": bullets[i * 10:(i + 1) * 10]} for i in range(3)
    ]}), [])
    result = await compare_requirements(SmallBatchModel(), inventory, "Requirements\nConfigure Datadog.", "What skills are missing?")
    assert reviewed == set(bullets)
    assert result.model_calls == 3


async def test_literal_sql_proof_can_join_declarations_from_distant_source_groups():
    class NoInferenceNeeded:
        async def complete(self, **kwargs):
            raise AssertionError("A complete literal source proof does not need a model verdict")

    inventory = build_inventory(Resume.model_validate({"skills": [{"label": "Technologies", "items": [
        "PostgreSQL", *[f"ArchiveTool{i}" for i in range(25)], "SQL",
    ]}]}), [])
    result = await compare_requirements(NoInferenceNeeded(), inventory,
        "Requirements\nWorking knowledge of relational databases and SQL (MySQL or Postgres).", "Compare skills")
    assert result.assessments[0].status == "documented"
    assert len(result.assessments[0].evidence_ids) == 2
    assert "PostgreSQL" in result.answer and "Evidence: SQL" in result.answer


async def test_separated_git_and_testing_support_is_reconciled_even_when_individual_groups_were_negative():
    class SeparatedModel:
        async def complete(self, *, messages, **kwargs):
            payload = json.loads(messages[0]["content"])
            git = next((fact["id"] for fact in payload["facts"] if fact["text"] == "Git"), None)
            tests = next((fact["id"] for fact in payload["facts"] if fact["text"].startswith("Wrote unit tests")), None)
            supported = bool(git and tests)
            return json.dumps({"assessments": [{"requirement_id": payload["requirements"][0]["id"],
                "status": "documented" if supported else "not_documented", "evidence_ids": [git, tests] if supported else []}]})

    inventory = build_inventory(Resume.model_validate({
        "projects": [{"name": "Validation API", "bullets": ["Wrote unit tests for request validation."]}],
        "skills": [{"label": "Technologies", "items": [*[f"ArchiveTool{i}" for i in range(25)], "Git"]}],
    }), [])
    result = await compare_requirements(SeparatedModel(), inventory,
        "Requirements\nFamiliarity with Git and basic software testing practices.", "Compare skills")
    assert result.assessments[0].status == "documented"
    assert "Evidence: Git" in result.answer and "Wrote unit tests for request validation." in result.answer


def test_a_technology_mention_in_general_prose_does_not_become_a_declared_language_proof():
    facts = {"F1": GapFact("F1", "Read the vendor's Python example.", "notes", "context")}
    assert _alternative_proof("Programming in Python or Java.", facts) == []


def test_project_technology_evidence_keeps_its_original_project_and_source_association():
    inventory = build_inventory(Resume.model_validate({"projects": [
        {"name": "Inventory API", "tech": ["Python", "FastAPI"], "bullets": ["Implemented request validation."]},
        {"name": "Configuration Parser", "tech": ["C++"], "bullets": ["Parsed configuration records."]},
    ]}), [])
    facts, _ = _facts(inventory)
    project_evidence = [fact for fact in facts.values() if fact.text.startswith("Project:")]
    assert len(project_evidence) == 2
    assert project_evidence[0].text == "Project: Inventory API; Technologies: Python, FastAPI"
    assert project_evidence[1].text == "Project: Configuration Parser; Technologies: C++"
    assert all(fact.source == "base_resume" for fact in project_evidence)


@pytest.mark.parametrize(("skill", "requirement", "expected"), [
    ("C", "C# backend services", False),
    ("C", "C++ programming", False),
    ("C++", "C programming", False),
    ("C++", "C++ programming", True),
    ("C#", "C# backend services", True),
    ("PostgreSQL", "SQL databases such as Postgres", True),
    ("Scikit-learn", "Read and learn the existing code", False),
    ("Scikit-learn", "Scikit-learn model evaluation", True),
])
def test_skill_labels_match_whole_technology_names_without_c_or_learn_collisions(skill, requirement, expected):
    assert _relevant_skill(GapFact("F1", skill, "base", "skill"), requirement) is expected


@pytest.mark.parametrize(("requirement", "expected"), [
    ("Learn monitoring and alerting with Datadog.", "development"),
    ("Shadow the on-call rotation.", "development"),
    ("Exposure to cloud deployment.", "development"),
    ("Docker experience is preferred.", "preferred"),
    ("Required monitoring and alerting experience.", "core"),
    ("Use Scikit-learn in production.", "core"),
])
def test_learning_exposure_is_distinct_from_required_qualifications(requirement, expected):
    assert _source_category(requirement) == expected
