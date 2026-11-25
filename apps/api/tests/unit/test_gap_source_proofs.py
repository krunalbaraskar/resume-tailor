"""Source proofs rebut absence without turning basic evidence into advanced claims."""

import pytest

from resumepilot_api.services.gap_source_proofs import ground_assessment
from resumepilot_api.services.skill_gaps import (
    GapAssessment,
    GapComparison,
    GapFact,
    validate_comparison,
)


def assess(requirement, facts, *, status="not_documented", evidence_ids=(), missing_terms=()):
    row = GapAssessment(requirement_id="J1", status=status, evidence_ids=list(evidence_ids), missing_terms=list(missing_terms))
    assert ground_assessment(row, requirement, facts) is row
    validate_comparison(GapComparison(assessments=[row]), {"J1": requirement}, facts)
    return row


def test_original_coursework_rebuts_total_cs_absence_but_does_not_invent_oop():
    requirement = "Strong grounding in data structures, algorithms and object-oriented programming"
    facts = {"F71": GapFact("F71", "Data Structures and Algorithms (CS1202)", "original-resume", "coursework")}
    row = assess(requirement, facts)
    assert row.status == "partial"
    assert row.evidence_ids == ["F71"]
    assert row.missing_terms == ["object-oriented programming"]
    assert facts["F71"].text == "Data Structures and Algorithms (CS1202)"


def test_coursework_does_not_silently_erase_an_unrelated_capability():
    requirement = "Knowledge of data structures and algorithms, plus distributed systems design"
    facts = {"F7": GapFact("F7", "Data Structures & Algorithms (CS1202)", "resume", "coursework")}
    row = assess(requirement, facts, missing_terms=["distributed systems design"])
    assert row.status == "partial" and row.evidence_ids == ["F7"]
    assert row.missing_terms == ["distributed systems design"]


def test_a_course_with_an_extra_topic_is_not_automatically_matched_to_a_smaller_topic():
    facts = {"F7": GapFact("F7", "Advanced Computer Networks (CS340)", "resume", "coursework")}
    row = assess("Basic computer knowledge", facts)
    assert row.status == "not_documented" and row.evidence_ids == []


@pytest.mark.parametrize(("skill", "requirement", "expected"), [
    ("Python", "Python proficiency and secure distributed system design", "partial"),
    ("C++", "C programming", "not_documented"),
    ("C#", "C programming", "not_documented"),
    ("JavaScript", "Java programming", "not_documented"),
    ("Scikit-learn", "Read and learn existing code", "not_documented"),
])
def test_declared_skills_rebut_literal_absence_without_certifying_other_facets(skill, requirement, expected):
    row = assess(requirement, {"F1": GapFact("F1", skill, "resume", "skill")})
    assert row.status == expected
    if expected == "partial":
        assert row.evidence_ids == ["F1"]


def basic_facts(test_text):
    return {"F18": GapFact("F18", "Git", "resume", "skill"),
            "F42": GapFact("F42", test_text, "last-upload", "experience")}


@pytest.mark.parametrize("text", [
    "Passed 19/19 migration verification cases, and wrote an end-to-end test covering database, OIC, REST API and error-audit paths.",
    "Wrote unit tests for valid and malformed API inputs.",
    "Ran contract tests against the existing API.",
    "Implemented CI/CD pipelines and continuous testing for reliable operation.",
])
def test_basic_git_and_testing_can_be_proven_by_owned_test_practice(text):
    row = assess("Familiarity with Git and basic software testing practices", basic_facts(text),
                 status="partial", evidence_ids=["F18"], missing_terms=["software testing practices"])
    assert row.status == "documented" and row.missing_terms == []
    assert row.evidence_ids == ["F18", "F42"]


@pytest.mark.parametrize("text", [
    "Did not write unit tests for the API.",
    "Planned to write unit tests for the API.",
    "Planning to add unit tests next month.",
    "Will implement integration tests later.",
    "Wrote an issue about missing unit tests.",
    "Wrote documentation describing absent end-to-end tests.",
    "Unit tests were missing in the inherited application.",
    "The vendor wrote unit tests for its sample application.",
    "Migrated an OIC integration from TEST to PROD.",
    "Implemented an integration with row-level fault isolation and audit logging.",
])
def test_negated_planned_or_missing_test_descriptions_cannot_prove_testing(text):
    row = assess("Familiarity with Git and basic software testing practices", basic_facts(text))
    assert row.status != "documented"
    assert "F42" not in row.evidence_ids


@pytest.mark.parametrize("requirement", [
    "Write unit and integration tests",
    "Advanced Git and software testing practices",
    "Familiarity with Git and basic software testing practices in distributed systems",
    "Familiarity with Git and basic software testing practices and production security",
    "3 years of Git and software testing experience",
])
def test_basic_testing_proof_never_upgrades_a_more_demanding_or_compound_requirement(requirement):
    row = assess(requirement, basic_facts("Wrote unit tests for the API."))
    assert row.status != "documented"


def test_testing_practice_does_not_make_an_unmentioned_git_skill_documented():
    facts = {"F42": GapFact("F42", "Wrote unit tests for the API.", "notes", "experience")}
    row = assess("Familiarity with Git and basic software testing practices", facts)
    assert row.status != "documented"


FRONTEND = "Frontend skills: HTML, CSS and JavaScript or TypeScript, plus exposure to a framework such as React or Angular, and consuming REST APIs from a web UI"


def test_documented_react_disproves_framework_gap_without_inventing_html_or_css():
    facts = {"F20": GapFact("F20", "React", "resume", "skill"),
             "F21": GapFact("F21", "TypeScript", "resume", "skill"),
             "F22": GapFact("F22", "Built a React web application consuming REST APIs.", "notes", "projects")}
    row = assess(FRONTEND, facts, status="partial", evidence_ids=["F22"],
                 missing_terms=["exposure to a framework such as React or Angular"])
    assert row.status == "partial"
    assert row.missing_terms == ["HTML", "CSS"]
    assert "F20" in row.evidence_ids


def test_documented_angular_also_satisfies_the_permitted_framework_alternative():
    facts = {"F20": GapFact("F20", "Angular", "resume", "skill"),
             "F23": GapFact("F23", "Built an HTML and CSS interface.", "resume", "projects")}
    row = assess(FRONTEND, facts, missing_terms=["React or Angular"])
    assert row.status == "partial" and row.missing_terms == []
    assert "F20" in row.evidence_ids


@pytest.mark.parametrize("text", ["React Native", "Plan to use React for the frontend.", "No React experience"])
def test_unproven_or_different_framework_does_not_erase_the_web_framework_gap(text):
    kind = "skill" if text == "React Native" else "projects"
    row = assess(FRONTEND, {"F20": GapFact("F20", text, "notes", kind)}, missing_terms=["React or Angular"])
    assert row.status == "not_documented"
    assert row.missing_terms == ["React or Angular"]


def test_an_optional_html_css_list_does_not_become_two_mandatory_gaps():
    requirement = "Experience with one of HTML, CSS and JavaScript, plus React or Angular"
    facts = {"F1": GapFact("F1", "React", "resume", "skill")}
    row = assess(requirement, facts, missing_terms=["React or Angular"])
    assert row.status == "partial" and row.missing_terms == []


def test_framework_exposure_never_certifies_other_frontend_capabilities():
    requirement = "React or Angular exposure and distributed rendering expertise"
    row = assess(requirement, {"F1": GapFact("F1", "React", "resume", "skill")},
                 missing_terms=["React or Angular", "distributed rendering expertise"])
    assert row.status == "partial" and row.missing_terms == ["distributed rendering expertise"]
