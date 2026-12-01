import pytest

from resumepilot_api.services.intent import RequestIntent
from resumepilot_api.services.removal_targets import resolve_targets
from resumepilot_api.services.resume_edits import EditError

DOCUMENT = {
    "experience": [{"company": "Success Numbers LLC", "bullets": ["Built a service."]}],
    "projects": [{"name": "CP2077 Discord Bot"}, {"name": "TSF GYM"}],
    "skills": [{"label": "Languages", "items": ["Python"]}],
}


def plan(reference, **kwargs):
    return RequestIntent(task="tailor", edit="remove", remove_ids=["W1"],
                         remove_targets=[{"section": "projects", "reference": reference, **kwargs}])


def test_missing_amazon_project_never_substitutes_the_valid_work_entry_id():
    ids, absent = resolve_targets(DOCUMENT, plan("Amazon ML challenge project"),
                                  "remove the Amazon ML challenge project from the resume")
    assert ids == [] and absent


def test_existing_named_project_is_resolved_independently_of_the_models_wrong_id():
    ids, absent = resolve_targets(DOCUMENT, plan("TSF GYM"), "remove TSF GYM from my resume")
    assert ids == ["P2"] and not absent


def test_model_cannot_quote_a_different_name_than_the_one_in_the_current_request():
    with pytest.raises(EditError):
        resolve_targets(DOCUMENT, plan("CP2077"), "remove the Amazon ML project")


def test_bare_row_ids_have_no_deletion_authority():
    with pytest.raises(EditError):
        resolve_targets(DOCUMENT, RequestIntent(task="tailor", edit="remove", remove_ids=["W1"]),
                        "remove Amazon ML")


def test_ordinal_reference_selects_the_correct_section_and_position():
    ids, absent = resolve_targets(DOCUMENT, plan("second project", selector="ordinal", position=2),
                                  "Please remove the second project")
    assert ids == ["P2"] and not absent


def test_generic_reference_does_not_match_all_entries():
    with pytest.raises(EditError):
        resolve_targets(DOCUMENT, plan("project"), "remove the project")


def test_duplicate_named_entries_require_clarification():
    duplicate = {"projects": [{"name": "Amazon ML Challenge 2025"}, {"name": "Amazon ML Challenge 2026"}]}
    with pytest.raises(EditError):
        resolve_targets(duplicate, plan("Amazon ML Challenge"), "remove Amazon ML Challenge")


def test_whole_section_requires_an_explicit_quantifier_and_correct_section():
    ids, _ = resolve_targets(DOCUMENT, plan("all projects", selector="all"), "remove all projects")
    assert ids == ["P1", "P2"]
    with pytest.raises(EditError):
        resolve_targets(DOCUMENT, plan("project", selector="all"), "remove a project")


def test_shared_machine_learning_words_do_not_substitute_an_unrelated_project_for_a_missing_brand():
    other_ml_project = {"projects": [{"name": "Fraud Detection Machine Learning"}]}
    ids, absent = resolve_targets(other_ml_project, plan("Amazon machine learning competition"),
                                  "remove the Amazon machine learning competition")
    assert ids == [] and absent


def test_ml_alias_matches_the_actual_named_project():
    projects = {"projects": [{"name": "Amazon ML Challenge 2026"}]}
    ids, absent = resolve_targets(projects, plan("Amazon machine learning competition"),
                                  "remove the Amazon machine learning competition")
    assert ids == ["P1"] and not absent


async def test_target_extraction_receives_only_the_current_request_not_available_names_or_history():
    from resumepilot_api.services.removal_targets import (
        EXTRACTION_SYSTEM,
        extract_targets,
    )

    class Extractor:
        async def complete(self, **kwargs):
            assert kwargs["system"] == EXTRACTION_SYSTEM
            assert kwargs["messages"] == [{"role": "user", "content": "Keep CP2077 but remove TSF GYM"}]
            return '{"targets":[{"section":"projects","reference":"TSF GYM"}]}'

    targets = await extract_targets(Extractor(), "Keep CP2077 but remove TSF GYM")
    assert [target.reference for target in targets] == ["TSF GYM"]


async def test_invented_quote_from_extraction_is_rejected_before_execution():
    from resumepilot_api.services.removal_targets import extract_targets

    class BadExtractor:
        async def complete(self, **kwargs):
            return '{"targets":[{"section":"experience","reference":"Success Numbers LLC"}]}'

    with pytest.raises(EditError):
        await extract_targets(BadExtractor(), "remove the Amazon ML project")


def test_a_name_is_found_when_the_model_guessed_the_wrong_section_but_not_against_a_stated_one():
    ids, absent = resolve_targets(DOCUMENT, plan("Success Numbers"), "remove success numbers")
    assert ids == ["W1"] and not absent
    ids, absent = resolve_targets(DOCUMENT, plan("Success Numbers project"), "remove the success numbers project")
    assert ids == [] and absent
