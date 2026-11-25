import pytest

from resumepilot_api.services.guard import RequestIntent
from resumepilot_api.services.resume_edits import (
    EditError,
    apply_selection_edit,
    resume_entries,
)

PREVIOUS = {
    "header": {"name": "Ada Example"},
    "projects": [{"name": "Amazon ML Challenge", "bullets": ["Built a model."]},
                 {"name": "Task API", "bullets": ["Built an API."]}],
    "skills": [{"label": "Languages", "items": ["Python"]}],
}


def test_model_selected_entry_is_removed_without_changing_any_other_facts():
    intent = RequestIntent(allowed=True, task="tailor", edit="remove", remove_ids=["P1"])
    result = apply_selection_edit(PREVIOUS, intent)
    assert [p.name for p in result.projects] == ["Task API"]
    assert result.header.name == "Ada Example"
    assert result.skills[0].items == ["Python"]
    assert len(PREVIOUS["projects"]) == 2


def test_fitting_never_implicitly_removes_entries_listed_by_the_model():
    intent = RequestIntent(allowed=True, task="tailor", edit="fit", target_pages=1, remove_ids=["P1", "P2"])
    result = apply_selection_edit(PREVIOUS, intent)
    assert len(result.projects) == 2  # fitting removes content only after measuring the PDF


@pytest.mark.parametrize("ids", [[], ["P99"], ["W1"]])
def test_missing_or_invalid_removal_target_asks_for_clarification(ids):
    with pytest.raises(EditError):
        apply_selection_edit(PREVIOUS, RequestIntent(allowed=True, task="tailor", edit="remove", remove_ids=ids))


def test_entry_labels_describe_the_current_resume_for_the_model():
    assert resume_entries(PREVIOUS) == [
        {"id": "P1", "section": "projects", "name": "Amazon ML Challenge"},
        {"id": "P2", "section": "projects", "name": "Task API"},
        {"id": "S1", "section": "skills", "name": "Languages"},
    ]


def test_one_entry_removal_cannot_delete_multiple_entries_on_a_bad_model_plan():
    with pytest.raises(EditError):
        apply_selection_edit(PREVIOUS, RequestIntent(allowed=True, task="tailor", edit="remove", remove_ids=["P1", "P2"]))
