"""The editor: the model reasons over the real material, code enforces grounding and scope."""

import json

import pytest

from resumepilot_api.agent import prompts
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.domain.latex_render import render_tex
from resumepilot_api.domain.resume import Layout, Resume
from resumepilot_api.domain.saved_resume import from_saved_tex
from resumepilot_api.services.intent import EditGoal
from resumepilot_api.services.resume_editor import (
    apply_layout,
    mentioned,
    plan_edit,
    without_last_addition,
)
from resumepilot_api.services.resume_import import parse_tex_resume
from resumepilot_api.services.tailoring_inventory import SourceDocument, build_inventory

UPLOAD = Resume.model_validate({
    "header": {"name": "Ada Example", "email": "ada@example.org"},
    "experience": [{"company": "SkyEasy", "title": "Intern", "dates": "2026", "bullets": [
        "Contributing to the development of a compute management platform for managing GPU servers.",
        "Designed booking workflows that let students reserve laboratory PCs by time slot.",
        "Wrote product requirement documents and tested user flows with administrators."]}],
    "projects": [{"name": "docpilot", "tech": ["Python"], "bullets": ["Built a Python CLI with batch processing and diff preview.",
                                                                     "Generated docstrings for large repositories."]},
                 {"name": "Churn Analysis", "tech": ["Pandas"], "bullets": ["Analyzed customer churn data with Pandas."]}],
    "skills": [{"label": "Languages", "items": ["Python", "C++"]}, {"label": "Libraries", "items": ["Pandas", "Matplotlib"]}],
    "achievements": [{"title": "Secured top 1.6% among 1.2 million candidates in a national entrance examination."}],
})


def current() -> Resume:
    resume = UPLOAD.model_copy(deep=True)
    resume.experience[0].bullets = ["Contribute to the development of a compute management platform for managing GPU servers"]
    resume.projects = resume.projects[:1]
    resume.skills[1].items = ["Pandas"]
    return resume


class Scripted:
    """Carries the assistant's goal, replies with the plan and records the context it was given."""

    def __init__(self, goal, plan=None):
        self.goal = EditGoal.model_validate({"about": "content", **goal})
        self.plan, self.seen = plan, {}

    async def complete(self, *, system, messages, **_):
        assert system == prompts.EDIT_SYSTEM
        self.seen["plan"] = json.loads(messages[-1]["content"])
        return json.dumps({"order": [], **self.plan})


async def edit(llm, request, evidence=()):
    inventory = build_inventory(UPLOAD, [SourceDocument("base", "resume.pdf", "x", "base")])
    return await plan_edit(llm, current(), inventory, list(evidence), request, "Python developer", llm.goal)


def lines(*items):
    return [item if isinstance(item, dict) else {"id": item, "text": ""} for item in items]


async def test_original_wording_is_copied_exactly_without_asking_the_model_to_write_it():
    llm = Scripted({"entries": ["W1", "S2"], "as_uploaded": True})
    result = await edit(llm, "keep skyeasy and my libraries as original document")
    assert llm.seen == {}
    assert result.resume.experience[0].bullets == UPLOAD.experience[0].bullets
    assert result.resume.skills[1].items == UPLOAD.skills[1].items
    assert result.resume.projects == current().projects


async def test_more_content_adds_documented_lines_without_repeating_a_reworded_one():
    llm = Scripted({"entries": ["W1"]},
                   {"changes": [{"entry": "W1", "lines": lines("W1.c1", "W1.d1", "W1.d2", "W1.d3")}]})
    result = await edit(llm, "increase skyeasy content")
    assert len(result.resume.experience[0].bullets) == 3  # c1 and d1 are the same work
    assert result.summary == ["SkyEasy: 1 → 3 bullets"]


async def test_shortening_or_deleting_in_an_entry_that_isnt_shown_never_adds_it():
    """"Delete the Churn Analysis bullet" used to put Churn Analysis on the resume."""
    from resumepilot_api.services.resume_edits import EditError

    llm = Scripted({"entries": ["P2"], "additions": "none"},
                   {"changes": [{"entry": "P2", "lines": lines("P2.d1")}]})
    with pytest.raises(EditError, match="Churn Analysis isn't on this version"):
        await edit(llm, "delete the churn analysis bullet about pandas")
    assert llm.seen == {}


async def test_a_font_request_never_loads_or_changes_content():
    llm = Scripted({"about": "layout", "fill_page": True, "text_size": "larger"})
    result = await edit(llm, "increase the font size so the page is filled")
    assert result.fill_page and result.resume == current() and "plan" not in llm.seen


async def test_a_content_request_does_not_change_the_layout():
    llm = Scripted({"entries": ["W1"], "fill_page": True, "text_size": "larger"},
                   {"changes": [{"entry": "W1", "lines": lines("W1.c1", "W1.d2")}]})
    result = await edit(llm, "add more to skyeasy")
    assert not result.fill_page and result.text_size == "unchanged"


@pytest.mark.parametrize("invented", [
    "Led a team of 10 engineers building a compute management platform for GPU servers",
    "Contribute to a Kubernetes platform for managing GPU servers",
])
async def test_invented_wording_falls_back_to_the_source_line(invented):
    llm = Scripted({"entries": ["W1"]},
                   {"changes": [{"entry": "W1", "lines": lines({"id": "W1.c1", "text": invented})}]})
    result = await edit(llm, "improve skyeasy")
    assert result.resume == current() and result.reverted == 1


async def test_a_line_cannot_move_to_another_entry():
    llm = Scripted({"entries": ["W1", "P1"]},
                   {"changes": [{"entry": "W1", "lines": lines("W1.c1", "P1.c1")}]})
    result = await edit(llm, "put the docpilot work under skyeasy")
    assert result.resume.experience[0].bullets == current().experience[0].bullets


async def test_the_right_line_under_a_repeated_id_is_recovered():
    llm = Scripted({"entries": ["W1"]}, {"changes": [{"entry": "W1", "lines": lines(
        "W1.c1", {"id": "W1.c1", "text": UPLOAD.experience[0].bullets[1]})}]})
    result = await edit(llm, "add more points to skyeasy")
    assert result.resume.experience[0].bullets[1] == UPLOAD.experience[0].bullets[1]


async def test_a_plan_cannot_empty_or_delete_an_entry():
    for change in ({"entry": "P1", "lines": []}, {"entry": "P1", "keep": False, "lines": []}):
        result = await edit(Scripted({"entries": ["P1"]}, {"changes": [change]}), "take docpilot out")
        assert result.resume == current()


async def test_lines_nobody_asked_to_add_are_not_even_loaded():
    llm = Scripted({"entries": ["W1"], "additions": "none"}, {"changes": []})
    await edit(llm, "make skyeasy shorter")
    entry, = llm.seen["plan"]["entries"]
    assert "uploaded_resume_lines" not in entry and "skills_not_listed" not in llm.seen["plan"]


async def test_more_adds_a_few_lines_and_everything_adds_all():
    shown = current()
    shown.experience[0].bullets = ["Kept the lab inventory spreadsheet current"]
    inventory = build_inventory(UPLOAD.model_copy(update={"experience": [UPLOAD.experience[0].model_copy(update={"bullets": [
        "Designed booking workflows for laboratory computers", "Tested payment flows with administrators",
        "Documented every public endpoint", "Deployed nightly backups on Linux servers",
        "Measured page latency using synthetic probes", "Migrated student records from spreadsheets"]})]}), [SourceDocument("base", "r.pdf", "x", "base")])
    plan = {"changes": [{"entry": "W1", "lines": ["W1.c1", *(f"W1.d{n}" for n in range(1, 7))]}]}
    for additions, count in (("some", 4), ("all", 7)):
        llm = Scripted({"entries": ["W1"], "additions": additions}, plan)
        result = await plan_edit(llm, shown, inventory, [], "more skyeasy", "", llm.goal)
        assert len(result.resume.experience[0].bullets) == count


def test_extra_lines_come_off_again_until_the_page_fits():
    grown = current()
    grown.experience[0].bullets += ["One more line about the platform", "Another line about the booking flow"]
    once = without_last_addition(current(), grown)
    assert len(once.experience[0].bullets) == 2
    assert without_last_addition(current(), without_last_addition(current(), once)) is None


async def test_a_documented_project_and_skill_can_be_added_but_an_undocumented_skill_cannot():
    llm = Scripted({"entries": ["P2", "S1", "S2"]}, {"changes": [
        {"entry": "P2", "lines": lines("P2.d1")},
        {"entry": "S1", "lines": lines("S1.1", "S1.2", "K1")},
        {"entry": "S2", "lines": lines("S2.1", {"id": "K1", "text": "Rust"})}]})
    result = await edit(llm, "add churn analysis and matplotlib")
    assert [project.name for project in result.resume.projects] == ["docpilot", "Churn Analysis"]
    # listed once, in the group the candidate's own resume uses for it
    assert [group.items for group in result.resume.skills] == [["Python", "C++"], ["Pandas", "Matplotlib"]]


async def test_one_order_id_does_not_reorder_but_a_sequence_does():
    change = {"changes": [{"entry": "S2", "lines": lines("S2.1", "K1")}]}
    result = await edit(Scripted({"entries": ["S2"]}, {**change, "order": ["S2"]}), "add matplotlib")
    assert [group.label for group in result.resume.skills] == ["Languages", "Libraries"]
    result = await edit(Scripted({"entries": ["S1", "S2"]}, {"changes": [], "order": ["S2", "S1"]}), "libraries first")
    assert [group.label for group in result.resume.skills] == ["Libraries", "Languages"]


async def test_a_retrieved_passage_must_be_quoted_and_about_that_entry():
    about = Evidence("1", "SkyEasy notes. Reduced booking conflicts by 30% with a waitlist for GPU servers.", "notes.md")
    other = Evidence("2", "Gym notes. Built a workout planner used by 50 members.", "gym.md")
    llm = Scripted({"entries": ["W1"]}, {"changes": [{"entry": "W1", "lines": lines(
        "W1.c1", {"id": "R1", "text": "Reduced booking conflicts by 30% with a waitlist for GPU servers"})}]})
    result = await edit(llm, "add more to skyeasy", [about, other])
    assert [row["id"] for row in llm.seen["plan"]["passages"]] == ["R1"]
    assert len(result.resume.experience[0].bullets) == 2
    llm.plan["changes"][0]["lines"][1]["text"] = "Reduced booking conflicts by 90% with a waitlist for GPU servers"
    assert len((await edit(llm, "add more to skyeasy", [about])).resume.experience[0].bullets) == 1


async def test_an_entry_found_only_after_reading_the_notes_is_included():
    llm = Scripted({"entries": ["W1"]}, {"changes": [{"entry": "P2", "lines": ["P2.d1"]}]})
    result = await edit(llm, "add churn analysis")
    assert [project.name for project in result.resume.projects] == ["docpilot", "Churn Analysis"]


async def test_the_context_fits_a_small_window_and_keeps_what_is_shown():
    llm = Scripted({"entries": ["W1", "P1"]}, {"changes": []})
    llm.input_char_budget = len(prompts.EDIT_SYSTEM) + 900 + 1_500
    await edit(llm, "more content", [Evidence("1", "SkyEasy " + "x" * 5000, "n.md")])
    assert all(entry["shown_now"] for entry in llm.seen["plan"]["entries"])
    assert "passages" not in llm.seen["plan"]


def test_names_survive_typos_but_do_not_match_everything():
    assert mentioned("SkyEasy", "increase skyesy content") and not mentioned("SkyEasy", "increase docpilot content")


# --- layout --------------------------------------------------------------------------------


def pages_by_size(fits_up_to):
    async def measure(resume):
        layout = resume.layout
        return 1 if (0 if layout.compact else layout.scale + layout.spacing) <= fits_up_to else 2
    return measure


async def test_fill_uses_the_largest_size_that_fits_and_only_changes_the_layout():
    result = await apply_layout(current(), "unchanged", True, pages_by_size(111), 1)
    assert result.layout == Layout(tall=True, scale=110, spacing=1)
    assert result.model_dump(exclude={"layout"}) == current().model_dump(exclude={"layout"})


async def test_a_larger_size_is_not_used_if_it_would_hide_a_technology():
    resume = current()
    resume.projects[0].name = "A fairly long project name that takes most of it"
    resume.projects[0].tech = ["Python", "PostgreSQL", "FastAPI", "Docker", "Redis"]
    grown = await apply_layout(resume, "unchanged", True, pages_by_size(999), 1)
    assert 100 <= grown.layout.scale < 120 and grown.layout.spacing == 8
    assert render_tex(grown).split(r"\begin{document}")[1] == render_tex(resume).split(r"\begin{document}")[1]


async def test_layout_never_spills_onto_another_page_or_guesses_without_a_measurement():
    async def unmeasurable(_):
        return None
    for measure in (pages_by_size(100), unmeasurable):
        assert (await apply_layout(current(), "larger", False, measure, 1)).layout == Layout()


async def test_smaller_steps_down_then_goes_compact():
    big = current().model_copy(update={"layout": Layout(scale=112, spacing=3)})
    smaller = await apply_layout(big, "smaller", False, pages_by_size(999), 1)
    assert smaller.layout == Layout(scale=106)
    assert (await apply_layout(current(), "smaller", False, pages_by_size(999), 1)).layout == Layout(compact=True)


def test_larger_text_is_only_typesetting_and_reads_back_identically():
    big = current().model_copy(update={"layout": Layout(scale=120, spacing=4)})
    tex = render_tex(big)
    assert r"\fontsize{12.00}" in tex and r"\vspace{4pt}" in tex
    assert tex.split(r"\begin{document}")[1] == render_tex(current()).split(r"\begin{document}")[1]
    assert parse_tex_resume(tex).resume == parse_tex_resume(render_tex(current())).resume


def test_an_achievement_without_a_description_has_no_stray_colon():
    tex = render_tex(current())
    assert "examination.:" not in tex and "examination." in tex
    assert from_saved_tex(tex).achievements == current().achievements


async def test_a_compact_page_can_still_be_filled_with_spacing():
    async def measure(resume):
        return 1 if resume.layout.compact and resume.layout.spacing <= 3 else 2
    result = await apply_layout(current(), "unchanged", True, measure, 1)
    assert result.layout == Layout(compact=True, tall=True, spacing=3)
    assert r"\vspace{3pt}" in render_tex(result)


def test_a_long_project_name_never_pushes_its_date_off_the_page():
    resume = current()
    resume.projects[0].name = "A hackathon challenge with a very long official title indeed"
    resume.projects[0].year = "25-28 Sep 2026"
    resume.projects[0].tech = ["Python", "pandas / Parquet", "LightGBM"]
    heading = next(line for line in render_tex(resume).splitlines() if "hackathon" in line)
    assert "Python" in heading and "Parquet" not in heading and "2026" in heading
    resume.projects[0].name += " and even longer than before"
    heading = next(line for line in render_tex(resume).splitlines() if "hackathon" in line)
    assert "Python" not in heading and "2026" in heading


def test_filling_uses_the_space_a_template_reserves_at_the_bottom():
    tex = render_tex(current().model_copy(update={"layout": Layout(tall=True)}))
    assert r"\headsep-29pt\relax" in tex and r"\ifdim\RTheight>\textheight" in tex and r"\RTheight" not in render_tex(current())
