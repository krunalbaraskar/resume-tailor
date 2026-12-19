"""The finishing pass: what separates a correct resume from one that can be sent as it is.

Each case is a defect seen on a real build.
"""

import pytest

from resumepilot_api.adapters.gemini_llm import _without_limits
from resumepilot_api.domain.latex_render import render_body, render_tex
from resumepilot_api.domain.resume import (
    Education,
    Experience,
    Header,
    Layout,
    Project,
    Resume,
    SkillGroup,
)
from resumepilot_api.services.bullet_rewrite import rewrite_bullets
from resumepilot_api.services.claims import check_rewrite
from resumepilot_api.services.grounding import original_excerpts
from resumepilot_api.services.polish import (
    introduces,
    missing_contact,
    polish,
    review,
    tidy_skills,
)
from resumepilot_api.services.resume_editor import relax_layout
from resumepilot_api.services.tailoring_inventory import _stack_items


def with_bullets(*bullets, **entry):
    return Resume(experience=[Experience(**{"company": "Acme", "dates": "2025", **entry}, bullets=list(bullets))])


def bullets_of(resume):
    return [bullet for entry in [*resume.experience, *resume.projects] for bullet in entry.bullets]


@pytest.mark.parametrize(("given", "expected"), [
    (["Built an API", "Cut costs by 5%", "Wrote tests."], ["Built an API", "Cut costs by 5%", "Wrote tests"]),
    (["Built an API.", "Cut costs by 5%.", "Wrote tests"], ["Built an API.", "Cut costs by 5%.", "Wrote tests."]),
    # Two sentences in one bullet: without its full stop the second would look cut off.
    (["Built an API", "Cut costs by 5%. Added tests", "Shipped v2.0"],
     ["Built an API.", "Cut costs by 5%. Added tests.", "Shipped v2.0."]),
])
def test_bullets_all_end_the_same_way(given, expected):
    assert bullets_of(polish(with_bullets(*given))) == expected


def test_places_and_dates_copied_from_notes_are_capitalised():
    entry = polish(with_bullets("Built an API", location="remote", dates="may 2026 - present")).experience[0]
    assert (entry.location, entry.dates) == ("Remote", "May 2026 - Present")
    entry = polish(with_bullets("Built an API", location="eBay HQ, San Jose", dates="May 2026 – present")).experience[0]
    assert (entry.location, entry.dates) == ("eBay HQ, San Jose", "May 2026 – Present")


def test_a_degree_line_read_from_a_pdf_gets_its_space_back():
    school = Education(institution="IIT", degree="BTech in Chemical Engineering;CPI: 8.53")
    assert polish(Resume(education=[school])).education[0].degree == "BTech in Chemical Engineering; CPI: 8.53"


@pytest.mark.parametrize("compact", [False, True])
async def test_space_left_on_the_page_is_shared_out_at_the_size_the_resume_needs(compact):
    async def measure(candidate):  # fits only at the size it already has, with up to 3pt of spacing
        layout = candidate.layout
        return 1 if layout.compact is compact and layout.scale == 100 and layout.spacing <= 3 else 2

    layout = (await relax_layout(Resume(layout=Layout(compact=compact)), measure)).layout
    assert (layout.compact, layout.tall, layout.spacing) == (compact, True, 3)


def test_skills_are_listed_once_under_one_line_per_kind():
    groups = tidy_skills([
        SkillGroup(label="Tools", items=["GitHub"]),
        SkillGroup(label="CS Fundamentals", items=["Data Structures & Algorithms", "Data Structures and Algorithms (CS1202)",
                                                   "Computer Programming (CS1212)"]),
        SkillGroup(label="Backend Development", items=["Flask", "PostgreSQL"]),
        SkillGroup(label="Backend & APIs", items=["REST API", "flask"]),
    ])
    assert [(g.label, g.items) for g in groups] == [
        ("CS Fundamentals", ["Data Structures & Algorithms", "Computer Programming"]),
        ("Backend Development", ["Flask", "PostgreSQL", "REST API"]),
        ("Tools", ["GitHub"])]


def test_a_project_opens_with_what_it_is():
    assert introduces("Resume Tailor", "Built Resume Tailor, an app that tailors resumes")
    assert introduces("CP2077 – Discord Bot", "Developed CP2077, a bot for contests")
    assert not introduces("Resume Tailor", "Cut a Resume Tailor build from 137 s to 46 s")


def test_polishing_changes_no_facts_and_is_stable():
    resume = with_bullets("Cut p95 latency from 1.2 s to 300 ms with C++", "Served 1,200 users.")
    once = polish(resume)
    assert bullets_of(once) == ["Cut p95 latency from 1.2 s to 300 ms with C++", "Served 1,200 users"]
    assert polish(once) == once


def test_a_resume_no_employer_could_answer_is_named_as_such():
    assert missing_contact(Resume()) == ["name", "email address"]
    assert missing_contact(Resume(header=Header(name="Ada", email="ada@x.org"))) == []


def test_review_points_out_only_what_needs_fixing():
    assert review(with_bullets("Built an API used by 40 teams")) == []
    notes = review(with_bullets("Cut costs by XX%", "Served [CONFIRM: how many] users", dates=""))
    assert len(notes) == 3 and "no dates" in notes[0]


# --- text an employer's system reads -------------------------------------------------------------


def test_the_default_font_is_replaced_but_a_templates_own_font_is_kept():
    ours = render_tex(Resume())
    assert r"\usepackage[T1]{fontenc}\usepackage{lmodern}" in ours
    preamble = ours.split(r"\begin{document}")[0].split("% resume-tailor layout start")[0]
    charter = render_tex(Resume(), preamble + "\\usepackage{charter}\n\\begin{document}\n\\end{document}")
    assert r"\usepackage[T1]{fontenc}" in charter and "lmodern}\n" not in charter.split("IfFileExists", 1)[1].split("}{%", 1)[1]
    # A commented-out font (Jake's template lists several) is not a choice.
    comment = render_tex(Resume(), preamble + "% \\usepackage{charter}\n\\begin{document}\n\\end{document}")
    assert r"\usepackage{lmodern}" in comment


def test_a_job_keyword_is_bold_once_not_in_every_bullet():
    resume = Resume(projects=[Project(name="P", bullets=["Wrote Python jobs", "Sped up Python jobs"])], emphasis=["Python"])
    assert render_body(resume).count(r"\textbf{Python}") == 1


# --- rewording ------------------------------------------------------------------------------------


class Rewrites:
    def __init__(self, *texts):
        self.texts = texts

    async def complete(self, **_):
        import json
        return json.dumps({"bullets": [{"id": f"P1.{i}", "text": text} for i, text in enumerate(self.texts, 1)]})


async def test_the_stack_is_not_stuffed_into_every_bullet():
    project = Project(name="Matcher", tech=["Python"], bullets=[
        "Built a pipeline matching 10M records", "Learned a dictionary from 1,318 pairs", "Removed 19k false matches"])
    report = await rewrite_bullets(Rewrites(
        "Built a Python pipeline matching 10M records", "Learned a dictionary from 1,318 pairs using Python",
        "Removed 19k false matches in Python"), Resume(projects=[project]), ["Python"])
    assert sum("Python" in bullet for bullet in report.resume.projects[0].bullets) == 1


async def test_a_rewording_that_loses_a_technology_or_number_is_refused():
    original = "Built a React and Flask app that cut reporting from 3 days to 40 minutes"
    for worse in ("Built a full-stack app that cut reporting from 3 days to 40 minutes",
                  "Built a React and Flask app that cut reporting time"):
        report = await rewrite_bullets(Rewrites(worse), Resume(projects=[Project(name="P", bullets=[original])]), ["x"])
        assert report.resume.projects[0].bullets == [original]
    fine = "Cut reporting from three days to 40 minutes with a React and Flask app"
    report = await rewrite_bullets(Rewrites(fine), Resume(projects=[Project(name="P", bullets=[original])]), ["x"])
    assert report.resume.projects[0].bullets == [fine]


async def test_figures_in_brackets_are_copied_not_interpreted():
    original = "Traced the gap to an unseen country (France: 0.947 vs 0.986)"
    for text, used in (("Traced the gap to an unseen country in France scoring 0.947 vs 0.986", False),
                       ("Diagnosed the gap: an unseen country (France: 0.947 vs 0.986)", True)):
        report = await rewrite_bullets(Rewrites(text), Resume(projects=[Project(name="P", bullets=[original])]), ["x"])
        assert (report.reworded == 1) is used


def test_larger_text_starts_from_the_templates_own_bullet_size():
    template = render_tex(Resume()).replace(r"\begin{document}", "\\renewcommand{\\small}{\\fontsize{10}{10.5}\\selectfont}\n\\begin{document}")
    larger = render_tex(Resume(layout=Layout(scale=110)), template.replace("11pt", "10pt"))
    assert r"\renewcommand{\small}{\fontsize{11.00}" in larger


async def test_refused_rewordings_get_one_more_try_that_names_the_problem():
    import json

    class Twice:
        def __init__(self):
            self.seen = []

        async def complete(self, *, messages, **_):
            self.seen.append(json.loads(messages[-1]["content"])["bullets"])
            invented = " on Kubernetes" if len(self.seen) == 1 else ""
            return json.dumps({"bullets": [{"id": b["id"], "text": f"Shipped service {b['id'][-1]} for billing{invented}"}
                                           for b in self.seen[-1]]})

    llm = Twice()
    project = Project(name="P", bullets=["Built service 1 for billing", "Built service 2 for billing", "Built service 3 for billing"])
    report = await rewrite_bullets(llm, Resume(projects=[project]), ["x"])
    assert report.reworded == 3 and len(llm.seen) == 2 and "Kubernetes" in llm.seen[1][0]["problem"]


async def test_a_stack_list_is_not_tacked_onto_a_bullet():
    project = Project(name="Bot", tech=["Python", "Docker"], bullets=["Built a bot with contest tracking"])
    report = await rewrite_bullets(Rewrites("Built a bot with contest tracking using Python, Docker"),
                                   Resume(projects=[project]), ["x"])
    assert report.resume.projects[0].bullets == ["Built a bot with contest tracking"]


async def test_a_rewording_keeps_how_the_candidate_ends_a_bullet():
    project = Project(name="Matcher", bullets=["Built a pipeline that matches 10M records."])
    report = await rewrite_bullets(Rewrites("Matched 10M records with a pipeline built"), Resume(projects=[project]), ["x"])
    assert report.resume.projects[0].bullets == ["Matched 10M records with a pipeline built."]


def test_curly_apostrophes_and_round_bullets_are_understood():
    # Both were unreadable to the checks while these characters were stored garbled.
    assert check_rewrite("Wrote to the client’s audit log", "Logged errors to the client's audit log").ok
    assert "Built an API" in original_excerpts("• Built an API")


def test_a_stack_written_with_plus_signs_is_several_skills():
    assert _stack_items("", {"stack": "Redux Toolkit + redux-persist, C++, Jest"}) == [
        "Redux Toolkit", "redux-persist", "C++", "Jest"]


def test_schema_limits_are_dropped_but_a_property_called_title_is_not():
    schema = {"title": "T", "type": "object", "properties": {
        "title": {"title": "Title", "type": "string", "maxLength": 9},
        "ids": {"type": "array", "maxItems": 3, "items": {"enum": ["a"]}}}}
    assert _without_limits(schema) == {"type": "object", "properties": {
        "title": {"type": "string"}, "ids": {"type": "array", "maxItems": 3, "items": {"enum": ["a"]}}}}
    assert "maxItems" not in _without_limits(schema, arrays=True)["properties"]["ids"]
