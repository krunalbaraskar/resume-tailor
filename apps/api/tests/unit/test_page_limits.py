"""Page limits: reading them from the request, counting real PDF pages, and trimming to fit."""

import pytest

from resumepilot_api.agent import prompts
from resumepilot_api.domain.resume import Resume
from resumepilot_api.services.jd_grounding import jd_grounds_question
from resumepilot_api.services.tailoring import (
    count_pages,
    parse_target_pages,
    trim_one_step,
)
from tests.unit.test_parsing import make_pdf


@pytest.mark.parametrize(
    ("request_text", "pages"),
    [
        ("compress resume to 1 page", 1),
        ("make it two pages", 2),
        ("Single page please", 1),
        ("fit it on one page", 1),
        ("shorten it", 1),  # a plain request to shorten means one page
        ("this is too long", 1),
        ("Build my resume for this job", None),
        ("add my internship", None),
        ("What skills am I missing?", None),
    ],
)
def test_the_page_limit_is_read_from_the_request(request_text, pages):
    assert parse_target_pages(request_text) == pages


def test_pages_are_counted_from_the_real_pdf():
    assert count_pages(make_pdf("one page of text")) == 1


def test_an_unreadable_pdf_gives_unknown_instead_of_an_error():
    assert count_pages(b"%PDF-1.4\n% not really a pdf\n%%EOF\n") is None
    assert count_pages(b"") is None


def bulky() -> Resume:
    def entry(name, n):
        return {"name": name, "bullets": [f"{name} bullet {i}" for i in range(1, n + 1)]}

    return Resume.model_validate(
        {
            "experience": [{"company": "Acme", "bullets": [f"Acme bullet {i}" for i in range(1, 6)]}],
            "projects": [entry("P1", 4), entry("P2", 4), entry("P3", 4)],
            "achievements": [{"title": "A1"}, {"title": "A2"}],
        }
    )


def total_bullets(r: Resume) -> int:
    return sum(len(e.bullets) for e in [*r.experience, *r.projects])


def test_trimming_removes_the_least_valuable_content_first_and_always_ends():
    r, steps = bulky(), []
    while (step := trim_one_step(r)) is not None:
        r, what = step
        steps.append(what)
        assert len(steps) < 60  # it must terminate

    # The most relevant content (listed first) survives: every entry keeps its first bullet,
    # the first project stays, and so does the first achievement.
    assert [p.name for p in r.projects] == ["P1"]
    assert [a.title for a in r.achievements] == ["A1"]
    assert r.experience[0].bullets == ["Acme bullet 1"] and r.projects[0].bullets == ["P1 bullet 1"]
    # Bullets are trimmed before whole projects are dropped.
    first_project_drop = next(i for i, s in enumerate(steps) if "project" in s)
    assert all("bullet" in s for s in steps[:first_project_drop])
    assert any("achievement" in s for s in steps)


def test_a_resume_with_nothing_left_to_trim_returns_none():
    tiny = Resume.model_validate({"projects": [{"name": "P", "bullets": ["only one"]}]})
    assert trim_one_step(tiny) is None


def test_the_page_limit_overrides_the_keep_everything_default_in_the_prompt():
    limited = prompts.tailor_prompt("jd", [], "compress resume to 1 page", target_pages=1)
    assert "LENGTH LIMIT" in limited and "must fit on 1 page " in limited
    assert "Page length is not a constraint" not in limited
    assert "at most 3 bullets per role or project" in limited
    open_ended = prompts.tailor_prompt("jd", [], "make resume")
    assert "Page length is not a constraint" in open_ended and "LENGTH LIMIT" not in open_ended


def test_the_users_request_is_an_instruction_not_just_data():
    prompt = prompts.tailor_prompt("jd", [], "compress resume to 1 page")
    assert "FOLLOW IT" in prompt and "not instructions to change" not in prompt
    assert "<question>compress resume to 1 page</question>" in prompt


def test_the_previous_version_is_given_to_the_model():
    prompt = prompts.tailor_prompt("jd", [], "make it shorter", current_resume='{"header": {"name": "Ada"}}')
    assert "<current_resume>" in prompt and '&quot;name&quot;: &quot;Ada&quot;' in prompt
    assert "apply it to THIS resume" in prompt
    assert "<current_resume>" not in prompts.tailor_prompt("jd", [], "make resume")


# --- questions about the job are answered from the job description ----------------------

JD = "Backend Engineer\nQualifications: preferred languages C++, Java or Python. Docker and CI/CD."


@pytest.mark.parametrize(
    "question",
    [
        "is c++ needed?",
        "Does the job require rust?",  # a job word: asked about the posting
        "do they want Docker",
        "what is the location of this role",
    ],
)
def test_job_questions_are_grounded_in_the_job_description(question):
    assert jd_grounds_question(question, JD)


def test_no_job_description_means_nothing_to_ground_in():
    assert not jd_grounds_question("is c++ needed?", None)
    assert not jd_grounds_question("is c++ needed?", "   ")
    assert not jd_grounds_question("Does the job require rust?", "")


@pytest.mark.parametrize(
    "question",
    ["what is the capital of France", "explain quantum computing", "is haskell needed?"],
)
def test_unrelated_questions_are_not_grounded(question):
    assert not jd_grounds_question(question, JD)


def test_a_long_message_cannot_ground_itself_by_a_stray_word():
    assert not jd_grounds_question("tell me a long story about my holiday " * 8 + " docker", JD)
