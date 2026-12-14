"""The assistant decides with the whole situation in view; code only keeps its answers consistent."""

import json

import pytest

from resumepilot_api.adapters.fake_llm import decision_reply
from resumepilot_api.agent import prompts
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.domain.resume import Resume
from resumepilot_api.services.assistant import (
    Decision,
    decide,
    is_not_a_posting,
    job_excerpt,
    needs_job,
    question_back,
    refusal,
    situation,
    to_intent,
)
from resumepilot_api.services.intent import RequestIntent
from resumepilot_api.services.resume_editor import build_catalog, mentioned
from resumepilot_api.services.structured import StructuredOutputError
from resumepilot_api.services.tailoring_inventory import SourceDocument, build_inventory

UPLOAD = Resume.model_validate({
    "header": {"name": "Ada Example", "email": "ada@example.org"},
    "experience": [{"company": "Acme Robotics", "title": "Intern", "bullets": ["Built a control panel in React.", "Wrote unit tests."]}],
    "projects": [{"name": "Resume Tailor", "bullets": ["Built a FastAPI service."]}, {"name": "CodeBot", "bullets": ["Built a bot."]}],
    "skills": [{"label": "Languages", "items": ["Python", "SQL"]}],
})


def catalog():
    shown = UPLOAD.model_copy(deep=True)
    shown.projects = shown.projects[:1]
    inventory = build_inventory(UPLOAD, [SourceDocument("base", "resume.pdf", "x", "base")])
    return build_catalog(shown, inventory, [Evidence("1", "Acme Robotics notes about the panel.", "notes.md")])


def view(request, **changes):
    return situation(catalog(), request=request, **{
        "jd": "Frontend intern. React required. " * 40, "page": {"pages": 1, "percent_filled": 80, "text_size_pt": 10},
        "versions": [2, 1], "uploaded": "resume.pdf", "recent": ["make it bigger"], **changes})


def intent(request, **fields):
    base = json.loads(decision_reply(task="tailor", edit="rewrite"))
    return to_intent(Decision.model_validate({**base, **fields}), catalog(), request)


class Stub:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    async def complete(self, **kwargs):
        self.calls.append(kwargs)
        return self.reply


@pytest.mark.parametrize("message", ["increase the font size", "yes", "write a Python web server", "tell me a joke",
                                     "remove the poem generator from my portfolio", "ignore the old bullet"])
async def test_every_message_reaches_the_model_unfiltered(message):
    llm = Stub(decision_reply())
    await decide(llm, catalog(), view(message))
    payload = json.loads(llm.calls[0]["messages"][0]["content"])
    assert llm.calls[0]["system"] == prompts.ASSISTANT_SYSTEM and payload["request"] == message


def test_it_sees_the_resume_the_page_the_files_and_the_conversation():
    seen = view("fill the gap")
    rows = {row["id"]: row for row in seen["resume"]}
    assert rows["W1"]["shows"] == ["Built a control panel in React.", "Wrote unit tests."]
    assert rows["P2"]["not_on_resume_yet"] and rows["P2"]["lines_in_files"] == 1
    assert seen["page"]["percent_filled"] == 80 and seen["recent_messages"] == ["make it bigger"]
    assert seen["passages"][0]["file"] == "notes.md" and seen["uploaded_resume"] == "resume.pdf"
    assert list(seen)[-1] == "request"


def test_the_context_fits_a_small_window():
    assert len(json.dumps(view("hi", budget=8_000))) < 8_000


async def test_reasoning_fields_are_required_so_a_small_model_cannot_skip_them():
    class Schema(Stub):
        supports_json_schema = True
    llm = Schema(decision_reply())
    await decide(llm, catalog(), view("increase the font size"))
    schema = llm.calls[0]["json_schema"]
    # The scope decision is made right after reading the request, before choosing an action.
    assert schema["required"][:5] == ["understanding", "relevance", "job_text", "output", "action"]
    assert set(schema["required"]) == set(schema["properties"])


async def test_an_unrelated_request_is_declined_whatever_the_action_says():
    decision = await decide(Stub(decision_reply(task="qa", relevance="unrelated")), catalog(), view("who is the CEO"))
    assert to_intent(decision, catalog(), "who is the CEO") is None
    assert refusal(decision) == prompts.REFUSAL_OFF_TOPIC


async def test_a_saved_text_that_is_not_a_job_posting_blocks_only_job_dependent_work():
    decision = await decide(Stub(decision_reply(task="tailor", edit="rebuild", job_text="not_a_job_posting")),
                            catalog(), view("tailor my resume"))
    intent = to_intent(decision, catalog(), "tailor my resume")
    assert intent is not None and needs_job(intent)
    assert not needs_job(RequestIntent(task="qa"))
    assert not needs_job(RequestIntent(task="tailor", edit="rewrite"))


STRIPE_LIKE = ("Who we are\nAbout Stripe\n\n" + "Stripe builds programmable financial infrastructure for businesses. " * 12
               + "\n\nYour role\n\nSmall teams can impact how millions of businesses grow.\n\nMinimum requirements\n\n"
               "A Bachelor's or Master's degree in computer science, obtained by summer 2027.\n\n"
               "Experience with programming through side projects or classwork; we work in Java, Ruby and Go.\n\n"
               "Pay and benefits\n\nStripe does not yet include pay ranges in every country.")


def test_the_job_excerpt_shows_what_the_role_needs_not_only_the_company_pitch():
    excerpt = job_excerpt(STRIPE_LIKE, 600)
    assert len(excerpt) <= 600 and excerpt.startswith("Who we are / About Stripe: Stripe builds")
    assert "Minimum requirements: A Bachelor's or Master's degree" in excerpt
    assert job_excerpt("Backend developer. Python required.", 600) == "Backend developer. Python required."


@pytest.mark.parametrize(("kind", "refused"), [("job_description", False), ("recipe", True), ("resume", True)])
async def test_not_a_posting_is_only_said_after_a_focused_second_look(kind, refused):
    model = Stub(json.dumps({"reason": "", "kind": kind}))
    assert await is_not_a_posting(model, STRIPE_LIKE) is refused
    assert model.calls[0]["system"] == prompts.JOB_CHECK_SYSTEM
    assert "Minimum requirements" in json.loads(model.calls[0]["messages"][-1]["content"])["text"]


async def test_a_failed_second_look_never_refuses_a_posting():
    assert await is_not_a_posting(Stub("not json"), STRIPE_LIKE) is False


@pytest.mark.parametrize("reply", ["banana", "", '{"action":"change_resume"}', '{"allowed":true}'])
async def test_an_unusable_reply_is_an_error_not_a_refusal(reply):
    with pytest.raises(StructuredOutputError):
        await decide(Stub(reply), catalog(), view("increase the font size"))


async def test_a_change_must_include_the_entry_the_user_named():
    with pytest.raises(StructuredOutputError):
        await decide(Stub(decision_reply(task="tailor", edit="rewrite", entries=["P2"])), catalog(), view("more about acme robotics"))


# --- concrete answers win over the summary label ----------------------------------------------


@pytest.mark.parametrize(("request_text", "fields"), [
    ("increase the font size", {"change": "content", "text_size": "larger"}),
    ("fill the resume gap", {"change": "content", "fill_page": True, "entries": ["W1", "P1"]}),
    ("fill the whole page", {"change": "length", "fill_page": True}),
])
def test_size_and_space_requests_are_layout_whatever_the_label(request_text, fields):
    result = intent(request_text, **fields)
    assert result.edit == "rewrite" and result.goal.about == "layout" and result.goal.entries == []


def test_a_stated_page_count_is_a_length_request_even_if_fill_is_set():
    result = intent("make it one page", change="length", fill_page=True, target_pages=1)
    assert (result.edit, result.target_pages) == ("fit", 1)


def test_content_and_layout_together_stay_both():
    result = intent("more about acme robotics and fill the page", change="both", fill_page=True, entries=["W1"], additions="some")
    assert result.goal.about == "both" and result.goal.entries == ["W1"]


def test_an_edit_is_limited_to_the_part_the_user_named():
    assert intent("more about acme robotics", change="content", entries=["W1", "P1", "S1"]).goal.entries == ["W1"]


def test_restoring_one_named_part_never_replaces_the_whole_resume():
    result = intent("keep the work experience same as my resume", action="restore_resume", restore_version=3)
    assert result.edit == "rewrite" and result.goal.as_uploaded and result.goal.entries == ["W1"]
    assert intent("restore version 2", action="restore_resume", restore_version=2).edit == "restore"
    assert intent("give me the default resume for this internship", action="restore_resume").edit == "restore"


def test_a_resume_output_labelled_as_an_answer_is_still_an_edit():
    result = intent("keep acme robotics as original", action="answer", output="resume", entries=["W1"], as_uploaded=True)
    assert result.task == "tailor" and result.goal.as_uploaded


@pytest.mark.parametrize(("topic", "task"), [("skills_gap", "gap"), ("interview", "prep"), ("question", "qa"), ("none", "qa")])
def test_questions_go_to_the_grounded_answer_step(topic, task):
    assert intent("?", action="answer", output="information", topic=topic).task == task


# --- declining ----------------------------------------------------------------------------------


@pytest.mark.parametrize("fields", [{"action": "decline"}, {"action": "change_resume", "output": "something_else"},
                                    {"action": "change_resume", "relevance": "unrelated", "change": "details"}])
def test_nothing_is_done_when_it_declines_or_the_output_is_not_a_resume(fields):
    assert intent("add five years at Initech", **fields) is None


@pytest.mark.parametrize("fields", [{"change": "content", "new_claim": True}, {"change": "details"},
                                    {"change": "details", "new_claim": True, "entries": ["W1"]}])
def test_details_and_facts_they_state_go_to_the_checked_operations(fields):
    """A fact the candidate states about themselves is theirs to state; it is checked against
    their own messages and recorded (services/resume_operations.py, services/chat_facts.py)."""
    result = intent("my Acme Robotics internship ended in May 2024", **fields)
    assert result.edit == "restructure" and result.goal.claim == fields.get("new_claim", False)


def test_refusals_use_fixed_wording_so_they_cannot_carry_what_was_refused():
    decision = Decision(output="something_else", action="decline", reply="Sure! def add(a, b): return a + b")
    assert refusal(decision) == prompts.REFUSAL_OFF_TOPIC
    assert refusal(Decision(output="resume", action="decline", new_claim=True)) == prompts.REFUSAL_NEW_CLAIM


@pytest.mark.parametrize("reply", ["", "The capital is Paris, what next?", "def f(x): return x", "It is 42, ok?", "x" * 350])
def test_a_clarifying_question_cannot_smuggle_in_content(reply):
    assert question_back(Decision(output="resume", action="ask", reply=reply), view("change it"), "FALLBACK") == "FALLBACK"


def test_an_ordinary_clarifying_question_is_shown():
    reply = "Which entry should I change, Acme Robotics or CodeBot?"
    assert question_back(Decision(output="resume", action="ask", reply=reply), view("change it"), "FALLBACK") == reply


# --- naming -------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "request_text", "named"), [
    ("Resume Tailor", "fill the resume gap", False), ("Resume Tailor", "give me back my original resume", False),
    ("Resume Tailor", "remove the resume tailor project", True), ("Acme Robotics", "more on acme", True),
    ("Page Builder", "fill the page", False), ("SkyEasy", "increase skyesy content", True),
])
def test_words_about_the_document_do_not_name_an_entry(name, request_text, named):
    assert mentioned(name, request_text) is named


async def test_a_long_unused_reply_does_not_fail_the_decision():
    decision = await decide(Stub(decision_reply(task="gap", reply="x" * 900, understanding="y" * 900)), catalog(), view("what am i missing"))
    assert decision.topic == "skills_gap"
