import asyncio
import json

import pytest
from test_chat import chat, history, setup_session, text_of
from test_tailor_and_outputs import output_event, tailor

from resumepilot_api.core.config import settings
from resumepilot_api.http.routers import chat as chat_router
from resumepilot_api.services.capacity import generation_capacity

TRUE = "DocPilot is a RAG platform built with FastAPI and pgvector."


def point(text, *citations, kind="fact"):
    return {"text": text, "citations": list(citations), "kind": kind}


class Model:
    """Classifier from the fake; the answer model returns the scripted points."""

    def __init__(self, points, classifier="ON_TOPIC"):
        self.points = points
        self.classifier = classifier
        self.streamed = False  # "the answer model was called"

    async def complete(self, **kwargs):
        from resumepilot_api.agent.prompts import ANSWER_SYSTEM, ASSISTANT_SYSTEM
        if self.classifier == "ON_TOPIC" and kwargs["system"] == ASSISTANT_SYSTEM:
            from resumepilot_api.adapters.fake_llm import fake_intent
            return fake_intent(kwargs["messages"][-1]["content"])
        if kwargs["system"] == ANSWER_SYSTEM:
            self.streamed = True
            return json.dumps({"status": "answered", "points": self.points})
        return self.classifier


@pytest.mark.parametrize("points", [
    [point("Ada worked at Google.", "E1")],                  # an employer the file never names
    [point(TRUE, "E99")],                                    # an invented citation
    [point(TRUE)],                                           # no citation at all
    [point("DocPilot served 10,000 users with FastAPI.", "E1")],  # an invented metric
])
def test_unverified_points_are_neither_sent_nor_saved(client, make_user, monkeypatch, points):
    model = Model(points)
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid = setup_session(client, user)
    events = chat(client, user, sid, "Which of my projects used FastAPI?")
    assert model.streamed
    assert "couldn't verify" in text_of(events)
    assert events[-1][1]["task_type"] == "refused"  # kept out of later conversation context
    saved = history(client, user, sid)[-1]["content"]
    assert "Google" not in saved and "E99" not in saved and "10,000" not in saved


def test_a_partly_invented_answer_keeps_only_the_verified_points(client, make_user, monkeypatch):
    model = Model([point(TRUE, "E1"), point("You also deployed it on AWS Lambda.", "E1")])
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid = setup_session(client, user)
    text = text_of(chat(client, user, sid, "Which of my projects used FastAPI?"))
    assert TRUE in text and "[E1]" in text
    assert "AWS" not in text and "left out 1 statement" in text


def test_validated_tokens_are_emitted_only_after_verify(client, make_user, monkeypatch):
    model = Model([point(TRUE, "E1")])
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid = setup_session(client, user)
    events = chat(client, user, sid, "Which of my projects used FastAPI?")
    verified = next(i for i, (name, data) in enumerate(events) if name == "status" and data["stage"] == "verify")
    first_token = next(i for i, (name, _) in enumerate(events) if name == "token")
    assert verified < first_token
    assert "FastAPI" in text_of(events) and events[-1][1]["task_type"] == "qa"


def test_an_unusable_decision_does_not_run_any_action(client, make_user, monkeypatch):
    model = Model(["unrelated answer"], classifier="uncertain")
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid = setup_session(client, user)
    events = chat(client, user, sid, "For my role, what is the meaning of life?")
    assert events[-1][1]["task_type"] == "refused"
    assert not model.streamed
    assert "sources" not in [name for name, _ in events]


def test_invented_employment_and_jd_tools_cannot_reach_the_saved_resume(client, make_user, monkeypatch):
    class Inventive:
        async def complete(self, **kwargs):
            from resumepilot_api.adapters.fake_llm import fake_intent
            from resumepilot_api.agent.prompts import ASSISTANT_SYSTEM
            if kwargs["system"] == ASSISTANT_SYSTEM:
                return fake_intent(kwargs["messages"][-1]["content"])
            return json.dumps({
                "experience": [{"company": "Google", "title": "Engineer", "dates": "2024"}],
                "education": [{"institution": "Harvard", "degree": "PhD"}],
                "projects": [{"name": "DocPilot", "tech": ["FastAPI", "Kubernetes"],
                              "bullets": ["Saved $5M.", "Cut latency by 40%."]}],
                "skills": [{"label": "Tools", "items": ["Python", "Kubernetes"]}],
            })

    monkeypatch.setattr(chat_router, "get_llm", lambda: Inventive())
    user = make_user()
    sid = setup_session(client, user, notes=b"PROJECTS\nDocPilot\nCut latency by 40%.\nSKILLS\nPython FastAPI", jd="Google requires Kubernetes and a PhD.")
    out = output_event(tailor(client, user, sid))
    tex = client.get(f"/outputs/{out['output_id']}/tex", headers=user.headers).text
    for invented in ("Google", "Harvard", "PhD", "Kubernetes", "5M", "2024"):
        assert invented not in tex
    assert "40" in tex and "Python" in tex
    assert len(out["warnings"]) >= 4


def test_capacity_limit_returns_an_error_without_generation(client, make_user, monkeypatch):
    model = Model(["anything"])
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    monkeypatch.setattr(settings, "max_concurrent_generations", 1)
    user = make_user()
    sid = setup_session(client, user)
    with generation_capacity.reserve(1):
        events = chat(client, user, sid, "Tailor my resume for this JD")
    assert events == [("error", {"message": "The AI service is busy. Please try again shortly."})]
    assert not model.streamed


def test_generation_deadline_does_not_publish_partial_output(client, make_user, monkeypatch):
    class Slow(Model):
        async def complete(self, **kwargs):
            from resumepilot_api.agent.prompts import ANSWER_SYSTEM
            if kwargs["system"] == ANSWER_SYSTEM:
                await asyncio.sleep(5)
                return json.dumps({"status": "answered", "points": [point("unverified partial output", "E1")]})
            return await super().complete(**kwargs)

    monkeypatch.setattr(chat_router, "get_llm", lambda: Slow([]))
    monkeypatch.setattr(settings, "generation_timeout_seconds", 0.1)
    user = make_user()
    sid = setup_session(client, user)
    events = chat(client, user, sid, "Which of my projects used FastAPI?")
    assert events[-1][0] == "error"
    assert "took too long" in events[-1][1]["message"]
    assert "unverified partial output" not in text_of(events)


def test_a_deadline_that_passes_while_an_event_is_being_sent_still_ends_with_an_error(client, make_user, monkeypatch):
    to_sse = chat_router.to_sse

    def slow_connection(events):
        async def delayed():
            async for event in events:
                yield event
                await asyncio.sleep(0.15)
        return to_sse(delayed())

    monkeypatch.setattr(chat_router, "get_llm", lambda: Model([]))
    monkeypatch.setattr(chat_router, "to_sse", slow_connection)
    monkeypatch.setattr(settings, "generation_timeout_seconds", 0.1)
    user = make_user()
    sid = setup_session(client, user)
    events = chat(client, user, sid, "Which of my projects used FastAPI?")
    assert events[-1][0] == "error" and "took too long" in events[-1][1]["message"]


def test_readiness_checks_database_and_configured_local_model(client, monkeypatch):
    from resumepilot_api import main
    from resumepilot_api.adapters.local_llm import LocalStatus

    class Local:
        async def probe(self):
            return LocalStatus(False, False, "offline")

    monkeypatch.setattr(settings, "llm_mode", "local")
    monkeypatch.setattr(main, "get_local_llm", lambda: Local())
    assert client.get("/health").status_code == 200
    response = client.get("/ready")
    assert response.status_code == 503 and response.json()["dependency"] == "local_model"
    monkeypatch.setattr(main, "get_local_llm", lambda: None)
    assert client.get("/ready").status_code == 503


def test_production_never_selects_the_development_fake(monkeypatch):
    from resumepilot_api.core.providers import ApiNotConfigured, select_llm

    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(settings, "llm_provider", "auto")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    cloud, local = object(), object()
    assert select_llm("auto", cloud, local) is local
    with pytest.raises(ApiNotConfigured):
        select_llm("api", cloud, local)


def test_concurrent_tailoring_allocates_distinct_versions(client, make_user, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    # Exercise version allocation with both requests admitted, independently of
    # the developer's local Ollama capacity (which may intentionally be one).
    monkeypatch.setattr(settings, "max_concurrent_generations", 2)
    user = make_user()
    sid = setup_session(client, user, jd="Backend Engineer. Python and FastAPI required.")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: output_event(tailor(client, user, sid)), range(2)))
    assert sorted(result["version"] for result in results) == [1, 2]


class Scoped(Model):
    """The assistant lets the message through; the answer model judges it out of scope."""

    async def complete(self, **kwargs):
        from resumepilot_api.agent.prompts import ANSWER_SYSTEM
        if kwargs["system"] == ANSWER_SYSTEM:
            self.streamed = True
            return json.dumps({"status": "out_of_scope", "points": []})
        return await super().complete(**kwargs)


def test_the_answer_model_can_decline_what_the_assistant_let_through(client, make_user, monkeypatch):
    from resumepilot_api.agent.prompts import REFUSAL_OFF_TOPIC

    model = Scoped([])
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid = setup_session(client, user)
    events = chat(client, user, sid, "Who is the CEO of the company and what is their net worth?")
    assert model.streamed and text_of(events) == REFUSAL_OFF_TOPIC
    assert events[-1][1]["task_type"] == "refused"  # never becomes context for later turns


class NotAPosting(Model):
    """The assistant judges the saved job text to be something other than a job posting."""

    async def complete(self, **kwargs):
        from resumepilot_api.adapters.fake_llm import fake_intent, fake_reply
        from resumepilot_api.agent.prompts import ANSWER_SYSTEM, ASSISTANT_SYSTEM
        if kwargs["system"] == ASSISTANT_SYSTEM:
            decision = json.loads(fake_intent(kwargs["messages"][-1]["content"]))
            return json.dumps({**decision, "job_text": "not_a_job_posting"})
        if kwargs["system"] == ANSWER_SYSTEM:
            return await super().complete(**kwargs)
        return fake_reply(kwargs["system"], kwargs["messages"][-1]["content"])  # the second look, the build


def test_a_saved_text_that_is_not_a_job_posting_is_not_tailored_to(client, make_user, monkeypatch):
    from resumepilot_api.agent.prompts import NOT_A_JOB_POSTING

    model = NotAPosting([point(TRUE, "E1")])
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid = setup_session(client, user, jd="Boil 400 g spaghetti. Fry the garlic in butter. Add cream.")
    events = chat(client, user, sid, "Tailor my resume for this job")
    assert text_of(events) == NOT_A_JOB_POSTING and "output" not in [name for name, _ in events]
    gap = chat(client, user, sid, "What skills am I missing for this role?")
    assert text_of(gap) == NOT_A_JOB_POSTING
    # Questions about their own files don't need a job posting.
    answer = chat(client, user, sid, "Which of my projects used FastAPI?")
    assert "FastAPI" in text_of(answer) and answer[-1][1]["task_type"] == "qa"


def test_a_posting_that_opens_with_the_company_pitch_is_still_tailored_to(client, make_user, monkeypatch):
    """A small model judged a Stripe posting "not a job posting" from its opening "About Stripe"
    paragraph. That verdict is checked again, on the whole posting, before anyone is refused."""
    from resumepilot_api.agent.prompts import NOT_A_JOB_POSTING

    model = NotAPosting([point(TRUE, "E1")])
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    jd = ("Who we are\nAbout Acme\n\n" + "Acme builds programmable infrastructure for businesses. " * 20
          + "\n\nMinimum requirements\n\nA Bachelor's degree in computer science and experience with Python.")
    sid = setup_session(client, user, jd=jd)
    events = chat(client, user, sid, "Tailor my resume for this job")
    assert text_of(events) != NOT_A_JOB_POSTING and "output" in [name for name, _ in events]
