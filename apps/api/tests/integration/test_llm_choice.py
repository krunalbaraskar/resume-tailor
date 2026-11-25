from resumepilot_api.adapters.fake_llm import fake_intent

"""Choosing between the cloud API and a local model, and falling back from one to the other."""

import json

import pytest
from test_chat import NOTES, setup_session, text_of

from resumepilot_api.adapters.local_llm import LocalStatus
from resumepilot_api.core.config import settings
from resumepilot_api.http.routers import chat as chat_router
from resumepilot_api.http.routers import llm as llm_router
from resumepilot_api.ports.llm import LLMBusyError, LLMQuotaError, used_model

JD = "Backend Engineer\nNeed FastAPI, pgvector and Docker."
QUOTA_TEXT = "Your Gemini API daily limit is used up (20 requests per day for gemini-3.6-flash on the free tier). It resets in about 11h 48m."


class ApiOutOfQuota:
    async def complete(self, **kwargs):
        raise LLMQuotaError(QUOTA_TEXT, 42480)

    async def stream(self, **kwargs):
        raise LLMQuotaError(QUOTA_TEXT, 42480)
        yield ""  # pragma: no cover


class ApiWorks:
    async def complete(self, *, system, messages, max_tokens, effort="low"):
        from resumepilot_api.agent.prompts import CLASSIFIER_SYSTEM
        return fake_intent(messages[-1]["content"]) if system == CLASSIFIER_SYSTEM else "invalid repair"

    async def stream(self, **kwargs):
        used_model.set("Gemini · stub")
        yield "DocPilot is a RAG platform built with FastAPI and pgvector. [E1]"


class LocalStub:
    supports_json = True

    def __init__(self, budget=None, status=None, error=None):
        if budget:
            self.input_char_budget = budget
        self._status = status or LocalStatus(True, True, "stub is ready")
        self._error = error
        self.prompts = []

    async def complete(self, *, system, messages, max_tokens, effort="low", json_mode=False):
        if self._error:
            raise self._error
        content = messages[-1]["content"]
        self.prompts.append(content)
        used_model.set("Local · stub")
        if "Build a tailored resume for the user" in content:
            assert json_mode  # the resume builder asks local models for JSON mode
            return json.dumps({"header": {"name": "Ada"}, "projects": [{"name": "DocPilot", "bullets": ["DocPilot is a RAG platform built with FastAPI and pgvector."]}], "skills": [{"label": "L", "items": ["Python"]}]})
        from resumepilot_api.agent.prompts import CLASSIFIER_SYSTEM
        return fake_intent(messages[-1]["content"]) if system == CLASSIFIER_SYSTEM else "invalid repair"

    async def stream(self, *, system, messages, max_tokens, effort="medium", json_mode=False):
        if self._error:
            raise self._error
        self.prompts.append(messages[-1]["content"])
        used_model.set("Local · stub")
        yield "DocPilot is a RAG platform "
        yield "built with FastAPI and pgvector. [E1]"

    async def probe(self):
        return self._status


@pytest.fixture(autouse=True)
def fresh_probe_cache(monkeypatch):
    from resumepilot_api.adapters.fake_llm import FakeLLM
    from resumepilot_api.agent import graph
    from resumepilot_api.services.guard import check_scope

    async def allowed(text, llm, context=""):
        return await check_scope(text, FakeLLM(), context)

    # Provider selection tests isolate generation failures from the independent classifier.
    monkeypatch.setattr(graph, "check_scope", allowed)
    llm_router._probe_cache.clear()
    yield
    llm_router._probe_cache.clear()


def use(monkeypatch, api, local):
    monkeypatch.setattr(chat_router, "get_llm", lambda: api)
    monkeypatch.setattr(chat_router, "get_local_llm", lambda: local)
    monkeypatch.setattr(llm_router, "get_local_llm", lambda: local)


def ask(client, user, sid, llm, content="Which of my projects used FastAPI?"):
    r = client.post(
        "/messages", json={"session_id": sid, "content": content, "llm": llm}, headers=user.headers
    )
    return r


def events_of(response):
    from test_chat import parse_sse

    assert response.status_code == 200, response.text
    return parse_sse(response.text)


def model_label(events):
    return next((d["label"] for e, d in events if e == "model"), None)


# --- what the picker shows -------------------------------------------------------------------


def test_options_need_a_login(client):
    assert client.get("/llm/options").status_code == 401


def test_with_no_local_model_there_is_nothing_to_choose_between(client, make_user, monkeypatch):
    use(monkeypatch, ApiWorks(), None)
    body = client.get("/llm/options", headers=make_user().headers).json()
    assert body["default"] == "api" and [o["id"] for o in body["options"]] == ["api"]


def test_with_a_local_model_there_are_three_choices(client, make_user, monkeypatch):
    use(monkeypatch, ApiWorks(), LocalStub())
    monkeypatch.setattr(settings, "local_llm_model", "qwen2.5:7b-instruct")
    body = client.get("/llm/options", headers=make_user().headers).json()
    assert [o["id"] for o in body["options"]] == ["auto", "api", "local"]
    assert all(o["available"] for o in body["options"])
    local = body["options"][2]
    assert "qwen2.5:7b-instruct" in local["label"] and local["detail"] == "stub is ready"
    assert body["default"] == "auto"


def test_an_unavailable_local_model_is_shown_as_such_and_never_the_default(client, make_user, monkeypatch):
    down = LocalStub(status=LocalStatus(False, False, "Not running. Start Ollama."))
    use(monkeypatch, ApiWorks(), down)
    monkeypatch.setattr(settings, "llm_mode", "local")  # the server asked for local...
    body = client.get("/llm/options", headers=make_user().headers).json()
    local = next(o for o in body["options"] if o["id"] == "local")
    assert local["available"] is False and "Start Ollama" in local["detail"]
    assert body["default"] == "auto"  # ...but it isn't usable, so don't default to it


# --- each choice --------------------------------------------------------------------------------


def test_api_only_uses_the_api_and_never_the_local_model(client, make_user, monkeypatch):
    local = LocalStub()
    use(monkeypatch, ApiOutOfQuota(), local)
    user = make_user()
    sid = setup_session(client, user)
    events = events_of(ask(client, user, sid, "api"))
    assert events[-1][0] == "error" and "daily limit is used up" in events[-1][1]["message"]
    assert local.prompts == []  # the person said API only


def test_local_only_uses_the_local_model_even_when_the_api_works(client, make_user, monkeypatch):
    use(monkeypatch, ApiWorks(), LocalStub())
    user = make_user()
    sid = setup_session(client, user)
    events = events_of(ask(client, user, sid, "local"))
    assert text_of(events) == "DocPilot is a RAG platform built with FastAPI and pgvector. [E1]" and model_label(events) == "Local · stub"


def test_picking_local_without_one_set_up_is_a_clear_error(client, make_user, monkeypatch):
    use(monkeypatch, ApiWorks(), None)
    user = make_user()
    sid = setup_session(client, user)
    r = ask(client, user, sid, "local")
    assert r.status_code == 400 and "LOCAL_LLM_MODEL" in r.json()["detail"]


def test_an_unknown_choice_is_rejected(client, make_user, monkeypatch):
    use(monkeypatch, ApiWorks(), None)
    user = make_user()
    sid = setup_session(client, user)
    assert ask(client, user, sid, "somewhere-else").status_code == 422


def test_no_choice_means_the_servers_default(client, make_user, monkeypatch):
    use(monkeypatch, ApiWorks(), LocalStub())
    monkeypatch.setattr(settings, "llm_mode", "local")
    user = make_user()
    sid = setup_session(client, user)
    r = client.post(
        "/messages", json={"session_id": sid, "content": "Which of my projects used FastAPI?"}, headers=user.headers
    )
    assert text_of(events_of(r)) == "DocPilot is a RAG platform built with FastAPI and pgvector. [E1]"


# --- falling back (auto) ------------------------------------------------------------------------


def test_auto_answers_from_the_api_when_it_works(client, make_user, monkeypatch):
    local = LocalStub()
    use(monkeypatch, ApiWorks(), local)
    user = make_user()
    sid = setup_session(client, user)
    events = events_of(ask(client, user, sid, "auto"))
    assert text_of(events) == "DocPilot is a RAG platform built with FastAPI and pgvector. [E1]" and model_label(events) == "Gemini · stub"
    assert local.prompts == []


def test_auto_falls_back_to_the_local_model_when_the_api_is_out_of_quota(client, make_user, monkeypatch):
    use(monkeypatch, ApiOutOfQuota(), LocalStub())
    user = make_user()
    sid = setup_session(client, user)
    events = events_of(ask(client, user, sid, "auto"))
    assert text_of(events) == "DocPilot is a RAG platform built with FastAPI and pgvector. [E1]"
    assert model_label(events) == "Local · stub"  # the chat tells you which model answered
    assert events[-1][0] == "done"


def test_the_resume_builder_falls_back_too_and_uses_json_mode(client, make_user, monkeypatch):
    use(monkeypatch, ApiOutOfQuota(), LocalStub())
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)
    events = events_of(ask(client, user, sid, "auto", "make resume"))
    out = next(d for e, d in events if e == "output")
    assert out["version"] == 1 and out["has_pdf"] is True
    assert model_label(events) == "Local · stub"


def test_when_both_fail_the_message_explains_both(client, make_user, monkeypatch):
    down = LocalStub(error=LLMBusyError("refused", user_message="The local model isn't running. Start Ollama."))
    use(monkeypatch, ApiOutOfQuota(), down)
    user = make_user()
    sid = setup_session(client, user)
    events = events_of(ask(client, user, sid, "auto"))
    said = events[-1][1]["message"]
    assert events[-1][0] == "error"
    assert "daily limit is used up" in said and "isn't running" in said and "Start Ollama" in said


def test_a_local_model_that_is_not_running_says_so_when_chosen_alone(client, make_user, monkeypatch):
    down = LocalStub(error=LLMBusyError("refused", user_message="The local model isn't running. Start Ollama."))
    use(monkeypatch, ApiWorks(), down)
    user = make_user()
    sid = setup_session(client, user)
    events = events_of(ask(client, user, sid, "local"))
    assert events[-1][0] == "error" and "Start Ollama" in events[-1][1]["message"]
    assert "overloaded" not in events[-1][1]["message"]  # not the cloud-overload wording


# --- a small context window --------------------------------------------------------------------


def test_prompts_are_trimmed_to_fit_a_small_local_model(client, make_user, monkeypatch):
    big_notes = "\n\n".join(f"PROJECTS\nProject {i} " + ("built a service with FastAPI and pgvector " * 60) for i in range(14))
    small = LocalStub(budget=6_000)
    use(monkeypatch, ApiWorks(), small)
    user = make_user()
    sid = setup_session(client, user, notes=big_notes.encode(), jd=JD)

    sources = next(d["sources"] for e, d in events_of(ask(client, user, sid, "local")) if e == "sources")
    assert 1 <= len(sources) <= 3  # eight chunks were found, but only what fits is sent

    roomy = LocalStub()  # no budget: a model with a huge window gets everything retrieved
    use(monkeypatch, ApiWorks(), roomy)
    sources = next(d["sources"] for e, d in events_of(ask(client, user, sid, "local")) if e == "sources")
    assert len(sources) == 8
