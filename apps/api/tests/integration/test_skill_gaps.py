"""Skill gaps compare complete owned uploads, not only a selected resume/retrieval window."""

import io
import json
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from test_chat import chat, text_of

from resumepilot_api.adapters.orm import Output
from resumepilot_api.agent import prompts
from resumepilot_api.core.config import settings
from resumepilot_api.domain.latex_render import render_tex
from resumepilot_api.domain.resume import Resume
from resumepilot_api.http.routers import chat as chat_router

JD = """Job Title: Backend Engineer
Requirements
Programming in C++, Python or Java.
Working knowledge of relational databases and SQL (MySQL or Postgres).
Write unit and integration tests.
Learn monitoring and alerting with tools such as Datadog.
"""


class ComparisonModel:
    supports_json = True
    supports_json_schema = True

    def __init__(self, fault=None):
        self.fault = fault
        self.comparison_calls = []

    async def complete(self, *, system, messages, **kwargs):
        if system == prompts.ASSISTANT_SYSTEM:
            from resumepilot_api.adapters.fake_llm import decision_reply
            return decision_reply(task="gap")
        payload = json.loads(messages[0]["content"])
        if system == prompts.EXTRACT_SYSTEM:
            return json.dumps({"entries": []})
        if system == prompts.GAP_REQUIREMENTS_SYSTEM:
            return json.dumps({"requirements": [
                {"id": s["id"], "label": s["text"].rstrip("."),
                 "importance": "learn" if s["text"].startswith("Learn") else "must"}
                for s in payload["statements"] if "Job Title" not in s["text"]]})
        assert system == prompts.GAP_ASSESS_SYSTEM, "Gap comparison must use the typed comparison service"
        self.comparison_calls.append(payload)
        rows = []
        for requirement in payload["requirements"]:
            quote = requirement["text"].casefold()
            if "datadog" in quote:
                row = {"requirement_id": requirement["id"], "status": "not_documented", "evidence_ids": [],
                       "missing": ["Datadog"], "advice": "Mention any monitoring you have set up."}
            else:
                term = "C++" if "programming" in quote else "PostgreSQL reporting API" if "databases" in quote else "unit tests"
                fact = next(fact for fact in payload["facts"] if term.casefold() in fact["text"].casefold())
                partial = "integration tests" in quote
                row = {"requirement_id": requirement["id"], "status": "partial" if partial else "documented",
                       "evidence_ids": [fact["id"]], "missing": ["integration tests"] if partial else []}
            if self.fault == "unknown_fact" and row["status"] != "not_documented":
                row["evidence_ids"] = ["F999999"]
            rows.append(row)
        return json.dumps({"assessments": [] if self.fault == "empty" else rows})


def upload(client, user, sid, name, data, kind="context"):
    response = client.post("/files", headers=user.headers, data={"session_id": sid, "kind": kind},
                           files={"file": (name, io.BytesIO(data))})
    assert response.status_code == 201, response.text


def source_session(client, user):
    sid = client.post("/sessions", headers=user.headers, json={"name": "Skill comparison integration"}).json()["id"]
    client.patch(f"/sessions/{sid}", headers=user.headers, json={"jd_text": JD})
    base = Resume.model_validate({
        "header": {"name": "Ada Example", "email": "ada@example.com"},
        "education": [{"institution": "Example University", "degree": "BSc Computer Science"}],
        "experience": [{"company": "Acme Labs", "title": "Software Engineer Intern", "dates": "2025",
                        "bullets": ["Built a Python REST API and wrote unit tests."]}],
        "projects": [{"name": "Parser", "bullets": ["Implemented a C++ parser."]}],
        "skills": [{"label": "Languages", "items": ["C++", "Python"]}],
    })
    upload(client, user, sid, "resume.tex", render_tex(base).encode(), "base")
    upload(client, user, sid, "environment_notes.md", b"# Vendor notes\nThe vendor plans to use Datadog. I did not configure or use Datadog.\n")
    upload(client, user, sid, "zz_last_project.md", b"# Projects\n## Reporting API\nTechnology: PostgreSQL, SQL\nYear: 2025\n- Built a PostgreSQL reporting API.\n")
    # The active generated resume intentionally omits C++ and the late project.
    current = Resume.model_validate({"header": {"name": "Ada Example"},
                                     "projects": [{"name": "Selected Python API", "bullets": ["Built a Python REST API."]}],
                                     "skills": [{"label": "Languages", "items": ["Python"]}]})
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        from resumepilot_api.adapters.orm import ResumeSession
        session = db.get(ResumeSession, uuid.UUID(sid))
        db.add(Output(session_id=session.id, user_id=session.user_id, version=1,
                      tex=render_tex(current), pdf=None, resume=current.model_dump(), warnings=[]))
        db.commit()
    engine.dispose()
    return sid


def test_gap_analysis_compares_original_and_late_uploads_instead_of_refusing_an_in_scope_request(client, make_user, monkeypatch):
    llm = ComparisonModel()
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = source_session(client, user)
    before = client.get("/outputs", headers=user.headers, params={"session_id": sid}).json()
    events = chat(client, user, sid, "What skills am I missing for this role?")
    answer = text_of(events)
    assert events[-1][1]["task_type"] == "gap"
    assert "Datadog" in answer and "not shown in your files" in answer.casefold()
    assert "partly documented" in answer.casefold() and "Not shown: integration tests" in answer
    assert "PostgreSQL reporting API" in answer
    assert "C++" in answer and "[JD]" in answer and "[E" in answer
    assert "That isn't in your files or the job description." not in answer
    assert "You lack Datadog" not in answer
    all_facts = [fact["text"] for call in llm.comparison_calls for fact in call["facts"]]
    assert any("C++" in fact for fact in all_facts)
    assert any("PostgreSQL reporting API" in fact for fact in all_facts)
    # A verbatim negative/vendor passage can remain evidence; it must not become
    # a standalone positive candidate skill during catalogue construction.
    assert "Datadog" not in all_facts
    assert client.get("/outputs", headers=user.headers, params={"session_id": sid}).json() == before


@pytest.mark.parametrize("fault", ["unknown_fact", "empty"])
def test_invalid_gap_comparison_fails_explicitly_instead_of_publishing_a_successful_abstention(client, make_user, monkeypatch, fault):
    monkeypatch.setattr(chat_router, "get_llm", lambda: ComparisonModel(fault))
    user = make_user()
    sid = source_session(client, user)
    events = chat(client, user, sid, "What skills am I missing for this role?")
    assert events[-1][0] == "error"
    assert "That isn't in your files or the job description." not in text_of(events)
    assert not any(event == "output" for event, _ in events)
