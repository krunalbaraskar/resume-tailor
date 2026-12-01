import json
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from test_chat import chat, setup_session
from test_tailor_and_outputs import output_event

from resumepilot_api.adapters.fake_llm import decision_reply
from resumepilot_api.adapters.orm import Output, ResumeSession
from resumepilot_api.agent.prompts import ASSISTANT_SYSTEM
from resumepilot_api.core.config import settings
from resumepilot_api.domain.latex_render import render_tex
from resumepilot_api.domain.resume import Resume
from resumepilot_api.http.routers import chat as chat_router


def seed(client, user, resume):
    sid = setup_session(client, user, jd="Backend Developer. Python required.")
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        session = db.get(ResumeSession, uuid.UUID(sid))
        db.add(Output(session_id=session.id, user_id=session.user_id, version=1,
                      tex="original", pdf=b"original", resume=resume, warnings=[]))
        db.commit()
    engine.dispose()
    return sid


class Interpreter:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []

    async def complete(self, **kwargs):
        from resumepilot_api.services.removal_targets import EXTRACTION_SYSTEM
        if kwargs["system"] == EXTRACTION_SYSTEM:
            return json.dumps({"targets": self.decision.get("remove_targets", [{"section": "projects", "reference": kwargs["messages"][0]["content"]}])})
        assert kwargs["system"] == ASSISTANT_SYSTEM, "An edit must not regenerate the whole resume"
        self.calls.append(json.loads(kwargs["messages"][0]["content"]))
        decision = dict(self.decision)
        if decision.get("edit") == "remove" and "remove_targets" not in decision:
            decision["remove_targets"] = [{"section": "projects", "reference": self.calls[-1]["request"]}]
        return decision_reply(**{key: value for key, value in decision.items() if key not in ("remove_ids", "remove_targets")})


class TexCompiler:
    async def compile(self, tex):
        return tex.encode()


def current_resume():
    return {"header": {"name": "Ada Example"}, "projects": [
        {"name": name, "bullets": [f"{name} original bullet {i}" for i in range(8)]}
        for name in ("Amazon ML Challenge", "Task API", "Data Pipeline")
    ], "skills": [{"label": "Languages", "items": ["Python"]}]}


def test_under_one_page_creates_a_measured_new_version_without_full_generation(client, make_user, monkeypatch):
    from resumepilot_api.services import answering

    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "fit", "target_pages": 1})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    monkeypatch.setattr(chat_router, "get_compiler", lambda: TexCompiler())
    monkeypatch.setattr(answering, "count_pages", lambda pdf: 1 + pdf.count(b"\\resumeItem{") // 5)
    user = make_user()
    sid = seed(client, user, current_resume())
    out = output_event(chat(client, user, sid, "need the resume to be under 1 page ."))
    assert out["version"] == 2 and out["has_pdf"]
    tex = client.get(f"/outputs/{out['output_id']}/tex", headers=user.headers).text
    assert tex.count("\\resumeItem{") < 5 and "Ada Example" in tex
    assert len(llm.calls) == 1
    assert "Amazon ML Challenge" in json.dumps(llm.calls[0]["resume"])


def test_remove_amazon_ml_is_applied_to_current_version_and_does_not_restore_it(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "remove", "remove_ids": ["P1"]})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, current_resume())
    out = output_event(chat(client, user, sid, "remove the Amazon ML challenge project from the resume ."))
    tex = client.get(f"/outputs/{out['output_id']}/tex", headers=user.headers).text
    assert out["version"] == 2
    assert "Amazon" not in tex and "Task API" in tex and "Data Pipeline" in tex
    assert "Task API original bullet 7" in tex
    assert len(llm.calls) == 1


def test_unmet_page_limit_does_not_save_a_successful_version(client, make_user, monkeypatch):
    from resumepilot_api.services import answering

    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "fit", "target_pages": 1})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    monkeypatch.setattr(chat_router, "get_compiler", lambda: TexCompiler())
    monkeypatch.setattr(answering, "count_pages", lambda pdf: 2)
    user = make_user()
    sid = seed(client, user, current_resume())
    events = chat(client, user, sid, "one page please")
    assert events[-1][0] == "error" and "previous version is unchanged" in events[-1][1]["message"]
    assert not any(name == "output" for name, _ in events)
    versions = client.get("/outputs", params={"session_id": sid}, headers=user.headers).json()
    assert [entry["version"] for entry in versions] == [1]


def test_unmeasurable_pdf_does_not_claim_the_page_limit_was_met(client, make_user, monkeypatch):
    from resumepilot_api.services import answering

    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "fit", "target_pages": 1})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    monkeypatch.setattr(answering, "count_pages", lambda pdf: None)
    user = make_user()
    sid = seed(client, user, current_resume())
    events = chat(client, user, sid, "fit it onto a page")
    assert events[-1][0] == "error" and "measure" in events[-1][1]["message"]
    assert not any(name == "output" for name, _ in events)


def test_legacy_tex_only_resume_is_edited_without_regenerating_and_without_losing_other_sections(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "remove", "remove_ids": ["P1"]})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    baseline = current_resume()
    baseline["education"] = [{"institution": "Example University", "degree": "BSc"}]
    sid = seed(client, user, baseline)
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        prior = db.query(Output).filter(Output.session_id == uuid.UUID(sid)).one()
        prior.resume, prior.tex = None, render_tex(Resume.model_validate(baseline))
        prior_id = str(prior.id)
        db.commit()
    response = client.post("/messages", headers=user.headers, json={
        "session_id": sid, "base_output_id": prior_id,
        "content": "remove the Amazon ML challenge project from the resume .",
    })
    from test_chat import parse_sse
    out = output_event(parse_sse(response.text))
    with Session(engine) as db:
        result = db.get(Output, uuid.UUID(out["output_id"])).resume
        assert db.get(Output, uuid.UUID(prior_id)).resume is None  # history was not rewritten
    engine.dispose()
    expected = Resume.model_validate(baseline).model_dump()
    expected["projects"].pop(0)
    assert result == expected
    assert len(llm.calls) == 1


def test_selected_older_version_is_the_edit_base_even_when_a_sparse_newer_version_exists(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "remove", "remove_ids": ["P1"]})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, current_resume())
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        prior = db.query(Output).filter(Output.session_id == uuid.UUID(sid)).one()
        prior_id = str(prior.id)
        db.add(Output(session_id=prior.session_id, user_id=prior.user_id, version=2, tex="sparse",
                      pdf=b"pdf", resume={"skills": [{"label": "Languages", "items": ["Python"]}]}, warnings=[]))
        db.commit()
    from test_chat import parse_sse
    response = client.post("/messages", headers=user.headers, json={
        "session_id": sid, "base_output_id": prior_id, "content": "remove the Amazon project",
    })
    out = output_event(parse_sse(response.text))
    with Session(engine) as db:
        result = db.get(Output, uuid.UUID(out["output_id"])).resume
    engine.dispose()
    assert out["version"] == 3
    assert [project["name"] for project in result["projects"]] == ["Task API", "Data Pipeline"]


def test_a_version_from_another_session_cannot_be_used_as_an_edit_base(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "remove", "remove_ids": ["P1"]})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    first, second = seed(client, user, current_resume()), seed(client, user, current_resume())
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        other = str(db.query(Output).filter(Output.session_id == uuid.UUID(second)).one().id)
    engine.dispose()
    from test_chat import parse_sse
    response = client.post("/messages", headers=user.headers, json={
        "session_id": first, "base_output_id": other, "content": "remove my first project",
    })
    timeline = parse_sse(response.text)
    assert timeline[-1][0] == "error"
    assert not llm.calls


@pytest.mark.parametrize("edit", ["fit"])
def test_page_limit_discards_stray_removal_ids_in_a_non_deletion_plan(client, make_user, monkeypatch, edit):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": edit, "target_pages": 1,
                       "remove_ids": ["P1", "P2", "P3"]})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, current_resume())
    out = output_event(chat(client, user, sid, "need the resume under 1 page"))
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        result = db.get(Output, uuid.UUID(out["output_id"])).resume
    engine.dispose()
    assert [entry["name"] for entry in result["projects"]] == ["Amazon ML Challenge", "Task API", "Data Pipeline"]


def test_an_edit_the_model_cannot_plan_changes_nothing(client, make_user, monkeypatch):
    """The whole resume is never regenerated for an edit, so a bad reply has nothing to discard."""
    class BadRewrite:
        async def complete(self, **kwargs):
            if kwargs["system"] == ASSISTANT_SYSTEM:
                return decision_reply(task="tailor", edit="rewrite", entries=["P1"], additions="some")
            return json.dumps({"skills": [{"label": "Languages", "items": ["Python"]}]})

    monkeypatch.setattr(chat_router, "get_llm", lambda: BadRewrite())
    user = make_user()
    sid = seed(client, user, current_resume())
    events = chat(client, user, sid, "rephrase the summary for this role")
    assert "didn't change anything" in "".join(data["text"] for event, data in events if event == "token")
    assert not any(event == "output" for event, _ in events)
    assert len(client.get("/outputs", params={"session_id": sid}, headers=user.headers).json()) == 1


def test_wrong_existing_work_id_cannot_replace_a_missing_project_target(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "remove", "target_pages": 1,
                       "remove_ids": ["W1"], "remove_targets": [{"section": "projects", "reference": "Amazon ML challenge project"}]})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    baseline = {"header": {"name": "Ada Example"}, "experience": [{"company": "Success Numbers LLC", "bullets": ["Built a service."]}],
                "skills": [{"label": "Languages", "items": ["Python"]}]}
    sid = seed(client, user, baseline)
    events = chat(client, user, sid, "remove the Amazon ML challenge project from the resume and make resume 1 page .")
    out = output_event(events)
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        result = db.get(Output, uuid.UUID(out["output_id"])).resume
    engine.dispose()
    assert result == Resume.model_validate(baseline).model_dump()
    assert result["experience"][0]["company"] == "Success Numbers LLC"


def test_incomplete_selected_draft_is_never_edited_into_another_incomplete_version(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "remove", "target_pages": 1, "remove_ids": ["W1"]})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, {"header": {"name": "Ada Example"}, "experience": [{"company": "Success Numbers LLC"}],
                              "skills": [{"label": "Languages", "items": ["Python"]}]})
    events = chat(client, user, sid, "remove the Amazon ML challenge project from the resume and make resume 1 page .")
    assert not any(event == "output" for event, _ in events)
    assert "incomplete" in "".join(data["text"] for event, data in events if event == "token")
    versions = client.get("/outputs", params={"session_id": sid}, headers=user.headers).json()
    assert len(versions) == 1 and versions[0]["usable"] is False


def test_default_good_resume_restores_a_complete_snapshot_instead_of_generating_from_sparse_latest(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "restore", "restore_version": 1})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, current_resume())
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        original = db.query(Output).filter(Output.session_id == uuid.UUID(sid)).one()
        good_data, good_pdf, good_tex = original.resume, original.pdf, original.tex
        bad = Output(session_id=original.session_id, user_id=original.user_id, version=2, tex="incomplete",
                     pdf=b"incomplete", resume={"skills": [{"label": "Languages", "items": ["Python"]}]}, warnings=[])
        db.add(bad)
        db.commit()
        bad_id = str(bad.id)
    from test_chat import parse_sse
    response = client.post("/messages", headers=user.headers, json={"session_id": sid, "base_output_id": bad_id,
                                                                  "content": "return me the default good resume for this internship ."})
    out = output_event(parse_sse(response.text))
    with Session(engine) as db:
        restored = db.get(Output, uuid.UUID(out["output_id"]))
        assert restored.resume == Resume.model_validate(good_data).model_dump()
        assert restored.pdf == good_pdf and restored.tex == good_tex
    engine.dispose()
    assert out["version"] == 3 and len(llm.calls) == 1


def test_first_generation_of_a_skills_only_document_does_not_publish_a_successful_resume(client, make_user, monkeypatch):
    class SparseModel:
        async def complete(self, **kwargs):
            if kwargs["system"] == ASSISTANT_SYSTEM:
                return decision_reply(task="tailor", edit="rebuild")
            return json.dumps({"skills": [{"label": "Languages", "items": ["Python"]}]})

    monkeypatch.setattr(chat_router, "get_llm", lambda: SparseModel())
    user = make_user()
    sid = setup_session(client, user, jd="Backend developer")
    events = chat(client, user, sid, "Build my resume for this job")
    assert not any(event == "output" for event, _ in events)
    assert client.get("/outputs", params={"session_id": sid}, headers=user.headers).json() == []


@pytest.mark.parametrize("request_text,expected_name,model_version", [
    ("return me the default good resume for this internship .", "Newer Complete", 1),
    ("restore version 1", "Amazon ML Challenge", 1),
    ("restore version 1", "Amazon ML Challenge", 999),
])
def test_restore_version_number_requires_evidence_in_the_current_request(client, make_user, monkeypatch, request_text, expected_name, model_version):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "restore", "restore_version": model_version})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, current_resume())
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        first = db.query(Output).filter(Output.session_id == uuid.UUID(sid)).one()
        newer = current_resume()
        newer["projects"][0]["name"] = "Newer Complete"
        db.add(Output(session_id=first.session_id, user_id=first.user_id, version=2, tex="newer complete", pdf=b"pdf", resume=newer, warnings=[]))
        bad = Output(session_id=first.session_id, user_id=first.user_id, version=3, tex="incomplete", pdf=b"pdf",
                     resume={"skills": [{"label": "Languages", "items": ["Python"]}]}, warnings=[])
        db.add(bad)
        db.commit()
        bad_id = str(bad.id)
    from test_chat import parse_sse
    response = client.post("/messages", headers=user.headers, json={"session_id": sid, "base_output_id": bad_id, "content": request_text})
    out = output_event(parse_sse(response.text))
    with Session(engine) as db:
        result = db.get(Output, uuid.UUID(out["output_id"])).resume
    engine.dispose()
    assert result["projects"][0]["name"] == expected_name


def test_earlier_messages_are_loaded_only_when_a_message_cannot_stand_alone(client, make_user, monkeypatch):
    class Unsure:
        def __init__(self):
            self.seen = []

        async def complete(self, **kwargs):
            payload = json.loads(kwargs["messages"][0]["content"])
            self.seen.append(payload)
            if "recent_messages" in payload or payload["request"] != "do that again":
                return decision_reply(allowed=False)
            return decision_reply(task="tailor", action="ask", reply="Which part?")

    llm = Unsure()
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, current_resume())
    chat(client, user, sid, "fill the page")
    chat(client, user, sid, "do that again")
    assert ["recent_messages" in payload for payload in llm.seen] == [False, False, True]
    assert llm.seen[-1]["recent_messages"] == ["fill the page"]
