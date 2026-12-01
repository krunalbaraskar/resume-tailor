import io
import json
import uuid

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from test_chat import chat, parse_sse, setup_session
from test_resume_revisions import Interpreter, TexCompiler, seed
from test_tailor_and_outputs import output_event

from resumepilot_api.adapters.orm import Output
from resumepilot_api.agent.prompts import ASSISTANT_SYSTEM
from resumepilot_api.core.config import settings
from resumepilot_api.http.routers import chat as chat_router
from resumepilot_api.ports.llm import LLMQuotaError
from resumepilot_api.services import answering


def resume_pdf():
    """An actual text PDF, with separately positioned columns and a wrapped bullet."""
    rows = [
        ("Ada Example", ""), ("+1 555 010 0200 | ada@example.com", ""),
        ("Education", ""), ("Example University", "Example City"),
        ("BSc Computer Science", "2023 - 2027"),
        ("Work Experience", ""), ("Acme Labs", "Remote"),
        ("Software Engineer Intern", "Dec 2025 - Jan 2026"),
        ("-Developed a Python API that processed", ""), ("   2,000 documents with input validation.", ""),
        ("-Deployed the application using Docker.", ""),
        ("Projects", ""), ("Task API", "Python, Docker"), ("Personal Project", "2025"),
        ("-Implemented rate limiting for 500 users.", ""),
        ("Skills", ""), ("Languages:Python, SQL", ""),
        ("Achievements", ""), ("-Programming Prize:Won a local contest.", "2025"),
        ("Coursework", ""), ("-Data Structures, Linear Algebra", ""),
    ]
    commands = []
    for i, (left, right) in enumerate(rows):
        for x, value in ((36, left), (385, right)):
            value = value.replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")
            if value:
                commands.append(f"BT /F1 10 Tf {x} {750-i*18} Td ({value}) Tj ET")
    stream = "\n".join(commands)
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
               f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    data, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n"
    data += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    return data + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()


def upload_base(client, user, sid):
    data = resume_pdf()
    response = client.post("/files", headers=user.headers, data={"session_id": sid, "kind": "base"},
                           files={"file": ("original.pdf", io.BytesIO(data), "application/pdf")})
    assert response.status_code == 201, response.text
    files = client.get("/files", params={"session_id": sid}, headers=user.headers).json()
    assert next(file for file in files if file["kind"] == "base")["status"] == "ready"
    return data


def saved(output_id):
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        output = db.get(Output, uuid.UUID(output_id))
        result = output.resume, bytes(output.pdf), output.tex
    engine.dispose()
    return result


def assert_original_content(resume):
    assert resume["header"]["name"] == "Ada Example"
    assert len(resume["education"]) == len(resume["experience"]) == len(resume["projects"]) == 1
    assert resume["experience"][0]["bullets"] == [
        "Developed a Python API that processed 2,000 documents with input validation.",
        "Deployed the application using Docker.",
    ]
    assert resume["projects"][0]["bullets"] == ["Implemented rate limiting for 500 users."]
    assert resume["achievements"][0]["description"] == "Won a local contest."
    assert resume["skills"][-1] == {"label": "Coursework", "items": ["Data Structures", "Linear Algebra"]}


@pytest.mark.parametrize("corrupt_snapshot", [False, True])
def test_restore_uses_uploaded_pdf_when_no_complete_saved_resume_exists(client, make_user, monkeypatch, corrupt_snapshot):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "restore"})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, {"skills": [{"label": "Languages", "items": ["Python"]}]})
    original_pdf = upload_base(client, user, sid)
    if corrupt_snapshot:
        engine = create_engine(settings.database_url)
        with Session(engine) as db:
            row = db.scalar(select(Output).where(Output.session_id == uuid.UUID(sid)))
            row.resume, row.tex = None, "unreadable legacy draft"
            db.commit()
        engine.dispose()
    result = output_event(chat(client, user, sid, "restore resume"))
    resume, pdf, tex = saved(result["output_id"])
    assert_original_content(resume)
    assert pdf == original_pdf  # restoration must not regenerate or lose original content
    assert "2,000" in tex
    assert llm.calls[0]["uploaded_resume"]
    versions = client.get("/outputs", params={"session_id": sid}, headers=user.headers).json()
    assert len(versions) == 2 and versions[0]["usable"] is True and versions[1]["usable"] is False


@pytest.mark.parametrize("invented_facts", [False, True])
def test_invalid_fresh_role_selection_does_not_publish_the_original_as_a_successful_tailored_resume(client, make_user, monkeypatch, invented_facts):
    class SparseBuilder:
        async def complete(self, **kwargs):
            if kwargs["system"] == ASSISTANT_SYSTEM:
                from resumepilot_api.adapters.fake_llm import decision_reply
                return decision_reply(task="tailor", edit="rebuild")
            result = {"skills": [{"label": "Languages", "items": ["Python", "Kubernetes"]}]}
            if invented_facts:
                result["experience"] = [{"company": "Google", "title": "CTO", "bullets": ["Saved $5M."]}]
                result["projects"] = [{"name": "Invented Project", "bullets": ["Managed 500 staff."]}]
            return json.dumps(result)

    monkeypatch.setattr(chat_router, "get_llm", lambda: SparseBuilder())
    user = make_user()
    sid = seed(client, user, {"skills": [{"label": "Languages", "items": ["Python"]}]})
    upload_base(client, user, sid)
    bad_id = client.get("/outputs", params={"session_id": sid}, headers=user.headers).json()[0]["id"]
    for _ in range(2):
        response = client.post("/messages", headers=user.headers, json={"session_id": sid, "base_output_id": bad_id,
                                                                      "content": "Build my resume for this job"})
        events = parse_sse(response.text)
        assert events[-1][0] == "error"
        assert not any(event == "output" for event, _ in events)
        assert "No new resume was saved" in events[-1][1]["message"]
    versions = client.get("/outputs", params={"session_id": sid}, headers=user.headers).json()
    assert len(versions) == 1 and versions[0]["id"] == bad_id
    assert any(file["kind"] == "base" and file["status"] == "ready"
               for file in client.get("/files", params={"session_id": sid}, headers=user.headers).json())


def test_page_limit_can_start_from_uploaded_original_when_selected_draft_is_incomplete(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "fit", "target_pages": 1})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    monkeypatch.setattr(chat_router, "get_compiler", lambda: TexCompiler())
    monkeypatch.setattr(answering, "count_pages", lambda pdf: 1)
    user = make_user()
    sid = seed(client, user, {"skills": [{"label": "Languages", "items": ["Python"]}]})
    upload_base(client, user, sid)
    result = output_event(chat(client, user, sid, "need the resume under 1 page"))
    assert_original_content(saved(result["output_id"])[0])


def test_an_upload_from_another_session_does_not_satisfy_restore(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "restore"})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    other = setup_session(client, user, notes=None, jd="Backend developer")
    upload_base(client, user, other)
    sid = seed(client, user, {"skills": [{"label": "Languages", "items": ["Python"]}]})
    events = chat(client, user, sid, "restore resume")
    assert not any(event == "output" for event, _ in events)
    assert llm.calls[0]["uploaded_resume"] is None


def test_an_explicit_missing_saved_version_does_not_silently_restore_upload(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "restore", "restore_version": 99})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = setup_session(client, user, notes=None, jd="Backend developer")
    upload_base(client, user, sid)
    events = chat(client, user, sid, "restore version 99")
    assert not any(event == "output" for event, _ in events)


def test_original_upload_can_be_restored_even_when_a_complete_generated_version_exists(client, make_user, monkeypatch):
    llm = Interpreter({"allowed": True, "task": "tailor", "edit": "restore", "restore_source": "upload"})
    monkeypatch.setattr(chat_router, "get_llm", lambda: llm)
    user = make_user()
    sid = seed(client, user, {"projects": [{"name": "Different Saved Project", "bullets": ["A previously saved bullet."]}]})
    original_pdf = upload_base(client, user, sid)
    result = output_event(chat(client, user, sid, "Restore my original uploaded resume"))
    resume, pdf, _ = saved(result["output_id"])
    assert_original_content(resume)
    assert pdf == original_pdf


def test_quota_failure_during_scope_check_is_explained_without_claiming_upload_is_missing(client, make_user, monkeypatch):
    class OutOfQuota:
        async def complete(self, **kwargs):
            raise LLMQuotaError("The API daily quota is used up.", 3600)

    monkeypatch.setattr(chat_router, "get_llm", lambda: OutOfQuota())
    user = make_user()
    sid = setup_session(client, user, notes=None, jd="Backend developer")
    upload_base(client, user, sid)
    events = chat(client, user, sid, "Build my resume for this job")
    assert events[-1][0] == "error"
    assert "quota" in events[-1][1]["message"] and "Choose Local" in events[-1][1]["message"]
    assert not any(event == "output" for event, _ in events)
