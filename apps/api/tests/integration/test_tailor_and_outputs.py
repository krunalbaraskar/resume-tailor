import io
import json

from test_chat import chat, setup_session, text_of

from resumepilot_api.http.routers import chat as chat_router

JD = "Backend Engineer\nNeed FastAPI, pgvector and Docker."
NOTES = (
    b"PROJECTS\nDocPilot is a RAG platform built with FastAPI and pgvector. Cut latency by 40%.\n"
    b"SKILLS\nPython SQL Docker"
)


def tailor(client, user, sid):
    return chat(client, user, sid, "Tailor my resume for this JD")


def output_event(events):
    return next(d for e, d in events if e == "output")


def test_tailor_produces_a_versioned_output_with_pdf_and_tex(client, make_user):
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)

    events = tailor(client, user, sid)
    assert events[-1][1]["task_type"] == "tailor"
    out = output_event(events)
    assert out["version"] == 1 and out["has_pdf"] is True
    assert "version 1" in text_of(events)

    pdf = client.get(f"/outputs/{out['output_id']}/pdf", headers=user.headers)
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")
    tex = client.get(f"/outputs/{out['output_id']}/tex", headers=user.headers)
    assert tex.status_code == 200 and r"\begin{document}" in tex.text and "DocPilot" in tex.text

    assert output_event(tailor(client, user, sid))["version"] == 2  # versions increase
    listed = client.get("/outputs", params={"session_id": sid}, headers=user.headers).json()
    assert [o["version"] for o in listed] == [2, 1] and listed[0]["has_pdf"] is True


def test_tailor_needs_a_jd_and_files(client, make_user):
    user = make_user()
    no_jd = setup_session(client, user, notes=NOTES)
    assert "Paste the job description first" in text_of(tailor(client, user, no_jd))
    no_files = setup_session(client, user, notes=None, jd=JD)
    assert "couldn't find anything" in text_of(tailor(client, user, no_files))


def test_made_up_skills_are_stripped_and_reported(client, make_user, monkeypatch):
    class InventiveLLM:
        async def complete(self, *, system, messages, max_tokens, effort="low"):
            if "Build a tailored one-page resume" in messages[-1]["content"]:
                return json.dumps({
                    "skills": [{"label": "Languages", "items": ["Python", "Haskell"]}],
                    "projects": [{"name": "DocPilot", "tech": ["FastAPI", "Kubernetes"],
                                  "bullets": ["Cut latency by 40%", "Saved $2M"]}],
                })
            return "ON_TOPIC"

    monkeypatch.setattr(chat_router, "get_llm", lambda: InventiveLLM())
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)

    out = output_event(tailor(client, user, sid))
    warnings = " ".join(out["warnings"])
    assert "Haskell" in warnings and "Kubernetes" in warnings and "2" in warnings
    tex = client.get(f"/outputs/{out['output_id']}/tex", headers=user.headers).text
    assert "Python" in tex and "FastAPI" in tex
    assert "Haskell" not in tex and "Kubernetes" not in tex


def test_without_a_latex_engine_the_tex_is_still_saved(client, make_user, monkeypatch):
    monkeypatch.setattr(chat_router, "get_compiler", lambda: None)
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)

    events = tailor(client, user, sid)
    out = output_event(events)
    assert out["has_pdf"] is False and "no LaTeX engine" in " ".join(out["warnings"])
    assert client.get(f"/outputs/{out['output_id']}/pdf", headers=user.headers).status_code == 404
    assert client.get(f"/outputs/{out['output_id']}/tex", headers=user.headers).status_code == 200


def test_a_failing_custom_template_falls_back_to_the_default_style(client, make_user, monkeypatch):
    from resumepilot_api.ports.compiler import CompileError

    class PickyCompiler:
        def __init__(self):
            self.calls = 0

        async def compile(self, tex):
            self.calls += 1
            if "10pt" in tex:  # the user's (broken) template
                raise CompileError("bad template")
            return b"%PDF-1.4 ok"

    from resumepilot_api.domain.latex_render import DEFAULT_PREAMBLE

    template = DEFAULT_PREAMBLE.replace("11pt", "10pt") + "\n\\begin{document}\nx\n\\end{document}\n"
    compiler = PickyCompiler()
    monkeypatch.setattr(chat_router, "get_compiler", lambda: compiler)
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)
    r = client.post(
        "/files", data={"session_id": sid},
        files={"file": ("resume.tex", io.BytesIO(template.encode()))}, headers=user.headers,
    )
    assert r.status_code == 201

    out = output_event(tailor(client, user, sid))
    assert out["has_pdf"] is True and compiler.calls == 2
    assert "default style was used" in " ".join(out["warnings"])


# --- isolation -------------------------------------------------------------------------


def test_outputs_belong_to_their_owner_only(client, make_user):
    alice, bob = make_user(), make_user()
    sid = setup_session(client, alice, notes=NOTES, jd=JD)
    oid = output_event(tailor(client, alice, sid))["output_id"]

    for path in (f"/outputs/{oid}/pdf", f"/outputs/{oid}/tex"):
        assert client.get(path, headers=bob.headers).status_code == 404
        assert client.get(path).status_code == 401
    assert client.get("/outputs", params={"session_id": sid}, headers=bob.headers).status_code == 404
    assert client.get("/outputs", params={"session_id": sid}).status_code == 401


def test_deleting_a_session_deletes_its_outputs(client, make_user):
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)
    oid = output_event(tailor(client, user, sid))["output_id"]
    assert client.delete(f"/sessions/{sid}", headers=user.headers).status_code == 204
    assert client.get(f"/outputs/{oid}/pdf", headers=user.headers).status_code == 404
