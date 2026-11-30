import io
import json

from test_chat import chat, setup_session, text_of

from resumepilot_api.adapters.fake_llm import fake_intent, fake_reply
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


def test_the_chat_message_stays_short_and_the_notes_go_in_the_output(client, make_user, monkeypatch):
    class InventiveLLM:
        async def complete(self, *, system, messages, max_tokens, effort="low"):
            if "Build a tailored resume for the user" in messages[-1]["content"]:
                return json.dumps({"projects": [{"name": "DocPilot", "bullets": ["Cut latency by 40%."]}], "skills": [{"label": "L", "items": ["Python", "Haskell", "Erlang", "Elixir"]}]})
            return fake_reply(system, messages[-1]["content"])

    monkeypatch.setattr(chat_router, "get_llm", lambda: InventiveLLM())
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)

    events = tailor(client, user, sid)
    said = text_of(events)
    # 3 removed skills + the missing-header note (no resume was uploaded to this session)
    assert "version 1" in said and "4 items need review" in said
    assert "Haskell" not in said and "â€¢" not in said  # the long list is not in the chat
    warnings = output_event(events)["warnings"]
    assert len(warnings) == 4  # ...it is in the output instead
    assert any("no resume was uploaded" in warning for warning in warnings)


def test_a_page_limit_is_enforced_on_the_real_pdf_by_trimming(client, make_user, monkeypatch):
    from resumepilot_api.services import answering

    long_resume = {
        "projects": [
            {"name": f"P{n}", "bullets": [f"P{n} bullet {i}" for i in range(1, 6)]} for n in (1, 2, 3)
        ]
    }

    class LongLLM:  # ignores the page limit, like a model that "made it longer"
        async def complete(self, *, system, messages, max_tokens, effort="low"):
            if "Build a tailored resume for the user" in messages[-1]["content"]:
                return json.dumps(long_resume)
            return fake_reply(system, messages[-1]["content"])

    class TexCompiler:  # the "PDF" is the LaTeX text, so page count can follow the content
        async def compile(self, tex):
            return tex.encode()

    # 1 page per 4 bullets: 15 bullets would be 4 pages.
    monkeypatch.setattr(answering, "count_pages", lambda pdf: 1 + pdf.count(b"\\resumeItem{") // 4)
    monkeypatch.setattr(chat_router, "get_llm", lambda: LongLLM())
    monkeypatch.setattr(chat_router, "get_compiler", lambda: TexCompiler())
    user = make_user()
    source = "\n\n".join(p["name"] + "\n" + "\n".join(p["bullets"]) for p in long_resume["projects"])
    sid = setup_session(client, user, notes=source.encode(), jd=JD)

    events = chat(client, user, sid, "compress resume to 1 page")
    out = output_event(events)
    assert "fit" in [d.get("stage") for e, d in events if e == "status"]  # the user sees the step
    note = " ".join(out["warnings"])
    assert "Trimmed to fit 1 page" in note and "Could not get below" not in note
    tex = client.get(f"/outputs/{out['output_id']}/tex", headers=user.headers).text
    assert tex.count("\\resumeItem{") < 4  # now fits "1 page"
    assert "P1 bullet 1" in tex  # the most relevant (first) content survived

    # Without a page limit nothing is trimmed: the long resume is kept whole.
    out2 = output_event(chat(client, user, sid, "make resume"))
    tex2 = client.get(f"/outputs/{out2['output_id']}/tex", headers=user.headers).text
    assert tex2.count("\\resumeItem{") == 15 and "Trimmed" not in " ".join(out2["warnings"])


def test_a_follow_up_request_is_applied_on_top_of_the_previous_version(client, make_user, monkeypatch):
    prompts_seen = []

    class SpyLLM:
        async def complete(self, *, system, messages, max_tokens, effort="low"):
            if "Build a tailored resume for the user" in messages[-1]["content"]:
                prompts_seen.append(messages[-1]["content"])
                return json.dumps({"header": {"name": "Ada Lovelace"}, "projects": [{"name": "DocPilot", "bullets": ["Cut latency by 40%."]}], "skills": [{"label": "L", "items": ["Python"]}]})
            return fake_reply(system, messages[-1]["content"])

    monkeypatch.setattr(chat_router, "get_llm", lambda: SpyLLM())
    user = make_user()
    sid = setup_session(client, user, notes=b"Ada Lovelace\n" + NOTES, jd=JD)

    first_events = tailor(client, user, sid)  # version 1
    second_events = chat(client, user, sid, "make it shorter")  # version 2 reuses the existing resume

    assert len(prompts_seen) == 1  # no full regeneration for a length-only edit
    assert "<current_resume>" not in prompts_seen[0]
    assert not any(event == "output" for event, _ in second_events)  # already a one-page document
    assert "No new version was needed" in text_of(second_events)
    tex = client.get(f"/outputs/{output_event(first_events)['output_id']}/tex", headers=user.headers).text
    assert "Ada Lovelace" in tex and "Python" in tex


def test_the_resume_behind_each_version_is_stored(client, make_user, db_url=None):
    from sqlalchemy import create_engine, text

    from resumepilot_api.core.config import settings

    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)
    out = output_event(tailor(client, user, sid))
    engine = create_engine(settings.database_url)
    with engine.connect() as conn:
        stored = conn.execute(
            text("SELECT resume FROM outputs WHERE id = :i"), {"i": out["output_id"]}
        ).scalar()
    engine.dispose()
    assert isinstance(stored, dict) and "projects" in stored


def test_the_base_resume_is_what_the_model_builds_on(client, make_user, monkeypatch):
    seen = []

    class SpyLLM:
        async def complete(self, *, system, messages, max_tokens, effort="low"):
            if "Build a tailored resume for the user" in messages[-1]["content"]:
                seen.append(messages[-1]["content"])
                return json.dumps({"header": {"name": "Ada"}})
            return fake_reply(system, messages[-1]["content"])

    monkeypatch.setattr(chat_router, "get_llm", lambda: SpyLLM())
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)
    r = client.post(
        "/files", data={"session_id": sid, "kind": "base"},
        files={"file": ("resume.md.tex", io.BytesIO(rb"\documentclass{article}\begin{document}\section{Projects}BASEMARKER built a data pipeline.\end{document}"))},
        headers=user.headers,
    )
    assert r.status_code == 201, r.text

    tailor(client, user, sid)
    prompt = seen[-1]
    assert "<base_resume>" in prompt and "BASEMARKER built a data pipeline" in prompt
    assert "START FROM IT" in prompt

    # Without a base resume the prompt has no such block.
    sid2 = setup_session(client, user, notes=NOTES, jd=JD)
    tailor(client, user, sid2)
    assert "<base_resume>" not in seen[-1]


def test_tailor_needs_a_jd_and_files(client, make_user):
    user = make_user()
    no_jd = setup_session(client, user, notes=NOTES)
    assert "Paste the job description first" in text_of(tailor(client, user, no_jd))
    no_files = setup_session(client, user, notes=None, jd=JD)
    assert "couldn't find anything" in text_of(tailor(client, user, no_files))


def test_made_up_skills_are_stripped_and_reported(client, make_user, monkeypatch):
    class InventiveLLM:
        async def complete(self, *, system, messages, max_tokens, effort="low"):
            if "Build a tailored resume for the user" in messages[-1]["content"]:
                return json.dumps({
                    "skills": [{"label": "Languages", "items": ["Python", "Haskell"]}],
                    "projects": [{"name": "DocPilot", "tech": ["FastAPI", "Kubernetes"],
                                  "bullets": ["Cut latency by 40%", "Saved $2M"]}],
                })
            return fake_reply(system, messages[-1]["content"])

    monkeypatch.setattr(chat_router, "get_llm", lambda: InventiveLLM())
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)

    out = output_event(tailor(client, user, sid))
    warnings = " ".join(out["warnings"])
    assert "Haskell" in warnings and "Kubernetes" in warnings and "2" in warnings
    tex = client.get(f"/outputs/{out['output_id']}/tex", headers=user.headers).text
    assert "Python" in tex and "FastAPI" in tex
    assert "Haskell" not in tex and "Kubernetes" not in tex


def test_an_overloaded_model_gives_a_clear_message_not_a_generic_error(client, make_user, monkeypatch):
    from resumepilot_api.ports.llm import LLMBusyError

    class BusyLLM:  # the scope decision works; every generation call is overloaded
        async def complete(self, *, system, messages, max_tokens, effort="low"):
            from resumepilot_api.agent.prompts import CLASSIFIER_SYSTEM, EXTRACT_SYSTEM
            if system == CLASSIFIER_SYSTEM:
                return fake_intent(messages[-1]["content"])
            if system == EXTRACT_SYSTEM:
                return fake_reply(system, messages[-1]["content"])
            raise LLMBusyError("503 UNAVAILABLE")

    monkeypatch.setattr(chat_router, "get_llm", lambda: BusyLLM())
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)

    events = tailor(client, user, sid)
    assert events[-1][0] == "error" and "overloaded right now" in events[-1][1]["message"]
    # the same for an ordinary question (the answer path)
    q = chat(client, user, sid, "Tell me about my DocPilot project experience")
    assert q[-1][0] == "error" and "overloaded right now" in q[-1][1]["message"]


def test_a_used_up_quota_is_explained_plainly_not_called_an_overload(client, make_user, monkeypatch):
    from resumepilot_api.ports.llm import LLMQuotaError

    reason = "Your Gemini API daily limit is used up (20 requests per day for gemini-3.6-flash on the free tier). It resets in about 11h 48m."

    class OutOfQuota:
        async def complete(self, *, system, messages, max_tokens, effort="low"):
            from resumepilot_api.agent.prompts import CLASSIFIER_SYSTEM
            if system == CLASSIFIER_SYSTEM:
                return fake_intent(messages[-1]["content"])
            raise LLMQuotaError(reason, 42480)

        async def stream(self, **kwargs):
            raise LLMQuotaError(reason, 42480)
            yield ""  # pragma: no cover

    monkeypatch.setattr(chat_router, "get_llm", lambda: OutOfQuota())
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)

    for message in ("Tailor my resume for this JD", "Tell me about my DocPilot project experience"):
        events = chat(client, user, sid, message)
        assert events[-1][0] == "error"
        said = events[-1][1]["message"]
        assert "daily limit is used up" in said and "11h 48m" in said
        assert "GEMINI_FALLBACK_MODELS" in said  # and it says how to keep going
        assert "overloaded" not in said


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
        "/files", data={"session_id": sid, "kind": "base"},  # the base resume is the template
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
