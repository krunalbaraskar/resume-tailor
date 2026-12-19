"""Public HTTP tailoring behavior, with grounded source cards and editorial choices.

The adapter below is an explicit model double: production still asks the model to
interpret scope, read the JD, rank evidence and select skills. These tests check that
the resulting choices survive ingestion, assembly, rendering, versioning and edits.
"""

import io
import json
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from test_chat import parse_sse
from test_tailor_and_outputs import output_event

from resumepilot_api.adapters.fake_llm import decision_reply
from resumepilot_api.adapters.orm import Output, ResumeSession, UploadedFile
from resumepilot_api.agent import prompts
from resumepilot_api.core.config import settings
from resumepilot_api.domain.latex_render import render_tex
from resumepilot_api.domain.resume import Resume
from resumepilot_api.http.routers import chat as chat_router
from resumepilot_api.services.ingestion import storage_path
from resumepilot_api.services.removal_targets import EXTRACTION_SYSTEM

JDS = {
    "ml": "Machine Learning Engineer. Use PyTorch and ONNX for image classification and inference deployment.",
    "backend": "Backend Engineer. Build Python REST APIs using FastAPI, PostgreSQL transactions and Redis. Kubernetes is preferred.",
    "data": "Data Engineer. Develop SQL and dbt warehouse analytics, data quality checks and reporting pipelines.",
}
PROJECTS = {
    "ml": ["Image Deployment", "Vision Pipeline"],
    "backend": ["Billing API"],
    "data": ["Warehouse Analytics"],
}
WORK_BULLETS = [
    "Built a Python REST API using FastAPI and PostgreSQL transactions for 500 users.",
    "Trained a PyTorch image classifier with 92% accuracy on 10,000 images.",
    "Implemented SQL and dbt data quality checks across 2 million warehouse rows.",
]
CONTEXT_WORK = "Deployed an ONNX image-classification service with 24 ms inference latency."


def source_resume():
    return Resume.model_validate({
        "header": {"name": "Ada Example", "email": "ada@example.com", "github": "https://github.com/example/ada"},
        "education": [{"institution": "Example University", "degree": "BSc Computer Science", "dates": "2023–2027"}],
        "experience": [{"company": "Acme Labs", "title": "Software Engineer Intern", "location": "Remote", "dates": "2025",
                        "bullets": WORK_BULLETS}],
        "projects": [
            {"name": "Vision Pipeline", "year": "2025", "tech": ["Python", "PyTorch"],
             "bullets": ["Trained an image classifier with PyTorch on 10,000 images.", "Validated image-classification accuracy at 92%."]},
            {"name": "Billing API", "year": "2024", "tech": ["Python", "FastAPI", "PostgreSQL", "Redis"],
             "bullets": ["Built a FastAPI billing API with PostgreSQL transactions.", "Implemented Redis idempotency for payment processing."]},
            {"name": "Warehouse Analytics", "year": "2024", "tech": ["SQL", "dbt"],
             "bullets": ["Built SQL and dbt warehouse models over 2 million rows.", "Implemented data quality checks for reporting pipelines."]},
        ],
        "skills": [{"label": "Languages", "items": ["Python", "SQL"]},
                   {"label": "Tools", "items": ["PyTorch", "ONNX", "FastAPI", "PostgreSQL", "Redis", "dbt"]}],
        "achievements": [{"title": "Programming Prize", "description": "Won a local programming contest.", "date": "2024"}],
    })


def source_pdf(resume):
    """Actual PDF text/columns, exercising PDF extraction rather than mocked imports."""
    rows = [(resume.header.name, ""), (resume.header.email, ""), ("Education", "")]
    for item in resume.education:
        rows.extend([(item.institution, item.location), (item.degree, item.dates)])
    rows.append(("Work Experience", ""))
    for item in resume.experience:
        rows.extend([(item.company, item.location), (item.title, item.dates)])
        rows.extend(("-" + text, "") for text in item.bullets)
    rows.append(("Projects", ""))
    for item in resume.projects:
        rows.extend([(item.name, ", ".join(item.tech)), ("Personal Project", item.year)])
        rows.extend(("-" + text, "") for text in item.bullets)
    rows.append(("Skills", ""))
    rows.extend((item.label + ":" + ", ".join(item.items), "") for item in resume.skills)
    rows.append(("Achievements", ""))
    rows.extend(("-" + item.title + ":" + item.description, item.date) for item in resume.achievements)
    commands = []
    for index, (left, right) in enumerate(rows):
        for x, value in ((36, left), (385, right)):
            value = value.replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")
            if value:
                commands.append(f"BT /F1 9 Tf {x} {755-index*17} Td ({value}) Tj ET")
    stream = "\n".join(commands)
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
               f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    data, offsets = b"%PDF-1.4\n", []
    for index, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{index} 0 obj\n{body}\nendobj\n".encode()
    xref = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n"
    data += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    return data + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()


class EditorialModel:
    supports_json = True
    input_char_budget = 20_000

    def __init__(self, fault=None):
        self.action = "rebuild"
        self.fault = fault
        self.calls = []

    async def complete(self, *, system, messages, **kwargs):
        raw = messages[-1]["content"]
        payload = raw if system == EXTRACTION_SYSTEM else json.loads(raw)
        self.calls.append((system, payload))
        if system == prompts.ASSISTANT_SYSTEM:
            return decision_reply(task="tailor", edit=self.action,
                                  target_pages=1 if self.action in {"rebuild", "fit"} else None)
        if system == EXTRACTION_SYSTEM:
            return json.dumps({"targets": [{"section": "projects", "reference": "Vision Pipeline", "selector": "name"}]})
        if system == prompts.EXTRACT_SYSTEM:  # free-form notes: nothing claimable in these fixtures
            return json.dumps({"entries": []})
        if system == prompts.REWRITE_SYSTEM:  # keep wording, so selection assertions stay exact
            return json.dumps({"bullets": [{"id": b["id"], "text": b["text"]} for b in payload["bullets"]]})
        role = next(key for key, value in JDS.items()
                    if payload.get("jd") == value or value in payload.get("requirements", []))
        if system == prompts.ROLE_REQUIREMENTS_SYSTEM:
            return json.dumps({"requirements": ["Invented JD requirement." if self.fault == "requirements" else payload["jd"]],
                               "project_count": len(PROJECTS[role])})
        if system == prompts.ROLE_RANK_SYSTEM:
            assert len(payload["entries"]) == 1, "Every source card must be evaluated, not hidden behind retrieval"
            entry = payload["entries"][0]
            entry_id = entry["id"]
            if self.fault == "entry":
                return json.dumps({"ranked": [{"entry_id": "P999", "bullet_ids": ["P999.B1"], "score": 100}]})
            name = entry.get("name", entry.get("company"))
            if entry["section"] == "experience":
                wanted = {"ml": [CONTEXT_WORK, WORK_BULLETS[1]], "backend": [WORK_BULLETS[0]], "data": [WORK_BULLETS[2]]}[role]
                selected = [fact["id"] for text in wanted for fact in entry["bullets"] if fact["text"] == text]
                score = 95
            else:
                selected = [fact["id"] for fact in entry["bullets"]]
                score = {"Image Deployment": 99, "Vision Pipeline": 96}.get(name, 5) if role == "ml" else 98 if name in PROJECTS[role] else 5
            if self.fault == "bullet":
                selected = ["W999.B1"]
            return json.dumps({"ranked": [{"entry_id": entry_id, "bullet_ids": selected or [entry["bullets"][0]["id"]],
                                            "requirement_indices": [1], "score": score,
                                            "reason": "Selected documented evidence matching the quoted job requirement."}]})
        if system == prompts.ROLE_SKILLS_SYSTEM:
            wanted = {"ml": {"Python", "PyTorch", "ONNX"}, "backend": {"Python", "FastAPI", "PostgreSQL", "Redis"},
                      "data": {"SQL", "dbt"}}[role]
            selected = [item["id"] for group in payload["skills"] for item in group["items"] if item["text"] in wanted]
            if self.fault == "skills":
                selected.append("S999.I1")
            return json.dumps({"skill_ids": selected, "achievement_ids": []})
        raise AssertionError("Fresh role tailoring and snapshot edits must never fall through to whole-resume regeneration")


def upload(client, user, sid, name, data, kind="context"):
    response = client.post("/files", headers=user.headers, data={"session_id": sid, "kind": kind},
                           files={"file": (name, io.BytesIO(data))})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def create_source_session(client, user, role="ml", base_type="tex"):
    sid = client.post("/sessions", headers=user.headers, json={"name": "Role selection integration"}).json()["id"]
    client.patch(f"/sessions/{sid}", headers=user.headers, json={"jd_text": JDS[role]})
    original = source_resume()
    if base_type == "pdf":
        original.header.github = ""  # the PDF fixture carries visible contacts, not link annotations
        original.education[0].dates = "2023-2027"
    source_bytes = source_pdf(original) if base_type == "pdf" else render_tex(original).encode()
    base_id = upload(client, user, sid, "resume." + base_type, source_bytes, "base")
    upload(client, user, sid, "01_work.md", f"""# Work experience
Company: Acme Labs
Role: Software Engineer Intern
Dates: 2025
## Resume bullets
- {CONTEXT_WORK}
- Migrated 3 store features to React Native and TypeScript with Jest contract tests.
""".encode())
    upload(client, user, sid, "zz_last_project.md", b"""# Projects
## Image Deployment
Technology: Python, ONNX
Year: 2025
- Deployed an ONNX image-classification service processing 100,000 images daily.
- Reduced inference latency from 80 ms to 24 ms.
""")
    upload(client, user, sid, "environment_notes.md", b"""# Environment notes
The vendor repository mentions Kubernetes, but I did not configure, use or contribute to Kubernetes.
Planned future work: migrate services to Kubernetes; this has not been implemented.
""")
    files = client.get("/files", headers=user.headers, params={"session_id": sid}).json()
    assert all(file["status"] == "ready" for file in files)
    return sid, original, base_id, source_bytes


def ask(client, user, sid, text="Build my resume for this job", base_id=None):
    response = client.post("/messages", headers=user.headers, json={"session_id": sid, "content": text, "base_output_id": base_id})
    assert response.status_code == 200, response.text
    return parse_sse(response.text)


def saved(output_id):
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        row = db.get(Output, uuid.UUID(output_id))
        result = row.resume, row.tex, bytes(row.pdf)
    engine.dispose()
    return result


def assert_core_metadata(result, original):
    assert result["header"] == original.header.model_dump()
    assert result["education"] == [item.model_dump() for item in original.education]
    assert len(result["experience"]) == 1
    assert {key: value for key, value in result["experience"][0].items() if key != "bullets"} == original.experience[0].model_dump(exclude={"bullets"})


@pytest.mark.parametrize("role", ["ml", "backend", "data"])
@pytest.mark.parametrize("base_type", ["tex", "pdf"])
def test_fresh_build_selects_role_specific_projects_and_work_facts_instead_of_restoring_every_original_entry(client, make_user, monkeypatch, role, base_type):
    model = EditorialModel()
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid, original, base_id, source_bytes = create_source_session(client, user, role, base_type)
    output = output_event(ask(client, user, sid))
    result, tex, pdf = saved(output["output_id"])
    assert [entry["name"] for entry in result["projects"]] == PROJECTS[role]
    expected_work = {"ml": [CONTEXT_WORK, WORK_BULLETS[1]], "backend": [WORK_BULLETS[0]], "data": [WORK_BULLETS[2]]}[role]
    assert result["experience"][0]["bullets"] == expected_work
    assert_core_metadata(result, original)
    assert "Kubernetes" not in json.dumps(result)
    assert pdf.startswith(b"%PDF") and "Ada Example" in tex
    # Name, contacts, education and achievements are always kept; the model only orders achievements.
    assert result["achievements"] == [item.model_dump() for item in original.achievements]
    assert len([call for call in model.calls if call[0] == prompts.ROLE_RANK_SYSTEM]) == 5
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        file = db.get(UploadedFile, uuid.UUID(base_id))
        assert storage_path(file.user_id, file.content_hash, file.file_type).read_bytes() == source_bytes
    engine.dispose()


def test_fresh_build_without_a_latex_engine_saves_the_tex_instead_of_failing(client, make_user, monkeypatch):
    # Role tailoring aims for one page by default; with no engine the page count can't be
    # measured, which must not throw away the whole build.
    model = EditorialModel()
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    monkeypatch.setattr(chat_router, "get_compiler", lambda: None)
    user = make_user()
    sid, _original, _base_id, _source = create_source_session(client, user, "backend")
    events = ask(client, user, sid)
    assert not any(kind == "error" for kind, _ in events), events
    output = output_event(events)
    assert output["has_pdf"] is False and "no LaTeX engine" in " ".join(output["warnings"])
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        row = db.get(Output, uuid.UUID(output["output_id"]))
        result, tex, pdf = row.resume, row.tex, row.pdf
    engine.dispose()
    assert pdf is None and "Ada Example" in tex
    assert [entry["name"] for entry in result["projects"]] == PROJECTS["backend"]


def test_targeted_fit_remove_and_saved_restore_preserve_the_already_selected_subset(client, make_user, monkeypatch):
    model = EditorialModel()
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid, _, _, _ = create_source_session(client, user)
    built = output_event(ask(client, user, sid))
    selected, selected_tex, selected_pdf = saved(built["output_id"])
    role_calls = sum(system in {prompts.ROLE_REQUIREMENTS_SYSTEM, prompts.ROLE_RANK_SYSTEM, prompts.ROLE_SKILLS_SYSTEM}
                     for system, _ in model.calls)
    model.action = "fit"
    fit_events = ask(client, user, sid, "need the resume under 1 page", built["output_id"])
    fitted = next((data for event, data in fit_events if event == "output"), None)
    fit_id = fitted["output_id"] if fitted else built["output_id"]
    assert saved(fit_id)[0] == selected
    model.action = "remove"
    removed = output_event(ask(client, user, sid, "remove Vision Pipeline from the resume", fit_id))
    expected = json.loads(json.dumps(selected))
    expected["projects"] = [project for project in expected["projects"] if project["name"] != "Vision Pipeline"]
    assert saved(removed["output_id"])[0] == expected
    model.action = "restore"
    restored = output_event(ask(client, user, sid, "restore version 1", removed["output_id"]))
    assert saved(restored["output_id"]) == (selected, selected_tex, selected_pdf)
    assert sum(system in {prompts.ROLE_REQUIREMENTS_SYSTEM, prompts.ROLE_RANK_SYSTEM, prompts.ROLE_SKILLS_SYSTEM}
               for system, _ in model.calls) == role_calls


def test_retargeting_the_same_session_reconsiders_original_projects_omitted_from_the_previous_resume(client, make_user, monkeypatch):
    model = EditorialModel()
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid, original, _, _ = create_source_session(client, user, "backend")
    backend = output_event(ask(client, user, sid))
    assert [entry["name"] for entry in saved(backend["output_id"])[0]["projects"]] == ["Billing API"]
    response = client.patch(f"/sessions/{sid}", headers=user.headers, json={"jd_text": JDS["ml"]})
    assert response.status_code == 200
    ml = output_event(ask(client, user, sid, "Build a new resume for this updated job description", backend["output_id"]))
    selected = saved(ml["output_id"])[0]
    assert [entry["name"] for entry in selected["projects"]] == ["Image Deployment", "Vision Pipeline"]
    assert_core_metadata(selected, original)
    assert [entry["name"] for entry in saved(backend["output_id"])[0]["projects"]] == ["Billing API"]


def test_fresh_build_from_a_selected_incomplete_snapshot_still_performs_role_selection(client, make_user, monkeypatch):
    model = EditorialModel()
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid, original, _, _ = create_source_session(client, user, "backend")
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        session = db.get(ResumeSession, uuid.UUID(sid))
        bad = Output(session_id=session.id, user_id=session.user_id, version=1, tex="incomplete", pdf=b"incomplete",
                     resume={"skills": [{"label": "Languages", "items": ["Python"]}]}, warnings=[])
        db.add(bad)
        db.commit()
        bad_id = str(bad.id)
    engine.dispose()
    output = output_event(ask(client, user, sid, base_id=bad_id))
    selected = saved(output["output_id"])[0]
    assert output["version"] == 2
    assert [entry["name"] for entry in selected["projects"]] == ["Billing API"]
    assert selected["experience"][0]["bullets"] == [WORK_BULLETS[0]]
    assert_core_metadata(selected, original)
    assert saved(bad_id)[0] == {"skills": [{"label": "Languages", "items": ["Python"]}]}


def test_an_invalid_skills_choice_still_builds_from_documented_skills_only(client, make_user, monkeypatch):
    # The evidence is already chosen and checked by then: losing the whole resume helped nobody.
    model = EditorialModel(fault="skills")
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid, original, _, _ = create_source_session(client, user)
    result = saved(output_event(ask(client, user, sid))["output_id"])[0]
    listed = {item for group in result["skills"] for item in group["items"]}
    documented = {item for group in original.skills for item in group.items} | {t for p in original.projects for t in p.tech}
    assert listed and listed <= documented
    assert_core_metadata(result, original)


@pytest.mark.parametrize("fault", ["requirements", "entry", "bullet"])
def test_invalid_editorial_plans_do_not_publish_original_or_fabricated_fallbacks(client, make_user, monkeypatch, fault):
    model = EditorialModel(fault=fault)
    monkeypatch.setattr(chat_router, "get_llm", lambda: model)
    user = make_user()
    sid, _, _, _ = create_source_session(client, user)
    events = ask(client, user, sid)
    assert events[-1][0] == "error"
    assert not any(event == "output" for event, _ in events)
    assert client.get("/outputs", headers=user.headers, params={"session_id": sid}).json() == []
    assert all(system != prompts.TAILOR_SYSTEM_PROMPT for system, _ in model.calls)
