"""Live regression for contextual edits using Ollama and measured Docker PDFs.

Creates a synthetic account and an intentionally long existing resume. The exact screenshot
requests must create versions 2 and 3. Deletes only that account and its uploads in finally.
"""

import base64
import io
import json
import secrets
import subprocess
import time
import uuid
from pathlib import Path

import httpx
from pypdf import PdfReader
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from resumepilot_api.adapters.orm import Output
from resumepilot_api.core.config import settings
from resumepilot_api.domain.resume import Resume


def compile_pdf(resume):
    command = (
        "import asyncio,base64,json,sys; "
        "from resumepilot_api.domain.resume import Resume; "
        "from resumepilot_api.domain.latex_render import render_tex; "
        "from resumepilot_api.core.providers import get_compiler; "
        "print(base64.b64encode(asyncio.run(get_compiler().compile(render_tex(Resume.model_validate(json.load(sys.stdin)))))).decode())"
    )
    result = subprocess.run(
        ["docker", "compose", "-f", str(Path("../../deploy/docker-compose.yml").resolve()),
         "exec", "-T", "api", "/opt/venv/bin/python", "-c", command],
        input=json.dumps(resume), capture_output=True, text=True, check=True, timeout=90,
    )
    return base64.b64decode(result.stdout.strip())


def events(response):
    response.raise_for_status()
    result = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        result.append((fields["event"], json.loads(fields["data"])))
    return result


def run():
    candidate = Resume.model_validate({
        "header": {"name": "Ada Example", "email": "ada@example.com"},
        "experience": [{"company": f"Source Company {i}", "title": "Software Engineer", "dates": "2021-2024",
                        "bullets": [f"Built Python service {j} with FastAPI, PostgreSQL, Docker and automated tests for internal reporting and document workflows." for j in range(8)]} for i in range(2)],
        "projects": [{"name": name, "tech": ["Python"], "bullets": [
            f"Built component {j} using Python and documented training, evaluation, data processing, deployment and test results for the project." for j in range(8)]}
            for name in ("Amazon ML Challenge", "Task API", "Data Pipeline", "Search Portal")],
        "skills": [{"label": "Languages", "items": ["Python", "SQL"]}],
    }).model_dump()
    baseline_pdf = compile_pdf(candidate)
    baseline_pages = len(PdfReader(io.BytesIO(baseline_pdf)).pages)
    assert baseline_pages > 1, baseline_pages
    report = {"baseline_pages": baseline_pages, "revisions": []}
    email = f"revision-eval-{uuid.uuid4().hex}@example.com"
    password = secrets.token_urlsafe(24)
    user_id, sid = None, None
    engine = create_engine(settings.database_url)
    with httpx.Client(base_url="http://localhost:8000", timeout=400) as client:
        try:
            user = client.post("/auth/register", json={"email": email, "password": password})
            user.raise_for_status()
            user_id = uuid.UUID(user.json()["id"])
            login = client.post("/auth/login", data={"username": email, "password": password})
            login.raise_for_status()
            client.headers["Authorization"] = "Bearer " + login.json()["access_token"]
            session = client.post("/sessions", json={"name": "Synthetic revision regression"})
            session.raise_for_status()
            sid = session.json()["id"]
            client.patch(f"/sessions/{sid}", json={"jd_text": "Backend Engineer. Python, FastAPI and PostgreSQL required."}).raise_for_status()
            source = "Ada Example\nada@example.com\n\n" + "\n\n".join(
                entry.get("name", entry.get("company", "")) + "\n" + "\n".join(entry["bullets"])
                for entry in candidate["experience"] + candidate["projects"]
            )
            client.post("/files", data={"session_id": sid}, files={"file": ("synthetic.txt", source.encode())}).raise_for_status()
            for _ in range(45):
                files = client.get("/files", params={"session_id": sid}).json()
                if files and all(file["status"] == "ready" for file in files):
                    break
                time.sleep(1)
            assert files and files[0]["status"] == "ready", files
            with Session(engine) as db:
                db.add(Output(session_id=uuid.UUID(sid), user_id=user_id, version=1,
                              tex="synthetic baseline", pdf=baseline_pdf, resume=candidate, warnings=[]))
                db.commit()
            for version, request in enumerate((
                "need the resume to be under 1 page .",
                "remove the Amazon ML challenge project from the resume .",
            ), 2):
                print("Testing:", request, flush=True)
                timeline = events(client.post("/messages", json={"session_id": sid, "content": request, "llm": "local"}))
                output = next((data for name, data in timeline if name == "output"), None)
                assert output and output["version"] == version and output["has_pdf"], timeline
                pdf = client.get(f"/outputs/{output['output_id']}/pdf")
                pdf.raise_for_status()
                pages = len(PdfReader(io.BytesIO(pdf.content)).pages)
                assert pages == 1, pages
                with Session(engine) as db:
                    stored = db.get(Output, uuid.UUID(output["output_id"])).resume
                names = [project["name"] for project in stored["projects"]]
                assert ("Amazon ML Challenge" in names) == (version == 2), names
                assert stored["header"] == candidate["header"]
                assert not any(name == "status" and data.get("stage") == "generate" for name, data in timeline)
                report["revisions"].append({"request": request, "version": version, "pages": pages,
                                             "projects": names, "warnings": output["warnings"], "passed": True})
            report["passed"] = True
        finally:
            if sid:
                for file in client.get("/files", params={"session_id": sid}).json():
                    client.delete(f"/files/{file['id']}").raise_for_status()
                client.delete(f"/sessions/{sid}").raise_for_status()
            if user_id:
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM users WHERE id=:id AND email=:email"), {"id": user_id, "email": email})
            engine.dispose()
            Path("../../docs/evals/revisions.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
