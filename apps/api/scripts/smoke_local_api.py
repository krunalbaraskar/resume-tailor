"""Opt-in live local API smoke: real embeddings, Ollama, PostgreSQL and PDF compiler.

Run with the Docker API on localhost:8000. Creates one synthetic evaluation user and
deletes that exact user and its uploads in finally. Does not touch other users' data.
"""

import io
import json
import re
import secrets
import uuid
from pathlib import Path

import httpx
from pypdf import PdfReader
from sqlalchemy import create_engine, text

from resumepilot_api.core.config import settings


def events_of(response):
    response.raise_for_status()
    events = []
    for block in response.text.strip().split("\n\n"):
        parts = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((parts["event"], json.loads(parts["data"])))
    return events


def main():
    email = f"evaluation-{uuid.uuid4().hex}@example.com"
    password = secrets.token_urlsafe(24)
    report = {"checks": []}
    user_id, session_id = None, None
    with httpx.Client(base_url="http://localhost:8000", timeout=400) as client:
        try:
            client.get("/ready").raise_for_status()
            user = client.post("/auth/register", json={"email": email, "password": password})
            user.raise_for_status()
            user_id = user.json()["id"]
            login = client.post("/auth/login", data={"username": email, "password": password})
            login.raise_for_status()
            client.headers["Authorization"] = "Bearer " + login.json()["access_token"]
            session = client.post("/sessions", json={"name": "Synthetic production smoke"})
            session.raise_for_status()
            session_id = session.json()["id"]
            client.patch(f"/sessions/{session_id}", json={"jd_text": "Backend Developer\nPython and FastAPI required. Kubernetes preferred."}).raise_for_status()
            source = b"Ada Example\nada@example.com\n\nPROJECTS\nTask API\nBuilt a task management API with Python and FastAPI.\n\nSKILLS\nPython, FastAPI."
            upload = client.post("/files", data={"session_id": session_id}, files={"file": ("synthetic.txt", source)})
            upload.raise_for_status()
            # Upload processing is a background task; poll without an unbounded wait.
            import time
            for _ in range(30):
                files = client.get("/files", params={"session_id": session_id}).json()
                if files and all(file["status"] == "ready" for file in files):
                    break
                time.sleep(1)
            assert files and files[0]["status"] == "ready", files
            report["checks"].append("Real embedding ingestion: ready")
            options = client.get("/llm/options").json()
            assert any(option["id"] == "local" and option["available"] for option in options["options"]), options
            events = events_of(client.post("/messages", json={"session_id": session_id, "content": "Tailor my resume for this JD to 1 page", "llm": "local"}))
            output = next(data for name, data in events if name == "output")
            assert output["has_pdf"], events
            pdf = client.get(f"/outputs/{output['output_id']}/pdf")
            pdf.raise_for_status()
            reader = PdfReader(io.BytesIO(pdf.content))
            extracted = "\n".join(page.extract_text() for page in reader.pages)
            assert len(reader.pages) == 1, len(reader.pages)
            report["pdf_text"] = extracted
            report["warnings"] = output["warnings"]
            assert "TaskAPI" in re.sub(r"\s+", "", extracted) and "Python" in extracted, extracted
            assert "YOUR NAME" not in extracted and "Ada" in extracted, extracted
            assert "Kubernetes" not in extracted and "Google" not in extracted, extracted
            assert "Built" in extracted and "FastAPI" in extracted, extracted
            report["checks"].append("Ollama resume rendered to a real one-page PDF with supported facts")
            report["pdf_text"] = extracted
            report["warnings"] = output["warnings"]
            for question in ("Which of my projects used Python?", "Does the job require Kubernetes?"):
                events = events_of(client.post("/messages", json={"session_id": session_id, "content": question, "llm": "local"}))
                answer = "".join(data["text"] for name, data in events if name == "token")
                assert re.search(r"\[(?:E[1-9]\d*|JD)\]", answer), (question, events)
                report["checks"].append({"question": question, "answer": answer})
            events = events_of(client.post("/messages", json={"session_id": session_id, "content": "For this role, write a Python web server", "llm": "local"}))
            assert events[-1][1]["task_type"] == "refused", events
            assert not any(name == "sources" for name, _ in events), events
            report["checks"].append("Off-topic coding request refused before retrieval")
            report["passed"] = True
        finally:
            if session_id:
                for file in client.get("/files", params={"session_id": session_id}).json():
                    client.delete(f"/files/{file['id']}").raise_for_status()
                client.delete(f"/sessions/{session_id}").raise_for_status()
            if user_id:
                engine = create_engine(settings.database_url)
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM users WHERE id = :id AND email = :email"), {"id": user_id, "email": email})
                engine.dispose()
            destination = Path("../../docs/evals/api-smoke.json")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
