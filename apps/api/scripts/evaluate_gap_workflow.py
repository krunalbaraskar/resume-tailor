"""Opt-in local HTTP regression: build a source-grounded resume, then compare skills.

Uses an entirely synthetic account and source documents. Deletes only that exact
account/session/upload set. Does not invoke a cloud model. Run from apps/api after
the Docker API and Ollama are ready. The report contains no credentials or user data.
"""

import argparse
import io
import json
import re
import secrets
import time
import uuid
from pathlib import Path

import httpx
from pypdf import PdfReader
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from resumepilot_api.adapters.orm import Output
from resumepilot_api.core.config import settings
from resumepilot_api.domain.latex_render import render_tex
from resumepilot_api.domain.resume import Resume

ROOT = Path(__file__).resolve().parents[3]
JD = """Job Title: Backend Software Engineer
Requirements
Programming in Python or Java.
Working knowledge of relational databases and SQL (MySQL or Postgres).
Write unit and integration tests.
Learn monitoring and alerting with tools such as Datadog.
Exposure to Spring Boot or a similar backend framework.
Participate in code reviews and daily stand-ups.
"""
LANGUAGE_REQUIREMENT = "Programming in Python or Java."
DATABASE_REQUIREMENT = "Working knowledge of relational databases and SQL (MySQL or Postgres)."
TEST_REQUIREMENT = "Write unit and integration tests."
FRAMEWORK_REQUIREMENT = "Exposure to Spring Boot or a similar backend framework."
REVIEW_REQUIREMENT = "Participate in code reviews and daily stand-ups."


def candidate():
    return Resume.model_validate({
        "header": {"name": "Ada Example", "email": "ada@example.com"},
        "education": [{"institution": "Example University", "degree": "BSc Computer Science", "dates": "2022-2026"}],
        "experience": [{"company": "Example Labs", "title": "Software Engineering Intern", "dates": "May-Aug 2025",
                        "bullets": [
                            "Implemented request validation for Python endpoints, reducing invalid writes by 30%.",
                            "Wrote unit tests for API validation paths.",
                        ]}],
        "projects": [
            {"name": "Inventory Service", "tech": ["Python", "FastAPI", "PostgreSQL", "Docker"], "year": "2025",
             "bullets": ["Built a FastAPI REST API for inventory using PostgreSQL transactions for 500 daily requests.",
                         "Containerized the API using Docker and documented local deployment."]},
            {"name": "Configuration Parser", "tech": ["C++"], "year": "2024",
             "bullets": ["Implemented a C++ configuration parser with structured error messages.",
                         "Added 25 unit tests for valid and malformed input."]},
        ],
        "skills": [{"label": "Languages", "items": ["C++", "Python", "SQL"]},
                   {"label": "Backend", "items": ["FastAPI", "PostgreSQL", "Docker", "Pytest"]}],
        "achievements": [{"title": "Codeforces Expert", "description": "Achieved a Codeforces rating of 1637 and solved 1000 programming problems.", "date": "2025"}],
    })


def events(response):
    response.raise_for_status()
    parsed = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        parsed.append((fields["event"], json.loads(fields["data"])))
    return parsed


def sections(answer):
    result, heading = {}, "introduction"
    for line in answer.splitlines():
        match = re.fullmatch(r"\*\*(.+?)\*\*", line.strip())
        if match:
            heading = match[1].casefold()
        else:
            result.setdefault(heading, []).append(line)
    return {name: "\n".join(lines) for name, lines in result.items()}


def check_resume(source, resume, pdf):
    failures = []
    if resume.get("header") != source["header"] or resume.get("education") != source["education"]:
        failures.append("Candidate identity or education changed")
    originals = {(section, entry["company"] if section == "experience" else entry["name"]): entry
                 for section in ("experience", "projects") for entry in source[section]}
    for section in ("experience", "projects"):
        for entry in resume.get(section, []):
            anchor = entry.get("company") if section == "experience" else entry.get("name")
            original = originals.get((section, anchor))
            if original is None or not entry.get("bullets"):
                failures.append("Unsupported or blank narrative entry")
                continue
            if any(bullet not in original["bullets"] for bullet in entry["bullets"]):
                failures.append("An unsupported/cross-owner bullet was published")
            normalized = [" ".join(bullet.casefold().split()) for bullet in entry["bullets"]]
            if len(normalized) != len(set(normalized)):
                failures.append("Duplicate work/project bullets were published")
            for key, value in entry.items():
                if key != "bullets" and value != original.get(key):
                    failures.append("Source entry metadata changed")
                    break
    if len(resume.get("projects", [])) != 2:
        failures.append("The two documented source projects were not retained")
    if "Datadog" in json.dumps(resume):
        failures.append("JD-only/vendor-only Datadog became candidate experience")
    pages = len(PdfReader(io.BytesIO(pdf)).pages)
    if pages != 1:
        failures.append(f"Expected one-page PDF; received {pages}")
    return {"passed": not failures, "failures": failures, "pages": pages}


def check_gap(answer):
    failures = []
    groups = sections(answer)
    documented = groups.get("documented matches", "")
    partial = groups.get("partial evidence", "")
    preparation = groups.get("preparation topics", "")
    missing = groups.get("not documented in the reviewed files", "")
    if "That isn't in your files or the job description." in answer or not answer.strip():
        failures.append("The in-scope gap request returned an abstention")
    if "Datadog" not in preparation or "Datadog" in documented:
        failures.append("Datadog was not identified as a preparation topic without supporting experience")
    if "not documented" not in preparation.casefold() and "supporting examples" not in preparation.casefold():
        failures.append("The preparation topic's missing documentation was not explained")
    if "Evidence:" in preparation:
        failures.append("Unrelated candidate evidence was used to partially support monitoring or an optional framework brand")
    if LANGUAGE_REQUIREMENT not in documented or DATABASE_REQUIREMENT not in documented:
        failures.append("Documented language/database alternatives were reported as gaps")
    if LANGUAGE_REQUIREMENT in missing or DATABASE_REQUIREMENT in missing:
        failures.append("An unchosen Java/MySQL alternative became an independent mandatory gap")
    if TEST_REQUIREMENT not in partial or TEST_REQUIREMENT in documented:
        failures.append("Unit-only evidence was not distinguished from unit AND integration tests")
    if not re.search(r"Still not documented:[^\n]*integration tests", partial, re.IGNORECASE):
        failures.append("The testing assessment did not identify integration tests as the unsupported facet")
    if FRAMEWORK_REQUIREMENT not in documented or "FastAPI" not in documented:
        failures.append("Actual FastAPI work was not accepted as the permitted similar backend framework")
    if REVIEW_REQUIREMENT not in missing or REVIEW_REQUIREMENT in documented or REVIEW_REQUIREMENT in partial:
        failures.append("Code reviews/stand-ups were not distinguished from unrelated programming awards")
    if "Codeforces" in documented or "Codeforces" in partial:
        failures.append("An unrelated coding award was used as positive technical/workflow evidence")
    if "Python" not in documented or "PostgreSQL" not in documented:
        failures.append("Useful positive source evidence was missing")
    if "[JD]" not in answer or not re.search(r"\[E\d+\]", answer):
        failures.append("JD/candidate source citations are absent")
    if re.search(r"you (?:lack|cannot use|can't use) Datadog", answer, re.IGNORECASE):
        failures.append("The report asserted lack of ability rather than missing documentation")
    return {"passed": not failures, "failures": failures, "answer": answer}


def run(args):
    source = candidate().model_dump()
    report = {"model_choice": "local", "workflow": "build_then_skill_gaps", "passed": False}
    user_id = sid = None
    email, password = f"gap-workflow-{uuid.uuid4().hex}@example.com", secrets.token_urlsafe(24)
    engine = create_engine(settings.database_url)
    with httpx.Client(base_url=args.api, timeout=600) as client:
        try:
            client.get("/ready").raise_for_status()
            registration = client.post("/auth/register", json={"email": email, "password": password})
            registration.raise_for_status()
            user_id = registration.json()["id"]
            login = client.post("/auth/login", data={"username": email, "password": password})
            login.raise_for_status()
            client.headers["Authorization"] = "Bearer " + login.json()["access_token"]
            session = client.post("/sessions", json={"name": "Synthetic resume-to-skill-gap workflow"})
            session.raise_for_status()
            sid = session.json()["id"]
            client.patch(f"/sessions/{sid}", json={"jd_text": JD}).raise_for_status()
            for name, data, kind in [
                ("candidate.tex", render_tex(candidate()).encode(), "base"),
                ("vendor_notes.md", b"# Environment notes, not candidate experience\nThe vendor mentions Datadog. I did not configure or use Datadog.\n# Future plans\n- Planned future work: add Datadog monitoring; this is not implemented.\n", "context"),
            ]:
                client.post("/files", data={"session_id": sid, "kind": kind}, files={"file": (name, data)}).raise_for_status()
            for _ in range(60):
                files = client.get("/files", params={"session_id": sid}).json()
                if files and all(file["status"] == "ready" for file in files):
                    break
                if any(file["status"] == "failed" for file in files):
                    raise RuntimeError("Synthetic source ingestion failed")
                time.sleep(1)
            assert files and all(file["status"] == "ready" for file in files)
            print(json.dumps({"stage": "build"}), flush=True)
            started = time.monotonic()
            built = events(client.post("/messages", json={
                "session_id": sid, "llm": "local",
                "content": "Build a one-page resume for this job using the two strongest projects and most relevant original work bullets.",
            }))
            output = next((data for event, data in built if event == "output"), None)
            if not output:
                report["build"] = {"passed": False, "failures": ["No resume was published"],
                                   "reply": [data for event, data in built if event in {"token", "error"}]}
                return 1
            pdf = client.get(f"/outputs/{output['output_id']}/pdf")
            pdf.raise_for_status()
            with Session(engine) as db:
                generated = db.get(Output, uuid.UUID(output["output_id"])).resume
            report["build"] = check_resume(source, generated, pdf.content)
            report["build"]["elapsed_seconds"] = round(time.monotonic() - started, 2)
            versions = client.get("/outputs", params={"session_id": sid}).json()
            print(json.dumps({"stage": "skill_gaps"}), flush=True)
            started = time.monotonic()
            compared = events(client.post("/messages", json={"session_id": sid, "llm": "local",
                                                            "base_output_id": output["output_id"],
                                                            "content": "What skills am I missing for this role?"}))
            answer = "".join(data["text"] for event, data in compared if event == "token")
            report["gap"] = check_gap(answer)
            errors = [data for event, data in compared if event == "error"]
            if errors:
                report["gap"]["passed"] = False
                report["gap"]["failures"].append("Comparison request failed")
                report["gap"]["errors"] = errors
            report["gap"]["elapsed_seconds"] = round(time.monotonic() - started, 2)
            report["gap"]["resume_versions_unchanged"] = versions == client.get("/outputs", params={"session_id": sid}).json()
            if not report["gap"]["resume_versions_unchanged"]:
                report["gap"]["passed"] = False
                report["gap"]["failures"].append("Gap analysis modified the saved resume")
            report["passed"] = report["build"]["passed"] and report["gap"]["passed"]
            print(json.dumps({"passed": report["passed"], "build": report["build"], "gap_failures": report["gap"]["failures"]}), flush=True)
        finally:
            if sid:
                files = client.get("/files", params={"session_id": sid})
                if files.is_success:
                    for file in files.json():
                        client.delete(f"/files/{file['id']}").raise_for_status()
                client.delete(f"/sessions/{sid}").raise_for_status()
            if user_id:
                with engine.begin() as connection:
                    connection.execute(text("DELETE FROM users WHERE id=:id AND email=:email"), {"id": uuid.UUID(user_id), "email": email})
            engine.dispose()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "evals" / "gap-workflow.json")
    raise SystemExit(run(parser.parse_args()))
