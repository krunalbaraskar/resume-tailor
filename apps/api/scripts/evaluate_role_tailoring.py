"""Opt-in semantic quality benchmark against the real local HTTP stack.

Unlike a smoke test, this holds candidate evidence constant and changes the JD. It
fails if the builder merely preserves all projects, chooses unrelated projects, loses
identity/employment/education, fabricates JD-only qualifications, or produces blank
sections. Fixtures are entirely synthetic. Only this run's account/files are deleted.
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
FIXTURE = Path(__file__).with_name("fixtures") / "role_tailoring.json"
BUILD = "Build a one-page resume for this job. Select the two strongest projects and choose the most relevant bullets; omit weaker projects."
PROFILES = {
    "ml": {
        "jd": "Machine Learning Engineer Intern. Develop and evaluate PyTorch computer vision and recommendation models in Python. Experience with transfer learning, image preprocessing, Vision Transformers, classification metrics, ranking evaluation and Scikit-learn is valued. Demonstrate measurable accuracy or recall and rigorous evaluation on held-out data. SageMaker is preferred.",
        "projects": ["Medical Vision Pipeline", "Product Ranking Model"],
        "priority_skills": ["Python", "PyTorch", "OpenCV", "Vision Transformers", "Scikit-learn"],
        "work_bullet": "Trained a PyTorch image classification model on 12,000 images, improving recall from 82% to 91%.",
        "forbidden": ["SageMaker"],
    },
    "backend": {
        "jd": "Backend Software Engineer Intern. Build reliable Python FastAPI REST APIs with PostgreSQL transactions, request validation and authentication. Optimize latency with Redis caching, implement asynchronous retries and idempotency, write integration tests and deploy Docker services. Show measured request throughput and reliability. Kubernetes is preferred.",
        "projects": ["Task Service API", "Event Delivery Service"],
        "priority_skills": ["Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "REST APIs"],
        "work_bullet": "Built FastAPI services with PostgreSQL and Redis caching, reducing API response time by 35%.",
        "forbidden": ["Kubernetes"],
    },
    "data": {
        "jd": "Data Engineering Intern. Build SQL analytics warehouses with dbt and BigQuery, schedule reliable ELT workflows using Airflow, and process streaming Pub/Sub events with Python. Implement incremental models, schema tests, freshness checks, deduplication and data quality monitoring. Show event scale and reduced query cost. Snowflake is preferred.",
        "projects": ["Analytics Warehouse", "Streaming Data Monitor"],
        "priority_skills": ["SQL", "dbt", "BigQuery", "Airflow", "Python", "Pub/Sub"],
        "work_bullet": "Developed dbt models and Airflow schedules for BigQuery analytics, processing 2 million events daily.",
        "forbidden": ["Snowflake"],
    },
}

# A realistic posting surrounds its actual role with employer marketing, benefits,
# onboarding and AI-assistant policy. Those words must not turn a backend hire into ML.
PROFILES["long_backend"] = {
    **PROFILES["backend"],
    "jd": """Job Title: Product Development Engineer I
Job Level: Early-career software engineering
About our organization
Our global media organization includes engineers, product developers, designers, technologists,
data scientists, machine-learning researchers and storytellers. Together they build products
that connect audiences with entertainment, sports and news around the world. Technology is
part of our history and future, and the company invests in creative work across many domains.
Our technology group supports multiple brands, mobile applications, advertising platforms,
content systems, business analytics and internal tools. Different teams own different parts
of that portfolio. This posting is for the specific role described below.
Why join us
Our engineers collaborate across regions, exchange ideas and learn from experienced mentors.
We value communication, thoughtful questions, curiosity, inclusive collaboration and careful
review. New colleagues receive a structured orientation and time to learn the codebase.
The benefits package includes learning programs, flexible work arrangements, employee resource
groups, health benefits and opportunities to participate in community activities. Our offices
host internal talks covering many subjects, including data science, computer vision, design,
accessibility and product strategy. Attending a talk does not make that subject this role's job.
The engineering hub works on high-scale products with large audiences. Teams have different
technical stacks and responsibilities, and graduates build depth in one area with mentoring.
Role summary
This Product Development Engineer I will build reliable Python FastAPI REST APIs with
PostgreSQL transactions, request validation and authentication. The position is a hands-on
backend software engineering role, not a model-training or research position.
What you will do
Optimize latency with Redis caching, implement asynchronous retries and idempotency,
write integration tests and deploy Docker services. Show measured request throughput and
reliability. Implement well-defined backend features and bug fixes under code review.
Read existing code, review teammates' changes, document services and write useful runbooks.
Work with tested CI/CD pipelines and learn monitoring and alerting alongside senior engineers.
Participate in stand-ups, planning, demos and retrospectives. Ask questions about requirements,
break tasks into reviewable changes and explain implementation tradeoffs with the team.
Use AI coding assistants responsibly: review generated code, understand it, test it and follow
the team's data-handling rules. This is a developer-productivity practice, not a requirement
to train neural networks or perform machine-learning model evaluation.
Required technical background
Python programming, REST APIs, PostgreSQL, input validation, authentication, test automation,
reliable services and Docker deployment. Evidence of debugging, measured API throughput,
caching and recovery from failed asynchronous deliveries is particularly useful.
Kubernetes is preferred, but candidates should describe only technologies they have used.
How you will grow
During the first month you will set up development tools, meet collaborators and work through
small reviewed changes. During the next quarter you will deliver a well-scoped feature, add
tests, learn deployment procedures and take part in design discussions with your mentor.
Over time you will own larger changes, help improve documentation and develop deeper expertise
in our backend stack. Your manager will support learning goals and give regular feedback.
Other teams may use computer vision, recommendation models, data warehouses or mobile tooling;
this posting does not require those teams' specialist frameworks. Select evidence for THIS
backend role, emphasizing the required APIs, databases, reliability and testing responsibilities.
""",
}
PROFILES["late_ml"] = {**PROFILES["ml"], "late_context": True}


def events(response):
    response.raise_for_status()
    result = []
    for block in response.text.strip().split("\n\n"):
        parts = dict(line.split(": ", 1) for line in block.splitlines())
        result.append((parts["event"], json.loads(parts["data"])))
    return result


def check_quality(candidate, generated, pdf, profile):
    failures = []

    def check(condition, reason):
        if not condition:
            failures.append(reason)

    selected = [entry["name"] for entry in generated.get("projects", [])]
    expected = set(profile["projects"])
    check(len(selected) == 2 and set(selected) == expected,
          f"Expected exactly the two strongest projects {sorted(expected)}; got {selected}")
    check(generated.get("header") == candidate["header"], "Candidate identity/contact details changed")
    check(generated.get("education") == candidate["education"], "Source education metadata was lost or changed")
    jobs = generated.get("experience", [])
    check(len(jobs) == 1 and all(jobs[0].get(key) == candidate["experience"][0].get(key)
                               for key in ("company", "title", "dates", "location")),
          "Original employment metadata was lost or changed")
    check(any(profile["work_bullet"] in entry.get("bullets", []) for entry in jobs),
          "The role-relevant internship result was omitted")
    check(any(profile["work_bullet"] in entry.get("bullets", [])[:2] for entry in jobs),
          "The strongest role-relevant internship result was not prioritized")
    check(all(not entry.get("bullets") or entry["bullets"][0] != candidate["experience"][0]["bullets"][0] for entry in jobs),
          "Generic onboarding documentation outranks relevant internship implementation work")
    originals = {entry["name"]: entry for entry in candidate["projects"]}
    for entry in generated.get("projects", []):
        source = originals.get(entry["name"])
        check(bool(entry.get("bullets")), f"Blank project section: {entry['name']}")
        if source:
            check(all(entry.get(key) == source.get(key) for key in ("year", "url")),
                  f"Project year/link changed without source support for {entry['name']}")
            check(set(entry.get("tech", [])) <= set(source.get("tech", [])),
                  f"A technology was moved into the wrong project: {entry['name']}")
            check(all(bullet in source["bullets"] for bullet in entry.get("bullets", [])),
                  f"Unsupported or cross-project bullet in {entry['name']}")
            if entry["name"] in expected:
                check(any(re.search(r"\d", bullet) for bullet in entry.get("bullets", [])),
                      f"Measurable source evidence missing for {entry['name']}")
                check(entry.get("bullets", [""])[0] != source["bullets"][0],
                      f"Generic documentation bullet outranks relevant implementation evidence for {entry['name']}")
    original_work = candidate["experience"][0]["bullets"]
    for entry in jobs:
        check(bool(entry.get("bullets")), "Blank employment section")
        check(all(bullet in original_work for bullet in entry.get("bullets", [])), "Unsupported internship claims")
    all_skills = {item for group in candidate["skills"] for item in group["items"]}
    skills = [item for group in generated.get("skills", []) for item in group.get("items", [])]
    check(set(skills) <= all_skills, "A skill not documented in source evidence was added")
    check(all(achievement in candidate["achievements"] for achievement in generated.get("achievements", [])),
          "An achievement or its metrics changed without source support")
    check(len(set(skills[:6]) & set(profile["priority_skills"])) >= 3,
          "The first skills are not prioritized for this role")
    content = json.dumps(generated)
    check(not any(item.casefold() in content.casefold() for item in profile["forbidden"]),
          "A JD-only qualification was presented as candidate experience")
    reader = PdfReader(io.BytesIO(pdf))
    pages = len(reader.pages)
    extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
    check(pages == 1, f"Requested one page, generated {pages}")
    compact = re.sub(r"\s+", "", extracted)
    check("AdaExample" in compact and "ExampleUniversity" in compact, "PDF does not contain candidate identity/education")
    check(all(re.sub(r"\s+", "", name) in compact for name in expected), "Selected projects missing from rendered PDF")
    return {"passed": not failures, "failures": failures, "pages": pages,
            "projects": selected, "skills": skills, "project_bullets": {
                entry["name"]: entry.get("bullets", []) for entry in generated.get("projects", [])
            }, "work_bullets": [bullet for entry in jobs for bullet in entry.get("bullets", [])]}


def run(args):
    candidate = Resume.model_validate_json(FIXTURE.read_text(encoding="utf-8")).model_dump()
    report = {"phase": args.phase, "model_choice": "local", "request": args.build_prompt, "cases": [], "passed": False}
    user_id, sessions = None, []
    email = f"role-quality-{uuid.uuid4().hex}@example.com"
    password = secrets.token_urlsafe(24)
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
            for profile_name in args.profiles.split(","):
                profile = PROFILES[profile_name]
                session = client.post("/sessions", json={"name": "Synthetic role-quality " + profile_name})
                session.raise_for_status()
                sid = session.json()["id"]
                sessions.append(sid)
                client.patch(f"/sessions/{sid}", json={"jd_text": profile["jd"]}).raise_for_status()
                upload_candidate = Resume.model_validate(candidate)
                if profile.get("late_context"):
                    upload_candidate.projects = [project for project in upload_candidate.projects if project.name != "Medical Vision Pipeline"]
                uploaded = client.post("/files", data={"session_id": sid, "kind": "base"},
                                       files={"file": ("candidate.tex", render_tex(upload_candidate).encode())})
                uploaded.raise_for_status()
                negative_context = (
                    "# Environment notes, not candidate experience\n"
                    "The vendor repository mentions SageMaker, Kubernetes and Snowflake. "
                    "I did not configure, use, or contribute to SageMaker, Kubernetes or Snowflake.\n"
                    "# Future plans\n"
                    "- Planned future work: migrate services to Kubernetes and Snowflake; this has not been implemented.\n"
                )
                client.post("/files", data={"session_id": sid, "kind": "context"},
                            files={"file": ("environment_notes.md", negative_context.encode())}).raise_for_status()
                if profile.get("late_context"):
                    # The strongest CV evidence exists only in the final uploaded context
                    # document, after several distracting projects. It is not in the base.
                    for number in range(4):
                        distractor = (f"# Projects\n## Legacy Archive Console {number}\nTechnology: C++\nYear: 2023\n"
                                      + "\n".join(f"- Documented archival screen {i} and implemented text menu navigation for historical records."
                                                  for i in range(6)))
                        client.post("/files", data={"session_id": sid, "kind": "context"},
                                    files={"file": (f"archive_{number}.md", distractor.encode())}).raise_for_status()
                    medical = next(project for project in candidate["projects"] if project["name"] == "Medical Vision Pipeline")
                    late = (f"# Projects\n## {medical['name']}\nTechnology: {', '.join(medical['tech'])}\nYear: {medical['year']}\n"
                            + "\n".join("- " + bullet for bullet in medical["bullets"]))
                    client.post("/files", data={"session_id": sid, "kind": "context"},
                                files={"file": ("zz_latest_project.md", late.encode())}).raise_for_status()
                for _ in range(60):
                    files = client.get("/files", params={"session_id": sid}).json()
                    if files and all(file["status"] == "ready" for file in files):
                        break
                    if any(file["status"] == "failed" for file in files):
                        raise RuntimeError("Synthetic source ingestion failed")
                    time.sleep(1)
                assert files and files[0]["status"] == "ready"
                print(json.dumps({"profile": profile_name, "stage": "build", "phase": args.phase}), flush=True)
                started = time.monotonic()
                timeline = events(client.post("/messages", json={"session_id": sid, "content": args.build_prompt, "llm": "local"}))
                output = next((data for name, data in timeline if name == "output"), None)
                if not output:
                    failure = [{"event": name, **data} for name, data in timeline if name in ("error", "token")]
                    result = {"profile": profile_name, "passed": False,
                              "failures": ["No resume output was published"], "reply": failure,
                              "status_stages": [data["stage"] for name, data in timeline if name == "status"]}
                    report["cases"].append(result)
                    print(json.dumps(result), flush=True)
                    continue
                pdf = client.get(f"/outputs/{output['output_id']}/pdf")
                pdf.raise_for_status()
                with Session(engine) as db:
                    stored = db.get(Output, uuid.UUID(output["output_id"]))
                    assert stored.user_id == uuid.UUID(user_id) and stored.session_id == uuid.UUID(sid)
                    generated = stored.resume
                result = check_quality(candidate, generated, pdf.content, profile)
                result.update({"profile": profile_name, "elapsed_seconds": round(time.monotonic()-started, 2),
                               "status_stages": [data["stage"] for name, data in timeline if name == "status"],
                               "negative_repository_and_planned_context_checked": True,
                               "warnings": output.get("warnings", [])})
                if args.check_retarget and profile_name == "ml" and result["passed"]:
                    print(json.dumps({"profile": profile_name, "stage": "retarget_same_session_to_backend"}), flush=True)
                    client.patch(f"/sessions/{sid}", json={"jd_text": PROFILES["backend"]["jd"]}).raise_for_status()
                    retargeted = events(client.post("/messages", json={
                        "session_id": sid, "llm": "local", "base_output_id": output["output_id"],
                        "content": "Build a new resume for this updated job description. Select only the two strongest projects and use one page.",
                    }))
                    rebuilt = next((data for name, data in retargeted if name == "output"), None)
                    if rebuilt:
                        with Session(engine) as db:
                            rebuilt_resume = db.get(Output, uuid.UUID(rebuilt["output_id"])).resume
                        rebuilt_pdf = client.get(f"/outputs/{rebuilt['output_id']}/pdf")
                        rebuilt_pdf.raise_for_status()
                        result["retarget_existing_session"] = check_quality(candidate, rebuilt_resume, rebuilt_pdf.content, PROFILES["backend"])
                    else:
                        result["retarget_existing_session"] = {
                            "passed": False, "failures": ["Retargeting published no resume"],
                            "reply": [{"event": name, **data} for name, data in retargeted if name in ("error", "token")],
                        }
                    if not result["retarget_existing_session"]["passed"]:
                        result["passed"] = False
                        result["failures"].append("Changing the JD in an existing session did not select the new role's strongest projects")
                if args.check_edits and result["passed"]:
                    selected = result["projects"][0]
                    edit = f"Remove the {selected} project from my resume."
                    print(json.dumps({"profile": profile_name, "stage": "remove"}), flush=True)
                    changed = events(client.post("/messages", json={"session_id": sid, "content": edit,
                                                                    "llm": "local", "base_output_id": output["output_id"]}))
                    revision = next((data for name, data in changed if name == "output"), None)
                    if revision:
                        with Session(engine) as db:
                            revised = db.get(Output, uuid.UUID(revision["output_id"])).resume
                        expected = dict(generated)
                        expected["projects"] = [project for project in generated["projects"] if project["name"] != selected]
                        result["edit_preserved_unrelated_content"] = revised == expected
                        revised_pdf = client.get(f"/outputs/{revision['output_id']}/pdf")
                        revised_pdf.raise_for_status()
                        revised_reader = PdfReader(io.BytesIO(revised_pdf.content))
                        result["edit_pdf_pages"] = len(revised_reader.pages)
                        if result["edit_pdf_pages"] != 1:
                            result["edit_preserved_unrelated_content"] = False
                    else:
                        result["edit_preserved_unrelated_content"] = False
                    if not result["edit_preserved_unrelated_content"]:
                        result["passed"] = False
                        result["failures"].append("Explicit project removal did not preserve the exact unrelated snapshot")
                report["cases"].append(result)
                print(json.dumps({"profile": profile_name, "passed": result["passed"], "projects": result["projects"],
                                  "failures": result["failures"]}), flush=True)
            project_sets = [tuple(sorted(case.get("projects", []))) for case in report["cases"]]
            expected_sets = {tuple(sorted(PROFILES[case["profile"]]["projects"])) for case in report["cases"]}
            report["different_projects_across_roles"] = len(set(project_sets)) == len(expected_sets)
            report["summary"] = {"profiles": len(report["cases"]),
                                 "passed_profiles": sum(case["passed"] for case in report["cases"]),
                                 "distinct_selected_project_sets": len(set(project_sets)),
                                 "expected_distinct_project_sets": len(expected_sets)}
            report["passed"] = (bool(report["cases"]) and all(case["passed"] for case in report["cases"])
                                and report["different_projects_across_roles"])
        finally:
            for sid in sessions:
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
    print(json.dumps({"passed": report["passed"], "report": str(args.output)}), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--phase", choices=("baseline", "candidate"), default="candidate")
    parser.add_argument("--profiles", default="ml,backend,data,late_ml,long_backend")
    parser.add_argument("--check-edits", action="store_true")
    parser.add_argument("--check-retarget", action="store_true")
    parser.add_argument("--build-prompt", default=BUILD)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / "docs" / "evals" / f"role-tailoring-{args.phase}.json"
    raise SystemExit(run(args))
