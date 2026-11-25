"""Evaluate an owned session's full source inventory through the local HTTP app.

Run in the API container so original uploads are available. Default clones metadata
and cleans up the clone. --apply appends one tailored output to the actual session.
No contacts, tokens or private source prose are printed or written to the report.
"""

import argparse
import asyncio
import io
import itertools
import json
import uuid
from pathlib import Path

import httpx
from pypdf import PdfReader
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from resumepilot_api.adapters.orm import Chunk, Output, ResumeSession, UploadedFile
from resumepilot_api.core.config import settings
from resumepilot_api.core.security import create_access_token
from resumepilot_api.domain.resume import Resume
from resumepilot_api.services.bullet_diversity import redundant_bullets
from resumepilot_api.services.resume_import import import_uploaded_resume
from resumepilot_api.services.tailoring_inventory import (
    build_inventory,
    load_source_documents,
)


def run(session_id, apply=False, output=None, required_skills=(), forbidden_skills=(), first_work=()):
    engine = create_engine(settings.database_url)
    clone_id = None
    with Session(engine) as db:
        source = db.get(ResumeSession, session_id)
        owner = source.user_id
        files = db.scalars(select(UploadedFile).where(UploadedFile.session_id == session_id,
                                                     UploadedFile.status == "ready")).all()
        base = next(file for file in files if file.kind == "base")
        imported = asyncio.run(import_uploaded_resume(base))
        inventory = build_inventory(imported.resume if imported else None, asyncio.run(load_source_documents(files)))
        if apply:
            target_id = session_id
        else:
            clone = ResumeSession(user_id=owner, name="Temporary full-source tailoring evaluation", jd_text=source.jd_text, base_tex=source.base_tex)
            db.add(clone)
            db.flush()
            target_id = clone_id = clone.id
            for file in files:
                copied = UploadedFile(session_id=target_id, user_id=owner, filename=file.filename, kind=file.kind,
                                      content_hash=file.content_hash, file_type=file.file_type, size_bytes=file.size_bytes,
                                      status=file.status, error=file.error)
                db.add(copied)
                db.flush()
                for chunk in db.scalars(select(Chunk).where(Chunk.file_id == file.id)).all():
                    db.add(Chunk(file_id=copied.id, session_id=target_id, user_id=owner, content=chunk.content,
                                 embedding=chunk.embedding, section_name=chunk.section_name, page_num=chunk.page_num,
                                 chunk_index=chunk.chunk_index))
            db.commit()
    report = {"mode": "apply" if apply else "isolated_clone", "model": settings.local_llm_model}
    try:
        with httpx.Client(base_url="http://127.0.0.1:8000", timeout=600,
                          headers={"Authorization": "Bearer " + create_access_token(owner)}) as client:
            response = client.post("/messages", json={"session_id": str(target_id), "llm": "local",
                                                       "content": "Build a one-page resume tailored to this job description. Choose the best projects and prioritize the most relevant technical results from all my uploaded files."})
            response.raise_for_status()
            events = []
            for block in response.text.strip().split("\n\n"):
                fields = dict(line.split(": ", 1) for line in block.splitlines())
                events.append((fields["event"], json.loads(fields["data"])))
            result = next((data for event, data in events if event == "output"), None)
            assert result, [data for event, data in events if event in {"error", "token"}]
            with Session(engine) as db:
                stored = db.get(Output, uuid.UUID(result["output_id"]))
                resume = Resume.model_validate(stored.resume)
                assert resume.header == inventory.header
                assert resume.education == inventory.education
                checked = 0
                for section, anchor in (("experience", "company"), ("projects", "name")):
                    for entry in getattr(resume, section):
                        original = next(item for item in inventory.entries if item.section == section
                                        and getattr(item.data, anchor) == getattr(entry, anchor))
                        assert entry.model_dump(exclude={"bullets"}) == original.data.model_dump(exclude={"bullets"})
                        assert entry.bullets and set(entry.bullets) <= {fact.text for fact in original.bullets}
                        assert not any(redundant_bullets(a, b) for a, b in itertools.combinations(entry.bullets, 2)), "Repeated source claims displaced distinct results"
                        checked += len(entry.bullets)
                original_jobs = {item.name for item in inventory.entries if item.section == "experience"}
                assert {entry.company for entry in resume.experience} == original_jobs
                assert len(PdfReader(io.BytesIO(stored.pdf)).pages) == 1
                assert all(fragment not in stored.tex for fragment in ("serving500", "userswith", "processing2,000", "by90")), "PDF-extraction spacing artifacts leaked into the rendered resume"
                skills = {item for group in inventory.skills for item in group.items}
                selected_skills = {item for group in resume.skills for item in group.items}
                assert selected_skills <= skills
                assert set(required_skills) <= selected_skills, "A role-critical documented skill was not selected"
                assert not set(forbidden_skills) & selected_skills, "Unrelated skills displaced the role's core skills"
                for expected in first_work:
                    company, _, term = expected.partition(":")
                    entry = next(item for item in resume.experience if item.company == company)
                    assert term.casefold() in entry.bullets[0].casefold(), "The strongest role-specific work result was not prioritized"
                report.update({"passed": True, "version": stored.version, "pages": 1,
                               "source_entries": len(inventory.entries),
                               "source_bullets": sum(len(entry.bullets) for entry in inventory.entries),
                               "selected_bullets": checked,
                               "selected_experience": len(resume.experience), "selected_projects": len(resume.projects),
                               "selected_skills": sum(len(group.items) for group in resume.skills),
                               "unchanged_identity_and_education": True, "source_owned_metadata_and_bullets": True,
                               "all_original_employers_retained": True, "warnings": result.get("warnings", [])})
                report.update({"repeated_claim_check": True, "display_spacing_check": True})
                if required_skills or forbidden_skills or first_work:
                    report["role_specific_expectations_checked"] = True
        print(json.dumps(report, indent=2), flush=True)
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        if clone_id:
            with Session(engine) as db:
                db.delete(db.get(ResumeSession, clone_id))
                db.commit()
        engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", type=uuid.UUID, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-skill", action="append", default=[])
    parser.add_argument("--forbid-skill", action="append", default=[])
    parser.add_argument("--first-work", action="append", default=[], help="company:term expected in its first selected work bullet")
    args = parser.parse_args()
    run(args.session_id, args.apply, args.output, args.require_skill, args.forbid_skill, args.first_work)
