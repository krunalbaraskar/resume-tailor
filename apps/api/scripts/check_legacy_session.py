"""Run inside the Docker API against an owned saved session.

Default: clone the session metadata/chunks without copying or changing original upload bytes,
exercise legacy recovery plus a selected edit over HTTP, then delete only the clone.
--recover saves the verified removal and page-fit versions in the original session instead.
Reports contain counts/version IDs, never resume text, contacts, source files or tokens.
"""

import argparse
import io
import json
import uuid

import httpx
from pypdf import PdfReader
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from resumepilot_api.adapters.orm import Chunk, Output, ResumeSession, UploadedFile
from resumepilot_api.core.config import settings
from resumepilot_api.core.security import create_access_token
from resumepilot_api.domain.saved_resume import output_resume
from resumepilot_api.services.guard import RequestIntent
from resumepilot_api.services.resume_edits import apply_selection_edit, resume_entries


def parse_events(response):
    response.raise_for_status()
    events = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def counts(resume):
    return {section: len(resume.get(section, [])) for section in ("experience", "projects", "education", "skills", "achievements")}


def run(session_id, source_version, recover=False):
    engine = create_engine(settings.database_url)
    clone_id = None
    with Session(engine) as db:
        source_session = db.get(ResumeSession, session_id)
        if source_session is None:
            raise RuntimeError("Source session not found")
        source_output = db.scalar(select(Output).where(Output.session_id == session_id, Output.version == source_version))
        baseline = output_resume(source_output).model_dump()
        owner = source_session.user_id
        target_id, base_id = session_id, source_output.id
        if not recover:
            clone = ResumeSession(user_id=owner, name="Temporary legacy revision check",
                                  jd_text=source_session.jd_text, base_tex=source_session.base_tex)
            db.add(clone)
            db.flush()
            clone_id = target_id = clone.id
            for file in db.scalars(select(UploadedFile).where(UploadedFile.session_id == session_id)).all():
                copy = UploadedFile(user_id=owner, session_id=target_id, filename=file.filename,
                                    content_hash=file.content_hash, file_type=file.file_type, kind=file.kind,
                                    size_bytes=file.size_bytes, status=file.status)
                db.add(copy)
                db.flush()
                for chunk in db.scalars(select(Chunk).where(Chunk.file_id == file.id)).all():
                    db.add(Chunk(user_id=owner, session_id=target_id, file_id=copy.id, content=chunk.content,
                                 page_num=chunk.page_num, chunk_index=chunk.chunk_index,
                                 section_name=chunk.section_name, embedding=chunk.embedding))
            legacy = Output(user_id=owner, session_id=target_id, version=1, tex=source_output.tex,
                            pdf=source_output.pdf, resume=None, warnings=[])
            db.add(legacy)
            db.flush()
            base_id = legacy.id
            # Reproduce the sparse newer version that used to hide the usable legacy draft.
            db.add(Output(user_id=owner, session_id=target_id, version=2, tex="sparse test version",
                          pdf=None, resume={"skills": baseline["skills"][:1]}, warnings=[]))
            db.commit()
    report = {"mode": "recover" if recover else "isolated_clone", "source_version": source_version,
              "baseline_counts": counts(baseline), "checks": []}
    try:
        with httpx.Client(base_url="http://127.0.0.1:8000", timeout=400,
                          headers={"Authorization": "Bearer " + create_access_token(owner)}) as client:
            request = "Remove the Amazon ML Challenge project from this version. Keep every other section and every other bullet exactly the same."
            timeline = parse_events(client.post("/messages", json={"session_id": str(target_id),
                                      "base_output_id": str(base_id), "content": request, "llm": "local"}))
            result = next((data for event, data in timeline if event == "output"), None)
            if result is None:
                raise AssertionError("Deletion did not produce a version: " + json.dumps(timeline[-2:]))
            with Session(engine) as db:
                removed = db.get(Output, uuid.UUID(result["output_id"])).resume
            matching_ids = [entry["id"] for entry in resume_entries(baseline)
                            if entry["section"] == "projects" and "Amazon ML Challenge" in entry["name"]]
            assert len(matching_ids) == 1
            expected = apply_selection_edit(baseline, RequestIntent(allowed=True, task="tailor", edit="remove",
                                                                  remove_ids=matching_ids)).model_dump()
            assert removed == expected, "Deletion changed unrelated content"
            report["checks"].append({"operation": "remove_one_project", "version": result["version"],
                                     "counts": counts(removed), "unrelated_content_identical": True})
            timeline = parse_events(client.post("/messages", json={"session_id": str(target_id),
                                      "base_output_id": result["output_id"], "content": "need the resume under 1 page", "llm": "local"}))
            result = next((data for event, data in timeline if event == "output"), None)
            if result is None:
                raise AssertionError("Page fitting did not produce a version: " + json.dumps(timeline[-2:]))
            pdf = client.get(f"/outputs/{result['output_id']}/pdf")
            pdf.raise_for_status()
            pages = len(PdfReader(io.BytesIO(pdf.content)).pages)
            with Session(engine) as db:
                fitted = db.get(Output, uuid.UUID(result["output_id"])).resume
            assert pages == 1
            assert counts(fitted) == counts(removed), json.dumps({"error":"Fitting deleted an entire entry", "before":counts(removed), "after":counts(fitted), "stages":[data for event,data in timeline if event == "status"]})
            assert fitted["header"] == removed["header"]
            for section in counts(removed):
                for before, after in zip(removed[section], fitted[section], strict=True):
                    assert {k: v for k, v in before.items() if k != "bullets"} == {k: v for k, v in after.items() if k != "bullets"}
                    if "bullets" in before:
                        assert after["bullets"] == before["bullets"][:len(after["bullets"])]
                        assert after["bullets"] or not before["bullets"]
            report["checks"].append({"operation": "one_page", "version": result["version"], "pages": pages,
                                     "counts": counts(fitted), "all_entries_preserved": True,
                                     "remaining_bullets": sum(len(item["bullets"]) for section in ("experience", "projects") for item in fitted[section])})
            report["passed"] = True
            print(json.dumps(report, indent=2), flush=True)
    finally:
        if clone_id:
            with Session(engine) as db:
                db.delete(db.get(ResumeSession, clone_id))
                db.commit()
        engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", type=uuid.UUID, required=True)
    parser.add_argument("--source-version", type=int, required=True)
    parser.add_argument("--recover", action="store_true")
    options = parser.parse_args()
    run(options.session_id, options.source_version, options.recover)
