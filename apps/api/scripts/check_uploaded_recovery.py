"""Replay uploaded-PDF recovery through HTTP; default uses a disposable session clone.

Run inside the API container. No resume text, credentials, contacts or URLs are printed.
--recover appends a source-restored version to the original session without rewriting history.
"""

import argparse
import asyncio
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
from resumepilot_api.services.ingestion import storage_path
from resumepilot_api.services.resume_import import import_uploaded_resume


def timeline(response):
    response.raise_for_status()
    events = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def run(session_id, llm="local", recover=False):
    engine = create_engine(settings.database_url)
    clone_id = None
    report = {"mode": "recover" if recover else "isolated_clone", "llm": llm, "checks": []}
    with Session(engine) as db:
        source = db.get(ResumeSession, session_id)
        owner = source.user_id
        base = db.scalar(select(UploadedFile).where(UploadedFile.session_id == session_id, UploadedFile.kind == "base"))
        assert base and base.status == "ready"
        expected = asyncio.run(import_uploaded_resume(base)).resume.model_dump()
        original_pdf = storage_path(base.user_id, base.content_hash, base.file_type).read_bytes()
        if recover:
            target_id = session_id
        else:
            clone = ResumeSession(user_id=owner, name="Temporary uploaded-original regression", jd_text=source.jd_text, base_tex=source.base_tex)
            db.add(clone)
            db.flush()
            clone_id = target_id = clone.id
            for file in db.scalars(select(UploadedFile).where(UploadedFile.session_id == session_id)).all():
                copied = UploadedFile(session_id=target_id, user_id=owner, filename=file.filename, kind=file.kind,
                                      content_hash=file.content_hash, file_type=file.file_type, size_bytes=file.size_bytes,
                                      status=file.status, error=file.error)
                db.add(copied)
                db.flush()
                for chunk in db.scalars(select(Chunk).where(Chunk.file_id == file.id)).all():
                    db.add(Chunk(file_id=copied.id, session_id=target_id, user_id=owner, content=chunk.content,
                                 embedding=chunk.embedding, section_name=chunk.section_name, page_num=chunk.page_num,
                                 chunk_index=chunk.chunk_index))
            for saved in db.scalars(select(Output).where(Output.session_id == session_id, Output.version <= 2)).all():
                db.add(Output(session_id=target_id, user_id=owner, version=saved.version, resume=saved.resume,
                              tex=saved.tex, pdf=saved.pdf, warnings=saved.warnings))
            db.commit()
        bad = db.scalar(select(Output).where(Output.session_id == target_id, Output.version == 2))
        bad_id = str(bad.id)

    try:
        with httpx.Client(base_url="http://127.0.0.1:8000", timeout=600,
                          headers={"Authorization": "Bearer " + create_access_token(owner)}) as client:
            def send(request, base_id=None):
                print(json.dumps({"request": request, "phase": "running"}), flush=True)
                events = timeline(client.post("/messages", json={"session_id": str(target_id), "base_output_id": base_id,
                                                                  "llm": llm, "content": request}))
                errors = [data for event, data in events if event == "error"]
                assert not errors, errors
                return next((data for event, data in events if event == "output"), None), events

            result, events = send("Restore my original uploaded resume." if recover else "restore resume", bad_id)
            assert result, [(event, data) for event, data in events if event in ("token", "error")]
            with Session(engine) as db:
                restored = db.get(Output, uuid.UUID(result["output_id"]))
                assert restored.resume == expected
                assert bytes(restored.pdf) == original_pdf
            restored_id = result["output_id"]
            report["checks"].append("Restore with zero complete saved drafts uses the original upload and copies the PDF byte for byte")
            if not recover:
                for _ in range(2):
                    result, events = send("Build my resume for this job", bad_id)
                    assert result, [(event, data) for event, data in events if event in ("token", "error")]
                    with Session(engine) as db:
                        built = db.get(Output, uuid.UUID(result["output_id"]))
                        for section, anchor in (("experience", "company"), ("projects", "name"), ("education", "institution"), ("achievements", "title")):
                            for original in expected[section]:
                                match = next((entry for entry in built.resume[section] if entry[anchor] == original[anchor]), None)
                                assert match is not None, f"Missing original {section} entry"
                                if "bullets" in original:
                                    assert set(original["bullets"]) <= set(match["bullets"])
                        assert built.pdf and len(PdfReader(io.BytesIO(built.pdf)).pages) > 0
                    report["checks"].append("Fresh build from the incomplete selected version retains every uploaded entry and original bullet")
                result, events = send("need the resume under 1 page", restored_id)
                fit_id = result["output_id"] if result else restored_id
                with Session(engine) as db:
                    fitted = db.get(Output, uuid.UUID(fit_id))
                    assert len(PdfReader(io.BytesIO(fitted.pdf)).pages) == 1
                    for section, anchor in (("projects", "name"), ("experience", "company"), ("education", "institution")):
                        assert [entry[anchor] for entry in fitted.resume[section]] == [entry[anchor] for entry in expected[section]]
                report["checks"].append("Page fit produces a measured one-page PDF without deleting original entries")
                result, events = send("remove the Amazon ML challenge project from the resume and make resume 1 page", fit_id)
                if result:
                    with Session(engine) as db:
                        fitted = db.get(Output, uuid.UUID(result["output_id"]))
                        assert fitted.resume == expected
                report["checks"].append("Absent Amazon project cannot cause a different project or the resume to be deleted")
            report.update({"passed": True, "restored_version": restored.version,
                           "original_counts": {key: len(expected[key]) for key in ("experience", "projects", "education", "skills", "achievements")},
                           "original_bullets": sum(len(item["bullets"]) for key in ("experience", "projects") for item in expected[key])})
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
    parser.add_argument("--llm", choices=("local", "api"), default="local")
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    run(args.session_id, args.llm, args.recover)
