"""Regression against a real saved history, including incomplete versions and repeated edits.

Run inside the API container. Default uses an isolated session clone and deletes it afterwards.
--recover copies a complete saved resume into the original session via the public HTTP flow.
Only aggregate validation results are printed; no tokens, contacts or resume prose are emitted.
"""

import argparse
import io
import json
import uuid

import httpx
from pypdf import PdfReader
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from resumepilot_api.adapters.orm import Output, ResumeSession
from resumepilot_api.core.config import settings
from resumepilot_api.core.security import create_access_token


def timeline(response):
    response.raise_for_status()
    result = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        result.append((fields["event"], json.loads(fields["data"])))
    return result


def run(session_id, good_version, incomplete_version, recover=False):
    engine = create_engine(settings.database_url)
    clone_id = None
    report = {"mode": "recover" if recover else "isolated_clone", "checks": []}
    with Session(engine) as db:
        source = db.get(ResumeSession, session_id)
        owner = source.user_id
        good = db.scalar(select(Output).where(Output.session_id == session_id, Output.version == good_version))
        complete_data, complete_tex, complete_pdf = good.resume, good.tex, good.pdf
        if recover:
            target_id = session_id
        else:
            clone = ResumeSession(user_id=owner, name="Temporary default-resume regression", jd_text=source.jd_text, base_tex=source.base_tex)
            db.add(clone)
            db.flush()
            clone_id = target_id = clone.id
            for saved in db.scalars(select(Output).where(Output.session_id == session_id, Output.version >= 7, Output.version <= max(good_version, incomplete_version))).all():
                db.add(Output(session_id=target_id, user_id=owner, version=saved.version, resume=saved.resume,
                              tex=saved.tex, pdf=saved.pdf, warnings=saved.warnings))
            db.commit()
        bad = db.scalar(select(Output).where(Output.session_id == target_id, Output.version == incomplete_version))
        bad_id = str(bad.id)
        good_id = str(db.scalar(select(Output.id).where(Output.session_id == target_id, Output.version == good_version)))

    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=400,
                      headers={"Authorization": "Bearer " + create_access_token(owner)}) as client:
        def send(base_id, request):
            events = timeline(client.post("/messages", json={"session_id": str(target_id), "base_output_id": base_id,
                                                              "llm": "local", "content": request}))
            result = next((data for event, data in events if event == "output"), None)
            return result, events

        def verify_copy(result):
            with Session(engine) as db:
                saved = db.get(Output, uuid.UUID(result["output_id"]))
                assert saved.resume == complete_data, "Restored content differs from the complete saved resume"
                assert saved.tex == complete_tex and bytes(saved.pdf) == bytes(complete_pdf), "Restore regenerated the artifact"
            pdf = client.get(f"/outputs/{result['output_id']}/pdf")
            pdf.raise_for_status()
            assert len(PdfReader(io.BytesIO(pdf.content)).pages) == 1

        try:
            combined = "remove the Amazon ML challenge project from the resume and make resume 1 page ."
            if not recover:
                result, events = send(bad_id, combined)
                assert result is None
                assert "incomplete" in "".join(data["text"] for event, data in events if event == "token")
                report["checks"].append("Incomplete selected version cannot be used to delete another entry")
                result, events = send(good_id, combined)
                assert result is None, "An already-absent project should not create another version"
                assert "absent" in "".join(data["text"] for event, data in events if event == "token")
                report["checks"].append("Absent named project is a no-op; work and other projects remain unchanged")
            result, events = send(bad_id, f"Restore version {good_version} as my complete default resume for this job." if recover else "return me the default good resume for this internship .")
            assert result is not None, events[-2:]
            assert not any(event == "status" and data.get("stage") == "generate" for event, data in events)
            verify_copy(result)
            restored_id, restored_version = result["output_id"], result["version"]
            report["checks"].append("Default-good request restores the complete saved artifact without generation")
            if not recover:
                for _ in range(2):
                    result, events = send(restored_id, combined)
                    assert result is None
                    result, events = send(restored_id, "return me the default good resume for this internship .")
                    assert result is not None
                    verify_copy(result)
                    restored_id = result["output_id"]
                report["checks"].append("Repeated combined edits and default restores preserve identical complete content")
            versions = client.get("/outputs", params={"session_id": str(target_id)}).json()
            selected = next(version for version in versions if version["id"] == restored_id)
            assert selected["usable"] is True
            assert next(version for version in versions if version["id"] == bad_id)["usable"] is False
            report.update({"restored_version": restored_version, "pages": 1,
                           "counts": {key: len(complete_data[key]) for key in ("experience", "projects", "education", "skills", "achievements")},
                           "bullets": sum(len(item["bullets"]) for key in ("experience", "projects") for item in complete_data[key]),
                           "passed": True})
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
    parser.add_argument("--good-version", type=int, required=True)
    parser.add_argument("--incomplete-version", type=int, required=True)
    parser.add_argument("--recover", action="store_true")
    options = parser.parse_args()
    run(options.session_id, options.good_version, options.incomplete_version, options.recover)
