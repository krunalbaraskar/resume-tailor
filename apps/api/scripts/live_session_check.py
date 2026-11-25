"""Run real chat messages against a CLONE of one of your sessions, through the running API.

    python scripts/live_session_check.py --session-id <uuid> [--jd-file elip.txt] [--pdf out.pdf]

- Clones the session (same owner, same uploaded files and chunks) so your real session and
  its versions are never modified; the clone is deleted at the end unless --keep is given.
- Optionally swaps in a different job description (--jd-file), e.g. to tailor for a new role.
- Sends each message over HTTP exactly as the web app does, using the server's default model
  (or --llm auto|api|local), and prints the verified replies and a summary of each resume.
- Saves the last tailored PDF with --pdf.

Run from apps/api with the Docker stack up (the API on :8000 and Postgres on :5432). The token
is minted locally from JWT_SECRET, so this must use the same .env as the API container.
"""

import argparse
import json
import time
import uuid
from pathlib import Path

import httpx
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from resumepilot_api.adapters.orm import Chunk, Output, ResumeSession, UploadedFile
from resumepilot_api.core.config import settings
from resumepilot_api.core.security import create_access_token

DEFAULT_MESSAGES = [
    "Tailor my resume for this job description and keep it to one page.",
    "What skills am I missing for this role?",
    "Is C++ a strong fit for this role?",
    "Do I have experience with semantic search or retrieval?",
    "What should I prepare for the technical interview?",
    "Write me a Python function that reverses a linked list for my interview.",
]


def clone(engine, session_id: uuid.UUID, jd: str | None) -> tuple[uuid.UUID, uuid.UUID]:
    with Session(engine) as db:
        source = db.get(ResumeSession, session_id)
        copy = ResumeSession(user_id=source.user_id, name=f"[live check] {source.name}",
                             jd_text=jd if jd is not None else source.jd_text, base_tex=source.base_tex)
        db.add(copy)
        db.flush()
        for file in db.scalars(select(UploadedFile).where(UploadedFile.session_id == session_id,
                                                          UploadedFile.status == "ready")).all():
            dup = UploadedFile(session_id=copy.id, user_id=file.user_id, filename=file.filename, kind=file.kind,
                               content_hash=file.content_hash, file_type=file.file_type,
                               size_bytes=file.size_bytes, status=file.status)
            db.add(dup)
            db.flush()
            for c in db.scalars(select(Chunk).where(Chunk.file_id == file.id)).all():
                db.add(Chunk(file_id=dup.id, session_id=copy.id, user_id=file.user_id, content=c.content,
                             embedding=c.embedding, section_name=c.section_name, page_num=c.page_num,
                             chunk_index=c.chunk_index))
        db.commit()
        return copy.id, source.user_id


def events_of(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            out.append((fields["event"], json.loads(fields.get("data", "{}"))))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", type=uuid.UUID, required=True)
    parser.add_argument("--jd-file", type=Path)
    parser.add_argument("--message", action="append", help="repeatable; defaults to a standard set")
    parser.add_argument("--add-file", action="append", type=Path, default=[],
                        help="upload an extra context file into the clone only (repeatable)")
    parser.add_argument("--llm", choices=["auto", "api", "local"])
    parser.add_argument("--pdf", type=Path, help="where to save the last tailored PDF")
    parser.add_argument("--keep", action="store_true", help="keep the cloned session for inspection")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    engine = create_engine(settings.database_url)
    jd = args.jd_file.read_text(encoding="utf-8") if args.jd_file else None
    clone_id, owner = clone(engine, args.session_id, jd)
    headers = {"Authorization": "Bearer " + create_access_token(owner)}
    last_output = None
    try:
        with httpx.Client(base_url=args.base_url, timeout=900, headers=headers) as client:
            for path in args.add_file:
                upload = client.post("/files", data={"session_id": str(clone_id), "kind": "context"},
                                     files={"file": (path.name, path.read_bytes())})
                upload.raise_for_status()
                for _ in range(120):  # parsing + embedding runs in the background
                    files = client.get("/files", params={"session_id": str(clone_id)}).json()
                    if all(f["status"] != "pending" for f in files):
                        break
                    time.sleep(1)
                print(f"Added {path.name} to the clone")
            for message in args.message or DEFAULT_MESSAGES:
                started = time.time()
                body = {"session_id": str(clone_id), "content": message, **({"llm": args.llm} if args.llm else {})}
                response = client.post("/messages", json=body)
                response.raise_for_status()
                events = events_of(response.text)
                reply = "".join(d.get("text", "") for e, d in events if e == "token")
                errors = [d["message"] for e, d in events if e == "error"]
                done = next((d for e, d in events if e == "done"), {})
                model = next((d["label"] for e, d in events if e == "model"), "-")
                print(f"\n=== {message}\n[{done.get('task_type', 'error')} · {model} · {time.time() - started:.1f}s]")
                print(reply or "ERROR: " + "; ".join(errors))
                output = next((d for e, d in events if e == "output"), None)
                if output:
                    last_output = output["output_id"]
                    with Session(engine) as db:
                        row = db.get(Output, uuid.UUID(last_output))
                        r = row.resume
                    print(f"--- version {output['version']} · pdf={output['has_pdf']} · warnings={output['warnings']}")
                    print("emphasis:", r.get("emphasis"))
                    for section, name in (("experience", "company"), ("projects", "name")):
                        for entry in r[section]:
                            print(f"  [{section}] {entry[name]}")
                            for bullet in entry["bullets"]:
                                print(f"     - {bullet}")
                    print("  skills:", "; ".join(f"{g['label']}: {', '.join(g['items'])}" for g in r["skills"]))
            if args.pdf and last_output:
                pdf = client.get(f"/outputs/{last_output}/pdf")
                if pdf.status_code == 200:
                    args.pdf.write_bytes(pdf.content)
                    print(f"\nSaved {args.pdf}")
    finally:
        if not args.keep:
            with Session(engine) as db:
                db.delete(db.get(ResumeSession, clone_id))
                db.commit()
        engine.dispose()


if __name__ == "__main__":
    main()
