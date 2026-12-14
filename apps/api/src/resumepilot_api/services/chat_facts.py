"""Facts a candidate tells the assistant about themselves, kept as one of their own files.

"My internship ended in Aug 2024" or "add my AWS Cloud Practitioner certificate" is the
candidate's own statement. It goes on the resume (services/resume_operations.py) and is written
to a file in the session, "stated-in-chat.md", listed with their uploads: they can see what was
taken from the chat, delete it, and every later build or edit reads it like any other note.
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime

from sqlalchemy import select

from resumepilot_api.adapters.orm import ResumeSession, UploadedFile, User
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.services.ingestion import (
    IngestionError,
    process_file,
    remove_files_bytes,
    storage_path,
    store_upload,
)

log = logging.getLogger(__name__)

FILENAME = "stated-in-chat.md"
HEADING = "# Stated in chat\n\nFacts the candidate stated about themselves in the resume chat.\n"
_pending: set[asyncio.Task] = set()  # keeps background indexing alive until it finishes


async def record_stated(user_id: uuid.UUID, session_id: uuid.UUID, facts: list[str]) -> bool:
    """Append `facts` to the session's stated-in-chat file. False if it couldn't be saved."""
    facts = [" ".join(fact.split()) for fact in facts if fact.strip()]
    if not facts:
        return True
    async with SessionLocal() as db:
        user = await db.get(User, user_id)
        session = await db.get(ResumeSession, session_id)
        if user is None or session is None or session.user_id != user_id:
            return False
        old = await db.scalar(select(UploadedFile).where(
            UploadedFile.session_id == session_id, UploadedFile.user_id == user_id,
            UploadedFile.filename == FILENAME, UploadedFile.kind == "context"))
        text = HEADING
        if old is not None:
            try:
                path = storage_path(old.user_id, old.content_hash, old.file_type)
                text = (await asyncio.to_thread(path.read_bytes)).decode("utf-8", errors="replace")
            except OSError:
                log.warning("Could not read the stated-in-chat file; starting a new one")
        known = set(text.splitlines())
        day = datetime.now(UTC).date().isoformat()
        added = [line for line in (f"- {fact} ({day})" for fact in facts) if line not in known]
        if not added:
            return True
        text = text.rstrip("\n") + "\n" + "\n".join(added) + "\n"
        if old is not None:
            await db.delete(old)  # its chunks go with it
            await db.commit()
            await remove_files_bytes(db, [old])
        try:
            record = await store_upload(db, user, session, FILENAME, text.encode("utf-8"), "context")
        except IngestionError as exc:
            log.warning("Could not save facts stated in chat: %s", exc.message)
            return False
    task = asyncio.create_task(process_file(record.id))
    _pending.add(task)
    task.add_done_callback(_pending.discard)
    return True
