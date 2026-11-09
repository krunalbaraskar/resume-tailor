"""Upload handling: validate -> hash -> store on disk -> (background) parse, chunk, embed."""

import asyncio
import hashlib
import logging
import uuid
from pathlib import Path, PurePath

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from resumepilot_api.adapters.orm import Chunk, ResumeSession, UploadedFile, User
from resumepilot_api.core.config import settings
from resumepilot_api.core.db import SessionLocal
from resumepilot_api.core.providers import get_embedder
from resumepilot_api.domain.chunking import chunk_sections
from resumepilot_api.services.parsing import SUPPORTED_TYPES, ParseError, parse_file

log = logging.getLogger(__name__)


class IngestionError(Exception):
    """A rejected upload. `status_code` is the HTTP status the router should return."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def storage_path(user_id: uuid.UUID, content_hash: str, file_type: str) -> Path:
    """Disk location. Built only from a UUID, a hex hash and a whitelisted extension,
    never from the client's filename, so path traversal is impossible."""
    return Path(settings.storage_dir) / str(user_id) / f"{content_hash}.{file_type}"


def _check_magic_bytes(data: bytes, file_type: str) -> None:
    """Cheap check that the content matches the extension (a .pdf that isn't a PDF, etc.)."""
    if file_type == "pdf" and not data.lstrip()[:5] == b"%PDF-":
        raise IngestionError("This file is not a valid PDF.", 415)
    if file_type == "docx" and not data.startswith(b"PK\x03\x04"):
        raise IngestionError("This file is not a valid .docx document.", 415)


async def store_upload(
    db: AsyncSession, user: User, session: ResumeSession, filename: str, data: bytes
) -> UploadedFile:
    """Validate and save an upload; returns the new row with status 'pending'."""
    display_name = PurePath(filename.replace("\\", "/")).name[:500] or "upload"
    file_type = PurePath(display_name).suffix.lower().lstrip(".")
    if file_type not in SUPPORTED_TYPES:
        raise IngestionError(
            f"Unsupported file type. Allowed: {', '.join(sorted(SUPPORTED_TYPES))}.", 415
        )
    if not data:
        raise IngestionError("The file is empty.", 400)
    if len(data) > settings.max_file_bytes:
        raise IngestionError(
            f"File too large (limit {settings.max_file_bytes // (1024 * 1024)} MB).", 413
        )
    _check_magic_bytes(data, file_type)

    content_hash = hashlib.sha256(data).hexdigest()
    duplicate = await db.execute(
        select(UploadedFile.id).where(
            UploadedFile.session_id == session.id, UploadedFile.content_hash == content_hash
        )
    )
    if duplicate.first() is not None:
        raise IngestionError("This file was already uploaded to this session.", 409)

    used = await db.scalar(
        select(func.coalesce(func.sum(UploadedFile.size_bytes), 0)).where(
            UploadedFile.session_id == session.id
        )
    )
    if (used or 0) + len(data) > settings.max_session_bytes:
        limit_mb = settings.max_session_bytes // (1024 * 1024)
        raise IngestionError(
            f"Session storage limit reached ({limit_mb} MB). Delete some files first.", 413
        )

    path = storage_path(user.id, content_hash, file_type)

    def _write() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():  # same bytes already stored for this user
            path.write_bytes(data)

    await asyncio.to_thread(_write)

    record = UploadedFile(
        session_id=session.id,
        user_id=user.id,
        filename=display_name,
        content_hash=content_hash,
        file_type=file_type,
        size_bytes=len(data),
        status="pending",
    )
    db.add(record)
    # The first .tex upload becomes the base resume template (kept raw, not stripped).
    if file_type == "tex" and not session.base_tex:
        session.base_tex = data.decode("utf-8-sig", errors="replace")
    try:
        await db.commit()
    except IntegrityError:  # two identical uploads raced; the unique constraint caught it
        await db.rollback()
        raise IngestionError("This file was already uploaded to this session.", 409) from None
    await db.refresh(record)
    return record


async def process_file(file_id: uuid.UUID) -> None:
    """Background job: read -> parse -> chunk -> embed -> save chunks -> mark ready.

    Chunks and the 'ready' flag are committed together, so a file is never 'ready'
    with missing chunks. Any failure marks the file 'failed' with a reason.
    """
    async with SessionLocal() as db:  # own DB session: the request's one is already closed
        record = await db.get(UploadedFile, file_id)
        if record is None:  # deleted before processing started
            return
        try:
            path = storage_path(record.user_id, record.content_hash, record.file_type)
            data = await asyncio.to_thread(path.read_bytes)
            sections = await asyncio.to_thread(parse_file, data, record.file_type)
            chunks = chunk_sections(sections)
            if not chunks:
                raise ParseError("No text could be extracted from this file.")

            texts = [c.content.replace("\x00", "") for c in chunks]  # Postgres rejects NUL
            vectors = await get_embedder().embed_many(texts)

            db.add_all(
                Chunk(
                    file_id=record.id,
                    session_id=record.session_id,
                    user_id=record.user_id,
                    content=text,
                    page_num=c.page_num,
                    chunk_index=c.chunk_index,
                    section_name=c.section_name,
                    embedding=vec,
                )
                for c, text, vec in zip(chunks, texts, vectors, strict=True)
            )
            record.status = "ready"
            record.error = None
            await db.commit()
        except ParseError as exc:
            await db.rollback()
            await _mark_failed(db, file_id, str(exc))
        except Exception:
            log.exception("Processing file %s failed", file_id)
            await db.rollback()
            await _mark_failed(db, file_id, "Something went wrong while processing this file.")


async def _mark_failed(db: AsyncSession, file_id: uuid.UUID, message: str) -> None:
    await db.execute(
        update(UploadedFile).where(UploadedFile.id == file_id).values(status="failed", error=message)
    )
    await db.commit()


async def delete_upload(db: AsyncSession, user: User, file_id: uuid.UUID) -> bool:
    """Delete a file (and its chunks, via cascade). False if it isn't this user's file."""
    result = await db.execute(
        select(UploadedFile).where(UploadedFile.id == file_id, UploadedFile.user_id == user.id)
    )
    record = result.scalar_one_or_none()
    if record is None:
        return False

    path = storage_path(record.user_id, record.content_hash, record.file_type)
    session = await db.get(ResumeSession, record.session_id)

    # If this file was the session's base template, clear it.
    if record.file_type == "tex" and session and session.base_tex and path.exists():
        raw = await asyncio.to_thread(path.read_bytes)
        if session.base_tex == raw.decode("utf-8-sig", errors="replace"):
            session.base_tex = None

    await db.delete(record)
    await db.commit()

    # Remove the bytes from disk unless another of this user's files shares them.
    still_used = await db.execute(
        select(UploadedFile.id).where(
            UploadedFile.user_id == user.id,
            UploadedFile.content_hash == record.content_hash,
            UploadedFile.file_type == record.file_type,
        )
    )
    if still_used.first() is None:
        await asyncio.to_thread(path.unlink, True)  # missing_ok=True
    return True
