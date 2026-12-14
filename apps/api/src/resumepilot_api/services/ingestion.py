"""Upload handling: validate -> hash -> store on disk -> (background) parse, chunk, embed."""

import asyncio
import hashlib
import logging
import shutil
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


KINDS = ("context", "base")
BASE_RESUME_TYPES = ("pdf", "tex")


async def store_upload(
    db: AsyncSession,
    user: User,
    session: ResumeSession,
    filename: str,
    data: bytes,
    kind: str = "context",
) -> UploadedFile:
    """Validate and save an upload; returns the new row with status 'pending'.

    kind="base" is the person's own resume (PDF or LaTeX) that the tailored resume is built on.
    A session has at most one, so a new one replaces the old one. Either kind is searchable
    context like any other file.
    """
    if kind not in KINDS:
        raise IngestionError("Unknown file kind.", 400)
    display_name = PurePath(filename.replace("\\", "/")).name[:500] or "upload"
    file_type = PurePath(display_name).suffix.lower().lstrip(".")
    if file_type not in SUPPORTED_TYPES:
        raise IngestionError(
            f"Unsupported file type. Allowed: {', '.join(sorted(SUPPORTED_TYPES))}.", 415
        )
    if kind == "base" and file_type not in BASE_RESUME_TYPES:
        raise IngestionError("Your base resume must be a PDF or a LaTeX (.tex) file.", 415)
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

    # The base resume being replaced doesn't count against the session's storage limit.
    old_base = None
    if kind == "base":
        old_base = (
            await db.execute(
                select(UploadedFile).where(
                    UploadedFile.session_id == session.id, UploadedFile.kind == "base"
                )
            )
        ).scalar_one_or_none()

    used = await db.scalar(
        select(func.coalesce(func.sum(UploadedFile.size_bytes), 0)).where(
            UploadedFile.session_id == session.id
        )
    )
    used = (used or 0) - (old_base.size_bytes if old_base else 0)
    if used + len(data) > settings.max_session_bytes:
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
        kind=kind,
        size_bytes=len(data),
        status="pending",
    )
    if old_base is not None:
        await db.delete(old_base)  # its chunks go with it (ON DELETE CASCADE)
        await db.flush()
    db.add(record)
    if kind == "base":
        # A LaTeX base resume is also the style template (kept raw, not stripped); a PDF base
        # has no source to reuse, so the built-in style is used.
        session.base_tex = data.decode("utf-8-sig", errors="replace") if file_type == "tex" else None
    try:
        await db.commit()
    except IntegrityError:  # two identical uploads raced; the unique constraint caught it
        await db.rollback()
        raise IngestionError("This file was already uploaded to this session.", 409) from None
    await db.refresh(record)
    if old_base is not None:
        await _remove_bytes_if_unused(db, old_base)
    return record


def user_storage_dir(user_id: uuid.UUID) -> Path:
    """The folder holding every upload of one user (a UUID, so never outside storage_dir)."""
    return Path(settings.storage_dir) / str(uuid.UUID(str(user_id)))


async def remove_user_storage(user_id: uuid.UUID) -> None:
    """Delete every stored upload of a user: called after their account rows are deleted."""
    root = Path(settings.storage_dir).resolve()
    folder = user_storage_dir(user_id).resolve()
    if folder.parent != root:  # defence in depth; a UUID name can't escape the root
        raise ValueError("Refusing to delete outside the storage directory")

    def _remove() -> None:
        if folder.is_dir():
            shutil.rmtree(folder)

    await asyncio.to_thread(_remove)


async def session_files(db: AsyncSession, session_id: uuid.UUID) -> list[UploadedFile]:
    result = await db.execute(select(UploadedFile).where(UploadedFile.session_id == session_id))
    return list(result.scalars())


async def remove_files_bytes(db: AsyncSession, records: list[UploadedFile]) -> None:
    """After their rows are deleted: remove each file's bytes unless another file still uses them."""
    for record in records:
        await _remove_bytes_if_unused(db, record)


async def _remove_bytes_if_unused(db: AsyncSession, record: UploadedFile) -> None:
    """Delete the stored bytes unless another of this user's files shares them."""
    still_used = await db.execute(
        select(UploadedFile.id).where(
            UploadedFile.user_id == record.user_id,
            UploadedFile.content_hash == record.content_hash,
            UploadedFile.file_type == record.file_type,
        )
    )
    if still_used.first() is None:
        path = storage_path(record.user_id, record.content_hash, record.file_type)
        await asyncio.to_thread(path.unlink, True)  # missing_ok=True


def embedding_text(section_name: str | None, content: str) -> str:
    """What the vector represents: the chunk with its heading, so a short line under "Skills" or
    "HarborWatch" carries what it is about. The stored content (shown and cited) stays as written."""
    return f"{section_name}: {content}" if section_name else content


async def embed_file(record: UploadedFile):
    """Parse, chunk and embed one stored upload. Raises ParseError when it has no text."""
    path = storage_path(record.user_id, record.content_hash, record.file_type)
    data = await asyncio.to_thread(path.read_bytes)
    sections = await asyncio.to_thread(parse_file, data, record.file_type)
    chunks = chunk_sections(sections)
    if not chunks:
        raise ParseError("No text could be extracted from this file.")
    texts = [c.content.replace("\x00", "") for c in chunks]  # Postgres rejects NUL
    vectors = await get_embedder().embed_many(
        [embedding_text(c.section_name, text) for c, text in zip(chunks, texts, strict=True)])
    return chunks, texts, vectors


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
            chunks, texts, vectors = await embed_file(record)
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

    session = await db.get(ResumeSession, record.session_id)

    # Removing the base resume also clears the LaTeX template that came from it.
    if record.kind == "base" and session:
        session.base_tex = None

    await db.delete(record)
    await db.commit()
    await _remove_bytes_if_unused(db, record)
    return True
