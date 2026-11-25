import uuid
from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import select

from resumepilot_api.adapters.orm import UploadedFile
from resumepilot_api.core.config import settings
from resumepilot_api.core.ratelimit import limiter, user_key
from resumepilot_api.http.dependencies import (
    CurrentUser,
    DbDep,
    OwnedSession,
    get_owned_session,
)
from resumepilot_api.http.schemas import FileOut
from resumepilot_api.services.ingestion import (
    IngestionError,
    delete_upload,
    process_file,
    store_upload,
)

router = APIRouter(prefix="/files", tags=["files"])


@router.post("", response_model=FileOut, status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.rate_limit_upload, key_func=user_key)
async def upload_file(
    request: Request,
    background: BackgroundTasks,
    user: CurrentUser,
    db: DbDep,
    session_id: Annotated[uuid.UUID, Form()],
    file: UploadFile,
    kind: Annotated[Literal["context", "base"], Form()] = "context",
) -> UploadedFile:
    """Upload a file. kind="base" is the person's own resume (PDF or .tex) to build on."""
    session = await get_owned_session(db, user, session_id)
    # Read one byte past the limit so oversize files are detected without loading them all.
    data = await file.read(settings.max_file_bytes + 1)
    try:
        record = await store_upload(db, user, session, file.filename or "upload", data, kind)
    except IngestionError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc
    background.add_task(process_file, record.id)  # runs after the response is sent
    return record


@router.get("", response_model=list[FileOut])
async def list_files(session: OwnedSession, user: CurrentUser, db: DbDep) -> list[UploadedFile]:
    """GET /files?session_id=...  (the frontend polls this while any file is 'pending')."""
    result = await db.execute(
        select(UploadedFile)
        .where(UploadedFile.session_id == session.id, UploadedFile.user_id == user.id)
        .order_by(UploadedFile.created_at)
    )
    return list(result.scalars())


@router.delete("/{file_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_file(file_id: uuid.UUID, user: CurrentUser, db: DbDep) -> Response:
    if not await delete_upload(db, user, file_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "File not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
