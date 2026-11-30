from fastapi import APIRouter, Response, status
from sqlalchemy import select

from resumepilot_api.adapters.orm import ResumeSession
from resumepilot_api.http.dependencies import CurrentUser, DbDep, OwnedSession
from resumepilot_api.http.schemas import SessionCreate, SessionOut, SessionUpdate
from resumepilot_api.services.ingestion import remove_files_bytes, session_files

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.post("", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
async def create_session(
    body: SessionCreate, user: CurrentUser, db: DbDep
) -> ResumeSession:
    session = ResumeSession(user_id=user.id, name=body.name.strip())
    db.add(session)
    await db.commit()
    await db.refresh(session)  # loads server-generated created_at
    return session


@router.get("", response_model=list[SessionOut])
async def list_sessions(user: CurrentUser, db: DbDep) -> list[ResumeSession]:
    result = await db.execute(
        select(ResumeSession)
        .where(ResumeSession.user_id == user.id)  # <- the isolation filter
        .order_by(ResumeSession.created_at.desc())
    )
    return list(result.scalars())


@router.get("/{session_id}", response_model=SessionOut)
async def get_session(session: OwnedSession) -> ResumeSession:
    return session


@router.patch("/{session_id}", response_model=SessionOut)
async def update_session(
    body: SessionUpdate, session: OwnedSession, db: DbDep
) -> ResumeSession:
    # model_fields_set = only the fields the client actually sent
    if "name" in body.model_fields_set and body.name is not None:
        session.name = body.name.strip()
    if "jd_text" in body.model_fields_set:
        session.jd_text = body.jd_text
    await db.commit()
    await db.refresh(session)
    return session


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(session: OwnedSession, db: DbDep) -> Response:
    files = await session_files(db, session.id)
    await db.delete(session)  # file rows/chunks go too (ON DELETE CASCADE) ...
    await db.commit()
    await remove_files_bytes(db, files)  # ... but the bytes on disk must be removed explicitly
    return Response(status_code=status.HTTP_204_NO_CONTENT)
