import uuid

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy import select

from resumepilot_api.adapters.orm import Output
from resumepilot_api.http.dependencies import CurrentUser, DbDep, OwnedSession
from resumepilot_api.http.schemas import OutputOut

router = APIRouter(prefix="/outputs", tags=["outputs"])


async def _owned_output(db, user, output_id: uuid.UUID) -> Output:
    """Load an output only if it belongs to the user; otherwise a plain 404."""
    output = await db.scalar(
        select(Output).where(Output.id == output_id, Output.user_id == user.id)
    )
    if output is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Output not found")
    return output


@router.get("", response_model=list[OutputOut])
async def list_outputs(session: OwnedSession, user: CurrentUser, db: DbDep) -> list[OutputOut]:
    """Generated resume versions for one session, newest first (GET /outputs?session_id=...)."""
    rows = (
        await db.scalars(
            select(Output)
            .where(Output.session_id == session.id, Output.user_id == user.id)
            .order_by(Output.version.desc())
        )
    ).all()
    return [OutputOut.from_row(o) for o in rows]


@router.get("/{output_id}/pdf")
async def download_pdf(output_id: uuid.UUID, user: CurrentUser, db: DbDep) -> Response:
    output = await _owned_output(db, user, output_id)
    if output.pdf is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No PDF for this version")
    return Response(
        output.pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="resume-v{output.version}.pdf"'},
    )


@router.get("/{output_id}/tex")
async def download_tex(output_id: uuid.UUID, user: CurrentUser, db: DbDep) -> Response:
    output = await _owned_output(db, user, output_id)
    return Response(
        output.tex,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="resume-v{output.version}.tex"'},
    )
