"""Choosing what the model reads for a chat answer: whole corpus when it fits, RAG when not.

A candidate's corpus is small: one resume and a handful of project notes, usually under 20k
characters. Top-k retrieval over a corpus that small mostly adds a way to miss the one chunk
that answers the question (the failure users reported as "it can't find my project"). So:

- full-context mode: if every ready chunk fits the model's budget, send all of them, in
  document order. Recall is 100% by construction.
- retrieval mode: otherwise run hybrid search (pgvector cosine + Postgres full-text, merged with
  Reciprocal Rank Fusion, see services/retrieval.py) and keep the best chunks that fit.

The same decision applies to cloud and local models; only the budget differs.
"""

import uuid
from dataclasses import dataclass

from sqlalchemy import case, select
from sqlalchemy.ext.asyncio import AsyncSession

from resumepilot_api.adapters.orm import Chunk, UploadedFile
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.ports.embedder import EmbedderPort
from resumepilot_api.services.context_budget import fit_evidence
from resumepilot_api.services.retrieval import retrieve

CLOUD_CONTEXT_CHARS = 60_000  # ~15k tokens of sources: generous, still fast and cheap
RETRIEVAL_TOP_K = 40  # 150-word chunks: about as much text as 24 of the old 300-word ones


@dataclass
class GatheredContext:
    evidence: list[Evidence]
    mode: str  # "full" | "retrieval"
    total_chunks: int


async def gather_context(
    db: AsyncSession,
    embedder: EmbedderPort,
    *,
    user_id: uuid.UUID,
    session_id: uuid.UUID,
    query: str,
    budget_chars: int | None,
    reserved_chars: int = 0,
) -> GatheredContext:
    room = (budget_chars or CLOUD_CONTEXT_CHARS + reserved_chars) - reserved_chars
    rows = (await db.execute(
        select(Chunk, UploadedFile.filename)
        .join(UploadedFile, UploadedFile.id == Chunk.file_id)
        .where(Chunk.session_id == session_id, Chunk.user_id == user_id,
               UploadedFile.status == "ready")
        # The candidate's own resume first, then notes, each in reading order.
        .order_by(case((UploadedFile.kind == "base", 0), else_=1), UploadedFile.created_at,
                  Chunk.chunk_index)
    )).all()
    everything = [
        Evidence(chunk_id=str(chunk.id), content=chunk.content, filename=filename,
                 section_name=chunk.section_name, page_num=chunk.page_num)
        for chunk, filename in rows
    ]
    if not everything:
        return GatheredContext([], "full", 0)
    if sum(len(e.content) + 120 for e in everything) <= room:
        return GatheredContext(everything, "full", len(everything))
    ranked = await retrieve(db, embedder, query, session_id=session_id, user_id=user_id,
                            top_k=RETRIEVAL_TOP_K)
    return GatheredContext(fit_evidence(ranked, room + reserved_chars, reserved_chars),
                           "retrieval", len(everything))
