"""Hybrid search over a user's own chunks: meaning (vectors) + keywords (full-text),
merged with Reciprocal Rank Fusion.

Every query filters on BOTH session_id and user_id.
"""

import re
import uuid
from collections.abc import Hashable, Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from resumepilot_api.adapters.orm import Chunk, UploadedFile
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.ports.embedder import EmbedderPort

CANDIDATES_PER_SEARCH = 20
RRF_K = 60  # standard constant: dampens the advantage of being rank 1 vs rank 3
_FTS_STOPWORDS = {"or", "and", "not"}  # words with special meaning in websearch syntax


def rrf_merge[T: Hashable](rankings: Sequence[Sequence[T]], k: int = RRF_K) -> list[T]:
    """Reciprocal Rank Fusion: an item's score is the sum of 1/(k + rank) across every
    ranking it appears in. Items ranked well by several searches float to the top."""
    scores: dict[T, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: scores[item], reverse=True)


def keyword_query(text: str, max_words: int = 32) -> str:
    """Turn free text into 'a or b or c' for Postgres websearch_to_tsquery.

    Only plain words are emitted, so user input can't inject query syntax.
    """
    words = [w for w in re.findall(r"\w{2,}", text.lower()) if w not in _FTS_STOPWORDS]
    return " or ".join(dict.fromkeys(words[:max_words]))  # de-duplicated, order kept


async def retrieve(
    db: AsyncSession,
    embedder: EmbedderPort,
    query: str,
    *,
    session_id: uuid.UUID,
    user_id: uuid.UUID,
    top_k: int = 8,
) -> list[Evidence]:
    owned = (Chunk.session_id == session_id, Chunk.user_id == user_id)

    # 1. meaning: nearest vectors by cosine distance
    query_vec = await embedder.embed(query)
    distance = Chunk.embedding.cosine_distance(query_vec)
    vec_rows = (
        await db.execute(
            select(Chunk.id, distance).where(*owned).order_by(distance).limit(max(CANDIDATES_PER_SEARCH, top_k))
        )
    ).all()
    vec_ids = [row[0] for row in vec_rows]
    distances = {row[0]: float(row[1]) for row in vec_rows}

    # 2. keywords: Postgres full-text search, ranked by relevance
    fts_ids: list[uuid.UUID] = []
    kw = keyword_query(query)
    if kw:
        tsq = func.websearch_to_tsquery("english", kw)
        fts_ids = list(
            (
                await db.scalars(
                    select(Chunk.id)
                    .where(*owned, Chunk.tsv.op("@@")(tsq))
                    .order_by(func.ts_rank_cd(Chunk.tsv, tsq).desc())
                    .limit(max(CANDIDATES_PER_SEARCH, top_k))
                )
            ).all()
        )

    # 3. merge, then load the winners (filtering by owner again as defence in depth)
    keyword_ids = set(fts_ids)
    top_ids = rrf_merge([list(vec_ids), fts_ids])[:top_k]
    if not top_ids:
        return []
    rows = (
        await db.execute(
            select(Chunk, UploadedFile.filename)
            .join(UploadedFile, UploadedFile.id == Chunk.file_id)
            .where(Chunk.id.in_(top_ids), *owned)
        )
    ).all()
    by_id = {chunk.id: (chunk, filename) for chunk, filename in rows}
    return [
        Evidence(
            chunk_id=str(cid),
            content=by_id[cid][0].content,
            filename=by_id[cid][1],
            section_name=by_id[cid][0].section_name,
            page_num=by_id[cid][0].page_num,
            distance=distances.get(cid),
            keyword_hit=cid in keyword_ids,
        )
        for cid in top_ids
        if cid in by_id
    ]


SHORT_QUESTION_WORDS = 25


def is_relevant(evidence: Sequence[Evidence], question: str, max_distance: float) -> bool:
    """Did the user's files actually match the question?

    Retrieval always returns the "closest" chunks, even for an unrelated question, so we check
    the match itself: a chunk whose meaning is close enough, or (for a short question) one that
    contains the question's own words. A long message's words prove nothing, so only distance
    counts for it."""
    distances = [e.distance for e in evidence if e.distance is not None]
    if distances and min(distances) <= max_distance:
        return True
    short = len(question.split()) <= SHORT_QUESTION_WORDS
    return short and any(e.keyword_hit for e in evidence)
