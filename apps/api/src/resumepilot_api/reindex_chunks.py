"""Re-chunk and re-embed every ready upload with the current chunking and embedding rules.

Chunks made before the 150-word windows were up to 300 words, and the embedding model ignores
everything past its 256-token input, so the end of many chunks was invisible to vector search.
Run inside the API container (where the storage volume is mounted):

    python -m resumepilot_api.reindex_chunks            # dry run: report what would change
    python -m resumepilot_api.reindex_chunks --apply    # replace the chunks

Each file's old chunks are replaced in one transaction, so a file is never left half indexed.
A file whose bytes are missing or no longer parse keeps its old chunks. Reports counts only.
"""

import argparse
import asyncio
import logging

from sqlalchemy import delete, func, select

from resumepilot_api.adapters.orm import Chunk, UploadedFile
from resumepilot_api.core.db import SessionLocal, engine
from resumepilot_api.services.ingestion import embed_file
from resumepilot_api.services.parsing import ParseError

log = logging.getLogger(__name__)


async def main(apply: bool) -> None:
    async with SessionLocal() as db:
        file_ids = (await db.scalars(select(UploadedFile.id).where(UploadedFile.status == "ready"))).all()
    done = kept = before_total = after_total = 0
    for file_id in file_ids:
        async with SessionLocal() as db:
            record = await db.get(UploadedFile, file_id)
            if record is None:
                continue
            before = await db.scalar(select(func.count()).select_from(Chunk).where(Chunk.file_id == file_id)) or 0
            try:
                chunks, texts, vectors = await embed_file(record)
            except (OSError, ParseError):
                log.warning("Kept the existing chunks of one file: its bytes are missing or unreadable")
                kept += 1
                continue
            before_total += before
            after_total += len(chunks)
            if apply:
                await db.execute(delete(Chunk).where(Chunk.file_id == file_id))
                db.add_all(Chunk(file_id=record.id, session_id=record.session_id, user_id=record.user_id,
                                 content=text, page_num=c.page_num, chunk_index=c.chunk_index,
                                 section_name=c.section_name, embedding=vec)
                           for c, text, vec in zip(chunks, texts, vectors, strict=True))
                await db.commit()
            done += 1
    print(f"files: {done} {'reindexed' if apply else 'would be reindexed'}, {kept} kept as they were; "
          f"chunks: {before_total} -> {after_total}")
    if not apply:
        print("dry run: nothing changed. Re-run with --apply to replace the chunks.")
    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--apply", action="store_true", help="replace the chunks (default: report only)")
    asyncio.run(main(parser.parse_args().apply))
