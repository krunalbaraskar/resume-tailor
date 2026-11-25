"""Read original, owned uploads for fact checks; retrieval windows are not complete records."""

import asyncio

from resumepilot_api.services.ingestion import storage_path
from resumepilot_api.services.parsing import parse_file


async def original_source_text(files) -> str:
    def read():
        documents = []
        for file in files:
            path = storage_path(file.user_id, file.content_hash, file.file_type)
            sections = parse_file(path.read_bytes(), file.file_type)
            documents.append("\n\n".join(
                (section.name + "\n" if section.name else "") + section.text
                for section in sections
            ))
        return "\n\n".join(documents)

    return await asyncio.to_thread(read)
