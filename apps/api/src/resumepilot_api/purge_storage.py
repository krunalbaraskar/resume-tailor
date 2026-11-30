"""Remove stored uploads that no database row refers to any more.

Account and session deletion now remove their files, but uploads from accounts or sessions
deleted before that (and any left by a crash between the database delete and the disk
delete) stay on disk. Run inside the API container, where the storage volume is mounted:

    python -m resumepilot_api.purge_storage            # dry run: report only
    python -m resumepilot_api.purge_storage --delete   # actually delete

Only names this app writes are touched: `<user-uuid>/` folders and `<sha256>.<type>` files.
Reports counts and sizes, never file names or contents.
"""

import argparse
import asyncio
import re
import shutil
import time
import uuid
from pathlib import Path

from sqlalchemy import select

from resumepilot_api.adapters.orm import UploadedFile, User
from resumepilot_api.core.config import settings
from resumepilot_api.core.db import SessionLocal, engine

_STORED_FILE = re.compile(r"[0-9a-f]{64}\.[a-z0-9]{1,8}")
GRACE_SECONDS = 15 * 60


def _is_uuid(name: str) -> bool:
    try:
        return str(uuid.UUID(name)) == name
    except ValueError:
        return False


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else path.stat().st_size


async def find_orphans(root: Path) -> tuple[list[Path], list[Path]]:
    """(folders of users that no longer exist, files no upload row refers to)."""
    async with SessionLocal() as db:
        users = {str(user_id) for user_id in (await db.execute(select(User.id))).scalars()}
        referenced = {(str(row.user_id), f"{row.content_hash}.{row.file_type}")
                      for row in (await db.execute(select(UploadedFile.user_id, UploadedFile.content_hash,
                                                          UploadedFile.file_type)))}
    return orphans_in(root, users, referenced)


def orphans_in(root: Path, users: set[str], referenced: set[tuple[str, str]]) -> tuple[list[Path], list[Path]]:
    folders: list[Path] = []
    files: list[Path] = []
    if not root.is_dir():
        return folders, files
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not _is_uuid(folder.name):
            continue  # never touch anything this app didn't create
        if folder.name not in users:
            folders.append(folder)
            continue
        for item in sorted(folder.iterdir()):
            # An upload's bytes are written just before its row is committed: skip recent files.
            if (item.is_file() and _STORED_FILE.fullmatch(item.name) and (folder.name, item.name) not in referenced
                    and time.time() - item.stat().st_mtime > GRACE_SECONDS):
                files.append(item)
    return folders, files


async def main(delete: bool) -> None:
    root = Path(settings.storage_dir).resolve()
    folders, files = await find_orphans(root)
    size = sum(map(_size, [*folders, *files]))
    print(f"storage: {root}")
    print(f"orphaned user folders: {len(folders)}; orphaned files of existing users: {len(files)}; "
          f"{size / 1024 / 1024:.1f} MB")
    if delete:
        for folder in folders:
            shutil.rmtree(folder)
        for item in files:
            item.unlink(missing_ok=True)
        print("deleted.")
    elif folders or files:
        print("dry run: nothing deleted. Re-run with --delete to remove them.")
    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--delete", action="store_true", help="delete (default: report only)")
    asyncio.run(main(parser.parse_args().delete))
