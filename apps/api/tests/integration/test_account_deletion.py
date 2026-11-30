"""Deleting an account or a session removes the uploaded files from disk, not only the rows."""

import os
import time
import uuid
from pathlib import Path

from sqlalchemy import create_engine, text

from resumepilot_api.core.config import settings
from resumepilot_api.purge_storage import GRACE_SECONDS, orphans_in
from resumepilot_api.services.ingestion import user_storage_dir
from tests.integration.test_files import NOTES, list_files, new_session, upload

OTHER = b"EXPERIENCE\nBuilt a Rust compiler front end with 2,000 tests.\nSKILLS\nRust"


def user_id(client, user) -> uuid.UUID:
    return uuid.UUID(client.get("/auth/me", headers=user.headers).json()["id"])


def stored(client, user) -> set[str]:
    folder = user_storage_dir(user_id(client, user))
    return {p.name for p in folder.iterdir()} if folder.is_dir() else set()


def count(sql: str, **params) -> int:
    engine = create_engine(settings.database_url)
    with engine.connect() as conn:
        value = conn.execute(text(sql), params).scalar()
    engine.dispose()
    return value


def test_deleting_the_account_removes_its_rows_and_every_uploaded_file(client, make_user):
    user, bystander = make_user(), make_user()
    first, second = new_session(client, user), new_session(client, user)
    upload(client, user, first, "notes.txt", NOTES)
    upload(client, user, second, "other.txt", OTHER)
    upload(client, bystander, new_session(client, bystander), "notes.txt", NOTES)
    owner = user_id(client, user)
    folder = user_storage_dir(owner)
    assert len(list(folder.iterdir())) == 2
    bystander_files = stored(client, bystander)

    wrong = client.request("DELETE", "/auth/me", json={"password": "not-my-password"}, headers=user.headers)
    assert wrong.status_code == 403 and len(list(folder.iterdir())) == 2  # nothing deleted

    ok = client.request("DELETE", "/auth/me", json={"password": "supersecret1"}, headers=user.headers)
    assert ok.status_code == 204, ok.text
    assert not folder.exists()
    assert client.get("/auth/me", headers=user.headers).status_code == 401  # the token is dead too
    for table in ("users", "sessions", "files", "chunks"):
        column = "id" if table == "users" else "user_id"
        assert count(f"SELECT count(*) FROM {table} WHERE {column} = :u", u=owner) == 0
    assert stored(client, bystander) == bystander_files  # another account's identical file is untouched


def test_account_deletion_requires_login_and_a_password(client, make_user):
    assert client.request("DELETE", "/auth/me", json={"password": "x"}).status_code == 401
    user = make_user()
    assert client.request("DELETE", "/auth/me", json={}, headers=user.headers).status_code == 422


def test_deleting_a_session_removes_its_files_but_keeps_bytes_another_session_uses(client, make_user):
    user = make_user()
    doomed, kept = new_session(client, user), new_session(client, user)
    upload(client, user, doomed, "notes.txt", NOTES)
    upload(client, user, doomed, "other.txt", OTHER)
    upload(client, user, kept, "notes.txt", NOTES)  # same bytes, stored once
    assert len(stored(client, user)) == 2

    assert client.delete(f"/sessions/{doomed}", headers=user.headers).status_code == 204
    remaining = stored(client, user)
    assert len(remaining) == 1 and remaining.pop().endswith(".txt")
    assert [f["filename"] for f in list_files(client, user, kept)] == ["notes.txt"]


def test_purge_finds_only_unreferenced_app_files_and_never_recent_or_foreign_ones():
    root = Path(settings.storage_dir)
    live_user, gone_user = str(uuid.uuid4()), str(uuid.uuid4())
    live, gone = root / live_user, root / gone_user
    live.mkdir()
    gone.mkdir()
    old = time.time() - GRACE_SECONDS - 60
    kept, orphan, fresh = ("a" * 64 + ".pdf", "b" * 64 + ".md", "c" * 64 + ".tex")
    for name in (kept, orphan, fresh, "notes-from-an-admin.txt"):
        (live / name).write_bytes(b"x")
        if name != fresh:
            os.utime(live / name, (old, old))
    (gone / ("d" * 64 + ".pdf")).write_bytes(b"x")
    (root / "not-a-uuid").mkdir(exist_ok=True)

    folders, files = orphans_in(root, users={live_user}, referenced={(live_user, kept)})
    assert gone in folders and live not in folders and root / "not-a-uuid" not in folders
    assert files == [live / orphan]  # the fresh upload and a foreign file name are left alone
