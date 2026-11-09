import io

import pytest
from sqlalchemy import create_engine, text

from resumepilot_api.core.config import settings
from tests.unit.test_parsing import make_pdf  # reuse the hand-made PDF builder

NOTES = b"PROJECTS\nDocPilot is a RAG platform built with FastAPI and pgvector.\nSKILLS\nPython SQL"


@pytest.fixture
def db():
    engine = create_engine(settings.database_url)
    with engine.connect() as conn:
        yield conn
    engine.dispose()


def new_session(client, user, name="s"):
    return client.post("/sessions", json={"name": name}, headers=user.headers).json()["id"]


def upload(client, user, session_id, filename, data):
    return client.post(
        "/files",
        data={"session_id": session_id},
        files={"file": (filename, io.BytesIO(data))},
        headers=user.headers,
    )


def list_files(client, user, session_id):
    r = client.get("/files", params={"session_id": session_id}, headers=user.headers)
    assert r.status_code == 200, r.text
    return r.json()


def test_upload_is_parsed_chunked_and_marked_ready(client, make_user, db):
    user = make_user()
    sid = new_session(client, user)

    r = upload(client, user, sid, "notes.txt", NOTES)
    assert r.status_code == 201, r.text
    assert r.json()["status"] in ("pending", "ready")  # background job may already be done

    (f,) = list_files(client, user, sid)  # TestClient finishes background tasks first
    assert f["status"] == "ready" and f["error"] is None and f["size_bytes"] == len(NOTES)

    rows = db.execute(
        text("SELECT section_name, vector_dims(embedding) FROM chunks WHERE file_id = :f ORDER BY chunk_index"),
        {"f": f["id"]},
    ).all()
    assert [r[0] for r in rows] == ["PROJECTS", "SKILLS"]
    assert all(r[1] == 384 for r in rows)


def test_duplicate_content_in_same_session_is_rejected_but_allowed_elsewhere(client, make_user):
    user = make_user()
    s1, s2 = new_session(client, user, "a"), new_session(client, user, "b")

    assert upload(client, user, s1, "a.txt", NOTES).status_code == 201
    dup = upload(client, user, s1, "renamed.txt", NOTES)  # same bytes, different name
    assert dup.status_code == 409
    assert upload(client, user, s2, "a.txt", NOTES).status_code == 201  # other session is fine


def test_rejects_bad_uploads(client, make_user):
    user = make_user()
    sid = new_session(client, user)
    assert upload(client, user, sid, "virus.exe", b"MZ...").status_code == 415
    assert upload(client, user, sid, "empty.txt", b"").status_code == 400
    assert upload(client, user, sid, "fake.pdf", b"just text").status_code == 415
    assert upload(client, user, sid, "fake.docx", b"just text").status_code == 415
    assert list_files(client, user, sid) == []


def test_oversize_file_is_rejected(client, make_user, monkeypatch):
    monkeypatch.setattr(settings, "max_file_bytes", 100)
    user = make_user()
    sid = new_session(client, user)
    assert upload(client, user, sid, "big.txt", b"x" * 101).status_code == 413
    assert upload(client, user, sid, "ok.txt", b"x" * 100).status_code == 201


def test_session_total_size_limit(client, make_user, monkeypatch):
    monkeypatch.setattr(settings, "max_session_bytes", 250)
    user = make_user()
    s1, s2 = new_session(client, user, "a"), new_session(client, user, "b")

    assert upload(client, user, s1, "a.txt", b"a" * 100).status_code == 201
    assert upload(client, user, s1, "b.txt", b"b" * 100).status_code == 201
    over = upload(client, user, s1, "c.txt", b"c" * 100)  # 300 > 250
    assert over.status_code == 413 and "limit" in over.json()["detail"]
    assert upload(client, user, s1, "d.txt", b"d" * 50).status_code == 201  # exactly 250

    # The limit is per session: another session starts fresh.
    assert upload(client, user, s2, "c.txt", b"c" * 100).status_code == 201

    # Deleting a file frees space.
    files = {f["filename"]: f["id"] for f in list_files(client, user, s1)}
    client.delete(f"/files/{files['a.txt']}", headers=user.headers)
    assert upload(client, user, s1, "c.txt", b"c" * 100).status_code == 201


def test_client_filename_cannot_escape_storage(client, make_user):
    user = make_user()
    sid = new_session(client, user)
    r = upload(client, user, sid, "..\\..\\evil/../../notes.txt", NOTES)
    assert r.status_code == 201
    assert r.json()["filename"] == "notes.txt"  # path parts dropped; disk name is the hash


def test_scanned_pdf_ends_up_failed_with_a_reason(client, make_user):
    user = make_user()
    sid = new_session(client, user)
    assert upload(client, user, sid, "scan.pdf", make_pdf(None)).status_code == 201
    (f,) = list_files(client, user, sid)
    assert f["status"] == "failed"
    assert "scanned" in f["error"]


def test_text_pdf_is_ready(client, make_user):
    user = make_user()
    sid = new_session(client, user)
    upload(client, user, sid, "cv.pdf", make_pdf("Python engineer"))
    assert list_files(client, user, sid)[0]["status"] == "ready"


def test_first_tex_upload_becomes_base_template_and_is_stored_raw(client, make_user, db):
    user = make_user()
    sid = new_session(client, user)
    tex = rb"\documentclass{article}\begin{document}\section{Skills}Python\end{document}"
    second = rb"\documentclass{article}\begin{document}\section{Other}Notes\end{document}"
    assert upload(client, user, sid, "resume.tex", tex).status_code == 201
    assert upload(client, user, sid, "other.tex", second).status_code == 201

    def base_tex():
        db.rollback()  # fresh snapshot
        return db.execute(text("SELECT base_tex FROM sessions WHERE id = :s"), {"s": sid}).scalar()

    # RAW source (commands intact, not stripped); the second .tex doesn't replace it.
    assert base_tex() == tex.decode()

    # Deleting a different .tex keeps the base; deleting the base file clears it.
    files = {f["filename"]: f["id"] for f in list_files(client, user, sid)}
    client.delete(f"/files/{files['other.tex']}", headers=user.headers)
    assert base_tex() == tex.decode()
    client.delete(f"/files/{files['resume.tex']}", headers=user.headers)
    assert base_tex() is None


def test_delete_removes_chunks(client, make_user, db):
    user = make_user()
    sid = new_session(client, user)
    upload(client, user, sid, "notes.txt", NOTES)
    fid = list_files(client, user, sid)[0]["id"]
    assert db.execute(text("SELECT count(*) FROM chunks WHERE file_id = :f"), {"f": fid}).scalar() > 0

    assert client.delete(f"/files/{fid}", headers=user.headers).status_code == 204
    db.rollback()  # fresh snapshot
    assert db.execute(text("SELECT count(*) FROM chunks WHERE file_id = :f"), {"f": fid}).scalar() == 0


def test_files_require_login(client):
    assert client.get("/files", params={"session_id": "00000000-0000-0000-0000-000000000000"}).status_code == 401
    assert client.post("/files", data={"session_id": "x"}, files={"file": ("a.txt", b"x")}).status_code == 401
