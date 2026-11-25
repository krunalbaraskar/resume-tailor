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


def upload(client, user, session_id, filename, data, kind=None):
    form = {"session_id": session_id}
    if kind:
        form["kind"] = kind
    return client.post(
        "/files",
        data=form,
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


TEX = rb"\documentclass{article}\begin{document}\section{Skills}Python and FastAPI\end{document}"
TEX2 = rb"\documentclass{article}\begin{document}\section{Skills}Go and Rust\end{document}"


def base_tex_of(db, sid):
    db.rollback()  # fresh snapshot
    return db.execute(text("SELECT base_tex FROM sessions WHERE id = :s"), {"s": sid}).scalar()


def chunk_count(db, sid):
    db.rollback()
    return db.execute(text("SELECT count(*) FROM chunks WHERE session_id = :s"), {"s": sid}).scalar()


def test_a_context_tex_file_is_just_context_and_never_the_template(client, make_user, db):
    user = make_user()
    sid = new_session(client, user)
    assert upload(client, user, sid, "notes.tex", TEX).status_code == 201
    (f,) = list_files(client, user, sid)
    assert f["kind"] == "context" and f["status"] == "ready"
    assert base_tex_of(db, sid) is None


def test_base_resume_tex_is_the_template_stored_raw_and_also_searchable_context(client, make_user, db):
    user = make_user()
    sid = new_session(client, user)
    r = upload(client, user, sid, "resume.tex", TEX, kind="base")
    assert r.status_code == 201 and r.json()["kind"] == "base"
    assert base_tex_of(db, sid) == TEX.decode()  # RAW source, commands intact
    (f,) = list_files(client, user, sid)
    assert f["status"] == "ready" and chunk_count(db, sid) >= 1  # added to the context too


def test_base_resume_can_be_a_pdf_and_then_there_is_no_template(client, make_user, db):
    user = make_user()
    sid = new_session(client, user)
    upload(client, user, sid, "old.tex", TEX, kind="base")
    assert base_tex_of(db, sid) is not None
    r = upload(client, user, sid, "resume.pdf", make_pdf("Python developer with FastAPI experience"), kind="base")
    assert r.status_code == 201
    assert base_tex_of(db, sid) is None  # a PDF has no LaTeX source to reuse
    assert [f["filename"] for f in list_files(client, user, sid)] == ["resume.pdf"]  # replaced
    assert chunk_count(db, sid) >= 1


def test_a_new_base_resume_replaces_the_old_one_and_its_context(client, make_user, db):
    user = make_user()
    sid = new_session(client, user)
    upload(client, user, sid, "notes.txt", NOTES)  # ordinary context stays
    upload(client, user, sid, "first.tex", TEX, kind="base")
    upload(client, user, sid, "second.tex", TEX2, kind="base")

    files = {f["filename"]: f["kind"] for f in list_files(client, user, sid)}
    assert files == {"notes.txt": "context", "second.tex": "base"}  # exactly one base
    assert base_tex_of(db, sid) == TEX2.decode()
    db.rollback()
    texts = db.execute(text("SELECT content FROM chunks WHERE session_id = :s"), {"s": sid}).scalars().all()
    assert any("Go and Rust" in t for t in texts)  # the new base is searchable
    assert not any("Python and FastAPI" in t for t in texts)  # the old base's text is gone


def test_base_resume_must_be_pdf_or_tex(client, make_user):
    user = make_user()
    sid = new_session(client, user)
    for name, data in (("resume.md", b"# Me\nPython"), ("resume.txt", b"Python developer")):
        r = upload(client, user, sid, name, data, kind="base")
        assert r.status_code == 415 and "PDF or a LaTeX" in r.json()["detail"]
    assert list_files(client, user, sid) == []  # nothing was stored
    assert upload(client, user, sid, "x.tex", TEX, kind="nonsense").status_code == 422


def test_failed_base_upload_keeps_the_previous_base(client, make_user, db):
    user = make_user()
    sid = new_session(client, user)
    upload(client, user, sid, "keep.tex", TEX, kind="base")
    assert upload(client, user, sid, "bad.pdf", b"not a pdf", kind="base").status_code == 415
    assert [f["filename"] for f in list_files(client, user, sid)] == ["keep.tex"]
    assert base_tex_of(db, sid) == TEX.decode()


def test_deleting_the_base_resume_clears_the_template_but_not_other_files(client, make_user, db):
    user = make_user()
    sid = new_session(client, user)
    upload(client, user, sid, "notes.tex", TEX2)  # context
    upload(client, user, sid, "resume.tex", TEX, kind="base")
    files = {f["filename"]: f["id"] for f in list_files(client, user, sid)}

    client.delete(f"/files/{files['notes.tex']}", headers=user.headers)
    assert base_tex_of(db, sid) == TEX.decode()  # deleting context keeps the base
    client.delete(f"/files/{files['resume.tex']}", headers=user.headers)
    assert base_tex_of(db, sid) is None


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
