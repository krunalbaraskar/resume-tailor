"""Users must never see, upload to, or delete from each other's sessions and files."""

import io

NOTES = b"PROJECTS\nPrivate project details"


def upload(client, user, session_id, data=NOTES, name="n.txt"):
    return client.post(
        "/files",
        data={"session_id": session_id},
        files={"file": (name, io.BytesIO(data))},
        headers=user.headers,
    )


def test_cannot_list_upload_to_or_delete_from_someone_elses_session(client, make_user):
    alice, bob = make_user(), make_user()
    sid = client.post("/sessions", json={"name": "a"}, headers=alice.headers).json()["id"]
    fid = upload(client, alice, sid).json()["id"]

    # Bob can't list Alice's files, upload into her session, or delete her file.
    assert client.get("/files", params={"session_id": sid}, headers=bob.headers).status_code == 404
    assert upload(client, bob, sid, b"BOB\nhello", "b.txt").status_code == 404
    assert client.delete(f"/files/{fid}", headers=bob.headers).status_code == 404

    # Alice still has exactly her one, untouched file.
    files = client.get("/files", params={"session_id": sid}, headers=alice.headers).json()
    assert [f["id"] for f in files] == [fid]


def test_same_file_for_two_users_is_stored_separately(client, make_user):
    """Dedupe is per session, so identical bytes from different users never collide."""
    alice, bob = make_user(), make_user()
    a = client.post("/sessions", json={"name": "a"}, headers=alice.headers).json()["id"]
    b = client.post("/sessions", json={"name": "b"}, headers=bob.headers).json()["id"]
    assert upload(client, alice, a).status_code == 201
    assert upload(client, bob, b).status_code == 201

    # Alice deleting her copy must not break Bob's.
    fid = client.get("/files", params={"session_id": a}, headers=alice.headers).json()[0]["id"]
    assert client.delete(f"/files/{fid}", headers=alice.headers).status_code == 204
    bobs = client.get("/files", params={"session_id": b}, headers=bob.headers).json()
    assert len(bobs) == 1 and bobs[0]["status"] == "ready"
