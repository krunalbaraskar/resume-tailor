"""The most important security test: users must never see each other's data."""


def test_user_only_lists_own_sessions(client, make_user):
    alice, bob = make_user(), make_user()
    client.post("/sessions", json={"name": "Alice resume"}, headers=alice.headers)
    client.post("/sessions", json={"name": "Bob resume"}, headers=bob.headers)

    alice_names = [s["name"] for s in client.get("/sessions", headers=alice.headers).json()]
    bob_names = [s["name"] for s in client.get("/sessions", headers=bob.headers).json()]

    assert alice_names == ["Alice resume"]
    assert bob_names == ["Bob resume"]


def test_cannot_read_update_or_delete_someone_elses_session(client, make_user):
    alice, bob = make_user(), make_user()
    sid = client.post("/sessions", json={"name": "private"}, headers=alice.headers).json()["id"]

    # Bob gets 404 (not 403), so he can't even tell the session exists.
    assert client.get(f"/sessions/{sid}", headers=bob.headers).status_code == 404
    assert (
        client.patch(f"/sessions/{sid}", json={"name": "hacked"}, headers=bob.headers).status_code
        == 404
    )
    assert client.delete(f"/sessions/{sid}", headers=bob.headers).status_code == 404

    # Alice's session is untouched.
    r = client.get(f"/sessions/{sid}", headers=alice.headers)
    assert r.status_code == 200
    assert r.json()["name"] == "private"


def test_sessions_require_login(client):
    assert client.get("/sessions").status_code == 401
    assert client.post("/sessions", json={"name": "x"}).status_code == 401
