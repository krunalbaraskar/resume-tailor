def test_create_get_patch_delete(client, make_user):
    user = make_user()

    created = client.post("/sessions", json={"name": "  Backend role  "}, headers=user.headers)
    assert created.status_code == 201
    body = created.json()
    assert body["name"] == "Backend role"  # whitespace trimmed
    assert body["jd_text"] is None and body["jd_title"] is None
    sid = body["id"]

    # Save a JD; the title is its first non-empty line.
    r = client.patch(
        f"/sessions/{sid}",
        json={"jd_text": "\n Senior Python Engineer\nWe need FastAPI..."},
        headers=user.headers,
    )
    assert r.status_code == 200
    assert r.json()["jd_title"] == "Senior Python Engineer"
    assert r.json()["name"] == "Backend role"  # untouched: field wasn't sent

    # Rename without touching the JD.
    r = client.patch(f"/sessions/{sid}", json={"name": "Renamed"}, headers=user.headers)
    assert r.json()["name"] == "Renamed"
    assert r.json()["jd_text"].startswith("\n Senior")

    assert client.delete(f"/sessions/{sid}", headers=user.headers).status_code == 204
    assert client.get(f"/sessions/{sid}", headers=user.headers).status_code == 404


def test_validation(client, make_user):
    user = make_user()
    assert client.post("/sessions", json={"name": ""}, headers=user.headers).status_code == 422
    sid = client.post("/sessions", json={"name": "ok"}, headers=user.headers).json()["id"]
    too_long = {"jd_text": "x" * 20_001}
    assert client.patch(f"/sessions/{sid}", json=too_long, headers=user.headers).status_code == 422
