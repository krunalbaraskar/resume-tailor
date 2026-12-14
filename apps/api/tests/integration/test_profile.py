"""The profile API, and builds that take the header and education from it."""

from test_chat import setup_session
from test_tailor_and_outputs import JD, NOTES, output_event, tailor

PROFILE = {
    "name": "Ada Example", "email": "ada@example.com", "phone": "+1 555 0100",
    "linkedin": "linkedin.com/in/ada-example", "github": "",
    "education": [{"institution": "Example University", "location": "Springfield", "degree": "BSc Computer Science",
                   "grade": "GPA: 3.9", "dates": "2021 – 2025"}],
}


def test_profile_is_created_read_and_replaced(client, make_user):
    user = make_user()
    assert client.get("/profile", headers=user.headers).status_code == 404  # the web app shows the form

    r = client.put("/profile", json=PROFILE, headers=user.headers)
    assert r.status_code == 200, r.text
    saved = client.get("/profile", headers=user.headers).json()
    assert saved["linkedin"] == "https://linkedin.com/in/ada-example" and saved["github"] == ""
    assert saved["education"][0]["grade"] == "GPA: 3.9"

    r = client.put("/profile", json={"name": "Ada E.", "email": "ada@example.com"}, headers=user.headers)
    assert r.status_code == 200
    assert client.get("/profile", headers=user.headers).json()["education"] == []  # replaced, not merged


def test_only_name_and_email_are_required(client, make_user):
    user = make_user()
    for body in ({"email": "ada@example.com"}, {"name": "Ada"}, {"name": "Ada", "email": "nope"},
                 {**PROFILE, "linkedin": "github.com/ada"}, {**PROFILE, "education": [{"degree": "BSc"}]}):
        assert client.put("/profile", json=body, headers=user.headers).status_code == 422, body
    assert client.get("/profile", headers=user.headers).status_code == 404


def test_a_profile_is_private_to_its_user(client, make_user):
    owner, other = make_user(), make_user()
    assert client.put("/profile", json=PROFILE, headers=owner.headers).status_code == 200
    assert client.get("/profile", headers=other.headers).status_code == 404
    assert client.get("/profile").status_code == 401


def test_a_build_without_an_uploaded_resume_uses_the_profile(client, make_user):
    user = make_user()
    client.put("/profile", json=PROFILE, headers=user.headers)
    sid = setup_session(client, user, notes=NOTES, jd=JD)  # notes only: no resume uploaded

    out = output_event(tailor(client, user, sid))
    assert not any("contact details are missing" in w for w in out["warnings"])
    tex = client.get(f"/outputs/{out['output_id']}/tex", headers=user.headers).text
    assert r"\scshape Ada Example}" in tex and "mailto:ada@example.com" in tex and "+1 555 0100" in tex
    assert r"\href{https://linkedin.com/in/ada-example}" in tex and "github" not in tex.casefold()
    assert r"{BSc Computer Science; \textbf{GPA: 3.9}}{2021 – 2025}" in tex
    assert "DocPilot" in tex  # the content still comes from the session's files


def test_without_a_profile_the_missing_header_is_still_reported(client, make_user):
    user = make_user()
    sid = setup_session(client, user, notes=NOTES, jd=JD)
    out = output_event(tailor(client, user, sid))
    assert any("Fill in your profile" in w for w in out["warnings"])
