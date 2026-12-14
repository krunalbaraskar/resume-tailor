"""The sign-up profile: validation, how it fills a resume, and how missing fields are typeset."""

import pytest
from pydantic import ValidationError

from resumepilot_api.domain.latex_render import render_body, render_tex
from resumepilot_api.domain.profile import Profile, apply_profile, normalise_link
from resumepilot_api.domain.resume import Education, Header, Resume
from resumepilot_api.domain.saved_resume import from_saved_tex

FULL = {
    "name": "Ada Example", "email": "ada@example.com", "phone": "+91 90000 00000",
    "linkedin": "linkedin.com/in/ada-example", "github": "https://github.com/ada-example",
    "education": [
        {"institution": "Example Institute of Technology", "location": "Patna, India",
         "degree": "B.Tech in Chemical Engineering", "grade": "CPI: 8.53", "dates": "Aug 2023 – May 2027"},
        {"institution": "Example Public School", "location": "Sausar, India",
         "degree": "Senior Secondary (Class 12), CBSE", "grade": "85.8%", "dates": "Apr 2020 – Mar 2022"},
    ],
}


def test_only_name_and_email_are_required():
    profile = Profile(name="  Ada   Example ", email="ada@example.com")
    assert profile.name == "Ada Example" and profile.phone == "" and profile.education == []
    for missing in ({"email": "ada@example.com"}, {"name": "Ada"}, {"name": "   ", "email": "ada@example.com"}):
        with pytest.raises(ValidationError):
            Profile(**missing)
    with pytest.raises(ValidationError):
        Profile(name="Ada", email="not-an-email")


def test_links_are_made_whole_and_checked_against_their_site():
    assert normalise_link("linkedin.com/in/ada", "linkedin.com") == "https://linkedin.com/in/ada"
    assert normalise_link("https://www.linkedin.com/in/ada/", "linkedin.com") == "https://www.linkedin.com/in/ada/"
    assert normalise_link("  ", "github.com") == ""
    for bad in ("github.com/ada", "my linkedin", "javascript:alert(1)"):
        with pytest.raises(ValueError):
            normalise_link(bad, "linkedin.com")


def test_a_school_needs_a_name_but_nothing_else():
    profile = Profile(name="Ada", email="ada@example.com", education=[{"institution": "Example University"}])
    assert profile.education[0].degree == "" and profile.education[0].grade == ""
    with pytest.raises(ValidationError):
        Profile(name="Ada", email="ada@example.com", education=[{"institution": " ", "degree": "BSc"}])


def test_the_profile_fills_the_header_and_education_and_keeps_what_it_leaves_empty():
    from_files = Resume(header=Header(name="A. Example", email="old@example.com", phone="555", github="https://github.com/old"),
                        education=[Education(institution="Old School")])
    filled = apply_profile(from_files, Profile(name="Ada Example", email="ada@example.com"))
    assert filled.header.name == "Ada Example" and filled.header.email == "ada@example.com"
    assert filled.header.phone == "555" and filled.header.github == "https://github.com/old"
    assert [e.institution for e in filled.education] == ["Old School"]  # no schools in the profile

    full = apply_profile(from_files, Profile(**FULL))
    assert [e.institution for e in full.education] == ["Example Institute of Technology", "Example Public School"]
    assert full.education[0].grade == "CPI: 8.53"
    assert from_files.header.name == "A. Example"  # the input is not changed
    assert apply_profile(from_files, None) == from_files


def test_the_full_profile_renders_like_the_reference_resume():
    body = render_body(apply_profile(Resume(), Profile(**FULL)))
    assert r"\textbf{\Large \scshape Ada Example}" in body
    assert "+91 90000 00000 $|$ " in body and r"\href{mailto:ada@example.com}" in body
    assert r"\href{https://linkedin.com/in/ada-example}" in body and r"\href{https://github.com/ada-example}" in body
    assert r"{B.Tech in Chemical Engineering; \textbf{CPI: 8.53}}{Aug 2023 – May 2027}" in body
    assert r"{Senior Secondary (Class 12), CBSE; \textbf{85.8\%}}{Apr 2020 – Mar 2022}" in body


def test_missing_fields_are_left_out_cleanly():
    body = render_body(apply_profile(Resume(), Profile(name="Ada Example", email="ada@example.com", education=[
        {"institution": "Only Degree", "degree": "BSc"},
        {"institution": "Only Grade", "grade": "9.1 CGPA"},
        {"institution": "Nothing Else"},
    ])))
    contact_line = body.split(r"\small", 1)[1].split(r"\end{center}", 1)[0].strip()
    assert contact_line == r"\href{mailto:ada@example.com}{\underline{ada@example.com}}"  # no stray separators
    assert "{BSc}{}" in body and "; " not in body.split("Only Degree", 1)[1].split("Only Grade", 1)[0]
    assert r"{\textbf{9.1 CGPA}}{}" in body
    # No details at all: one row, not an empty second row that prints as a blank line.
    nothing = body.split("Nothing Else", 1)[0].rsplit("\n", 2)[-2:]
    assert r"\resumeProjectHeading" in "".join(nothing)


def test_documents_saved_with_an_empty_school_row_are_still_recoverable():
    resume = Resume(header=Header(name="Ada", email="ada@example.com"), education=[Education(institution="Example University")])
    old_body = render_body(resume, legacy_education=True)
    assert r"\resumeSubheading" in old_body
    tex = render_tex(resume).replace(render_body(resume), old_body)
    assert from_saved_tex(tex) == resume
