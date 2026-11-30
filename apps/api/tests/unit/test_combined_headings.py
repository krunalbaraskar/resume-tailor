"""Combined section headings ("Projects & Open Source") must start a section, not join a bullet."""

import pytest

from resumepilot_api.services.pdf_text import (
    heading_section,
    logical_lines,
    source_text,
)


@pytest.mark.parametrize(("line", "section"), [
    ("Projects & Open Source", "projects"),
    ("PROJECTS & OPEN SOURCE", "projects"),
    ("Projects and Open Source", "projects"),
    ("Awards & Achievements", "achievements"),
    ("Education & Certifications", "education"),
    ("Skills & Interests", "skills"),
    ("# Projects & Open Source:", "projects"),
    ("Projects", "projects"),
])
def test_combined_headings_start_their_first_section(line, section):
    assert heading_section(line) == section


@pytest.mark.parametrize("line", [
    "research and education",  # a wrapped bullet line, not a heading
    "Experience and Passion",
    "Open Source",
    "Projects & Widgets",
    "Built projects and open source tools",
    "Python / Skills",
])
def test_ordinary_text_is_not_a_heading(line):
    assert heading_section(line) is None


def test_a_combined_heading_is_not_glued_to_the_previous_bullet():
    text = "Work Experience\n• Trained an image model with 90% recall.\nProjects & Open Source\nTool   2026\n• Built it."
    lines = logical_lines(text)
    assert "Projects & Open Source" in lines
    assert "• Trained an image model with 90% recall." in lines
    assert "# Projects & Open Source" in source_text(text).splitlines()
