import pytest

from resumepilot_api.domain.latex_render import render_tex
from resumepilot_api.domain.resume import Resume
from resumepilot_api.domain.saved_resume import SavedResumeError, from_saved_tex


def document():
    return Resume.model_validate({
        "header": {"name": "Ada Example", "phone": "+91 12345 67890", "email": "ada@example.com",
                   "linkedin": "https://linkedin.com/in/ada", "github": "https://github.com/ada"},
        "education": [{"institution": "Example University", "location": "Remote", "degree": "BSc & MSc", "dates": "2016–2020"}],
        "experience": [{"company": "R&D Labs", "title": "Engineer", "dates": "2021–Present",
                        "url": "https://example.com/about#team", "bullets": ["Reduced latency by 20%.", r"Handled a_b, $5, #1, {braces}, C:\paths and ~^."]}],
        "projects": [{"name": "Amazon ML Challenge – Resolution", "url": "https://example.com/x%20y#z",
                      "tech": ["Python", "C++"], "year": "2026", "bullets": ["Built an evaluation pipeline."]},
                     {"name": "Task API", "bullets": ["Built a task API."]}],
        "skills": [{"label": "Languages", "items": ["Python", "C++"]}],
        "achievements": [{"title": "Programming Prize", "description": "Ranked #1 of 100.", "date": "2020"}],
    })


def test_all_renderer_fields_round_trip_without_a_model_or_source_reextraction():
    original = document()
    assert from_saved_tex(render_tex(original)).model_dump() == original.model_dump()


def test_legacy_bare_contact_labels_are_preserved_without_inventing_urls():
    original = document()
    original.header.linkedin, original.header.github = "LinkedIn", "GitHub"
    recovered = from_saved_tex(render_tex(original))
    assert recovered.model_dump() == original.model_dump()


@pytest.mark.parametrize("change", [
    lambda tex: tex.replace(r"\section{Skills}", r"\section{Unknown section}"),
    lambda tex: tex.replace(r"\end{document}", r"\someUnknownMacro{Unparsed content}\end{document}"),
    lambda tex: tex.replace(r"\resumeItem{Built a task API.}", r"\unsupportedItem{Built a task API.}"),
])
def test_unknown_or_incomplete_recovery_is_rejected_instead_of_losing_content(change):
    with pytest.raises(SavedResumeError):
        from_saved_tex(change(render_tex(document())))
