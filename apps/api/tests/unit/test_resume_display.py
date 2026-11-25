from resumepilot_api.domain.latex_render import render_tex
from resumepilot_api.domain.resume import Resume


def test_bullet_display_repairs_pdf_style_boundaries_without_mutating_source_facts():
    original = (
        "Built a bot serving500+ userswith request validation; processing2,000+ documents "
        "reduced manual effort by90%."
    )
    resume = Resume.model_validate({"projects": [{"name": "Task API", "bullets": [original]}]})
    before = resume.model_dump()
    tex = render_tex(resume)
    assert "serving 500+ users with request validation" in tex
    assert "processing 2,000+ documents" in tex
    assert r"by 90\%" in tex
    assert resume.model_dump() == before


def test_bullet_spacing_keeps_metric_digits_and_technical_identifiers_intact():
    original = "Stored 500documentsusing S3, solved CS1202 problems, and used C++, C#, Codeforces, CodeChef4-Star and Ruby90."
    resume = Resume.model_validate({"projects": [{"name": "Task API", "bullets": [original]}]})
    tex = render_tex(resume)
    assert "500 documents using S3" in tex
    assert "CS1202" in tex and "CodeChef4-Star" in tex and "Ruby90" in tex
    assert r"C++, C\#" in tex
    assert resume.projects[0].bullets == [original]


def test_display_spacing_is_confined_to_narrative_bullets_not_names_or_metadata():
    resume = Resume.model_validate({
        "header": {"name": "by90"},
        "projects": [{"name": "processing2000", "tech": ["S3", "CS1202"], "bullets": ["Reduced effort by90%."]}],
    })
    tex = render_tex(resume)
    assert r"\scshape by90" in tex
    assert r"\textbf{processing2000}" in tex
    assert r"by 90\%" in tex


def test_spacing_repair_still_escapes_untrusted_latex_and_special_characters():
    resume = Resume.model_validate({"projects": [{"name": "Task API", "bullets": [
        r"Reduced effort by90% & serving500+ userswith C#; \input{secrets}.",
    ]}]})
    tex = render_tex(resume)
    assert r"by 90\% \& serving 500+ users with C\#" in tex
    assert r"\input{secrets}" not in tex
    assert r"\textbackslash{}input\{secrets\}" in tex
