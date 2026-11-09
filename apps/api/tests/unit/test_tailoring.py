import json

import pytest

from resumepilot_api.domain.latex_render import (
    DEFAULT_PREAMBLE,
    esc,
    render_tex,
    safe_url,
    split_preamble,
)
from resumepilot_api.domain.resume import Project, Resume, SkillGroup
from resumepilot_api.services.tailoring import (
    TailorError,
    check_facts,
    extract_links,
    generate_resume,
    parse_resume,
)

# --- escaping / rendering --------------------------------------------------------------


def test_esc_neutralises_latex_special_characters():
    assert esc("R&D 50% #1 a_b $5 {x} ~ ^") == (
        r"R\&D 50\% \#1 a\_b \$5 \{x\} \textasciitilde{} \textasciicircum{}"
    )
    assert esc("a\\input{/etc/passwd}") == r"a\textbackslash{}input\{/etc/passwd\}"
    assert esc("line1\nline2\t\x00x") == "line1 line2 x"


def test_safe_url_only_allows_plain_http_links():
    assert safe_url("https://github.com/a/b") == "https://github.com/a/b"
    assert safe_url("https://x.com/a%20b#c") == r"https://x.com/a\%20b\#c"
    for bad in ["javascript:alert(1)", "file:///etc/passwd", "https://x.com/}\\input{y}", ""]:
        assert safe_url(bad) is None


def test_hostile_text_cannot_inject_commands_into_the_document():
    evil = r"\input{secrets} \write18{rm -rf /} }\end{document}"
    resume = Resume(projects=[Project(name=evil, bullets=[evil], tech=[evil])])
    tex = render_tex(resume)
    body = tex.split(r"\begin{document}", 1)[1]
    assert tex.count(r"\end{document}") == 1  # only ours
    assert r"\input{secrets}" not in body and r"\write18" not in body.replace(r"\textbackslash{}write18", "")


def test_render_includes_sections_only_when_present():
    tex = render_tex(Resume(skills=[SkillGroup(label="Languages", items=["Python", "SQL"])]))
    assert r"\section{Skills}" in tex and r"\textbf{Languages:} Python, SQL" in tex
    assert r"\section{Education}" not in tex and r"\section{Projects}" not in tex
    assert tex.rstrip().endswith(r"\end{document}")


def test_users_template_preamble_is_reused_when_it_defines_our_macros():
    custom = DEFAULT_PREAMBLE.replace("11pt", "10pt") + "\n\\begin{document}\nOLD BODY\\end{document}"
    assert "10pt" in render_tex(Resume(), custom)
    assert "OLD BODY" not in render_tex(Resume(), custom)


def test_pdftex_only_lines_in_a_users_template_are_made_conditional():
    template = (
        DEFAULT_PREAMBLE.replace(r"\ifdefined\pdfgentounicode\input{glyphtounicode}\fi",
                                 r"\input{glyphtounicode}")
        .replace(r"\ifdefined\pdfgentounicode\pdfgentounicode=1\fi", r"\pdfgentounicode=1")
        + "\n\\begin{document}\n\\end{document}"
    )
    out = split_preamble(template)
    assert r"\ifdefined\pdfgentounicode\input{glyphtounicode}\fi" in out
    assert r"\ifdefined\pdfgentounicode\pdfgentounicode=1\fi" in out
    assert split_preamble(out + r"\begin{document}") == out  # already safe: unchanged


def test_incompatible_templates_fall_back_to_the_default_style():
    assert split_preamble(None) is DEFAULT_PREAMBLE
    assert split_preamble(r"\documentclass{article}\begin{document}x\end{document}") is DEFAULT_PREAMBLE


# --- parsing ---------------------------------------------------------------------------


def test_parse_resume_accepts_fenced_json_and_rejects_garbage():
    r = parse_resume('Here you go:\n```json\n{"header": {"name": "Ada"}}\n```')
    assert r.header.name == "Ada"
    with pytest.raises(TailorError):
        parse_resume("no json here")
    with pytest.raises(TailorError):
        parse_resume('{"projects": "not a list"}')


# --- fact checking ---------------------------------------------------------------------

SOURCE = (
    "Ada Lovelace ada@example.com +91 99999 11111\n"
    "DocPilot RAG platform using FastAPI, pgvector and Docker. Cut latency by 40%.\n"
    "Skills: Python, SQL, C++"
)


def test_unsupported_skills_tech_and_contacts_are_removed():
    resume = Resume.model_validate(
        {
            "header": {"email": "ada@example.com", "phone": "+1 000", "github": "https://github.com/fake"},
            "projects": [{"name": "DocPilot", "tech": ["FastAPI", "Kubernetes"], "bullets": []}],
            "skills": [{"label": "Languages", "items": ["Python", "C++", "Rust"]}],
        }
    )
    checked = check_facts(resume, SOURCE)
    r = checked.resume
    assert r.header.email == "ada@example.com"  # supported -> kept
    assert r.header.phone == "" and r.header.github == ""
    assert r.projects[0].tech == ["FastAPI"]
    assert r.skills[0].items == ["Python", "C++"]
    text = " ".join(checked.warnings)
    assert "Rust" in text and "Kubernetes" in text and "+1 000" in text


def test_unsupported_links_are_removed():
    resume = Resume.model_validate({"projects": [{"name": "X", "url": "https://evil.example/x"}]})
    assert check_facts(resume, SOURCE).resume.projects[0].url == ""


def test_invented_numbers_are_flagged_but_real_ones_are_not():
    resume = Resume.model_validate(
        {"projects": [{"name": "DocPilot", "bullets": ["Cut latency by 40%", "Served 10,000 users"]}]}
    )
    warnings = check_facts(resume, SOURCE).warnings
    assert any("10,000" in w for w in warnings)
    assert not any("40%" in w for w in warnings)


def test_links_are_extracted_from_raw_tex():
    raw = r"\href{mailto:a@b.com}{\underline{a@b.com}} \href{https://github.com/x}{GitHub}"
    assert extract_links(raw) == ["a@b.com", "https://github.com/x"]


# --- generation retry --------------------------------------------------------------------


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    async def complete(self, *, system, messages, max_tokens, effort="low"):
        self.calls.append(messages)
        return self.replies.pop(0)


async def test_one_corrective_retry_on_malformed_json():
    llm = ScriptedLLM(["sorry, here is a resume", json.dumps({"header": {"name": "Ada"}})])
    resume = await generate_resume(llm, "jd", [], "tailor")
    assert resume.header.name == "Ada" and len(llm.calls) == 2


async def test_gives_up_after_the_retry():
    with pytest.raises(TailorError):
        await generate_resume(ScriptedLLM(["bad", "still bad"]), "jd", [], "tailor")
