import json
import re

import pytest

from resumepilot_api.domain.latex_render import (
    BUILTIN_PREAMBLE,
    BUILTIN_TEMPLATE,
    DEFAULT_PREAMBLE,
    esc,
    load_default_preamble,
    render_tex,
    safe_url,
    split_preamble,
    template_fallbacks,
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


def test_the_default_style_is_the_bundled_template_and_carries_no_ones_content():
    """Sessions without a LaTeX resume get a polished style, never another person's resume."""
    assert DEFAULT_PREAMBLE != BUILTIN_PREAMBLE
    assert r"\usepackage[letterpaper,left=0.55in" in DEFAULT_PREAMBLE
    assert r"\begin{document}" not in DEFAULT_PREAMBLE
    body = render_tex(Resume()).split(r"\begin{document}", 1)[1]
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w", DEFAULT_PREAMBLE + body)  # no email address
    assert r"\href" not in DEFAULT_PREAMBLE and "Your Name" in body  # the empty header's placeholder only


def test_an_unusable_default_template_falls_back_to_the_built_in_style(tmp_path):
    broken = tmp_path / "broken.tex"
    broken.write_text(r"\documentclass{article}\begin{document}\end{document}", encoding="utf-8")
    assert load_default_preamble(broken) == BUILTIN_PREAMBLE
    assert load_default_preamble(tmp_path / "missing.tex") == BUILTIN_PREAMBLE


def test_template_fallbacks_try_theirs_then_the_default_then_built_in():
    theirs = BUILTIN_PREAMBLE.replace("11pt", "10pt") + "\n\\begin{document}\n\\end{document}"
    assert template_fallbacks(theirs) == [theirs, None, BUILTIN_TEMPLATE]
    assert template_fallbacks(None) == [None, BUILTIN_TEMPLATE]
    assert split_preamble(BUILTIN_TEMPLATE).strip() == BUILTIN_PREAMBLE.strip()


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


def test_matching_uses_whole_words_not_substrings():
    resume = Resume.model_validate(
        {"skills": [{"label": "Languages", "items": ["Java", "JavaScript", "Script"]}]}
    )
    source = "Built a dashboard in JavaScript.\n\nUsed Python for data cleaning."
    kept = check_facts(resume, source).resume.skills[0].items
    assert kept == ["JavaScript"]  # "Java" is not in the files; it only sits inside "JavaScript"


def test_multiword_skills_match_when_their_words_share_a_paragraph():
    resume = Resume.model_validate(
        {
            "skills": [
                {
                    "label": "Tools",
                    "items": ["RESTful APIs", "AWS S3", "Data Structures & Algorithms"],
                }
            ]
        }
    )
    source = (
        "Developed custom REST APIs for intake and state reports.\n\n"
        "Provisioned AWS EC2 instances and used S3 for artifact storage.\n\n"
        "Studied data structures and algorithms in coursework."
    )
    kept = check_facts(resume, source).resume.skills[0].items
    assert kept == ["RESTful APIs", "AWS S3", "Data Structures & Algorithms"]
    # ...but the words scattered over DIFFERENT paragraphs are not enough:
    scattered = check_facts(
        Resume.model_validate({"skills": [{"label": "T", "items": ["Machine Learning"]}]}),
        "A machine was moved.\n\nLearning to cook.",
    )
    assert scattered.resume.skills == []


def test_the_resume_builder_is_not_told_to_be_brief():
    from resumepilot_api.agent import prompts

    assert "Up to 6 points" in prompts.SYSTEM_PROMPT  # the chat is short
    assert "brief" not in prompts.TAILOR_SYSTEM_PROMPT.replace("Do not be brief", "")
    assert "do not shorten" in prompts.TAILOR_SYSTEM_PROMPT and "request always wins" in prompts.TAILOR_SYSTEM_PROMPT
    # ...and its own prompt asks for completeness rather than a page limit.
    prompt = prompts.tailor_prompt("jd", [], "make resume")
    assert "Page length is not a constraint" in prompt and "at most 4 bullets" not in prompt


async def test_tailoring_uses_the_resume_system_prompt():
    from resumepilot_api.agent import prompts

    seen = []

    class Spy:
        async def complete(self, *, system, messages, max_tokens, effort="low"):
            seen.append((system, max_tokens))
            return json.dumps({"header": {"name": "Ada"}})

    await generate_resume(Spy(), "jd", [], "make resume")
    assert seen == [(prompts.TAILOR_SYSTEM_PROMPT, 8000)]


def test_unsupported_links_are_removed():
    resume = Resume.model_validate({"projects": [{"name": "DocPilot", "url": "https://evil.example/x"}]})
    assert check_facts(resume, SOURCE).resume.projects[0].url == ""


def test_invented_numbers_are_removed_but_exact_source_claims_survive():
    resume = Resume.model_validate(
        {"projects": [{"name": "DocPilot", "bullets": ["Cut latency by 40%.", "Served 10,000 users"]}]}
    )
    checked = check_facts(resume, SOURCE)
    assert checked.resume.projects[0].bullets == ["Cut latency by 40%."]
    warnings = checked.warnings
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
