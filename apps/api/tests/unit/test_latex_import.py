"""Uploaded LaTeX resumes and the sections that must always be on the resume.

Regression: a Jake's-template `resume.tex` (not one the app generated) was rejected whole, so
the build lost the candidate's name, contacts, education and achievements, and the model read
raw LaTeX as notes ("Programming Languages: Python, C, SQL" became one "skill").
"""

import json
import time
import types

import pytest

from resumepilot_api.agent import prompts
from resumepilot_api.domain.latex_render import render_tex
from resumepilot_api.domain.latex_text import tex_layout
from resumepilot_api.domain.resume import Resume
from resumepilot_api.services import resume_import
from resumepilot_api.services.answering import keep_essentials
from resumepilot_api.services.resume_import import header_from_text, parse_tex_resume
from resumepilot_api.services.role_tailoring import select_for_role
from resumepilot_api.services.source_extraction import (
    enrich_inventory,
    extract_document,
)
from resumepilot_api.services.tailoring_inventory import (
    LEFTOVER_SUFFIX,
    SourceDocument,
    base_resume_material,
    build_inventory,
)

PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}
\usepackage[hidelinks]{hyperref}
\usepackage{enumitem}
% \newcommand{\commented}[1]{never used}
\newcommand{\resumeItem}[1]{\item\small{#1\vspace{-2pt}}}
\newcommand{\resumeSubheading}[4]{%
  \vspace{-1pt}\item
    \begin{tabular*}{0.97\textwidth}[t]{l@{\extracolsep{\fill}}r}
      \textbf{#1} & #2 \\
      \textit{\small#3} & \textit{\small #4} \\
    \end{tabular*}\vspace{-5pt}
}
\newcommand{\resumeProjectHeading}[2]{
    \item
    \begin{tabular*}{0.97\textwidth}{l@{\extracolsep{\fill}}r}
      \small#1 & #2 \\
    \end{tabular*}\vspace{-5pt}
}
\newcommand{\resumeItemListStart}{\begin{itemize}[leftmargin=0.15in, itemsep=1pt]}
\newcommand{\resumeItemListEnd}{\end{itemize}\vspace{-5pt}}
\newcommand{\resumeSubHeadingListStart}{\begin{itemize}[leftmargin=0.15in, label={}]}
\newcommand{\resumeSubHeadingListEnd}{\end{itemize}}
"""

BODY = r"""\begin{document}
\begin{center}
    \textbf{\Large \scshape Ada Lovelace} \\ \vspace{2pt}
    \small +44~2071234567 $|$ \href{mailto:ada_l@example.org}{\underline{ada\_l@example.org}} $|$
    \href{https://www.linkedin.com/in/ada-lovelace-123/}{\underline{linkedin.com/in/ada-lovelace}} $|$
    \href{https://github.com/adal}{\underline{github.com/adal}}
\end{center}

\section{Education}
\resumeSubHeadingListStart
  \resumeSubheading
    {University of London}{London, UK}
    {B.Sc. in Mathematics; \textbf{GPA: 3.9}}{Sep 2021 -- Jun 2025}
\resumeSubHeadingListEnd

\section{Work Experience}
\resumeSubHeadingListStart
  \resumeSubheading
    {\underline{\href{https://engines.example.com/}{Analytical Engines Ltd}}}{Remote}
    {Software Engineer Intern}{May 2026 -- Present}
  \resumeItemListStart
    \resumeItem{Built a \textbf{React} dashboard over 40\% faster queries with PostgreSQL.}
    \resumeItem{Migrated 12 cron jobs to Airflow, cutting failures by 3$\times$.}
  \resumeItemListEnd
\resumeSubHeadingListEnd

\section{Projects}
\resumeSubHeadingListStart
  \resumeProjectHeading
    {\textbf{\href{https://github.com/adal/notes}{Note Engine -- Bernoulli Solver}} $|$ \emph{Python, NumPy}}{2025}
  \resumeItemListStart
    \resumeItem{Computed Bernoulli numbers to 10{,}000 terms with exact rational arithmetic.}
  \resumeItemListEnd
\resumeSubHeadingListEnd

\section{Skills}
\begin{itemize}[leftmargin=0.15in,itemsep=0pt]
  \item \textbf{Languages:} Python, C++, SQL
  \item \textbf{Tools:} Git, Docker
\end{itemize}

\section{Achievements}
\begin{itemize}[leftmargin=0.15in,itemsep=1pt]
  \item \textbf{ICPC Regional:} Rank \href{https://icpc.example/r}{12 of 300} teams \hfill Nov 2025
  \item \textbf{Codeforces Expert (Rating: 1700):} Solved 900+ problems \hfill Apr 2025
\end{itemize}
\end{document}
"""

JAKE_TEX = PREAMBLE + BODY


def test_a_jake_template_tex_imports_completely_with_header_education_and_achievements():
    parsed = parse_tex_resume(JAKE_TEX)
    assert parsed is not None and parsed.complete and parsed.leftover == "", parsed.problems
    r = parsed.resume
    assert r.header.model_dump() == {
        "name": "Ada Lovelace", "phone": "+44 2071234567", "email": "ada_l@example.org",
        "linkedin": "https://www.linkedin.com/in/ada-lovelace-123/", "github": "https://github.com/adal"}
    assert [(e.institution, e.location, e.degree, e.dates) for e in r.education] == [
        ("University of London", "London, UK", "B.Sc. in Mathematics; GPA: 3.9", "Sep 2021 – Jun 2025")]
    job = r.experience[0]
    assert (job.company, job.title, job.dates, job.url) == (
        "Analytical Engines Ltd", "Software Engineer Intern", "May 2026 – Present", "https://engines.example.com/")
    assert job.bullets == ["Built a React dashboard over 40% faster queries with PostgreSQL.",
                           "Migrated 12 cron jobs to Airflow, cutting failures by 3×."]
    project = r.projects[0]
    assert (project.name, project.tech, project.year, project.url) == (
        "Note Engine – Bernoulli Solver", ["Python", "NumPy"], "2025", "https://github.com/adal/notes")
    assert [(g.label, g.items) for g in r.skills] == [("Languages", ["Python", "C++", "SQL"]), ("Tools", ["Git", "Docker"])]
    assert [(a.title, a.description, a.date) for a in r.achievements] == [
        ("ICPC Regional", "Rank 12 of 300 teams", "Nov 2025"),
        ("Codeforces Expert (Rating: 1700)", "Solved 900+ problems", "Apr 2025")]
    # A project repository link never replaces the header's GitHub profile.
    assert r.header.github == "https://github.com/adal"


async def test_uploaded_tex_goes_through_the_importer(monkeypatch):
    stored = types.SimpleNamespace(read_bytes=lambda: JAKE_TEX.encode())
    monkeypatch.setattr(resume_import, "storage_path", lambda *args: stored)
    imported = await resume_import.import_uploaded_resume(
        types.SimpleNamespace(user_id="u", content_hash="h", file_type="tex", filename="resume.tex"))
    assert imported is not None and imported.complete and imported.resume.header.name == "Ada Lovelace"
    assert len(imported.resume.achievements) == 2


def test_an_imported_tex_round_trips_through_the_users_own_preamble():
    resume = parse_tex_resume(JAKE_TEX).resume
    again = parse_tex_resume(render_tex(resume, JAKE_TEX)).resume
    assert again.model_dump() == resume.model_dump()


def test_original_jake_order_title_and_dates_first_is_placed_by_recognisable_words():
    body = r"""\begin{document}
\begin{center}\textbf{Jake Ryan} \\ 123-456-7890 $|$ \href{mailto:jake@su.edu}{jake@su.edu}\end{center}
\section{Experience}
\resumeSubHeadingListStart
  \resumeSubheading{Undergraduate Research Assistant}{June 2020 -- Present}{Texas A\&M University}{College Station, TX}
  \resumeItemListStart \resumeItem{Developed a REST API using FastAPI and PostgreSQL.} \resumeItemListEnd
  \resumeSubheading{Platform Team}{2019 -- 2020}{Data Group}{Austin, TX}
  \resumeItemListStart \resumeItem{Ambiguous rows are never guessed.} \resumeItemListEnd
\resumeSubHeadingListEnd
\end{document}"""
    parsed = parse_tex_resume(PREAMBLE + body)
    job = parsed.resume.experience[0]
    assert (job.company, job.title, job.location, job.dates) == (
        "Texas A&M University", "Undergraduate Research Assistant", "College Station, TX", "June 2020 – Present")
    assert len(parsed.resume.experience) == 1 and not parsed.complete
    assert "Ambiguous rows are never guessed." in parsed.leftover


@pytest.mark.parametrize("tex", [
    PREAMBLE.replace(r"\newcommand{\resumeItem}[1]{\item\small{#1\vspace{-2pt}}}",
                     r"\newcommand{\resumeItem}[1]{\resumeItem{#1}}") + BODY,  # infinite recursion
    r"\newcommand{\x}{\x\x}\begin{document}\x\end{document}",  # exponential
    r"\begin{document}\section{Skills}\input{/etc/passwd}\end{document}",
    r"\begin{document}{{{{{\textbf{\href{a}{" + "{" * 5000 + r"\end{document}",
    r"\begin{document}\item[}\begin{itemize}[label=\end{document}",
    r"\begin{document}" + "\\" * 999 + r"\end{document}",
    "\\begin{document}" + "&" * 200_000 + "\\end{document}",
    "no document here",
])
def test_hostile_tex_never_raises_or_hangs(tex):
    start = time.monotonic()
    layout = tex_layout(tex)
    parse_tex_resume(tex)
    assert time.monotonic() - start < 5
    if layout and r"\input" in tex:
        assert layout.problems and not any("passwd" in line for line in layout.lines)


def test_header_from_unreadable_text_is_copied_by_pattern_only():
    flat = "Ada Lovelace +44 2071234567 ada_l@example.org linkedin.com/in/ada-lovelace github.com/adal Education ..."
    header = header_from_text(flat)
    assert header.model_dump() == {"name": "Ada Lovelace", "phone": "+44 2071234567", "email": "ada_l@example.org",
                                   "linkedin": "https://linkedin.com/in/ada-lovelace", "github": "https://github.com/adal"}
    assert header_from_text("Experience\nBuilt things in 2020 - 2024") is None
    assert header_from_text("SUMMARY OF WORK\nada@example.org").name == ""


def test_a_base_resume_that_cannot_be_parsed_still_keeps_its_header():
    text = "Ada Lovelace | ada_l@example.org | +44 2071234567\nA free-form CV in prose only, mentioning a Rust compiler."
    resume, documents, notice = base_resume_material(None, [SourceDocument("b", "cv.pdf", text, "base")])
    assert resume.header.name == "Ada Lovelace" and resume.header.email == "ada_l@example.org"
    assert "cv.pdf" in notice and any(doc.source_id == "b" + LEFTOVER_SUFFIX for doc in documents)


class ResumeExtractor:
    """Returns education/achievements for the leftover of the candidate's own resume, one invented."""

    supports_json = True

    def __init__(self):
        self.systems = []

    async def complete(self, *, system, messages, **kwargs):
        self.systems.append(system)
        return json.dumps({
            "entries": [{"section": "projects", "name": "Rust compiler", "tech": ["Rust", "Languages: Rust, C"],
                         "bullets": ["Wrote a Rust compiler front end with 2,000 tests."]}],
            "education": [{"institution": "University of London", "degree": "B.Sc. Mathematics", "dates": "2021 – 2025"},
                          {"institution": "Harvard University", "degree": "PhD"}],
            "achievements": [{"title": "ICPC Regional", "description": "Rank 12 of 300", "date": "2025"},
                             {"title": "Turing Award", "description": "", "date": ""}],
        })


async def test_education_and_achievements_of_an_unreadable_resume_are_extracted_verbatim_only():
    text = ("Ada Lovelace | ada@example.org\nUniversity of London, B.Sc. Mathematics, 2021 – 2025\n"
            "Rust compiler: Wrote a Rust compiler front end with 2,000 tests. Rust, C.\n"
            "ICPC Regional: Rank 12 of 300 (2025)")
    resume, documents, _ = base_resume_material(None, [SourceDocument("b", "cv.pdf", text, "base")])
    inventory = build_inventory(resume, documents)
    llm = ResumeExtractor()
    await enrich_inventory(llm, inventory)
    assert prompts.EXTRACT_RESUME_ADDENDUM in llm.systems[0]
    assert [(e.institution, e.degree, e.dates) for e in inventory.education] == [
        ("University of London", "B.Sc. Mathematics", "2021 – 2025")]  # the invented PhD is rejected
    assert [a.title for a in inventory.achievements] == ["ICPC Regional"]
    project = next(entry for entry in inventory.entries if entry.name == "Rust compiler")
    assert project.data.tech == ["Rust"]  # a whole "Label: a, b" line is not a technology


async def test_notes_files_are_never_asked_for_education():
    llm = ResumeExtractor()
    extraction = await extract_document(llm, "notes.md", "Rust compiler notes. " * 10)
    assert prompts.EXTRACT_RESUME_ADDENDUM not in llm.systems[0]
    assert not hasattr(extraction, "education")


class NoAchievementsModel:
    """Picks no achievements at all (the old prompt allowed `[]`)."""

    supports_json = True
    supports_json_schema = True

    async def complete(self, *, system, messages, json_schema=None, **kwargs):
        payload = json.loads(messages[-1]["content"])
        if system == prompts.ROLE_REQUIREMENTS_SYSTEM:
            return json.dumps({"requirement_ids": [payload["jd_statements"][0]["id"]], "project_count": 1,
                               "primary_role": "backend", "role_focus": "Build APIs."})
        if system == prompts.ROLE_RANK_SYSTEM:
            return json.dumps({"ranked": [{"entry_id": card["id"], "bullet_ids": [card["bullets"][0]["id"]],
                                           "score": 80} for card in payload["entries"]]})
        if system == prompts.ROLE_SKILLS_SYSTEM:
            ids = [item["id"] for group in payload["skills"] for item in group["items"]]
            achievement = payload["achievements"][1]["id"]
            return json.dumps({"skill_groups": [{"label": payload["labels"][0], "skill_ids": ids[:2]}],
                               "achievement_ids": [achievement]})
        raise AssertionError(system)


async def test_every_achievement_is_kept_and_the_models_choice_only_orders_them():
    base = parse_tex_resume(JAKE_TEX).resume
    result = await select_for_role(NoAchievementsModel(), build_inventory(base, []),
                                   "Requirements\n- Build REST APIs in Python and PostgreSQL.", "Build my resume")
    r = result.resume
    assert r.header == base.header and r.education == base.education
    assert [a.title for a in r.achievements] == ["Codeforces Expert (Rating: 1700)", "ICPC Regional"]


def test_a_generated_draft_cannot_drop_the_essentials():
    base = parse_tex_resume(JAKE_TEX).resume
    draft = Resume.model_validate({"header": {"name": "A. L."}, "experience": [base.experience[0].model_dump()]})
    kept = keep_essentials(draft, base)
    assert kept.header == base.header and kept.education == base.education and kept.achievements == base.achievements
    assert keep_essentials(draft, None) == draft


async def test_a_chosen_projects_stated_language_is_listed_even_if_the_model_forgets_it():
    class CppOnly(NoAchievementsModel):
        async def complete(self, *, system, messages, json_schema=None, **kwargs):
            if system == prompts.ROLE_SKILLS_SYSTEM:
                payload = json.loads(messages[-1]["content"])
                cpp = next(i["id"] for g in payload["skills"] for i in g["items"] if i["text"] == "C++")
                return json.dumps({"skill_groups": [{"label": "Languages", "skill_ids": [cpp]}], "achievement_ids": []})
            return await super().complete(system=system, messages=messages, json_schema=json_schema, **kwargs)

    base = parse_tex_resume(JAKE_TEX).resume
    result = await select_for_role(CppOnly(), build_inventory(base, []),
                                   "Requirements\n- Strong C++ and data structures.", "Build my resume")
    listed = {item for group in result.resume.skills for item in group.items}
    assert {"C++", "Python"} <= listed  # Python is the stated stack of the chosen project


def test_a_jd_skill_already_listed_under_another_spelling_is_not_added_again():
    from resumepilot_api.services.answering import ensure_listed

    inventory = build_inventory(Resume.model_validate({"skills": [
        {"label": "CS Fundamentals", "items": ["Data Structures & Algorithms"]},
        {"label": "Coursework", "items": ["Data Structures and Algorithms (CS1202)"]}]}), [])
    resume = Resume.model_validate({"skills": [{"label": "CS Fundamentals", "items": ["Data Structures & Algorithms"]}]})
    ensure_listed(resume, inventory, ["Data Structures and Algorithms"])
    assert [(g.label, g.items) for g in resume.skills] == [("CS Fundamentals", ["Data Structures & Algorithms"])]
