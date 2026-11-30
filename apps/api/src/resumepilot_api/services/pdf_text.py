"""Recover PDF reading order and wrapped list items without changing factual text."""

import re

# Section heading (casefolded, without a trailing colon) -> the resume section it starts.
# "other" sections (leadership, volunteering, ...) hold real facts the layout parser does
# not model; they are handed to the verified extractor instead of being silently dropped.
SECTION_ALIASES = {
    "education": "education", "academic background": "education", "academics": "education",
    "work experience": "experience", "experience": "experience", "employment": "experience",
    "professional experience": "experience", "internships": "experience", "internship": "experience",
    "work history": "experience", "industry experience": "experience",
    "projects": "projects", "technical projects": "projects", "personal projects": "projects",
    "academic projects": "projects", "key projects": "projects", "selected projects": "projects",
    "skills": "skills", "technical skills": "skills", "skills and interests": "skills",
    "skills & interests": "skills", "core skills": "skills", "technologies": "skills",
    "achievements": "achievements", "awards": "achievements", "honors": "achievements",
    "honors and awards": "achievements", "honours and awards": "achievements",
    "awards and achievements": "achievements", "achievements and awards": "achievements",
    "scholastic achievements": "achievements", "certifications": "achievements",
    "coursework": "coursework", "relevant coursework": "coursework",
    "positions of responsibility": "other", "leadership": "other", "extracurricular activities": "other",
    "extra-curricular activities": "other", "extracurriculars": "other", "activities": "other",
    "volunteer experience": "other", "volunteering": "other", "publications": "other",
    "research experience": "other", "research": "other",
    "summary": "summary", "professional summary": "summary", "profile": "summary", "objective": "summary",
}
HEADINGS = set(SECTION_ALIASES)
# Typical list markers, plus the private-use / C1-control glyphs that LaTeX icon fonts
# (e.g. \faCircle, $\bullet$ in some encodings) extract as, such as "\x88".
BULLET = re.compile(r"^\s*(?:[•●▪◦‣∙·■□►➢✓✔*–—-]|[\x80-\x9f]|[-])\s*")


def heading_section(line: str) -> str | None:
    """The section a heading line starts, or None when the line is not a known heading."""
    # "# Education" is how parsed upload text marks headings (see source_text below).
    return SECTION_ALIASES.get(" ".join(line.casefold().lstrip("# ").rstrip(": ").split()))


def logical_lines(text: str) -> list[str]:
    """Keep layout columns, but join visual continuations of a bullet or skill list.

    Layout extraction avoids kerning artifacts like `T echnology`. A continuation has
    no column boundary, list marker or section heading. No spelling/metric repair is
    attempted: the returned words and numbers are the original PDF's words and numbers.
    """
    result: list[str] = []
    continuing = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = line.casefold().rstrip(":") in HEADINGS
        bullet = bool(BULLET.match(line))
        columns = bool(re.search(r"\S\s{3,}\S", line))
        if continuing and not (heading or bullet or columns):
            result[-1] += " " + line
        else:
            result.append(line)
        continuing = bullet or (continuing and not (heading or columns)) or line.endswith(",")
    return result


def source_text(text: str) -> str:
    # Explicit headings make section splitting work with title-case PDF headings too.
    return "\n".join(
        "# " + line if line.casefold().rstrip(":") in HEADINGS else line
        for line in logical_lines(text)
    )
