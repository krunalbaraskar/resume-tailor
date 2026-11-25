"""Recover PDF reading order and wrapped list items without changing factual text."""

import re

HEADINGS = {
    "education", "work experience", "experience", "employment", "projects",
    "technical projects", "skills", "technical skills", "achievements", "awards",
    "coursework", "relevant coursework",
}
BULLET = re.compile(r"^\s*[•●▪–—-]\s*")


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
