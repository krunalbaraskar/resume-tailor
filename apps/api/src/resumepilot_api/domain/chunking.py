"""Splitting text into retrievable chunks. Pure functions: no DB, no network."""

import re

from resumepilot_api.domain.entities import Section, TextChunk

# The embedding model (all-MiniLM-L6-v2) reads at most 256 tokens and silently ignores the rest.
# Resume text runs 1.3-1.7 tokens per word, so a 300-word window left its last ~40% unembedded:
# a fact there was invisible to vector search. 150 words stays inside the window.
DEFAULT_CHUNK_WORDS = 150
DEFAULT_OVERLAP_WORDS = 30

_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(?P<title>.+?)\s*#*\s*$")
_UNDERLINE = re.compile(r"^\s*(?:={3,}|-{3,})\s*$")


def _is_caps_heading(line: str) -> bool:
    """'EDUCATION', 'WORK EXPERIENCE': short, all caps, not a sentence fragment."""
    s = line.strip()
    letters = [c for c in s if c.isalpha()]
    return (
        len(letters) >= 4  # skips acronyms like AWS / NLP on their own line
        and len(s) <= 60
        and len(s.split()) <= 6
        and s.upper() == s
        and not s.endswith((",", ";", ".", ":"))
    )


def split_plain_sections(text: str, page_num: int | None = None) -> list[Section]:
    """Split plain text / markdown / PDF text into sections by detecting headings.

    Recognised headings: markdown `# Title`, ALL CAPS lines, and lines underlined
    with === or ---. Text before the first heading gets `name=None`.
    """
    lines = text.splitlines()
    sections: list[Section] = []
    name: str | None = None
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(Section(name, content, page_num))

    in_fence = False  # inside a ``` code block, "# comment" lines are code, not headings
    i = 0
    while i < len(lines):
        line = lines[i]
        heading: str | None = None
        skip = 1

        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            body.append(line)
            i += 1
            continue
        if in_fence:
            body.append(line)
            i += 1
            continue

        md = _MD_HEADING.match(line)
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if md:
            heading = md.group("title")
        elif line.strip() and len(line.strip()) <= 80 and _UNDERLINE.match(nxt):
            heading, skip = line.strip(), 2
        elif _is_caps_heading(line):
            heading = line.strip()

        if heading is not None:
            flush()
            name, body = heading, []
        else:
            body.append(line)
        i += skip

    flush()
    return sections


def chunk_sections(
    sections: list[Section],
    size: int = DEFAULT_CHUNK_WORDS,
    overlap: int = DEFAULT_OVERLAP_WORDS,
) -> list[TextChunk]:
    """Cut each section into `size`-word windows that overlap by `overlap` words.

    Windows never cross a section boundary. chunk_index runs across the whole document.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    step = size - overlap

    chunks: list[TextChunk] = []
    for section in sections:
        words = list(re.finditer(r"\S+", section.text))
        start = 0
        while words:
            window = words[start : start + size]
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    content=section.text[window[0].start() : window[-1].end()],
                    section_name=section.name,
                    page_num=section.page_num,
                )
            )
            if start + size >= len(words):  # this window reached the end
                break
            start += step
    return chunks
