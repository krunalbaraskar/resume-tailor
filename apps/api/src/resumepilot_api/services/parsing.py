"""Turn uploaded file bytes into `Section`s (ready for chunking)."""

import io

from markdown_it import MarkdownIt

from resumepilot_api.domain.chunking import split_plain_sections
from resumepilot_api.domain.entities import Section
from resumepilot_api.domain.latex_strip import split_tex_sections
from resumepilot_api.services.pdf_text import source_text

SUPPORTED_TYPES = {"tex", "pdf", "md", "txt", "docx"}


class ParseError(Exception):
    """The file is readable as an upload but no usable text could be extracted.

    The message is shown to the user, so keep it friendly.
    """


def _decode(data: bytes) -> str:
    return data.decode("utf-8-sig", errors="replace")


def _markdown_to_text(md_text: str) -> str:
    """Strip markdown syntax (**bold**, [links](url), lists...) leaving the words."""
    out: list[str] = []
    for token in MarkdownIt().parse(md_text):
        if token.type == "inline":
            parts = []
            for child in token.children or []:
                if child.type in ("text", "code_inline", "image"):
                    parts.append(child.content)
                elif child.type in ("softbreak", "hardbreak"):
                    parts.append(" ")
            out.append("".join(parts))
        elif token.type in ("fence", "code_block"):
            out.append(token.content)
    return "\n".join(out)


def _parse_markdown(data: bytes) -> list[Section]:
    sections = split_plain_sections(_decode(data))  # headings first, on the raw markdown
    cleaned = [Section(s.name, _markdown_to_text(s.text), s.page_num) for s in sections]
    return [s for s in cleaned if s.text.strip()]


def _parse_pdf(data: bytes) -> list[Section]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ParseError("This PDF is password-protected.")
        sections: list[Section] = []
        carried_name: str | None = None  # a section often continues onto the next page
        for page_num, page in enumerate(reader.pages, start=1):
            layout = page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False) or ""
            for s in split_plain_sections(source_text(layout), page_num=page_num):
                name = s.name if s.name is not None else carried_name
                sections.append(Section(name, s.text, s.page_num))
                carried_name = name
    except ParseError:
        raise
    except (PyPdfError, ValueError, KeyError, OSError) as exc:
        raise ParseError("Could not read this PDF. It may be corrupted.") from exc

    if not sections:
        raise ParseError(
            "No text found in this PDF. It may be a scanned image; "
            "upload a text-based PDF or a .tex/.docx version instead."
        )
    return sections


def _parse_docx(data: bytes) -> list[Section]:
    from docx import Document

    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:  # python-docx raises many different errors for bad zips
        raise ParseError("Could not read this Word document. It may be corrupted.") from exc

    lines: list[str] = []
    for p in doc.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        style = (p.style.name if p.style is not None else "") or ""
        # Word heading styles -> markdown-style headings so the splitter sees them.
        lines.append(f"# {text}" if style.startswith(("Heading", "Title")) else text)
    for table in doc.tables:  # resumes often use tables for layout
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append(" ".join(cells))
    return split_plain_sections("\n".join(lines))


def parse_file(data: bytes, file_type: str) -> list[Section]:
    if file_type == "tex":
        return split_tex_sections(_decode(data))
    if file_type == "md":
        return _parse_markdown(data)
    if file_type == "txt":
        return split_plain_sections(_decode(data))
    if file_type == "pdf":
        return _parse_pdf(data)
    if file_type == "docx":
        return _parse_docx(data)
    raise ParseError(f"Unsupported file type: {file_type}")
