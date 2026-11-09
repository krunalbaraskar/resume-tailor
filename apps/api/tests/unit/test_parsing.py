import io

import pytest
from docx import Document

from resumepilot_api.services.parsing import ParseError, parse_file


def make_pdf(text: str | None) -> bytes:
    """Build a tiny valid one-page PDF by hand (text=None -> blank page, like a scan)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


def test_txt_with_headings():
    secs = parse_file(b"SKILLS\nPython and SQL\nEDUCATION\nBSc", "txt")
    assert [(s.name, s.text) for s in secs] == [("SKILLS", "Python and SQL"), ("EDUCATION", "BSc")]


def test_markdown_syntax_is_stripped():
    md = b"# Projects\n\nBuilt **DocPilot** with [FastAPI](https://fastapi.tiangolo.com).\n\n- RAG\n- `pgvector`\n"
    secs = parse_file(md, "md")
    assert secs[0].name == "Projects"
    text = secs[0].text
    assert "DocPilot" in text and "FastAPI" in text and "pgvector" in text
    assert "**" not in text and "https://" not in text and "`" not in text


def test_markdown_code_fence_comments_are_not_headings():
    md = b"# Setup\nRun this:\n```bash\n# install deps\npip install x\n```\nDone."
    secs = parse_file(md, "md")
    assert [s.name for s in secs] == ["Setup"]
    assert "install deps" in secs[0].text


def test_tex_uses_latex_sections():
    secs = parse_file(rb"\begin{document}\section{Skills}Python\end{document}", "tex")
    assert [(s.name, s.text) for s in secs] == [("Skills", "Python")]


def test_docx_headings_and_tables():
    doc = Document()
    doc.add_heading("Experience", level=1)
    doc.add_paragraph("Built APIs at Acme.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Languages"
    table.rows[0].cells[1].text = "Python, SQL"
    buf = io.BytesIO()
    doc.save(buf)

    secs = parse_file(buf.getvalue(), "docx")
    assert secs[0].name == "Experience"
    assert "Built APIs at Acme." in secs[0].text
    assert "Languages Python, SQL" in secs[0].text


def test_docx_garbage_is_a_friendly_error():
    with pytest.raises(ParseError):
        parse_file(b"PK\x03\x04 not really a docx", "docx")


def test_pdf_text_is_extracted_with_page_number():
    secs = parse_file(make_pdf("Hello resume world"), "pdf")
    assert secs[0].page_num == 1
    assert "Hello resume world" in secs[0].text


def test_scanned_pdf_without_text_is_rejected_with_explanation():
    with pytest.raises(ParseError, match="scanned"):
        parse_file(make_pdf(None), "pdf")


def test_corrupt_pdf_is_a_friendly_error():
    with pytest.raises(ParseError):
        parse_file(b"%PDF-1.4 this is garbage", "pdf")
