import io

from pypdf import PdfWriter


class FakeCompiler:
    """A valid blank one-page test PDF; real layout tests use the Docker compiler."""

    async def compile(self, tex: str) -> bytes:
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        buffer = io.BytesIO()
        writer.write(buffer)
        return buffer.getvalue()
