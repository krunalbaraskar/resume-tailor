class FakeCompiler:
    """Stand-in for tests: returns a tiny fake PDF without needing LaTeX installed."""

    async def compile(self, tex: str) -> bytes:
        return b"%PDF-1.4\n% fake pdf for tests\n%%EOF\n"
