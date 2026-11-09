from typing import Protocol


class CompileError(Exception):
    """The LaTeX did not compile (message is safe to log, not to show raw to users)."""


class CompilerPort(Protocol):
    async def compile(self, tex: str) -> bytes:
        """Return PDF bytes for a complete .tex document."""
        ...
