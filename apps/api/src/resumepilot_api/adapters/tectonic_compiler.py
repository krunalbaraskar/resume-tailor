import asyncio
import shutil
import subprocess
import tempfile
from pathlib import Path

from resumepilot_api.ports.compiler import CompileError

TIMEOUT_SECONDS = 90  # first run may download LaTeX packages


class TectonicCompiler:
    """Compiles with the `tectonic` engine.

    - `--untrusted` disables shell-escape and other risky features, because the preamble
      can come from a user-uploaded template.
    - Runs in a throwaway directory with a hard timeout.
    - Uses a thread (not asyncio subprocesses), which also works on Windows's selector loop.
    """

    def __init__(self, binary: str) -> None:
        self._binary = binary

    @staticmethod
    def find(configured: str = "") -> str | None:
        return shutil.which(configured or "tectonic")

    def _run(self, tex: str) -> bytes:
        with tempfile.TemporaryDirectory(prefix="resumepilot-") as tmp:
            src = Path(tmp) / "resume.tex"
            src.write_text(tex, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [self._binary, "-X", "compile", "--untrusted", "--outdir", tmp, str(src)],
                    check=False, capture_output=True, text=True, timeout=TIMEOUT_SECONDS, cwd=tmp,
                )
            except subprocess.TimeoutExpired as exc:
                raise CompileError("LaTeX compile timed out") from exc
            pdf = Path(tmp) / "resume.pdf"
            if proc.returncode != 0 or not pdf.exists():
                raise CompileError((proc.stderr or proc.stdout or "unknown error")[-1500:])
            return pdf.read_bytes()

    async def compile(self, tex: str) -> bytes:
        return await asyncio.to_thread(self._run, tex)
