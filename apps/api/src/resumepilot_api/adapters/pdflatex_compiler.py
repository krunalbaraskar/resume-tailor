import asyncio
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from resumepilot_api.ports.compiler import CompileError

TIMEOUT_SECONDS = 60


class PdflatexCompiler:
    """Compiles with `pdflatex` (TeX Live): the engine resume templates are written for.

    The template can be user-uploaded, so the run is locked down:
    - `-no-shell-escape` / `shell_escape=f`: LaTeX can't run commands
    - `openin_any=p`, `openout_any=p` ("paranoid"): no absolute or parent-directory paths,
      so a template can't read /etc/passwd or write outside its temp directory
    - throwaway directory, hard timeout
    Uses a thread (not asyncio subprocesses), which also works on Windows's selector loop.
    """

    def __init__(self, binary: str) -> None:
        self._binary = binary

    @staticmethod
    def find(configured: str = "") -> str | None:
        return shutil.which(configured or "pdflatex")

    def _run(self, tex: str) -> bytes:
        with tempfile.TemporaryDirectory(prefix="resumepilot-") as tmp:
            (Path(tmp) / "resume.tex").write_text(tex, encoding="utf-8")
            env = {**os.environ, "openin_any": "p", "openout_any": "p", "shell_escape": "f"}
            try:
                proc = subprocess.run(
                    [
                        self._binary, "-no-shell-escape", "-interaction=nonstopmode",
                        "-halt-on-error", "resume.tex",
                    ],
                    check=False, capture_output=True, text=True, errors="replace",
                    timeout=TIMEOUT_SECONDS, cwd=tmp, env=env,
                )
            except subprocess.TimeoutExpired as exc:
                raise CompileError("LaTeX compile timed out") from exc
            pdf = Path(tmp) / "resume.pdf"
            if proc.returncode != 0 or not pdf.exists():
                # pdflatex prints errors on stdout, starting with "!"
                errors = [ln for ln in proc.stdout.splitlines() if ln.startswith("!")]
                raise CompileError("\n".join(errors[:5]) or proc.stdout[-1500:] or "unknown error")
            return pdf.read_bytes()

    async def compile(self, tex: str) -> bytes:
        return await asyncio.to_thread(self._run, tex)
