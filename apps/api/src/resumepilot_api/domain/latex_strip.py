"""Turn LaTeX into plain text for indexing/retrieval.

Only for search. The raw .tex must be stored untouched as the template for tailoring.
"""

import re

from resumepilot_api.domain.entities import Section

# A "%" starts a comment unless escaped as "\%".
_COMMENT = re.compile(r"(?<!\\)%.*")
# \cmd{arg} or \cmd*[opt]{arg} whose arg has no nested braces (so we peel innermost first).
_CMD_WITH_ARG = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}")
# \begin{itemize}[leftmargin=0.15in] : drop the environment tag and its [options]
_ENV = re.compile(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?")
# Spacing commands take a length, not text: \vspace{2pt}, \hspace*{1em}, \setlength{\tabcolsep}{4pt}
_SPACING = re.compile(r"\\(?:[hv]space|setlength|addtolength|vskip|hskip)\*?(?:\{[^{}]*\})+")
_BARE_CMD = re.compile(r"\\[a-zA-Z]+\*?")
_ESCAPED = re.compile(r"\\([&%$#_{}])")
_SECTION = re.compile(r"\\(?:sub)*section\*?\{([^{}]*)\}")
_DOC_BODY = re.compile(r"\\begin\{document\}(.*?)(?:\\end\{document\}|$)", re.DOTALL)


def _document_body(tex: str) -> str:
    """Drop the preamble (and anything after \\end{document}) if there is a document body."""
    m = _DOC_BODY.search(tex)
    return m.group(1) if m else tex


def strip_latex(tex: str) -> str:
    tex = _COMMENT.sub("", tex)
    tex = _document_body(tex)
    tex = tex.replace("\\\\", " ")  # forced line break
    tex = _ENV.sub(" ", tex)
    tex = _SPACING.sub(" ", tex)
    # \href{url}{text}: keep only the text, drop the url
    tex = re.sub(r"\\href\{[^{}]*\}", "", tex)
    # Unwrap \cmd{arg} -> arg, repeating so nested commands peel from the inside out.
    while True:
        new = _CMD_WITH_ARG.sub(r" \1 ", tex)
        if new == tex:
            break
        tex = new
    tex = _BARE_CMD.sub(" ", tex)
    tex = _ESCAPED.sub(lambda m: "\x00" + m.group(1), tex)  # protect \% \& etc. as literals
    tex = re.sub(r"[{}~$|]", " ", tex).replace("\x00", "")  # braces, nbsp, math delimiters
    return re.sub(r"\s+", " ", tex).strip()


def split_tex_sections(tex: str) -> list[Section]:
    """Split a .tex file into sections at \\section / \\subsection, stripping LaTeX from each.

    Text before the first \\section (e.g. the name/contact header) gets name=None.
    Headings with no body text of their own are dropped.
    """
    body = _document_body(_COMMENT.sub("", tex))
    sections: list[Section] = []

    matches = list(_SECTION.finditer(body))
    boundaries = [(None, 0, matches[0].start() if matches else len(body))]
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        boundaries.append((strip_latex(m.group(1)), m.end(), end))

    for name, start, end in boundaries:
        text = strip_latex(body[start:end])
        if text:
            sections.append(Section(name, text))
    return sections
