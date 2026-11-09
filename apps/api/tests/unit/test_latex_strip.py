from resumepilot_api.domain.latex_strip import split_tex_sections, strip_latex


def test_removes_comments_but_keeps_escaped_percent():
    assert strip_latex("Cut costs 50\\% % secret note\nnext") == "Cut costs 50% next"


def test_unwraps_commands_including_nested():
    tex = r"\textbf{Built \emph{fast} APIs} with \href{https://x.io}{FastAPI}"
    assert strip_latex(tex) == "Built fast APIs with FastAPI"


def test_multi_argument_commands_keep_all_text():
    tex = r"\resumeSubheading{Acme Corp}{May 2026}{Engineer}{Remote}"
    assert strip_latex(tex) == "Acme Corp May 2026 Engineer Remote"


def test_environments_and_bare_commands_removed():
    tex = "\\begin{itemize}[leftmargin=0.15in]\n\\item Wrote tests\\\\\n\\vspace{2pt}\n\\end{itemize}"
    assert strip_latex(tex) == "Wrote tests"  # no list options, no spacing lengths


def test_escapes_and_tilde():
    assert strip_latex(r"R\&D~team, C\# and 10\_000") == "R&D team, C# and 10_000"


def test_only_document_body_is_used():
    tex = "\\documentclass{article}\n\\usepackage{foo}\n\\begin{document}\nHello\n\\end{document}\ntrailing"
    assert strip_latex(tex) == "Hello"


def test_split_tex_sections():
    tex = r"""
\documentclass{article}
\begin{document}
\textbf{Jane Doe} jane@x.com
\section{Experience}
\resumeItem{Built APIs}
\section*{Projects}
\subsection{DocPilot}
RAG platform
\end{document}
"""
    secs = split_tex_sections(tex)
    # The "Projects" heading has no body of its own, so it is dropped.
    assert [(s.name, s.text) for s in secs] == [
        (None, "Jane Doe jane@x.com"),
        ("Experience", "Built APIs"),
        ("DocPilot", "RAG platform"),
    ]
