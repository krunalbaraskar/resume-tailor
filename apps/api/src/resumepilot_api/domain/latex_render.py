"""Turns a structured Resume into a .tex file, reusing the user's own template styling.

Safety: every value coming from the model or the user's files goes through `esc()` /
`safe_url()`, so it can only ever be text, never LaTeX commands.
"""

import re

from resumepilot_api.domain.resume import Resume

# The macros our body uses. A user template must define all of them to be reused.
REQUIRED_MACROS = (
    r"\resumeItem",
    r"\resumeSubheading",
    r"\resumeProjectHeading",
    r"\resumeItemListStart",
    r"\resumeItemListEnd",
    r"\resumeSubHeadingListStart",
    r"\resumeSubHeadingListEnd",
)

DEFAULT_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}

\usepackage{latexsym}
\usepackage[empty]{fullpage}
\usepackage{titlesec}
\usepackage{marvosym}
\usepackage[usenames,dvipsnames]{color}
\usepackage{verbatim}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{fancyhdr}
\usepackage[english]{babel}
\usepackage{tabularx}
\ifdefined\pdfgentounicode\input{glyphtounicode}\fi

\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}

\addtolength{\oddsidemargin}{-0.5in}
\addtolength{\evensidemargin}{-0.5in}
\addtolength{\textwidth}{1in}
\addtolength{\topmargin}{-0.8in}
\addtolength{\textheight}{1.0in}

\urlstyle{same}
\raggedbottom
\raggedright
\setlength{\tabcolsep}{0in}

\titleformat{\section}
{\vspace{-8pt}\scshape\raggedright\large}
{}{0em}{}[\color{black}\titlerule\vspace{-5pt}]

\ifdefined\pdfgentounicode\pdfgentounicode=1\fi

\newcommand{\resumeItem}[1]{
    \item\small{#1\vspace{-2pt}}
}

\newcommand{\resumeSubheading}[4]{%
    \vspace{-1pt}\item
    \begin{tabular*}{0.97\textwidth}[t]{l@{\extracolsep{\fill}}r}
        \textbf{#1} & #2 \\
        \textit{\small#3} & \textit{\small #4} \\
    \end{tabular*}\vspace{-5pt}
}

\newcommand{\resumeProjectHeading}[2]{
    \vspace{-1pt}\item
    \begin{tabular*}{0.97\textwidth}{l@{\extracolsep{\fill}}r}
        \small#1 & #2 \\
    \end{tabular*}\vspace{-5pt}
}

\newcommand{\resumeItemListStart}{
    \begin{itemize}[leftmargin=0.15in, itemsep=1pt]
}

\newcommand{\resumeItemListEnd}{
    \end{itemize}\vspace{-5pt}
}

\newcommand{\resumeSubHeadingListStart}{
    \begin{itemize}[leftmargin=0.15in, label={}]
}

\newcommand{\resumeSubHeadingListEnd}{
    \end{itemize}
}
"""

_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_URL_OK = re.compile(r"^https?://[^\s{}\\<>\"']+$", re.IGNORECASE)
_EMAIL_OK = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
_BULLET_NUMBER_GAP = re.compile(r"\b(serving|processing|by)(?=\d)")
_BULLET_NOUN_GAP = re.compile(r"(?<![A-Za-z])(users|documents|requests|records|items|teams|problems)(with|using)\b")
_BULLET_QUANTITY_GAP = re.compile(r"(?<=\d)(?=(?:users|documents|requests|records|items|teams|problems)\b)")


def esc(text: str) -> str:
    """Make arbitrary text safe to place inside LaTeX."""
    text = _CONTROL.sub("", " ".join(text.split()))  # also collapses newlines/tabs
    return "".join(_SPECIALS.get(ch, ch) for ch in text)


def safe_url(url: str) -> str | None:
    """Return the URL ready for \\href{...}, or None if it isn't a plain http(s) link."""
    url = url.strip()
    if not _URL_OK.match(url):
        return None
    return url.replace("%", r"\%").replace("#", r"\#")


def _link(url: str, label: str) -> str:
    safe = safe_url(url)
    return rf"\href{{{safe}}}{{\underline{{{label}}}}}" if safe else label


_GLYPH_INPUT = re.compile(r"^\\input\{glyphtounicode\}[ \t]*$", re.MULTILINE)
_GLYPH_FLAG = re.compile(r"^\\pdfgentounicode\s*=\s*1[ \t]*$", re.MULTILINE)


def _engine_safe(preamble: str) -> str:
    """pdfTeX-only lines break XeTeX engines like tectonic; run them only where defined."""
    preamble = _GLYPH_INPUT.sub(r"\\ifdefined\\pdfgentounicode\\input{glyphtounicode}\\fi", preamble)
    return _GLYPH_FLAG.sub(r"\\ifdefined\\pdfgentounicode\\pdfgentounicode=1\\fi", preamble)


def split_preamble(base_tex: str | None) -> str:
    """The user's template up to \\begin{document}, if it defines our macros; else ours."""
    if base_tex and r"\begin{document}" in base_tex:
        preamble = base_tex.split(r"\begin{document}", 1)[0]
        if r"\documentclass" in preamble and all(m in preamble for m in REQUIRED_MACROS):
            return _engine_safe(preamble.rstrip()) + "\n"
    return DEFAULT_PREAMBLE


def _emphasis_pattern(terms: list[str]) -> re.Pattern[str] | None:
    terms = sorted({t.strip() for t in terms if t.strip()}, key=len, reverse=True)
    if not terms:
        return None
    # Technology boundaries: "Java" must not match inside "JavaScript", "C" not inside "C++".
    return re.compile(r"(?<![\w+#])(?:" + "|".join(re.escape(t) for t in terms) + r")(?![\w+#])",
                      re.IGNORECASE)


def emphasize(text: str, pattern: re.Pattern[str] | None) -> str:
    """Escape text for LaTeX, setting matched skill names in bold. Matching happens on the raw
    text and each piece is escaped separately, so bold can never wrap an escape sequence."""
    text = " ".join(text.split())
    if pattern is None:
        return esc(text)

    def piece(segment: str) -> str:  # like esc(), but keeps the spaces around a bold term
        return "".join(_SPECIALS.get(ch, ch) for ch in _CONTROL.sub("", segment))

    out, last = [], 0
    for match in pattern.finditer(text):
        out += [piece(text[last:match.start()]), rf"\textbf{{{piece(match.group(0))}}}"]
        last = match.end()
    out.append(piece(text[last:]))
    return "".join(out)


def _bullets(items: list[str], pattern: re.Pattern[str] | None = None) -> list[str]:
    items = [b for b in items if b.strip()]
    if not items:
        return []
    return [r"\resumeItemListStart",
            *[rf"    \resumeItem{{{emphasize(' '.join(_bullet_display(b).split()), pattern)}}}" for b in items],
            r"\resumeItemListEnd"]


def display_text(text: str) -> str:
    """A source fact as people should read it (PDF spacing artifacts repaired)."""
    return " ".join(_bullet_display(text).split())


def _bullet_display(text: str) -> str:
    """Repair bounded PDF word-spacing artifacts for display, never source facts.

    Lowercase grammatical cues and quantity nouns are deliberately specific: a
    general letters/digits split would corrupt S3, CS1202 and other identifiers.
    Every change is a space; metric digits, punctuation and source JSON stay intact.
    """
    text = _BULLET_NUMBER_GAP.sub(r"\1 ", text)
    text = _BULLET_NOUN_GAP.sub(r"\1 \2", text)
    return _BULLET_QUANTITY_GAP.sub(" ", text)


def _header(resume: Resume) -> list[str]:
    h = resume.header
    parts: list[str] = []
    if h.phone.strip():
        parts.append(esc(h.phone))
    if h.email.strip() and _EMAIL_OK.match(h.email.strip()):
        e = h.email.strip()
        parts.append(rf"\href{{mailto:{e}}}{{\underline{{{esc(e)}}}}}")
    if h.linkedin.strip():
        parts.append(_link(h.linkedin, "LinkedIn"))
    if h.github.strip():
        parts.append(_link(h.github, "GitHub"))
    lines = [r"\begin{center}",
             rf"    \textbf{{\Large \scshape {esc(h.name) or 'Resume'}}} \\ \vspace{{2pt}}",
             r"    \small"]
    lines.append("    " + " $|$ ".join(parts) if parts else "")
    lines.append(r"\end{center}")
    return lines


HEADING_TECH_CHARS = 95  # name + stack on one tabular row; longer runs off the page


def heading_tech(tech: list[str], wanted: set[str], budget: int) -> list[str]:
    """The stack shown next to a project name: JD-matched first, cut to fit one line.
    A tabular row can't wrap, so a 14-item stack would run past the right margin."""
    ordered = sorted(tech, key=lambda t: t.casefold() not in wanted)
    shown, used = [], 0
    for item in ordered:
        if shown and used + len(item) + 2 > budget:
            break
        shown.append(item)
        used += len(item) + 2
    return shown


def render_body(resume: Resume) -> str:
    out = _header(resume)
    pattern = _emphasis_pattern(resume.emphasis)
    wanted = {t.casefold() for t in resume.emphasis}

    if resume.education:
        out += ["", r"\section{Education}", r"\resumeSubHeadingListStart"]
        for e in resume.education:
            out += [r"    \resumeSubheading",
                    f"        {{{esc(e.institution)}}}{{{esc(e.location)}}}",
                    f"        {{{esc(e.degree)}}}{{{esc(e.dates)}}}"]
        out.append(r"\resumeSubHeadingListEnd")

    if resume.experience:
        out += ["", r"\section{Work Experience}", r"\resumeSubHeadingListStart"]
        for x in resume.experience:
            company = _link(x.url, esc(x.company)) if x.url else esc(x.company)
            out += [r"    \resumeSubheading",
                    f"        {{{company}}}{{{esc(x.location)}}}",
                    f"        {{{esc(x.title)}}}{{{esc(x.dates)}}}",
                    *_bullets(x.bullets, pattern)]
        out.append(r"\resumeSubHeadingListEnd")

    if resume.projects:
        out += ["", r"\section{Projects}", r"\resumeSubHeadingListStart"]
        for p in resume.projects:
            name = rf"\textbf{{{esc(p.name)}}}"
            if safe_url(p.url):
                name = rf"\textbf{{\underline{{\href{{{safe_url(p.url)}}}{{{esc(p.name)}}}}}}}"
            shown_tech = heading_tech(p.tech, wanted, budget=HEADING_TECH_CHARS - len(p.name))
            tech = f" $|$ \\emph{{{esc(', '.join(shown_tech))}}}" if shown_tech else ""
            out += [r"    \resumeProjectHeading", f"        {{{name}{tech}}}{{{esc(p.year)}}}",
                    *_bullets(p.bullets, pattern)]
        out.append(r"\resumeSubHeadingListEnd")

    groups = [g for g in resume.skills if g.items]
    if groups:
        out += ["", r"\section{Skills}", r"\begin{itemize}[leftmargin=0.15in,itemsep=0pt]"]
        for g in groups:
            # Skills the JD asks for come first in their group and are set in bold.
            items = sorted(g.items, key=lambda item: item.casefold() not in wanted)
            shown = ", ".join(rf"\textbf{{{esc(i)}}}" if i.casefold() in wanted else esc(i) for i in items)
            out.append(rf"    \item \textbf{{{esc(g.label)}:}} {shown}")
        out.append(r"\end{itemize}")

    if resume.achievements:
        out += ["", r"\section{Achievements}", r"\begin{itemize}[leftmargin=0.15in,itemsep=1pt]"]
        for a in resume.achievements:
            date = rf" \hfill {esc(a.date)}" if a.date.strip() else ""
            desc = f" {esc(a.description)}" if a.description.strip() else ""
            out.append(rf"    \item \textbf{{{esc(a.title)}:}}{desc}{date}")
        out.append(r"\end{itemize}")

    return "\n".join(out)


def render_tex(resume: Resume, base_tex: str | None = None, *, compact: bool = False) -> str:
    """Full document: the user's preamble (or ours) + the generated body."""
    preamble = split_preamble(base_tex)
    if compact:
        preamble = re.sub(r"(\\documentclass\[[^\]]*)\b(?:11|12)pt\b", r"\g<1>10pt", preamble)
        preamble = preamble.replace("itemsep=1pt", "itemsep=0pt")
        preamble += "\n" + r"\renewcommand{\small}{\fontsize{10}{10.5}\selectfont}" + "\n"
    return (
        preamble
        + "\n\\begin{document}\n\n"
        + render_body(resume)
        + "\n\n\\end{document}\n"
    )
