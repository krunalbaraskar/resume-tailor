"""Turns a structured Resume into a .tex file, reusing the user's own template styling.

Safety: every value coming from the model or the user's files goes through `esc()` /
`safe_url()`, so it can only ever be text, never LaTeX commands.
"""

import logging
import re
import unicodedata
from pathlib import Path

from resumepilot_api.domain.resume import (
    DEFAULT_TITLES,
    SECTION_KEYS,
    Achievement,
    Education,
    Layout,
    Resume,
    extra_key,
)

log = logging.getLogger(__name__)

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

# The last-resort style, kept in code so a PDF can always be built: used when the default style
# below fails to compile.
BUILTIN_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}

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
# Symbols that appear in real notes ("F0.5 ≈ 0.985", "role × status", "MFCS → WMS"). Raw, several
# of them stop pdflatex with a fatal "Unicode character not set up" error (no PDF at all), and
# × prints as "Ö" in the default OT1 template. Each is typeset with a standard command instead.
_UNICODE = {
    "×": r"$\times$", "→": r"$\rightarrow$", "←": r"$\leftarrow$", "↔": r"$\leftrightarrow$",
    "⇒": r"$\Rightarrow$", "⇐": r"$\Leftarrow$", "≈": r"$\approx$", "≥": r"$\geq$", "≤": r"$\leq$",
    "≠": r"$\neq$", "∼": r"$\sim$", "±": r"$\pm$", "÷": r"$\div$", "°": r"$^\circ$", "µ": r"$\mu$",
    "μ": r"$\mu$", "•": r"$\bullet$", "·": r"$\cdot$", "…": r"\ldots{}", "₹": "Rs.", "✓": "", "✔": "",
    "★": "", "☆": "", "\u200b": "", "\ufeff": "", "\u00a0": " ",
}
# Typographic punctuation pdflatex's UTF-8 input handles natively.
_NATIVE = set("—–‘’‚“”„€£¥©®™‰†‡§¶")
# Latin letters that need the T1 font encoding (absent from the default OT1 template); measured
# by compiling every code point U+0080-U+017F. Ogonek letters decompose (ą -> a) below.
_NEEDS_T1 = {"Ð": "D", "ð": "d", "Þ": "Th", "þ": "th", "Ħ": "H", "ħ": "h", "ĸ": "k", "Ŀ": "L", "ŀ": "l",
             "ŉ": "'n", "Ŋ": "Ng", "ŋ": "ng", "Ŧ": "T", "ŧ": "t", "ſ": "s"}
_T1_DECOMPOSE = set("ĄąĘęĮįŲų")


def _latex_char(ch: str) -> str:
    if ch in _SPECIALS:
        return _SPECIALS[ch]
    if ch in _UNICODE:
        return _UNICODE[ch]
    if ch in _NEEDS_T1:
        return _NEEDS_T1[ch]
    if (ord(ch) < 0x180 and ch not in _T1_DECOMPOSE) or ch in _NATIVE:  # ASCII, Latin-1, Extended-A
        return ch
    # Anything else (Greek, CJK, emoji, rare symbols) would abort the compile: keep an ASCII
    # transliteration when one exists ("ﬁ" -> "fi", "ș" -> "s"), otherwise drop the character.
    ascii_form = unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode()
    return "".join(_SPECIALS.get(c, c) for c in ascii_form)
_URL_OK = re.compile(r"^https?://[^\s{}\\<>\"']+$", re.IGNORECASE)
_EMAIL_OK = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
_BULLET_NUMBER_GAP = re.compile(r"\b(serving|processing|by)(?=\d)")
_BULLET_NOUN_GAP = re.compile(r"(?<![A-Za-z])(users|documents|requests|records|items|teams|problems)(with|using)\b")
_BULLET_QUANTITY_GAP = re.compile(r"(?<=\d)(?=(?:users|documents|requests|records|items|teams|problems)\b)")


def esc(text: str) -> str:
    """Make arbitrary text safe to place inside LaTeX."""
    text = _CONTROL.sub("", " ".join(text.split()))  # also collapses newlines/tabs
    return "".join(_latex_char(ch) for ch in text)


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


def _usable_preamble(tex: str | None) -> str | None:
    """A template's preamble, if it is a LaTeX document that defines every macro our body uses."""
    if tex and r"\begin{document}" in tex:
        preamble = tex.split(r"\begin{document}", 1)[0]
        if r"\documentclass" in preamble and all(m in preamble for m in REQUIRED_MACROS):
            return _engine_safe(preamble.rstrip()) + "\n"
    return None


# A complete document in the built-in style: pass it as a template to force that style.
BUILTIN_TEMPLATE = BUILTIN_PREAMBLE + "\n\\begin{document}\n\\end{document}\n"
_BUNDLED_TEMPLATE = Path(__file__).resolve().parent.parent / "assets" / "default_template.tex"


def load_default_preamble(path: str | Path | None = None) -> str:
    """The style for a session without a LaTeX resume of its own (nothing uploaded, or a PDF).

    Only the preamble of the file is read, so the default can never put anyone's content on a
    resume. A file that is missing or doesn't define our macros falls back to the built-in style.
    """
    source = Path(path) if path else _BUNDLED_TEMPLATE
    try:
        preamble = _usable_preamble(source.read_text(encoding="utf-8-sig"))
    except OSError:
        preamble = None
    if preamble is None:
        log.warning("Default resume template %s is unusable; using the built-in style", source)
    return preamble or BUILTIN_PREAMBLE


DEFAULT_PREAMBLE = load_default_preamble()


def set_default_template(path: str | Path | None) -> None:
    """Use another file's style as the default (settings.default_template_path, set at startup)."""
    global DEFAULT_PREAMBLE
    DEFAULT_PREAMBLE = load_default_preamble(path)


def split_preamble(base_tex: str | None) -> str:
    """The user's template up to \\begin{document}, if it defines our macros; else the default."""
    return _usable_preamble(base_tex) or DEFAULT_PREAMBLE


def template_fallbacks(base_tex: str | None) -> list[str | None]:
    """Templates to try in order when a PDF won't compile: theirs, the default style, built-in.
    None means the default style. Styles that are the same preamble are tried once."""
    chain, seen = [], set()
    for template in (base_tex, None, BUILTIN_TEMPLATE):
        preamble = split_preamble(template)
        if preamble not in seen:
            seen.add(preamble)
            chain.append(template)
    return chain


# Compound technology names whose first word is another technology: "React" must not be bolded
# inside "React Native", nor "Node" inside "Node.js".
_COMPOUND_SKILLS = ("React Native", "Spring Boot", "Node.js", "Next.js", "Vue.js", "Express.js", "Nest.js",
                    "Ruby on Rails", "ASP.NET", "Objective-C", "Google Cloud", "Azure DevOps", "Java EE",
                    "Visual Basic", "PL/SQL", "T-SQL", "Amazon Web Services", "React Router", "React Navigation", "React Query")


def _emphasis_pattern(terms: list[str], shields: list[str] | None = None) -> re.Pattern[str] | None:
    """Match emphasised skills, and longer skill names that contain one (`shields`), so the
    longest name wins and only exact emphasised names are bolded (see `emphasize`)."""
    wanted = {t.strip().casefold() for t in terms if t.strip()}
    if not wanted:
        return None
    covering = [s for s in [*(shields or []), *_COMPOUND_SKILLS]
                if s.strip().casefold() not in wanted and any(re.search(rf"(?<![\w+#]){re.escape(t)}(?![\w+#])",
                                                                        s, re.IGNORECASE) for t in wanted)]
    names = sorted({t.strip() for t in [*terms, *covering] if t.strip()}, key=len, reverse=True)
    # Technology boundaries: "Java" must not match inside "JavaScript", "C" not inside "C++".
    return re.compile(r"(?<![\w+#])(?:" + "|".join(re.escape(t) for t in names) + r")(?![\w+#])",
                      re.IGNORECASE)


def emphasize(text: str, pattern: re.Pattern[str] | None, wanted: set[str] | None = None,
              done: set[str] | None = None) -> str:
    """Escape text for LaTeX, setting matched skill names in bold. Matching happens on the raw
    text and each piece is escaped separately, so bold can never wrap an escape sequence.
    With `wanted`, only matches that ARE an emphasised name are bolded (not a longer name).
    `done` collects the names already bolded: bold marks a skill once, not every mention."""
    text = " ".join(text.split())
    if pattern is None:
        return esc(text)

    def piece(segment: str) -> str:  # like esc(), but keeps the spaces around a bold term
        return "".join(_latex_char(ch) for ch in _CONTROL.sub("", segment))

    out, last = [], 0
    for match in pattern.finditer(text):
        name = match.group(0).casefold()
        bold = (wanted is None or name in wanted) and (done is None or name not in done)
        if bold and done is not None:
            done.add(name)
        out += [piece(text[last:match.start()]),
                rf"\textbf{{{piece(match.group(0))}}}" if bold else piece(match.group(0))]
        last = match.end()
    out.append(piece(text[last:]))
    return "".join(out)


def _bullets(items: list[str], pattern: re.Pattern[str] | None = None, wanted: set[str] | None = None,
             done: set[str] | None = None) -> list[str]:
    items = [b for b in items if b.strip()]
    if not items:
        return []
    return [r"\resumeItemListStart",
            *[rf"    \resumeItem{{{emphasize(' '.join(_bullet_display(b).split()), pattern, wanted, done)}}}" for b in items],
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
             rf"    \textbf{{\Large \scshape {esc(h.name) or 'Your Name'}}} \\ \vspace{{2pt}}",
             r"    \small"]
    lines.append("    " + " $|$ ".join(parts) if parts else "")
    lines.append(r"\end{center}")
    return lines


def _education(e: Education, legacy: bool = False) -> list[str]:
    """One school. Missing details are left out: no "; " before an absent grade, and no empty
    second row (it would leave a blank line) when there is neither a degree, a grade nor dates.
    `legacy` reproduces documents saved when that empty row was still printed."""
    degree, grade, dates = e.degree.strip(), e.grade.strip(), e.dates.strip()
    detail = "; ".join(part for part in (esc(degree), rf"\textbf{{{esc(grade)}}}" if grade else "") if part)
    if not detail and not dates and not legacy:
        return [r"    \resumeProjectHeading",
                rf"        {{\normalsize\textbf{{{esc(e.institution)}}}}}{{\normalsize {esc(e.location)}}}"]
    return [r"    \resumeSubheading",
            f"        {{{esc(e.institution)}}}{{{esc(e.location)}}}",
            f"        {{{detail}}}{{{esc(dates)}}}"]


HEADING_TECH_CHARS = 95  # name + stack on one tabular row; longer runs off the page


def heading_tech(tech: list[str], wanted: set[str], budget: int) -> list[str]:
    """The stack shown next to a project name: JD-matched first, cut to fit one line.
    A tabular row can't wrap, so a 14-item stack would run past the right margin."""
    ordered = sorted(tech, key=lambda t: t.casefold() not in wanted)
    shown, used = [], 0
    for item in ordered:
        if used + len(item) > budget:  # the last item has no separator after it
            break
        shown.append(item)
        used += len(item) + 2
    return shown


MAX_BOLD_ACHIEVEMENT = 60  # a longer title without a description is a sentence, not a label


def _achievement(a: Achievement, legacy: bool = False) -> str:
    date = rf" \hfill {esc(a.date)}" if a.date.strip() else ""
    if a.description.strip() or legacy:
        desc = f" {esc(a.description)}" if a.description.strip() else ""
        return rf"    \item \textbf{{{esc(a.title)}:}}{desc}{date}"
    title = esc(a.title)
    if len(a.title) <= MAX_BOLD_ACHIEVEMENT:
        title = rf"\textbf{{{title}}}"
    return rf"    \item {title}{date}"


def _stack_room(name: str, year: str, layout: Layout) -> int:
    """Characters left for the stack on a row it shares with the project's name and its date."""
    return HEADING_TECH_CHARS - (len(name) + len(year)) * layout.scale // 100


def keeps_stacks(resume: Resume, layout: Layout) -> bool:
    """Would this text size still show every technology the normal size shows?"""
    wanted = {t.strip().casefold() for t in resume.emphasis}
    return all(heading_tech(p.tech, wanted, _stack_room(p.name, p.year, layout))
               == heading_tech(p.tech, wanted, _stack_room(p.name, p.year, Layout()))
               and _stack_room(p.name, p.year, layout) >= min(0, _stack_room(p.name, p.year, Layout()))
               for p in resume.projects)


def render_body(resume: Resume, *, legacy_achievements: bool = False, legacy_education: bool = False) -> str:
    """`legacy_achievements` reproduces documents saved when every title ended in a colon;
    `legacy_education` those saved when a school with no details still had an empty second row."""
    known = [item for group in resume.skills for item in group.items] + [t for p in resume.projects for t in p.tech]
    pattern = _emphasis_pattern(resume.emphasis, known)
    wanted = {t.strip().casefold() for t in resume.emphasis}
    bolded: set[str] = set()
    titles = {**DEFAULT_TITLES, **{key: value for key, value in resume.section_titles.items() if value.strip()}}

    def heading(key: str) -> list[str]:
        return ["", rf"\section{{{esc(titles[key])}}}"]

    blocks: dict[str, list[str]] = {}
    if resume.summary.strip():
        blocks["summary"] = [*heading("summary"), rf"{{\small {esc(' '.join(resume.summary.split()))}}}"]

    education = [e for e in resume.education if e.institution.strip() or legacy_education]
    if education:
        out = [*heading("education"), r"\resumeSubHeadingListStart"]
        for e in education:
            out += _education(e, legacy_education)
        out.append(r"\resumeSubHeadingListEnd")
        blocks["education"] = out

    if resume.experience:
        out = [*heading("experience"), r"\resumeSubHeadingListStart"]
        for x in resume.experience:
            company = _link(x.url, esc(x.company)) if x.url else esc(x.company)
            out += [r"    \resumeSubheading",
                    f"        {{{company}}}{{{esc(x.location)}}}",
                    f"        {{{esc(x.title)}}}{{{esc(x.dates)}}}",
                    *_bullets(x.bullets, pattern, wanted, bolded)]
        out.append(r"\resumeSubHeadingListEnd")
        blocks["experience"] = out

    if resume.projects:
        out = [*heading("projects"), r"\resumeSubHeadingListStart"]
        for p in resume.projects:
            name = rf"\textbf{{{esc(p.name)}}}"
            if safe_url(p.url):
                name = rf"\textbf{{\underline{{\href{{{safe_url(p.url)}}}{{{esc(p.name)}}}}}}}"
            shown_tech = heading_tech(p.tech, wanted, _stack_room(p.name, p.year, resume.layout))
            tech = f" $|$ \\emph{{{esc(', '.join(shown_tech))}}}" if shown_tech else ""
            out += [r"    \resumeProjectHeading", f"        {{{name}{tech}}}{{{esc(p.year)}}}",
                    *_bullets(p.bullets, pattern, wanted, bolded)]
        out.append(r"\resumeSubHeadingListEnd")
        blocks["projects"] = out

    groups = [g for g in resume.skills if g.items]
    if groups:
        out = [*heading("skills"), r"\begin{itemize}[leftmargin=0.15in,itemsep=1pt,parsep=0pt]"]
        for g in groups:
            # Skills the JD asks for come first in their group and are set in bold, unless the
            # candidate chose the order of this group themselves.
            items = g.items if g.label in resume.ordered_skill_groups else sorted(
                g.items, key=lambda item: item.casefold() not in wanted)
            shown = ", ".join(rf"\textbf{{{esc(i)}}}" if i.casefold() in wanted else esc(i) for i in items)
            out.append(rf"    \item \textbf{{{esc(g.label)}:}} {shown}")
        out.append(r"\end{itemize}")
        blocks["skills"] = out

    if resume.achievements:
        out = [*heading("achievements"), r"\begin{itemize}[leftmargin=0.15in,itemsep=1pt,parsep=0pt]"]
        out += [_achievement(a, legacy_achievements) for a in resume.achievements]
        out.append(r"\end{itemize}")
        blocks["achievements"] = out

    for section in resume.extra_sections:
        if section.items:
            out = ["", rf"\section{{{esc(section.title)}}}", r"\begin{itemize}[leftmargin=0.15in,itemsep=1pt,parsep=0pt]"]
            out += [_achievement(Achievement(title=i.title, description=i.detail, date=i.date)) for i in section.items]
            out.append(r"\end{itemize}")
            blocks.setdefault(extra_key(section), out)

    # The candidate's order first, then every other section in its default place.
    order = [key for key in dict.fromkeys([*resume.section_order, *SECTION_KEYS, *blocks]) if key in blocks]
    return "\n".join([*_header(resume), *(line for key in order for line in blocks[key])])


# Typesetting only: an importer reading the .tex back skips everything between these comments.
LAYOUT_START, LAYOUT_END = "% resume-tailor layout start", "% resume-tailor layout end"
_LAYOUT_BLOCK = re.compile(rf"^{LAYOUT_START}$.*?^{LAYOUT_END}$", re.MULTILINE | re.DOTALL)


BOTTOM_MARGIN_PT = 29  # 0.4 inch


def without_layout(tex: str) -> str:
    return _LAYOUT_BLOCK.sub("", tex)


def _enlarge(layout: Layout, preamble: str) -> str:
    """Preamble lines for a larger text size and/or looser spacing, for any template."""
    lines = []
    if layout.scale > 100:
        lines.append(r"\usepackage{anyfontsize}")
        declared = re.search(r"\\documentclass\[[^\]]*\b(10|11|12)pt\b", preamble)
        base = {"11": (10.0, 10.95, 12.0, 14.4), "12": (10.95, 12.0, 14.4, 17.28)}.get(
            declared[1] if declared else "10", (9.0, 10.0, 12.0, 14.4))
        # A template that sets its own \small (the bullets) is enlarged from that size: starting
        # from LaTeX's would print "larger" bullets smaller than they were.
        if own := re.findall(r"\\renewcommand\*?\{?\\small\}?\{\\fontsize\{([\d.]+)\}", preamble):
            base = (max(base[0], float(own[-1])), *base[1:])
        for command, size in zip(("small", "normalsize", "large", "Large"), base, strict=True):
            points = size * layout.scale / 100
            lines.append(rf"\renewcommand{{\{command}}}{{\fontsize{{{points:.2f}}}{{{points * 1.2:.2f}}}\selectfont}}")
        # The stack shares one unwrappable row with the project name: it keeps its normal size, so
        # larger text never pushes a technology off the resume.
        lines += [r"\let\RTemph\emph",
                  rf"\renewcommand{{\emph}}[1]{{{{\fontsize{{{base[0]:.2f}}}{{{base[0] * 1.2:.2f}}}\selectfont\RTemph{{#1}}}}}}"]
    if layout.tall:
        # Templates often reserve far more space at the bottom than at the top, which reads as an
        # empty gap on a "full" page. Measured from the template's own geometry, never shrunk.
        lines += [r"\newdimen\RTheight",
                  rf"\RTheight=\dimexpr\paperheight-1in-\voffset-\topmargin-\headheight-\headsep-{BOTTOM_MARGIN_PT}pt\relax",
                  r"\ifdim\RTheight>\textheight\setlength{\textheight}{\RTheight}\fi"]
    if layout.spacing:
        lines += [r"\let\RTsection\section",
                  rf"\renewcommand{{\section}}[1]{{\par\vspace{{{layout.spacing}pt}}\RTsection{{#1}}}}",
                  r"\let\RTresumeItem\resumeItem",
                  rf"\renewcommand{{\resumeItem}}[1]{{\RTresumeItem{{#1}}\vspace{{{layout.spacing / 2:.1f}pt}}}}"]
    return "\n" + "\n".join([LAYOUT_START, *lines, LAYOUT_END]) + "\n" if lines else ""


_OWN_FONT = re.compile(
    r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\b(?:lmodern|X?[Cc]harter|helvet|times|mathptmx|newtx\w*|newpx\w*|palatino|"
    r"mathpazo|bookman|tg\w+|libertin\w*|source(?:sans|serif)\w*|roboto|lato|open[-]?sans|FiraSans|noto\w*|"
    r"[Cc]ormorant\w*|ebgaramond|garamondx|kpfonts|fourier|utopia|cmbright|cfr-lm|carlito|raleway|montserrat|"
    r"fontspec)\b|\\renewcommand\*?\s*\{?\\(?:rm|sf|family)default")


def _readable_fonts(preamble: str) -> str:
    """Preamble lines that make the PDF's TEXT as correct as its picture, for any template.

    LaTeX's default font has no underscore or bullet character: it draws an underscore as a line,
    so "ada_l@mail.com" looked right on paper while an applicant tracking system read
    "ada l@mail.com" and stored an address that bounces. Latin Modern is the same design with the
    complete character set. A template that picks its own font keeps it.
    """
    code = re.sub(r"(?<!\\)%.*", "", preamble)
    lines = []
    if "fontenc" not in code and "fontspec" not in code:
        lines.append(r"\usepackage[T1]{fontenc}\usepackage{lmodern}" if not _OWN_FONT.search(code)
                     else r"\usepackage[T1]{fontenc}")
    if "glyphtounicode" not in code:
        lines.append(r"\input{glyphtounicode}\pdfgentounicode=1")
    if not lines:
        return ""
    # Without the font package (or on a XeTeX engine, which is Unicode already) nothing changes.
    return "\n" + "\n".join([LAYOUT_START, r"\ifdefined\pdfgentounicode\IfFileExists{lmodern.sty}{%",
                             *lines, r"}{}\fi", LAYOUT_END]) + "\n"


def render_tex(resume: Resume, base_tex: str | None = None, *, compact: bool = False) -> str:
    """Full document: the user's preamble (or ours) + the generated body."""
    preamble = split_preamble(base_tex)
    if compact or resume.layout.compact:
        preamble = re.sub(r"(\\documentclass\[[^\]]*)\b(?:11|12)pt\b", r"\g<1>10pt", preamble)
        preamble = preamble.replace("itemsep=1pt", "itemsep=0pt")
        preamble += "\n" + r"\renewcommand{\small}{\fontsize{10}{10.5}\selectfont}" + "\n"
    preamble += _readable_fonts(preamble) + _enlarge(resume.layout, preamble)
    return (
        preamble
        + "\n\\begin{document}\n\n"
        + render_body(resume)
        + "\n\n\\end{document}\n"
    )
