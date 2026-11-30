"""Read an uploaded LaTeX resume as visual rows, without running TeX.

The resume importer understands a rendered layout: section headings, entry header rows with
a dates column, bullet rows. A .tex file states that layout through macros the author defined
in the preamble (`\\resumeSubheading{Company}{Location}{Title}{Dates}` expands to a two-row
tabular). This module expands the file's own simple macro definitions and writes the result
as the same row format the PDF path produces, so one entry parser serves both:

- `\\\\` ends a row; `&` and `\\hfill` separate columns; `\\item` starts a bullet row unless
  its list sets `label={}`; `\\section{...}` is a heading row.
- Links are collected: the header's (before the first section) and every labelled link.
- Nothing is executed and nothing is read from disk: `\\input`/`\\include` are reported as
  problems, never followed. Expansion depth and output size are bounded, so a recursive or
  exploding macro can't hang an upload.
"""

import re
import unicodedata
from dataclasses import dataclass, field

COLUMN = "\x1f"
MAX_DEPTH = 24  # real resume templates nest macros 3-6 deep
MAX_OUTPUT = 300_000
MAX_WORK = 2_000_000  # characters of macro bodies expanded, in total
MAX_INPUT = 400_000

_COMMENT = re.compile(r"(?<!\\)%.*")
_DEFINE = re.compile(
    r"\\(?:re|provide)?newcommand\*?\s*(?:\{\s*\\([A-Za-z@]+)\s*\}|\\([A-Za-z@]+))\s*"
    r"(?:\[\s*(\d)\s*\])?\s*(?:\[([^\]]*)\])?\s*")
_DEF = re.compile(r"\\[egx]?def\s*\\([A-Za-z@]+)\s*((?:#\d)*)\s*")
_CONTROL = re.compile(r"\\([A-Za-z@]+\*?|.)", re.DOTALL)
_PARAGRAPH = re.compile(r"\n[ \t]*\n\s*")
_DIMENSION = re.compile(r"\s*=?\s*-?[\d.]+\s*(?:pt|em|ex|in|cm|mm|bp|sp|pc|dd|cc|mu)\b(?:\s*(?:plus|minus)\s*-?[\d.]+\s*[a-z]{2})*")

_LISTS = {"itemize", "enumerate", "description", "compactitem", "compactenum", "tightitemize", "tightlist"}
_HEADINGS = {"section", "subsection", "subsubsection", "chapter", "part", "paragraph"}
_TEXT_WRAPPERS = {
    "textbf", "textit", "emph", "underline", "uline", "textsc", "texttt", "textrm", "textsf", "textmd",
    "textup", "textnormal", "textsl", "mbox", "hbox", "fbox", "text", "mathbf", "mathrm", "mathit",
    "mathsf", "mathtt", "textsuperscript", "textsubscript", "footnote", "uppercase", "MakeUppercase",
    "lowercase", "MakeLowercase", "centerline", "boldmath", "ensuremath",
}
# Commands whose first N braced arguments are not text (colours, lengths, file names).
_SKIP_ARGS = {
    "vspace": 1, "hspace": 1, "color": 1, "pagestyle": 1, "thispagestyle": 1, "label": 1, "ref": 1,
    "phantom": 1, "hphantom": 1, "vphantom": 1, "fontsize": 2, "setlength": 2, "addtolength": 2,
    "setcounter": 2, "extracolsep": 1, "linespread": 1, "usepackage": 1, "RequirePackage": 1,
    "documentclass": 1, "titleformat": 1, "titlespacing": 1, "hypersetup": 1, "urlstyle": 1,
    "setlist": 1, "pdfstringdefDisableCommands": 1, "faIcon": 1, "fontfamily": 1, "geometry": 1,
    "definecolor": 3, "colorlet": 2, "newlength": 1, "settowidth": 2, "renewenvironment": 3,
    "newenvironment": 3, "setstretch": 1, "cline": 1, "arrayrulecolor": 1, "rowcolor": 1,
    "columncolor": 1, "cellcolor": 1, "addvspace": 1, "enlargethispage": 1,
}
# The first argument is skipped, the next is text: \textcolor{blue}{Text}.
_SKIP_THEN_TEXT = {"textcolor": 1, "colorbox": 1, "raisebox": 1, "parbox": 1, "foreignlanguage": 1}
_FILES = {"input", "include", "InputIfFileExists", "includeonly", "subfile", "import"}
_BREAKS = {"newline", "par", "linebreak", "hrule", "hrulefill", "titlerule", "bigskip", "medskip",
           "smallskip", "vfill", "clearpage", "newpage", "pagebreak", "cr", "tabularnewline", "midrule",
           "toprule", "bottomrule", "hline"}
_COLUMNS = {"hfill", "hfil", "hss", "dotfill"}
_SYMBOLS = {
    "textasciitilde": "~", "textbar": "|", "textbullet": "•", "bullet": "•", "textendash": "–",
    "textemdash": "—", "ldots": "…", "dots": "…", "textellipsis": "…", "LaTeX": "LaTeX", "TeX": "TeX",
    "textperiodcentered": "·", "cdot": "·", "cdotp": "·", "times": "×", "rightarrow": "→", "to": "→",
    "longrightarrow": "→", "Rightarrow": "⇒", "leftarrow": "←", "approx": "≈", "sim": "~",
    "textasciicircum": "^", "textbackslash": "\\", "textdollar": "$", "pounds": "£", "euro": "€",
    "texteuro": "€", "textdegree": "°", "degree": "°", "pm": "±", "geq": "≥", "ge": "≥", "leq": "≤",
    "le": "≤", "neq": "≠", "textregistered": "®", "texttrademark": "™", "copyright": "©",
    "textcopyright": "©", "S": "§", "vert": "|", "mid": "|", "lvert": "|", "rvert": "|",
    "checkmark": "✓", "infty": "∞", "textless": "<", "textgreater": ">", "textquotedbl": '"',
    "textquoteleft": "'", "textquoteright": "'", "textquotedblleft": '"', "textquotedblright": '"',
    "quad": " ", "qquad": " ", "enspace": " ", "thinspace": " ", "space": " ", "nobreakspace": " ",
    "i": "i", "j": "j", "o": "ø", "O": "Ø", "ss": "ß", "ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ",
    "aa": "å", "AA": "Å", "l": "ł", "L": "Ł", "textunderscore": "_", "textampersand": "&",
    "slash": "/", "textslash": "/", "alpha": "α", "beta": "β", "mu": "µ", "lambda": "λ",
}
_ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303", "=": "\u0304",
            ".": "\u0307", "c": "\u0327", "v": "\u030c", "u": "\u0306", "H": "\u030b", "k": "\u0328",
            "r": "\u030a", "b": "\u0331", "d": "\u0323"}


@dataclass
class Macro:
    nargs: int
    default: str | None
    body: str


@dataclass
class TexLayout:
    lines: list[str]
    header_links: list[str] = field(default_factory=list)
    labelled_links: list[tuple[str, str]] = field(default_factory=list)  # (visible text, url)
    problems: list[str] = field(default_factory=list)


class _Budget(Exception):
    pass


def _skip_space(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def _group(text: str, i: int) -> tuple[str, int] | None:
    """The braced group starting at text[i] (after spaces), or None."""
    i = _skip_space(text, i)
    if i >= len(text) or text[i] != "{":
        return None
    depth, j = 1, i + 1
    while j < len(text):
        if text[j] == "\\":
            j += 2
            continue
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0:
            return text[i + 1:j], j + 1
        j += 1
    return text[i + 1:], len(text)  # unclosed: take the rest rather than fail


def _optional(text: str, i: int) -> tuple[str | None, int]:
    """[optional] argument with nested braces, or (None, i)."""
    j = _skip_space(text, i)
    if j >= len(text) or text[j] != "[":
        return None, i
    depth, k = 0, j + 1
    while k < len(text):
        if text[k] == "\\":
            k += 2
            continue
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
        elif text[k] == "]" and depth <= 0:
            return text[j + 1:k], k + 1
        k += 1
    return None, i


def _argument(text: str, i: int) -> tuple[str, int]:
    """One macro argument: a braced group, a control sequence, or a single character."""
    braced = _group(text, i)
    if braced is not None:
        return braced
    i = _skip_space(text, i)
    if i >= len(text):
        return "", i
    if text[i] == "\\":
        match = _CONTROL.match(text, i)
        return match.group(), match.end()
    return text[i], i + 1


def _definitions(tex: str) -> dict[str, Macro]:
    macros: dict[str, Macro] = {}
    for match in _DEFINE.finditer(tex):
        body = _group(tex, match.end())
        if body is not None:
            name = match[1] or match[2]
            macros[name] = Macro(int(match[3] or 0), match[4], body[0])
    for match in _DEF.finditer(tex):
        body = _group(tex, match.end())
        if body is not None:
            macros.setdefault(match[1], Macro(len(match[2]) // 2, None, body[0]))
    return macros


class _Reader:
    def __init__(self, macros: dict[str, Macro]):
        self.macros = macros
        self.out: list[str] = []
        self.size = 0
        self.work = 0
        self.lists: list[bool] = []  # per open list: does \item show a marker?
        self.in_header = True
        self.layout = TexLayout([])
        self.unknown: set[str] = set()

    def emit(self, value: str) -> None:
        self.size += len(value)
        if self.size > MAX_OUTPUT:
            raise _Budget
        self.out.append(value)

    def capture(self, text: str, depth: int) -> str:
        saved, self.out = self.out, []
        try:
            self.run(text, depth + 1)
            return "".join(self.out)
        finally:
            self.out = saved

    def run(self, text: str, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise _Budget
        i, n = 0, len(text)
        while i < n:
            ch = text[i]
            if ch == "\\":
                i = self.command(text, i, depth)
            elif ch == "{":
                content, i = _group(text, i) or ("", i + 1)
                self.run(content, depth + 1)
            elif ch in "}$":
                i += 1
            elif ch == "&":
                self.emit(COLUMN)
                i += 1
            elif ch == "~":
                self.emit(" ")
                i += 1
            elif text.startswith("---", i):
                self.emit("—")
                i += 3
            elif text.startswith("--", i):
                self.emit("–")
                i += 2
            elif text.startswith(("``", "''"), i):
                self.emit('"')
                i += 2
            elif ch == "\n":
                paragraph = _PARAGRAPH.match(text, i)
                self.emit("\n" if paragraph else " ")
                i = paragraph.end() if paragraph else i + 1
            else:
                self.emit(ch)
                i += 1

    def command(self, text: str, i: int, depth: int) -> int:
        match = _CONTROL.match(text, i)
        if not match:
            return i + 1
        name, i = match[1], match.end()
        if name == "\\":
            if i < len(text) and text[i] == "*":
                i += 1
            _, i = _optional(text, i)
            self.emit("\n")
            return i
        if not (name[0].isalpha() or name[0] == "@"):
            return self.symbol(name, text, i, depth)
        if name[0] != "@":
            # TeX skips the spaces after a control word.
            while i < len(text) and text[i] in " \t":
                i += 1
        base = name.rstrip("*")
        if base in self.macros and base not in _HEADINGS | {"item", "begin", "end", "href", "url"}:
            return self.expand(base, text, i, depth)
        if base in _HEADINGS:
            _, i = _optional(text, i)
            title, i = _argument(text, i)
            self.in_header = False
            self.emit("\n")
            self.run(title, depth + 1)
            self.emit("\n")
            return i
        if base == "item":
            label, i = _optional(text, i)
            marker = self.lists[-1] if self.lists else True
            if label is not None:
                marker = bool(self.capture(label, depth).strip())
            self.emit("\n• " if marker else "\n")
            return i
        if base == "begin":
            return self.begin(text, i)
        if base == "end":
            env, i = _argument(text, i)
            if env.strip().rstrip("*") in _LISTS and self.lists:
                self.lists.pop()
            self.emit("\n")
            return i
        if base == "href":
            url, i = _argument(text, i)
            label, i = _argument(text, i)
            visible = self.capture(label, depth)
            self.link(url.strip(), visible)
            self.emit(visible)
            return i
        if base in ("url", "nolinkurl"):
            url, i = _argument(text, i)
            self.link(url.strip(), url.strip())
            self.emit(url.strip())
            return i
        if base in _TEXT_WRAPPERS:
            return i
        if base in _SKIP_THEN_TEXT:
            for _ in range(_SKIP_THEN_TEXT[base]):
                _, i = _optional(text, i)
                _, i = _argument(text, i)
            while True:  # \raisebox{1pt}[h][d]{text}
                value, i = _optional(text, i)
                if value is None:
                    return i
        if base in _FILES:
            target, i = _argument(text, i)
            self.layout.problems.append(f"\\{base}{{{target.strip()[:80]}}} was not read")
            return i
        if base in ("newcommand", "renewcommand", "providecommand", "def", "edef", "gdef", "xdef"):
            return self.skip_definition(base, text, i)
        if base in _SKIP_ARGS:
            _, i = _optional(text, i)
            for _ in range(_SKIP_ARGS[base]):
                _, i = _argument(text, i)
            return i
        if base in ("includegraphics", "rule", "makebox", "framebox"):
            _, i = _optional(text, i)
            _, i = _optional(text, i)
            if base in ("includegraphics", "rule"):
                for _ in range(1 if base == "includegraphics" else 2):
                    _, i = _argument(text, i)
            return i
        if base in ("vskip", "hskip", "kern"):
            dimension = _DIMENSION.match(text, i)
            return dimension.end() if dimension else i
        if base in _BREAKS:
            if base == "titlerule":
                _, i = _optional(text, i)
            self.emit("\n")
            return i
        if base in _COLUMNS:
            self.emit(COLUMN)
            return i
        if base in _SYMBOLS:
            self.emit(_SYMBOLS[base])
            return i
        if base in _ACCENTS:
            return self.accent(base, text, i, depth)
        # Size/style switches (\small, \scshape, \centering ...) and unknown commands: no text.
        # An unknown command's braced arguments are read as text by the caller.
        self.unknown.add(base)
        return i

    def symbol(self, name: str, text: str, i: int, depth: int) -> int:
        if name in "&%$#_{}":
            self.emit(name)
        elif name in " ,;:!>\n\t":
            self.emit(" ")
        elif name in _ACCENTS:
            return self.accent(name, text, i, depth)
        elif name in "-/@)([]":
            pass
        else:
            self.emit(name)
        return i

    def accent(self, name: str, text: str, i: int, depth: int) -> int:
        target, i = _argument(text, i)
        letters = self.capture(target, depth)
        if letters:
            self.emit(unicodedata.normalize("NFC", letters[0] + _ACCENTS[name] + letters[1:]))
        return i

    def expand(self, name: str, text: str, i: int, depth: int) -> int:
        macro = self.macros[name]
        args: list[str] = []
        count = macro.nargs
        if macro.default is not None and count:
            value, i = _optional(text, i)
            args.append(macro.default if value is None else value)
            count -= 1
        for _ in range(count):
            value, i = _argument(text, i)
            args.append(value)
        # Depth alone doesn't bound a branching recursive macro (`\x` -> `\x\x`, found by fuzzing):
        # every expansion is charged against a total work budget.
        self.work += 1 + len(macro.body) + sum(map(len, args))
        if self.work > MAX_WORK:
            raise _Budget
        # Braces keep an argument a separate token: `\small#3` must not become `\smallText`.
        body = re.sub(r"#(\d)", lambda m: "{" + args[int(m[1]) - 1] + "}" if 0 < int(m[1]) <= len(args) else "",
                      macro.body)
        self.run(body, depth + 1)
        return i

    def begin(self, text: str, i: int) -> int:
        env, i = _argument(text, i)
        env = env.strip()
        plain = env.rstrip("*")
        if plain in _LISTS:
            options, i = _optional(text, i)
            hidden = bool(options and re.search(r"label\s*=\s*(?:\{\s*\}|(?=,|$))", options))
            self.lists.append(not hidden)
        elif plain in ("tabular", "longtable", "array"):
            if env == "tabular*":
                _, i = _argument(text, i)
            _, i = _optional(text, i)
            _, i = _argument(text, i)
        elif plain in ("tabularx", "tabulary"):
            _, i = _argument(text, i)
            _, i = _optional(text, i)
            _, i = _argument(text, i)
        elif plain == "minipage":
            for _ in range(3):
                value, i = _optional(text, i)
                if value is None:
                    break
            _, i = _argument(text, i)
        elif plain in ("multicols", "wrapfigure"):
            _, i = _optional(text, i)
            _, i = _argument(text, i)
        elif plain == "adjustwidth":
            _, i = _argument(text, i)
            _, i = _argument(text, i)
        elif env in self.macros:  # unlikely, but a user environment name must not be read as text
            pass
        self.emit("\n")
        return i

    def skip_definition(self, base: str, text: str, i: int) -> int:
        if base.endswith("def"):
            match = re.compile(r"\s*\\[A-Za-z@]+\s*(?:#\d)*").match(text, i)
            i = match.end() if match else i
        else:
            _, i = _argument(text, i)
            for _ in range(2):
                _, i = _optional(text, i)
        _, i = _argument(text, i)
        return i

    def link(self, url: str, visible: str) -> None:
        if not url:
            return
        if self.in_header:
            self.layout.header_links.append(url)
        label = " ".join(visible.replace(COLUMN, " ").split())
        if label:
            self.layout.labelled_links.append((label, url))


def tex_layout(tex: str) -> TexLayout | None:
    """Rows of the rendered document body, or None when there is no document body."""
    if len(tex) > MAX_INPUT or r"\begin{document}" not in tex:
        return None
    source = "\n".join(_COMMENT.sub("", line) for line in tex.splitlines())
    preamble, _, body = source.partition(r"\begin{document}")
    body = body.split(r"\end{document}", 1)[0]
    reader = _Reader(_definitions(preamble + "\n" + body))
    try:
        reader.run(body, 0)
    except _Budget:
        reader.layout.problems.append("the document expands beyond the supported size")
    except RecursionError:
        reader.layout.problems.append("the document nests too deeply")
    return _finish(reader)


def _finish(reader: _Reader) -> TexLayout:
    rows = []
    for raw in "".join(reader.out).split("\n"):
        row = re.sub(r"[ \t\u00a0]+", " ", raw)
        row = re.sub(rf"\s*{COLUMN}[\s{COLUMN}]*", "   ", row).strip()
        if row.startswith("•"):
            row = "• " + row[1:].strip()
        if row and row != "•":
            rows.append(row)
    reader.layout.lines = rows
    return reader.layout
