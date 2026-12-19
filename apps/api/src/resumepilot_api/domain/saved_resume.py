"""Recover our own generated LaTeX documents from before JSON snapshots were stored.

This reads the renderer's fixed macros, never executes TeX and never asks a model to
recreate facts. Unknown or lossy layouts are rejected by a rendered-body round trip.
"""

import re

from resumepilot_api.domain.latex_render import render_body
from resumepilot_api.domain.resume import Resume


class SavedResumeError(ValueError):
    pass


def group(text: str, start: int) -> tuple[str, int]:
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text) or text[start] != "{":
        raise SavedResumeError("Expected a renderer argument")
    depth, i = 1, start + 1
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text) and text[i + 1] in "{}":
            i += 2
            continue
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start + 1:i], i + 1
        i += 1
    raise SavedResumeError("Unclosed renderer argument")


def args(text: str, start: int, count: int) -> tuple[list[str], int]:
    values = []
    for _ in range(count):
        value, start = group(text, start)
        values.append(value)
    return values, start


def plain(text: str) -> str:
    out, i = [], 0
    specials = {"textbackslash": "\\", "textasciitilde": "~", "textasciicircum": "^"}
    while i < len(text):
        if text[i] == "{" :
            value, i = group(text, i)
            out.append(plain(value))
        elif text[i] == "\\":
            if i + 1 < len(text) and text[i + 1] in "&%$#_{}":
                out.append(text[i + 1])
                i += 2
                continue
            match = re.match(r"\\([A-Za-z]+)", text[i:])
            if not match:
                raise SavedResumeError("Unknown renderer escape")
            name, i = match[1], i + match.end()
            if name in specials:
                _, i = group(text, i)
                out.append(specials[name])
            elif name == "href":
                values, i = args(text, i, 2)
                out.append(plain(values[1]))
            elif name in ("textbf", "textit", "underline", "emph"):
                value, i = group(text, i)
                out.append(plain(value))
            elif name in ("Large", "scshape", "small"):
                continue
            else:
                raise SavedResumeError("Unsupported renderer command")
        else:
            out.append(text[i])
            i += 1
    return " ".join("".join(out).split())


def links(text: str) -> list[tuple[str, str]]:
    result = []
    for match in re.finditer(r"\\href\b", text):
        values, _ = args(text, match.end(), 2)
        result.append((plain(values[0]), plain(values[1])))
    return result


def from_saved_tex(tex: str) -> Resume:
    if r"\begin{document}" not in tex or r"\end{document}" not in tex:
        raise SavedResumeError("No saved document body")
    body = tex.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0].strip()
    header = re.search(r"\\begin\{center\}(.*?)\\end\{center\}", body, re.DOTALL)
    if not header:
        raise SavedResumeError("Unrecognized saved header")
    name = re.search(r"\\textbf\b", header[1])
    if not name:
        raise SavedResumeError("No saved name field")
    raw_name, _ = group(header[1], name.end())
    data = {"header": {"name": plain(raw_name)}, "education": [], "experience": [],
            "projects": [], "skills": [], "achievements": []}
    for url, label in links(header[1]):
        field = "email" if url.startswith("mailto:") else "github" if label == "GitHub" else "linkedin" if label == "LinkedIn" else None
        if field:
            data["header"][field] = url.removeprefix("mailto:")
    contacts = header[1].rsplit(r"\small", 1)[-1].strip()
    # Older renders sometimes kept a link label after its invalid URL was removed.
    # Preserve that visible label without inventing a replacement URL.
    for contact in contacts.split(" $|$ "):
        if contact.strip() in ("LinkedIn", "GitHub"):
            data["header"]["linkedin" if contact.strip() == "LinkedIn" else "github"] = contact.strip()
    first = contacts.split(" $|$ ")[0].strip()
    if first and not first.startswith(r"\href"):
        data["header"]["phone"] = plain(first)
    sections = list(re.finditer(r"\\section\b", body))
    for n, match in enumerate(sections):
        section_name, start = group(body, match.end())
        content = body[start:sections[n + 1].start() if n + 1 < len(sections) else len(body)]
        if section_name in ("Education", "Work Experience", "Projects"):
            macro = "resumeProjectHeading" if section_name == "Projects" else "resumeSubheading"
            entries = list(re.finditer(r"\\" + macro + r"\b", content))
            for j, entry in enumerate(entries):
                values, end = args(content, entry.end(), 2 if macro == "resumeProjectHeading" else 4)
                tail = content[end:entries[j + 1].start() if j + 1 < len(entries) else len(content)]
                bullets = [plain(group(tail, item.end())[0]) for item in re.finditer(r"\\resumeItem\b", tail)]
                if section_name == "Projects":
                    title, _, tech = values[0].partition(" $|$ ")
                    project_links = links(title)
                    data["projects"].append({"name": plain(title), "url": project_links[0][0] if project_links else "",
                                             "year": plain(values[1]), "tech": plain(tech).split(", ") if tech else [], "bullets": bullets})
                elif section_name == "Education":
                    data["education"].append(dict(zip(("institution", "location", "degree", "dates"), map(plain, values), strict=True)))
                else:
                    company_links = links(values[0])
                    data["experience"].append({**dict(zip(("company", "location", "title", "dates"), map(plain, values), strict=True)),
                                               "url": company_links[0][0] if company_links else "", "bullets": bullets})
        elif section_name in ("Skills", "Achievements"):
            for line in content.splitlines():
                item = re.match(r"\s*\\item\s+\\textbf\b", line)
                if not item and section_name == "Achievements" and (bare := re.match(r"\s*\\item\s+", line)):
                    # A sentence-length achievement is printed without a bold title.
                    sentence, _, date = line[bare.end():].partition(r"\hfill")
                    data["achievements"].append({"title": plain(sentence), "description": "", "date": plain(date)})
                    continue
                if not item:
                    continue
                title, end = group(line, item.end())
                if section_name == "Skills":
                    data["skills"].append({"label": plain(title).removesuffix(":"), "items": plain(line[end:]).split(", ")})
                else:
                    description, _, date = line[end:].partition(r"\hfill")
                    data["achievements"].append({"title": plain(title).removesuffix(":"), "description": plain(description), "date": plain(date)})
        else:
            raise SavedResumeError("Unsupported saved section")
    result = Resume.model_validate(data)
    # Reconstruct exactly the visible saved body. Never quietly accept a partial parse.
    compact = lambda value: re.sub(r"\s+|(?<=leftmargin=0\.15in),itemsep=\dpt(?:,parsep=0pt)?", "", value)
    renders = {compact(render_body(result, legacy_achievements=old_titles, legacy_education=old_schools))
               for old_titles in (False, True) for old_schools in (False, True)}
    if compact(body) not in renders:
        raise SavedResumeError("Saved content could not be recovered losslessly")
    return result


def output_resume(output) -> Resume:
    return Resume.model_validate(output.resume) if output.resume else from_saved_tex(output.tex)
