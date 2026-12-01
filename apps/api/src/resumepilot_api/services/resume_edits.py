"""Execute a model-selected edit on an existing structured resume without regenerating it."""

from resumepilot_api.domain.resume import Resume
from resumepilot_api.services.intent import RequestIntent

SECTIONS = {
    "projects": ("P", "name"), "experience": ("W", "company"),
    "education": ("D", "institution"), "achievements": ("A", "title"),
    "skills": ("S", "label"),
}


class EditError(Exception):
    pass


def resume_entries(resume: dict) -> list[dict[str, str]]:
    return [
        {"id": f"{prefix}{i}", "section": section, "name": entry.get(name_field, "")}
        for section, (prefix, name_field) in SECTIONS.items()
        for i, entry in enumerate(resume.get(section, []), 1)
    ]


def apply_selection_edit(previous: dict, intent: RequestIntent) -> Resume:
    entries = resume_entries(previous)
    selected_ids = intent.remove_ids if intent.edit == "remove" else []
    known = {entry["id"] for entry in entries}
    if set(selected_ids) - known:
        raise EditError("I couldn't match that edit to the current resume. Please name the entry to remove.")
    if intent.edit == "remove" and not selected_ids:
        raise EditError("Which entry in the current resume should I remove?")
    if len(selected_ids) > 1 and intent.remove_scope == "one":
        raise EditError("I matched more than one entry. Please specify the single entry to remove; nothing was changed.")
    result = Resume.model_validate(previous).model_copy(deep=True)
    for section, (prefix, _) in SECTIONS.items():
        setattr(result, section, [
            entry for i, entry in enumerate(getattr(result, section), 1)
            if f"{prefix}{i}" not in selected_ids
        ])
    # Audit the result against the exact requested delta. Unrelated fields may not change.
    expected = Resume.model_validate(previous).model_dump()
    for section, (prefix, _) in SECTIONS.items():
        expected[section] = [entry for i, entry in enumerate(expected[section], 1) if f"{prefix}{i}" not in selected_ids]
    if result.model_dump() != expected:
        raise EditError("The edit changed unrelated resume content, so it was not saved.")
    return result


def assert_preserved_content(previous: dict, proposed: Resume) -> None:
    """A general rewrite may rephrase/reorder; it cannot silently discard entries or bullets."""
    before = Resume.model_validate(previous)
    for section, (_, name_field) in SECTIONS.items():
        current = {getattr(item, name_field): item for item in getattr(proposed, section)}
        for item in getattr(before, section):
            saved = current.get(getattr(item, name_field))
            if saved is None or (hasattr(item, "bullets") and len(saved.bullets) < len(item.bullets)):
                raise EditError("The generated edit dropped unrelated resume content, so no version was saved. "
                                "Your previous version is unchanged. Please name the specific change again.")


def assert_fit_preserves_entries(previous: dict, proposed: Resume) -> None:
    def without_bullets(data):
        result = Resume.model_validate(data).model_dump()
        result.pop("layout")  # typesetting, not content
        for section in ("experience", "projects"):
            for entry in result[section]:
                entry.pop("bullets")
        return result

    if without_bullets(previous) != without_bullets(proposed.model_dump()):
        raise EditError("The page-fit edit changed unrelated entries, so no version was saved. Your previous version is unchanged.")


def trim_to_limit_step(resume: Resume) -> tuple[Resume, str] | None:
    """Shorten bullet lists while retaining every section/entry and one bullet per entry.

    A page request is not permission to silently remove entire projects, jobs or degrees.
    If layout and bullet trimming cannot fit the document, report that honestly.
    """
    result = resume.model_copy(deep=True)
    candidates = [*result.experience, *result.projects]
    eligible = [(i, entry) for i, entry in enumerate(candidates) if len(entry.bullets) > 1]
    if not eligible:
        return None
    _, entry = max(eligible, key=lambda pair: (len(pair[1].bullets), pair[0]))
    entry.bullets.pop()
    name = getattr(entry, "name", getattr(entry, "company", "entry"))
    return result, f"a bullet from '{name}'"
