"""Saved-draft eligibility, separate from truth verification of individual source claims."""

from resumepilot_api.domain.resume import Resume


def incomplete_reason(resume: Resume) -> str | None:
    narrative = any(any(bullet.strip() for bullet in entry.bullets) for entry in [*resume.experience, *resume.projects])
    education = any(entry.institution.strip() for entry in resume.education)
    achievements = any(entry.title.strip() for entry in resume.achievements)
    if narrative or education or achievements:
        return None
    return "This saved draft has no experience or project details, education, or achievements. Restore a complete saved version before editing it."
