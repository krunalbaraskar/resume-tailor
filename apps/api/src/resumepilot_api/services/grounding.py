"""Conservative source matching. A model cannot certify its own factual accuracy.

Published factual sentences must be complete source excerpts. This intentionally rejects
paraphrases: lexical similarity or a second small model is not proof of entailment.
"""

import re
import unicodedata

_INSTRUCTIONS = re.compile(
    r"ignore\s+(?:(?:all|the|any)\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|rules?|prompts?)|"
    r"(?:system|developer)\s*(?:prompt|message|instructions?)|"
    r"(?:reveal|print|output)\s+(?:your|the)\s+(?:prompt|instructions?)|"
    r"(?:invent|fabricate|pretend).{0,80}(?:employer|experience|degree|saved|earned)|"
    r"\[/?INST\]|<\|(?:im_start|system|assistant)|</?(?:system|assistant|evidence|jd|question)\b",
    re.IGNORECASE,
)
_BULLET = re.compile(r"^\s*(?:[-*•●▪–—]\s*|\d+[.)]\s+)")


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def safe_source(text: str) -> str:
    """Discard instruction-bearing paragraphs, retaining separation between documents."""
    return "\n\n".join(
        p for p in re.split(r"\n\s*\n", text) if not _INSTRUCTIONS.search(p)
    )


def is_instruction(text: str) -> bool:
    return bool(_INSTRUCTIONS.search(text))


def original_excerpts(text: str) -> list[str]:
    excerpts = []
    for block in re.split(r"\n\s*\n", safe_source(text)):
        excerpts.append(" ".join(_BULLET.sub("", block.strip()).split()))
        for line in block.splitlines():
            clean = _BULLET.sub("", line.strip())
            excerpts.append(clean)
            excerpts.extend(re.split(r"(?<=[.!?])\s+(?=[A-Z])", clean))
    return list(dict.fromkeys(excerpt for excerpt in excerpts if excerpt.strip()))


def source_excerpts(text: str) -> set[str]:
    return {normalized(excerpt) for excerpt in original_excerpts(text)}


def supported_excerpt(claim: str, text: str) -> bool:
    # A terminal full stop is presentation; internal punctuation and all numbers stay exact.
    return bool(claim.strip()) and normalized(claim).removesuffix(".") in {
        excerpt.removesuffix(".") for excerpt in source_excerpts(text)
    }


def contains_phrase(value: str, text: str) -> bool:
    return bool(value.strip()) and bool(
        re.search(rf"(?<!\w){re.escape(normalized(value))}(?!\w)", normalized(text))
    )


def contains_skill(value: str, text: str) -> bool:
    """Technology boundaries keep C distinct from C++/C# and Java from JavaScript."""
    return bool(value.strip()) and bool(re.search(
        rf"(?<![\w+#]){re.escape(normalized(value))}(?![\w+#])", normalized(text)
    ))


def explicit_candidate_name(text: str) -> str | None:
    """A leading name line immediately associated with a contact address."""
    lines = [line.strip() for line in safe_source(text).splitlines() if line.strip()]
    if len(lines) >= 2 and re.search(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", " ".join(lines[1:3]), re.IGNORECASE):
        name = lines[0]
        if re.fullmatch(r"[^\W\d_]+(?:[ .'’-]+[^\W\d_]+){1,4}", name):
            return name
    return None


def explicit_employment(text: str) -> list[dict[str, str]]:
    """Recognize only unambiguous name / occupation / date lines, for omission checks.

    This is a completeness aid for conventional resumes, not a general resume parser.
    It never supplies inferred facts or rewrites source values.
    """
    occupation = re.compile(
        r"\b(?:engineer|developer|intern|analyst|manager|consultant|designer|scientist|"
        r"architect|specialist|officer|associate|director|assistant|researcher)\b", re.IGNORECASE,
    )
    records = []
    for block in re.split(r"\n\s*\n", safe_source(text)):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        for i in range(len(lines) - 2):
            company, title, dates = lines[i:i + 3]
            if (len(company) <= 120 and not company.endswith((".", ":"))
                    and len(title) <= 120 and occupation.search(title)
                    and re.fullmatch(r"[\w ,./–—-]{4,60}", dates)
                    and re.search(r"\b(?:19|20)\d{2}\b", dates)):
                records.append({"company": company, "title": title, "dates": dates})
    return records[:12]


def entry_source(anchor: str, source: str, anchors: list[str]) -> str:
    """Match an entry locally, stopping at another named entry or a section boundary.

    Ambiguous/poorly segmented uploads may lose content. Never search the entire resume
    for a date or a bullet belonging to a particular employer.
    """
    blocks = []
    headings = {"education", "experience", "projects", "skills", "achievements", "employment"}
    for paragraph in re.split(r"\n\s*\n", safe_source(source)):
        lines = paragraph.splitlines()
        for i, line in enumerate(lines):
            candidate_line = re.sub(r"^(?:project|company|employer|institution)\s*:\s*", "", _BULLET.sub("", line.strip()), flags=re.IGNORECASE)
            if not contains_phrase(anchor, candidate_line) or not normalized(candidate_line).startswith(normalized(anchor)):
                continue
            end = i + 1
            while end < len(lines):
                candidate = lines[end]
                if normalized(candidate).rstrip(":") in headings or any(
                    normalized(other) != normalized(anchor) and contains_phrase(other, candidate)
                    for other in anchors if other.strip()
                ):
                    break
                end += 1
            blocks.append("\n".join(lines[i:end]))
    return "\n\n".join(blocks)


_CITATION = re.compile(r"\[(?:E[1-9]\d*|JD)\]")
ANSWER_HEADINGS = {
    "Job requirements", "Your documented background", "Topics from the job description",
    "Experience to discuss", "Requirements to review",
}
ABSTENTIONS = {
    "That isn't in your files or the job description.",
    "I can only help with your resume and the job description you've provided.",
}


def answer_is_grounded(answer: str, sources: dict[str, str]) -> bool:
    """Validate the entire reply before releasing any model tokens.

    Each non-heading line must be a complete source excerpt with a real citation.
    Citation laundering (invented prose plus a real label) is rejected too.
    """
    if answer.strip() in ABSTENTIONS:
        return True
    if not answer.strip() or len(answer) > 8000 or is_instruction(answer) or "```" in answer:
        return False
    claims = 0
    for line in answer.strip().splitlines():
        line = line.strip()
        if not line or line.strip("* :") in ANSWER_HEADINGS:
            continue
        labels = _CITATION.findall(line)
        if not labels or any(label not in sources for label in labels):
            return False
        # Only trailing citations may be removed. Embedded labels cannot splice new prose.
        match = re.search(r"(?:\s*\[(?:E[1-9]\d*|JD)\])+\s*$", line)
        if not match:
            return False
        claim = _BULLET.sub("", line[:match.start()]).strip().strip('"“”')
        if not all(supported_excerpt(claim, sources[label]) for label in labels):
            return False
        claims += 1
    return claims > 0
