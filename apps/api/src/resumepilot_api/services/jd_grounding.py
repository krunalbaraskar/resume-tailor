"""Is a question about the job description itself?

Answers must come from the user's own material: their files AND the job description they
saved. A question like "is C++ needed?" is about the job, so it is grounded in the job
description even though none of the user's files mention it.
"""

import re

# Words that mark a question as being about the job / posting.
_JOB_WORDS = re.compile(
    r"\b(?:job|jd|role|position|posting|vacancy|company|employer|requirements?|requires?|required|"
    r"qualifications?|responsibilit\w+|salary|pay|stipend|location|remote|hybrid|on-?site|"
    r"apply|applying|application|benefits?|perks?|preferred|mandatory|must[- ]have|nice[- ]to[- ]have|"
    r"tech\s+stack|team|duration|deadline)\b",
    re.IGNORECASE,
)

# Everyday words that say nothing about the topic of a question.
_COMMON = {
    "is", "are", "was", "be", "am", "do", "does", "did", "the", "a", "an", "and", "or", "of", "to",
    "in", "on", "at", "for", "with", "this", "that", "it", "its", "i", "my", "me", "we", "you",
    "your", "what", "which", "who", "how", "why", "when", "where", "need", "needed", "needs",
    "have", "has", "can", "should", "would", "could", "will", "any", "there", "about", "tell",
    "give", "show", "also", "really", "much", "many", "than", "then", "so", "if", "not", "no", "yes",
}
_TERM = re.compile(r"[a-z0-9][a-z0-9+#.]*", re.IGNORECASE)
SHORT_QUESTION_WORDS = 25


def _terms(text: str) -> list[str]:
    out = []
    for raw in _TERM.findall(text.lower()):
        term = raw.rstrip(".")
        if term in _COMMON:
            continue
        if len(term) >= 2 or "+" in term or "#" in term:  # keep "c++" and "c#", drop stray letters
            out.append(term)
    return out


def jd_grounds_question(question: str, jd: str | None) -> bool:
    """True when the saved job description can answer (or at least be asked about) this question."""
    if not jd or not jd.strip():
        return False
    if _JOB_WORDS.search(question):
        return True
    if len(question.split()) > SHORT_QUESTION_WORDS:
        return False  # a long message's words prove nothing
    jd_text = jd.lower()
    for term in _terms(question):
        if re.search(rf"(?<![a-z0-9+#]){re.escape(term)}(?![a-z0-9+#])", jd_text):
            return True
    return False
