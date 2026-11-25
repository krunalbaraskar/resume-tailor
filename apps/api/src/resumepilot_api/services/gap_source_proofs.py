"""Small source proofs that correct an assessment without generating candidate claims.

These checks run after semantic comparison. They never classify request scope or
certify advanced competence from a technology label. Every added citation points
to an unchanged, positive source fact supplied by the caller.
"""

import re

from resumepilot_api.services.grounding import (
    contains_skill,
    is_instruction,
    normalized,
)

_COURSE_CODE = re.compile(r"\(\s*[a-z]{1,8}[- ]?\d{2,5}[a-z]?\s*\)", re.IGNORECASE)
_NON_POSITIVE = re.compile(
    r"^\s*(?:(?:the\s+)?(?:vendor|third[- ]party|documentation|example|tutorial)|planned|future)\b|"
    r"\b(?:did not|have not|has not|never|without|not implemented|not candidate experience)\b|"
    r"\b(?:plan(?:s|ned|ning)? to|will (?:add|write|run|implement|use|learn|study|build)|future work|todo)\b|"
    r"\b(?:no|missing|absent|unwritten)\s+(?:(?:unit|integration|software|automated|end[- ]to[- ]end)\s+)?(?:tests?|testing)\b|"
    r"\btests?\s+(?:(?:are|were|is|was)\s+)?(?:missing|absent|unwritten)\b|"
    r"\b(?:not|never)\s+(?:used|studied|learned|familiar|worked|written|wrote|run|ran)\b|"
    r"\bno\s+(?:\w+\s+){0,3}(?:experience|proficiency|familiarity|knowledge)\b|"
    r"\b(?:didn['’]t|haven['’]t|hasn['’]t|not yet)\b",
    re.IGNORECASE,
)
_CS_FACETS = (
    re.compile(r"\bdata\s+structures?\b", re.IGNORECASE),
    re.compile(r"\balgorithms?\b", re.IGNORECASE),
    re.compile(r"\bobject[- ]oriented\s+programming\b|\bOOP\b", re.IGNORECASE),
)
_TEST_PRACTICE = re.compile(
    r"\b(?:wrote|written|added|implemented|created|ran|executed|passed|maintained|automated|built|developed)\b"
    r"[^.!?]{0,120}\b(?:(?:unit|integration|end[- ]to[- ]end|e2e|contract|continuous|regression|software|automated)"
    r"\s+(?:tests?|testing)|test\s+suite)\b",
    re.IGNORECASE,
)


def _words(text):
    return {word.removesuffix("s") for word in re.findall(r"[a-z0-9+#]+", normalized(text)) if word not in {"and", "the", "in", "of"}}


def _positive(fact):
    return not is_instruction(fact.text) and not _NON_POSITIVE.search(fact.text)


def _name(fact):
    return _COURSE_CODE.sub("", fact.text).split(" (")[0].strip()


def _mentions(name, fact):
    if not contains_skill(name, fact.text):
        return False
    # React Native alone does not establish the web React alternative.
    return normalized(name) != "react" or bool(re.search(r"\bReact\b(?!\s+Native\b)", fact.text, re.IGNORECASE))


def _refs(name, facts):
    return [key for key, fact in facts.items() if _mentions(name, fact)]


def _add_refs(row, refs):
    row.evidence_ids = list(dict.fromkeys([*refs, *row.evidence_ids]))[:3]


def _declared_support(row, requirement, facts):
    proofs, names = [], []
    wanted = _words(requirement)
    for key, fact in facts.items():
        name = _name(fact)
        if ((fact.kind == "skill" and contains_skill(name, requirement))
                or (fact.kind == "coursework" and _words(name) and _words(name) <= wanted)):
            proofs.append(key)
            names.append(name)
    if proofs:
        if row.status == "not_documented":
            row.status = "partial"
        _add_refs(row, proofs)
        row.missing_terms = [term for term in row.missing_terms if normalized(term) not in {normalized(name) for name in names}]


def _coursework_facets(row, requirement, facts):
    facets = [match.group() for pattern in _CS_FACETS if (match := pattern.search(requirement))]
    if len(facets) < 2:
        return
    residual = requirement
    for pattern in _CS_FACETS:
        residual = pattern.sub("", residual)
    if _words(residual) - {"strong", "grounding", "basic", "knowledge", "understanding", "fundamental", "computer", "science", "cs", "core", "solid", "good"}:
        return
    supported, missing = [], []
    for facet in facets:
        tokens = _words(facet)
        refs = [key for key, fact in facts.items() if tokens <= _words(_COURSE_CODE.sub("", fact.text))
                or (normalized(facet) in {"object-oriented programming", "object oriented programming"} and contains_skill("OOP", fact.text))]
        if refs:
            supported.extend(refs)
        else:
            missing.append(facet)
    if supported:
        if row.status == "not_documented" or missing:
            row.status = "partial"
        _add_refs(row, supported)
        row.missing_terms = missing


def _basic_testing(row, requirement, facts):
    lower = normalized(requirement)
    if not re.search(r"\b(?:basic|familiarity)\b", lower) or not re.search(r"\b(?:software\s+)?testing\b", lower):
        return
    # This is a whole-qualification proof only for a bounded familiarity clause.
    # Extra capabilities, years, production claims or unit AND integration remain
    # semantic assessments; a basic test example cannot certify those clauses.
    allowed = {"basic", "familiarity", "knowledge", "understanding", "with", "of", "in", "git", "and", "software", "testing", "practice"}
    if _words(lower) - allowed:
        return
    git = _refs("Git", facts) if contains_skill("Git", requirement) else []
    testing = [key for key, fact in facts.items() if fact.kind not in {"skill", "coursework", "education", "achievement"}
               and _TEST_PRACTICE.search(fact.text)]
    if testing and (git or not contains_skill("Git", requirement)):
        row.status = "documented"
        row.evidence_ids = list(dict.fromkeys([*git[:1], *testing[:2]]))[:3]
        row.missing_terms = []


def _frontend_alternatives(row, requirement, facts):
    if not re.search(r"\bReact\s+or\s+Angular\b", requirement, re.IGNORECASE):
        return
    framework = _refs("React", facts) or _refs("Angular", facts)
    if not framework:
        return
    if row.status == "not_documented":
        row.status = "partial"
    _add_refs(row, framework[:1])
    kept = []
    for term in row.missing_terms:
        # Only remove the disproven framework facet, retaining mixed labels that
        # also name other unsupported technologies.
        framework_words = {"react", "angular", "or", "framework", "exposure", "to", "a", "such", "as", "frontend", "web"}
        if re.search(r"\b(?:React|Angular)\b", term, re.IGNORECASE) and not (_words(term) - framework_words):
            continue
        kept.append(term)
    # HTML and CSS are separate conjunctive requirements here, not inferred gaps
    # from an optional list such as 'one of HTML, CSS and JavaScript'.
    required = re.search(r"\bHTML\s*,\s*CSS\s+and\b|\bHTML\s+and\s+CSS\b", requirement, re.IGNORECASE)
    if required and not re.search(r"\b(?:one|any)\s+of\b|\bsuch as\s+HTML\b", requirement[:required.end()], re.IGNORECASE):
        for name in ("HTML", "CSS"):
            if not _refs(name, facts):
                term = re.search(rf"\b{name}\b", requirement, re.IGNORECASE).group()
                if normalized(term) not in {normalized(value) for value in kept}:
                    kept.append(term)
    row.missing_terms = kept[:4]
    if row.missing_terms:
        row.status = "partial"


def ground_assessment(row, requirement, facts):
    """Correct source-disproved absence claims in-place and return the assessment.

    ``row`` and the fact values use the caller's typed objects; no dependency on
    the comparison service is needed, so source validation stays cycle-free.
    """
    positive = {key: fact for key, fact in facts.items() if _positive(fact)}
    _declared_support(row, requirement, positive)
    _coursework_facets(row, requirement, positive)
    _basic_testing(row, requirement, positive)
    _frontend_alternatives(row, requirement, positive)
    return row
