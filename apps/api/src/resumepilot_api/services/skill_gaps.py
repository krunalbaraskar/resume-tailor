"""Grounded JD-to-background comparison, separate from extractive question answering."""

import json
import logging
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from resumepilot_api.agent import prompts
from resumepilot_api.services.gap_source_proofs import ground_assessment
from resumepilot_api.services.grounding import (
    contains_phrase,
    contains_skill,
    normalized,
    original_excerpts,
    safe_source,
)
from resumepilot_api.services.role_tailoring import _job_statements

BACKEND_FRAMEWORKS = {"flask", "fastapi", "django", "express", "rails"}


class GapError(Exception):
    """A comparison could not be verified; never substitute an unrelated abstention."""


@dataclass(frozen=True)
class GapFact:
    id: str
    text: str
    source: str
    kind: str = "fact"


class GapAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    requirement_id: str
    status: Literal["documented", "partial", "not_documented"]
    evidence_ids: list[str] = Field(default_factory=list, max_length=3)
    category: Literal["core", "preferred", "development"] = "core"
    missing_terms: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(default_factory=list, max_length=4)


class GapComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    assessments: list[GapAssessment]


class RequirementReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    programming_language: str | None = None
    sql_databases: str | None = None
    backend_framework: str | None = None
    monitoring_alerting: str | None = None
    additional_quotes: list[str] = Field(default_factory=list, max_length=4)


class AlternativeEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["documented", "partial", "not_documented"]
    evidence_ids: list[str] = Field(default_factory=list, max_length=2)
    missing_terms: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(default_factory=list, max_length=4)


@dataclass
class GapResult:
    answer: str
    sources: list[dict]
    assessments: list[GapAssessment]
    model_calls: int


def validate_comparison(comparison, requirements, facts):
    ids = [row.requirement_id for row in comparison.assessments]
    if len(ids) != len(set(ids)) or set(ids) != set(requirements):
        raise GapError("Compare every supplied JD requirement exactly once.")
    for row in comparison.assessments:
        if len(row.evidence_ids) != len(set(row.evidence_ids)) or set(row.evidence_ids) - set(facts):
            raise GapError("A comparison cited unknown or duplicate candidate evidence.")
        if row.status == "not_documented" and row.evidence_ids:
            raise GapError("An evidence-free requirement cannot cite candidate evidence.")
        if row.status != "not_documented" and not row.evidence_ids:
            raise GapError("Documented and partial matches require actual candidate evidence.")
        if row.status == "documented" and row.missing_terms:
            raise GapError("A fully documented requirement cannot also have missing terms.")
        if any(not contains_phrase(term, requirements[row.requirement_id]) for term in row.missing_terms):
            raise GapError("Review topics must be exact terms from this JD requirement.")


def render_comparison(comparison, requirements, facts, source_labels):
    groups = [
        ("Not documented in the reviewed files", [row for row in comparison.assessments if row.status == "not_documented" and row.category != "development"]),
        ("Partial evidence", [row for row in comparison.assessments if row.status == "partial" and row.category != "development"]),
        ("Preparation topics", [row for row in comparison.assessments if row.category == "development" and row.status != "documented"]),
        ("Documented matches", [row for row in comparison.assessments if row.status == "documented"]),
    ]
    lines = []
    for title, rows in groups:
        if not rows:
            continue
        lines.append(f"**{title}**")
        for row in rows:
            lines.append(f"- {requirements[row.requirement_id]} [JD]")
            for key in row.evidence_ids[:2]:
                fact = facts[key]
                lines.append(f"  Evidence: {fact.text} [{source_labels[fact.source]}]")
            if row.status == "not_documented":
                lines.append("  Positive evidence is not documented in the reviewed files.")
            elif row.missing_terms:
                lines.append("  Still not documented: " + "; ".join(row.missing_terms) + ".")
            elif row.status == "partial":
                lines.append("  The evidence covers part of this requirement; the rest needs supporting examples.")
        lines.append("")
    lines.append("Not documented means the reviewed files do not show it; it does not mean you lack the skill. Learning topics are not assumed to require prior expertise.")
    return "\n".join(lines).strip()


def _requirements(jd):
    result = {}
    # Resume skill review concerns specific responsibilities/qualifications, not
    # generic role introductions that would otherwise crowd out concrete tool gaps.
    lines, summary = [], False
    for line in safe_source(jd).splitlines():
        heading = normalized(line).strip("#: ").replace("’", "").replace("'", "")
        if heading in {"role summary", "role overview"}:
            summary = True
            continue
        if heading in {"what youll do", "what you will do", "responsibilities", "key responsibilities", "requirements", "qualifications", "what youll bring", "basic qualifications"}:
            summary = False
        if not summary:
            lines.append(line)
    statements = _job_statements("\n".join(lines))
    for key, text in statements.items():
        text = re.sub(r"^[●•*-]\s*", "", text).strip()
        previous = next(reversed(result), None)
        if (previous and not result[previous].endswith((".", "!", "?", ":"))
                and not re.match(r"^[●•*-]", statements[key])
                and len(result[previous]) + len(text) < 700
                and contains_phrase(result[previous] + " " + text, jd)):
            result[previous] += " " + text
        elif text:
            result[key] = text
    if not result or len(result) > 48:
        raise GapError("I couldn't isolate a manageable set of JD requirements for a reliable comparison. Use a focused job description and try again.")
    return result


def _facts(inventory):
    facts = {}
    known = set()

    def add(text, source, kind):
        if not text.strip() or normalized(text) in known:
            return
        key = f"F{len(facts) + 1}"
        facts[key] = GapFact(key, text, source, kind)
        known.add(normalized(text))

    for entry in inventory.entries:
        if entry.section == "projects" and entry.data.tech:
            # Keep the explicit project/technology association. A global Python
            # label alone loses the source's evidence of hands-on project usage.
            add("Project: " + entry.data.name + "; Technologies: " + ", ".join(entry.data.tech),
                entry.source_ids[0] if entry.source_ids else entry.bullets[0].source, "projects")
        for fact in entry.bullets:
            add(fact.text, fact.source, entry.section)
    for i, group in enumerate(inventory.skills, 1):
        for j, value in enumerate(group.items, 1):
            kind = "coursework" if "coursework" in group.label.casefold() else "skill"
            add(value, inventory.skill_sources.get(f"S{i}.I{j}", "base_resume"), kind)
    base_source = next((doc.source_id for doc in inventory.documents if doc.kind == "base"), "base_resume")
    for education in inventory.education:
        add("; ".join(value for value in (education.institution, education.degree, education.dates) if value), base_source, "education")
    for i, achievement in enumerate(inventory.achievements, 1):
        add("; ".join(value for value in (achievement.title, achievement.description) if value),
            inventory.achievement_sources.get(f"A{i}", base_source), "achievement")
    covered = {fact.source for fact in facts.values()}
    partial_coverage = False
    # Legacy plain notes may not have structured entry headings. Review their source
    # excerpts too; vendor-only and unimplemented plans cannot establish proficiency.
    for document in inventory.documents:
        if document.source_id in covered:
            continue
        if re.search(r"(?im)^#+\s*(?:vendor|future|environment)|not candidate experience|did not (?:configure|use)|not implemented", document.text):
            continue
        excerpts = [text for text in original_excerpts(document.text) if 10 <= len(text) <= 1000]
        for text in excerpts[:60]:
            add(text, document.source_id, "context")
        partial_coverage = partial_coverage or document.kind == "base" or len(excerpts) > 60
    return facts, partial_coverage


def _focus(requirement, facts):
    ignored = {"the", "and", "with", "for", "from", "that", "this", "your", "will", "you", "our", "work", "such", "some", "have", "their", "using"}
    def tokens(text):
        words = [word.removesuffix("s") for word in re.findall(r"[a-z0-9+#]+", text.casefold()) if word not in ignored]
        return {word[:-3] if word.endswith("ing") and len(word) > 6 else word for word in words}
    wanted = tokens(requirement)
    eligible = [fact for fact in facts.values() if _relevant_skill(fact, requirement)]
    ranked = sorted(eligible, key=lambda fact: -(len(wanted & tokens(fact.text)) / max(1, len(tokens(fact.text))) ** 0.4))
    return [fact for fact in ranked[:2] if wanted & tokens(fact.text)]


def _relevant_skill(fact, requirement):
    if fact.kind != "skill":
        return True
    name = fact.text.split(" (")[0].strip()
    if normalized(name) in BACKEND_FRAMEWORKS and _allows_framework_alternative(requirement):
        return True
    aliases = [name, "Postgres"] if normalized(name) == "postgresql" else [name]
    # A library called scikit-learn cannot prove 'learn/read existing code'. A skill
    # label only supports an explicitly named technology; work facts support behavior.
    return any(contains_skill(alias, requirement) for alias in aliases)


def _allows_framework_alternative(requirement):
    return bool(re.search(r"\bor\s+(?:a\s+)?(?:similar|equivalent)\b", requirement, re.IGNORECASE)
                and re.search(r"\b(?:backend|web)\s+framework\b", requirement, re.IGNORECASE))


def _source_category(requirement):
    if re.search(r"(?<![\w-])(?:learn\s|shadow\s|exposure to\s|familiarity with\s|as you grow\b)", requirement, re.IGNORECASE):
        return "development"
    if re.search(r"\b(?:preferred|nice to have|bonus|advantage)\b", requirement, re.IGNORECASE):
        return "preferred"
    return "core"


def _alternative_proof(requirement, facts):
    """Verify a literal named-skill alternative without changing request scope.

    A declared Python skill satisfies Python OR Java. Multi-part/years/grade claims
    remain model assessments; a technology mention cannot establish those qualifications.
    """
    lower = normalized(requirement)
    if not re.search(r"\bor\b|at least one", lower) or re.search(r"\d|\byears?\b", lower):
        return []
    outside = re.sub(r"\([^)]*\)", "", lower)
    database = "sql" in outside and "database" in outside
    remaining = re.sub(r"(?:databases?\s+and\s+sql|sql\s+and\s+(?:relational\s+)?databases?)", "", outside)
    if " and " in (remaining if database else outside):
        return []
    alternatives = next((part for part in re.findall(r"\(([^()]*)\)", requirement) if re.search(r"\bor\b", part, re.IGNORECASE)), requirement)
    if re.search(r"\band\b", alternatives, re.IGNORECASE):
        return []
    # This shortcut certifies only a simple named-skill familiarity claim. A bare
    # Python label cannot establish secure API design, distributed systems, or
    # production observability merely because their clause also says Python OR Java.
    # Richer clauses remain semantic model assessments, without a forced upgrade.
    names = ("PostgreSQL", "Postgres", "MySQL", "SQLite", "MariaDB", "Oracle", "SQL Server") if database else (
        "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "C", "Go", "Rust", "Ruby", "Swift", "Kotlin", "Scala", "PHP", "R", "SQL",
    )
    residual = lower
    for name in sorted(names, key=len, reverse=True):
        residual = re.sub(r"(?<![\w+#])" + re.escape(normalized(name)) + r"(?![\w+#])", " ", residual)
    allowed = {"basic", "working", "proficiency", "familiarity", "knowledge", "in", "with", "of", "at", "least", "one", "or", "such", "as", "e", "g", "preferably", "preferred"}
    allowed |= {"relational", "database", "databases", "sql", "and"} if database else {"programming", "skill", "skills", "language", "languages", "backend"}
    if set(re.findall(r"[\w+#]+", residual)) - allowed:
        return []
    found = []
    for fact in facts.values():
        if fact.kind != "skill" or normalized(fact.text) not in {normalized(name) for name in names}:
            continue
        aliases = [fact.text]
        if normalized(fact.text) == "postgresql":
            aliases.append("Postgres")
        if any(contains_skill(alias, alternatives) for alias in aliases):
            found.append(fact.id)
    if database:
        sql = next((fact.id for fact in facts.values() if fact.kind == "skill" and normalized(fact.text) == "sql"), None)
        if not sql:
            return []
        if found:
            found.append(sql)
    return list(dict.fromkeys(found))[:3]


async def _select_requirements(llm, requirements, question):
    if len(requirements) <= 8:
        return requirements
    original_keys = {f"J{index}": key for index, key in enumerate(requirements, 1)}
    payload = {"question": question, "requirements": [{"id": local, "quote": requirements[key]} for local, key in original_keys.items()]}
    slots = ("programming_language", "sql_databases", "backend_framework", "monitoring_alerting")
    properties = {slot: {"anyOf": [{"type": "string"}, {"type": "null"}]} for slot in slots}
    properties["additional_quotes"] = {"type": "array", "maxItems": 4, "items": {"type": "string"}}
    schema = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    extra = {"json_mode": True} if getattr(llm, "supports_json", False) else {}
    if getattr(llm, "supports_json_schema", False):
        extra["json_schema"] = schema
    for attempt in range(2):
        reply = await llm.complete(system=prompts.SKILL_GAP_REQUIREMENTS_SYSTEM,
                                   messages=[{"role": "user", "content": json.dumps(payload)}],
                                   max_tokens=1100, effort="low", **extra)
        try:
            selection = RequirementReview.model_validate_json(reply)
            values = [*[getattr(selection, slot) for slot in slots], *selection.additional_quotes]
            selected = []
            for value in values:
                if value is None:
                    continue
                # Both wire IDs and complete original quotes preserve exact source
                # ownership; short invented labels and unknown IDs are rejected.
                key = value if value in original_keys else next((local for local, original in original_keys.items()
                            if normalized(value) == normalized(requirements[original])), None)
                if key is None:
                    raise GapError("Select an actual supplied local ID or its complete source quote.")
                if key not in selected:
                    selected.append(key)
            if not selected:
                raise GapError("Select at least one supplied technical requirement.")
            return {original_keys[key]: requirements[original_keys[key]] for key in selected}
        except (ValidationError, GapError) as exc:
            if attempt:
                raise GapError("The model couldn't identify the job's key skill requirements.") from exc
            payload["correction"] = "Every non-null slot must be an actual supplied local ID or its complete original source quote. Do not invent IDs or quote text."


async def _similar_alternative(llm, requirement, facts):
    fact_keys = {key: f"F{index}" for index, key in enumerate(facts, 1)}
    original_facts = {local: key for key, local in fact_keys.items()}
    schema = AlternativeEvidence.model_json_schema()
    schema["properties"]["evidence_ids"]["items"]["enum"] = list(original_facts)
    order = ("evidence_ids", "missing_terms", "status")
    schema["properties"] = {key: schema["properties"][key] for key in order}
    schema["required"] = list(order)
    extra = {"json_mode": True} if getattr(llm, "supports_json", False) else {}
    if getattr(llm, "supports_json_schema", False):
        extra["json_schema"] = schema
    reply = await llm.complete(system=prompts.SKILL_GAP_ALTERNATIVE_SYSTEM,
                               messages=[{"role": "user", "content": json.dumps({"requirement": requirement,
                                   "facts": [{"id": fact_keys[key], "text": fact.text} for key, fact in facts.items()]}, ensure_ascii=False)}],
                               max_tokens=160, effort="low", **extra)
    try:
        proof = AlternativeEvidence.model_validate_json(reply)
        if set(proof.evidence_ids) - set(original_facts):
            raise GapError("Alternative evidence cited an unknown local evidence ID.")
        proof.evidence_ids = [original_facts[key] for key in proof.evidence_ids]
        validate_comparison(GapComparison(assessments=[GapAssessment(
            requirement_id="J1", status=proof.status, evidence_ids=proof.evidence_ids, missing_terms=proof.missing_terms,
        )]), {"J1": requirement}, facts)
        return proof
    except (ValidationError, GapError):
        return None


async def _compare(llm, requirements, facts, *, audit=True, focus_map=None):
    # Small models handled the same evidence differently with sparse global IDs,
    # repeated focus quotes, and source metadata. Give each bounded decision a simple
    # local catalogue, then map verified references back to the original source IDs.
    fact_keys = {key: f"F{index}" for index, key in enumerate(facts, 1)}
    original_facts = {local: key for key, local in fact_keys.items()}
    requirement_keys = {key: f"J{index}" for index, key in enumerate(requirements, 1)}
    original_requirements = {local: key for key, local in requirement_keys.items()}
    payload = {"facts": [{"id": fact_keys[key], "text": fact.text} for key, fact in facts.items()],
               "requirements": [{"id": requirement_keys[key], "quote": text} for key, text in requirements.items()]}
    focus = {key: ([facts[identifier] for identifier in (focus_map or {}).get(key, []) if identifier in facts][:4]
                   or _focus(text, facts)) for key, text in requirements.items()}
    schema = GapComparison.model_json_schema()
    schema["properties"]["assessments"].update({"minItems": len(requirements), "maxItems": len(requirements)})
    fields = schema["$defs"]["GapAssessment"]["properties"]
    fields["requirement_id"]["enum"] = list(original_requirements)
    fields["evidence_ids"]["items"]["enum"] = list(original_facts)
    # Ask for source support and unsupported facets before the verdict. In live
    # 3B probes, predicting status first incorrectly upgraded two unit-test facts
    # to integration testing and unrelated awards to monitoring experience.
    order = ("requirement_id", "evidence_ids", "missing_terms", "status", "category")
    schema["$defs"]["GapAssessment"]["properties"] = {key: fields[key] for key in order}
    schema["$defs"]["GapAssessment"]["required"] = list(order)
    extra = {"json_mode": True} if getattr(llm, "supports_json", False) else {}
    if getattr(llm, "supports_json_schema", False):
        extra["json_schema"] = schema
    for attempt in range(2):
        # Preserve ordinary JSON spacing: live 3B probes lost compound requirement
        # distinctions with compact JSON despite identical prompt and schema.
        text = json.dumps(payload, ensure_ascii=False)
        budget = getattr(llm, "input_char_budget", None)
        if budget and len(text) + len(prompts.SKILL_GAP_SYSTEM) + 250 > budget:
            raise GapError("This comparison exceeds the selected model's context window. No skill gaps were inferred from incomplete evidence.")
        reply = await llm.complete(system=prompts.SKILL_GAP_SYSTEM, messages=[{"role": "user", "content": text}],
                                   max_tokens=1200, effort="low", **extra)
        try:
            comparison = GapComparison.model_validate_json(reply)
            for row in comparison.assessments:
                if row.requirement_id not in original_requirements or set(row.evidence_ids) - set(original_facts):
                    raise GapError("A comparison cited an unknown local requirement or evidence ID.")
                row.requirement_id = original_requirements[row.requirement_id]
                row.evidence_ids = [original_facts[key] for key in row.evidence_ids]
            # An optional topic label must not introduce invented wording or make an
            # otherwise valid comparison fail. Drop labels that aren't source phrases.
            for row in comparison.assessments:
                if row.requirement_id in requirements:
                    row.missing_terms = [term for term in row.missing_terms if contains_phrase(term, requirements[row.requirement_id])]
                    row.category = _source_category(requirements[row.requirement_id])
                    row.evidence_ids = [key for key in row.evidence_ids if key not in facts or _relevant_skill(facts[key], requirements[row.requirement_id])]
                    if row.status == "not_documented" and all(key in facts for key in row.evidence_ids):
                        # Rejected support is not a citation. Small models sometimes
                        # return inspected IDs alongside an explicit negative verdict.
                        row.evidence_ids = []
                    if row.status != "not_documented" and not row.evidence_ids:
                        row.status = "not_documented"
                    if row.status == "documented" and row.missing_terms:
                        row.status = "partial"
            validate_comparison(comparison, requirements, facts)
            for row in comparison.assessments:
                proof = _alternative_proof(requirements[row.requirement_id], facts)
                if proof:
                    related = [identifier for identifier in row.evidence_ids
                               if any(contains_skill(facts[key].text, facts[identifier].text) for key in proof)]
                    row.status, row.evidence_ids, row.missing_terms = "documented", list(dict.fromkeys([*related[:1], *proof]))[:3], []
                elif audit and row.status != "not_documented" and len(facts) > 3:
                    # Re-evaluate proposed support in isolation. A real source ID is
                    # necessary but cannot turn an unrelated award into code-review
                    # experience. The small proof set removes full-catalogue distraction.
                    subset = {identifier: facts[identifier] for identifier in row.evidence_ids}
                    checked = await _compare(llm, {row.requirement_id: requirements[row.requirement_id]}, subset, audit=False)
                    replacement = checked.assessments[0]
                    row.status, row.evidence_ids, row.category, row.missing_terms = replacement.status, replacement.evidence_ids, replacement.category, replacement.missing_terms
                if audit and row.status != "documented" and re.search(r"\bor\s+(?:a\s+)?(?:similar|equivalent)\b", requirements[row.requirement_id], re.IGNORECASE):
                    subset = {fact.id: fact for fact in focus[row.requirement_id]}
                    if subset:
                        alternative = await _similar_alternative(llm, requirements[row.requirement_id], subset)
                        if alternative and (alternative.status == "documented" or (alternative.status == "partial" and row.status == "not_documented")):
                            row.status, row.evidence_ids, row.missing_terms = alternative.status, alternative.evidence_ids, alternative.missing_terms
            return comparison
        except (ValidationError, GapError) as exc:
            logging.getLogger("uvicorn.error").warning("gap_comparison_invalid requirements=%s error=%s", list(requirements),
                                                       [(row["loc"], row["type"]) for row in exc.errors(include_input=False)] if isinstance(exc, ValidationError) else str(exc))
            if attempt:
                raise GapError("The model couldn't verify a skill comparison. No unsupported gap analysis was published.") from exc
            payload["correction"] = str(exc)[:250]
    raise AssertionError("unreachable")


async def compare_requirements(llm, inventory, jd, question, *, embedder=None):
    all_requirements = _requirements(jd)
    requirements = await _select_requirements(llm, all_requirements, question)
    facts, partial_coverage = _facts(inventory)
    if not facts:
        raise GapError("Your files do not contain enough readable candidate evidence for a reliable skill comparison.")
    focus_map = {}
    if embedder is not None:
        identifiers = list(facts)
        keys = list(requirements)
        vectors = await embedder.embed_many([facts[key].text for key in identifiers] + [requirements[key] for key in keys])
        for index, key in enumerate(keys):
            query = vectors[len(identifiers) + index]
            eligible = [position for position, identifier in enumerate(identifiers) if _relevant_skill(facts[identifier], requirements[key])]
            ranked = sorted(eligible, key=lambda position: -sum(a * b for a, b in zip(query, vectors[position], strict=True)))
            focus_map[key] = [identifiers[position] for position in ranked[:4]]
    budget = getattr(llm, "input_char_budget", None) or 45_000
    pairs = list(requirements.items())
    requirement_batches = [dict([pair]) for pair in pairs]
    # All facts are reviewed, even if a large source inventory needs multiple calls.
    requirement_room = max(len(json.dumps({"requirements": [{"id": key, "quote": text} for key, text in group.items()],
                                            "facts": []}, ensure_ascii=False)) for group in requirement_batches)
    fact_room = budget - len(prompts.SKILL_GAP_SYSTEM) - requirement_room - 850 - 2 * max(len(fact.text) for fact in facts.values())
    if fact_room < 1500:
        raise GapError("The selected model has too little context for a reliable comparison.")
    fact_batches, batch, used = [], {}, 0
    for key, fact in facts.items():
        size = len(json.dumps({"id": fact.id, "text": fact.text, "source": "S999", "kind": fact.kind}, ensure_ascii=False)) + 5
        # Context capacity is not reasoning capacity. A 3B model offered the whole
        # catalogue began marking almost everything partial and citing unrelated facts.
        # Review every fact in small groups instead of inferring absence from top-k hits.
        if batch and (used + size > fact_room or len(batch) >= 12):
            fact_batches.append(batch)
            batch, used = {}, 0
        batch[key] = fact
        used += size
    if batch:
        fact_batches.append(batch)
    if len(fact_batches) * len(requirement_batches) > 96:
        raise GapError("There is too much material for one reliable comparison. Ask about a narrower set of job requirements.")
    rows, calls = [], 0
    for group in requirement_batches:
        key = next(iter(group))
        proof = _alternative_proof(group[key], facts)
        if proof:
            # A literal OR match can span source groups (e.g. SQL and PostgreSQL).
            # Prove it against the complete catalogue rather than requiring both
            # declarations to happen to occupy one model batch.
            related = [fact.id for fact in facts.values() if fact.kind in {"experience", "projects"}
                       and any(contains_skill(facts[identifier].text, fact.text) for identifier in proof)]
            related.sort(key=lambda identifier: facts[identifier].text.startswith("Project:"))
            evidence_ids = list(dict.fromkeys([*related[:1], *proof]))[:3]
            rows.append(GapAssessment(requirement_id=key, status="documented", evidence_ids=evidence_ids,
                                      category=_source_category(group[key])))
            continue
        known = ground_assessment(GapAssessment(requirement_id=key, status="not_documented",
                                  category=_source_category(group[key])), group[key], facts)
        if known.status == "documented":
            rows.append(known)
            continue
        candidates = {key: [] for key in group}
        for fact_batch in fact_batches:
            result = await _compare(llm, group, fact_batch, focus_map=focus_map)
            calls += 1
            for row in result.assessments:
                candidates[row.requirement_id].append(row)
        for key, matches in candidates.items():
            positive = [row for row in matches if row.status != "not_documented"]
            if len(fact_batches) == 1:
                rows.append(matches[0])
            else:
                framework_ids = [fact.id for fact in facts.values()
                                 if any(contains_skill(name, fact.text) for name in BACKEND_FRAMEWORKS)] if _allows_framework_alternative(group[key]) else []
                relevant = list(dict.fromkeys([*framework_ids,
                    *[fact.id for fact in _focus(group[key], facts)],
                    *focus_map.get(key, []),
                    *[fact_id for row in positive for fact_id in row.evidence_ids]]))[:8]
                if not relevant:
                    rows.append(matches[0])
                    continue
                selected = {fact_id: facts[fact_id] for fact_id in relevant}
                # Reconcile separated facets even when individual groups were all
                # negative. Git and testing, or SQL and database evidence, can live
                # in different groups. Every fact was inspected before this focused
                # final proof; a top-k miss never establishes absence by itself.
                merged = await _compare(llm, {key: group[key]}, selected, audit=False)
                calls += 1
                if framework_ids:
                    # Verify permitted framework equivalents against the actual
                    # framework evidence, rather than retaining a noisy OIC/API hit.
                    framework_facts = {identifier: facts[identifier] for identifier in framework_ids[:2]}
                    equivalent = await _similar_alternative(llm, group[key], framework_facts)
                    calls += 1
                    if equivalent and equivalent.status != "not_documented":
                        merged.assessments = [GapAssessment(requirement_id=key, status=equivalent.status,
                            evidence_ids=equivalent.evidence_ids, missing_terms=equivalent.missing_terms,
                            category=_source_category(group[key]))]
                rows.extend(merged.assessments)
    comparison = GapComparison(assessments=[ground_assessment(row, requirements[row.requirement_id], facts) for row in rows])
    validate_comparison(comparison, requirements, facts)
    labels, sources = {}, []
    for document in inventory.documents:
        if document.source_id in labels:
            continue
        label = f"E{len(labels) + 1}"
        labels[document.source_id] = label
        sources.append({"label": label, "filename": document.filename, "section": "Reviewed source", "page": None})
    for fact in facts.values():
        if fact.source not in labels:
            label = f"E{len(labels) + 1}"
            labels[fact.source] = label
            sources.append({"label": label, "filename": "Uploaded background", "section": None, "page": None})
    answer = render_comparison(comparison, requirements, facts, labels)
    if len(requirements) < len(all_requirements):
        answer = f"Reviewed {len(requirements)} of {len(all_requirements)} JD requirements.\n\n" + answer
    if partial_coverage:
        answer += "\nSome source content could only be reviewed as text; these findings are limited to the evidence that could be read."
    return GapResult(answer, sources, rows, calls)
