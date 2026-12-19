"""Conservative detection of repeated source claims within one resume entry.

This is an editorial redundancy check, not an entailment or scope classifier. It
never combines text, changes a metric, or moves evidence between employers/projects.
The richer original remains a source fact with its original identifier/provenance.
"""

import re
import unicodedata
from typing import Protocol


class TextFact(Protocol):
    text: str


_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9+#]*|\d+(?:[.,]\d+)*", re.UNICODE)
_NUMBER = re.compile(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?(?:\+|\s*%)?")
_STOP = {
    "a", "an", "the", "and", "or", "of", "for", "to", "from", "in", "on", "at", "by",
    "with", "using", "through", "that", "which", "as", "its", "their", "our", "this",
    "into", "across", "against", "is", "are", "was", "were", "be", "been", "s",
}
_SCOPE = re.compile(
    r"\b(?:no|not|never|without|cannot|cant|dont|doesnt|didnt|havent|hasnt|hadnt|isnt|wasnt|werent|"
    r"couldnt|shouldnt|wouldnt|wont|only|partially|partly|planned|proposed|prototype|future)\b",
    re.IGNORECASE,
)
_NON_ENTITIES = {
    "built", "developed", "implemented", "created", "rewrote", "designed", "verified", "tested",
    "behaviour", "behavior", "this", "the", "all", "used", "achieved", "integrated", "enabled",
    "reduced", "improved", "delivered", "added", "migrated", "ported", "maintained", "deployed",
}


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("’", "'").replace("'", "")


def _word(value: str) -> str:
    value = value.casefold()
    if value.endswith("s") and not value.endswith("ss") and len(value) > 3:
        value = value[:-1]
    return value


def _tokens(text: str) -> list[str]:
    return [_word(match.group()) for match in _TOKEN.finditer(_plain(text))
            if match.group().casefold() not in _STOP]


def _metrics(text: str) -> tuple[tuple[str, str], ...]:
    """Protect metric values AND their adjacent unit/scale from fuzzy matching."""
    result = []
    text = _plain(text).casefold()
    for match in _NUMBER.finditer(text):
        number = match.group().replace(",", "").replace(" ", "")
        tail = text[match.end():].lstrip()
        unit = re.match(r"[a-z]+", tail)
        result.append((number, _word(unit.group()) if unit else ""))
    return tuple(sorted(result))


def _entities(text: str) -> set[str]:
    return {_word(match.group()) for match in _TOKEN.finditer(_plain(text))
            if match.group()[0].isupper() and match.group().casefold() not in _NON_ENTITIES}


def redundant_bullets(first: str, second: str) -> bool:
    """Recognize high-confidence restatements of the same action and named target.

    A changed metric, negation, named client/tool, or early target word prevents a
    fuzzy merge. Conservative misses are preferable to deleting distinct evidence.
    """
    if " ".join(_plain(first).casefold().split()) == " ".join(_plain(second).casefold().split()):
        return True
    if _SCOPE.search(_plain(first)) or _SCOPE.search(_plain(second)) or _metrics(first) != _metrics(second):
        return False
    left, right = _tokens(first), _tokens(second)
    if min(len(left), len(right)) < 8:
        return False
    # Same action and early target: shared technologies alone do not identify a project.
    if left[:5] != right[:5]:
        return False
    a, b = set(left), set(right)
    overlap = len(a & b)
    if overlap / min(len(a), len(b)) < 0.78 or overlap / len(a | b) < 0.42:
        return False
    names_a, names_b = _entities(first), _entities(second)
    # Extra details in a richer variant are allowed; conflicting client/tool names are not.
    return names_a <= names_b or names_b <= names_a


_RESTATE_STOP = _STOP | {"via", "while", "so", "each", "all", "per", "one", "it"}


def _content_words(text: str) -> set[str]:
    return {_word(token) for token in re.findall(r"[a-z0-9+#]+(?:[./-][a-z0-9+#]+)*", _plain(text).casefold())
            if token not in _RESTATE_STOP}


def restates(first: str, second: str) -> bool:
    """True when two bullets very likely describe the same piece of work in other words.

    Used when CHOOSING bullets for one resume entry (never to delete source facts): notes often
    hold several ready-made phrasings of one contribution, and a resume must not list two of
    them. Calibrated on real notes: restatements share >= 60% of the shorter bullet's content
    words (or >= 50% with Jaccard >= 0.3); distinct-but-related bullets about the same
    project ("reverse-engineered the API contracts" vs "diagnosed the gateway 500") stay below.
    """
    a, b = _content_words(first), _content_words(second)
    if not a or not b:
        return False
    shared = len(a & b)
    overlap, jaccard = shared / min(len(a), len(b)), shared / len(a | b)
    return overlap >= 0.6 or (overlap >= 0.5 and jaccard >= 0.3)


def may_repeat(first: str, second: str) -> bool:
    """True when two bullets share enough words that a reader should compare them.

    Word counts cannot settle these: two notes about one gateway fix shared 45% of their words,
    and so do some pairs about different work. The model decides (role_tailoring._same_work).
    """
    a, b = _content_words(first), _content_words(second)
    shared = len(a & b)
    return shared >= 4 and shared / min(len(a), len(b)) >= 0.3


def deduplicate_facts[FactT: TextFact](facts: list[FactT]) -> list[FactT]:
    """Keep one original per complete-link redundancy cluster, without renumbering IDs."""
    clusters: list[list[FactT]] = []
    buckets: dict[tuple, list[list[FactT]]] = {}
    for fact in facts:
        # Different early targets or quantities cannot merge. Avoid quadratic scans
        # over unrelated records in a large uploaded portfolio.
        key = (tuple(_tokens(fact.text)[:5]), _metrics(fact.text))
        candidates = buckets.setdefault(key, [])
        cluster = next((group for group in candidates
                        if all(redundant_bullets(fact.text, prior.text) for prior in group)), None)
        if cluster is None:
            cluster = [fact]
            clusters.append(cluster)
            candidates.append(cluster)
        else:
            cluster.append(fact)
    return [max(group, key=lambda fact: (len(set(_tokens(fact.text))), len(fact.text))) for group in clusters]
