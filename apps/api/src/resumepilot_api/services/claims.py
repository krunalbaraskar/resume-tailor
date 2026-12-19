"""Deterministic checks for model-written sentences. A model cannot certify its own facts.

Every generated sentence in the app (a chat answer point, a reworded resume bullet, an
extracted project bullet) names the source it came from. This module checks the sentence
against that source, without calling another model:

- numbers:   every number in the sentence must appear in the source ("35%" can't become "40%")
- entities:  every technology, product, acronym or proper noun must appear in the source
             (a reworded bullet can't add "Kubernetes"; an answer can't credit you with "AWS")
- support:   for factual sentences, most content words must come from the source
- inflation: ownership verbs ("led", "architected") can't appear unless the source has them
- negation:  "not", "no", "without" in the source can't silently disappear

These are intentionally lexical. They don't prove a sentence is true; they prove it doesn't
introduce specifics the cited source doesn't contain, which is what hallucination in this
product looks like. Every rejected sentence is logged with the reason, so the eval suite can
measure false rejections as well as caught fabrications.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache


def _words(block: str) -> frozenset[str]:
    return frozenset(block.split())


# Technologies that are ordinary lowercase words in a resume, so shape alone won't catch them.
# Ambiguous English words ("go", "rest", "express", "spring", "excel") are deliberately absent:
# they are caught by shape (Go, REST) or as part of a longer term ("spring boot").
TECH_TERMS = _words("""
python java javascript typescript golang rust kotlin scala php perl haskell elixir erlang
matlab julia dart bash powershell sql nosql graphql grpc html css sass tailwind
postgresql postgres mysql sqlite mariadb mongodb redis cassandra dynamodb elasticsearch
opensearch neo4j kafka rabbitmq celery spark pyspark hadoop hive airflow dagster prefect dbt
bigquery snowflake redshift databricks docker kubernetes k8s helm terraform ansible aws gcp
azure s3 ec2 cloudflare vercel heroku netlify react angular vue svelte next.js nextjs nuxt
node node.js nodejs express.js django flask fastapi rails laravel
pytorch tensorflow keras jax scikit-learn sklearn xgboost lightgbm catboost pandas numpy
scipy polars matplotlib langchain langgraph llamaindex openai huggingface transformers bert
gpt llm llms rag faiss pinecone weaviate qdrant milvus pgvector chromadb jenkins gitlab
circleci git github linux nginx prometheus grafana datadog sentry kibana splunk tableau
looker figma jira selenium playwright cypress jest pytest junit mocha vitest xamarin flutter
android ios swiftui oracle salesforce sap presto trino flink dask mlflow kubeflow sagemaker
bedrock gemini claude llama mistral ollama vllm onnx cuda opencv yolo websocket websockets
microservices serverless firebase supabase prisma sqlalchemy alembic pydantic redux webpack
vite storybook
""")
# Multi-word technologies, matched as phrases.
TECH_PHRASES = ("spring boot", "react native", "power bi", "github actions", "google cloud",
                "vertex ai", "ruby on rails", "sql server", "hugging face", "scikit learn")

# Capitalized words that are not claims (sentence furniture, pronouns, months, titles).
_NOT_ENTITIES = _words("""
i you your yours we our they the a an this that these those it its he she my me and or but
if then for to in on at by with from as of is are was were be been being have has had do
does did can could should would will may might must not no yes also however overall
january february march april may june july august september october november december
jan feb mar apr jun jul aug sep sept oct nov dec monday tuesday wednesday thursday friday
jd cv pdf e1 e2 e3 e4 e5 e6 e7 e8 e9 resume emphasize highlight mention prepare discuss
be ready expect consider focus describe explain show talk use frame lead start
""")

_STOP = _words("""
a an the and or but if then so of to in on at by for with from into onto over under about as
is are was were be been being have has had do does did can could should would will may might
must this that these those it its their there here which who whom whose what when where why
how all any both each few more most other some such only own same than too very just also
using used use via per across within without your you yours our we they them he she his her
not no nor ever never don doesn didn isn aren wasn weren
""")
# Words that describe the sources rather than assert a fact ("your files mention ...").
# Stemmed forms (see _stem): "projects" -> "project", "listed" -> "list".
_META = _words("""
file document upload source mention show list include contain describe state say
note requir require need want expect ask role job posting description candidate evidence based cited section
project skill under profile tool language experience background
""")
_GENERIC_VERBS = _words("have built build use work worked made make done know")

_INFLATION = _words("""
led lead leading spearheaded spearheading architected architecting owned owning headed
directed managed managing mentored mentoring pioneered founded supervised oversaw
""")
# Words that widen the scope of a claim. A rewrite may not add them: "unit tests" must not
# become "unit and integration tests", "an API" must not become "a scalable production API".
_SCOPE = _words("""
integration end-to-end e2e scalable scalability production distributed real-time realtime
enterprise large-scale high-availability microservices automated automation cloud-native
multi-tenant fault-tolerant secure security optimized performant robust
""")
_NEGATION = re.compile(r"\b(?:not|no|never|without|none|neither|nor|n't)\b|n't\b", re.IGNORECASE)
_ABOUT_FILES = re.compile(
    r"\byour (?:files|resume|documents|uploads|background|experience|skills)\b|"
    r"\byou (?:have not|haven't|don't|do not|never)\b", re.IGNORECASE)
_ADDRESSED_BY_JOB = re.compile(
    r"\b(?:requires?|wants?|expects?|asks?|needs?)\s+you\b|"
    r"\byou(?:'ll|'d|\s+will|\s+would|\s+must|\s+need|\s+should|\s+are\s+expected|\s+are\s+required)\b",
    re.IGNORECASE)
# Wording that talks ABOUT a skill without claiming it ("rather than C++", "C++ is missing").
_CONTRAST = re.compile(r"\b(?:rather than|instead of|lacks?|lacking|missing|absent|gap|not yet)\b",
                       re.IGNORECASE)
# No letter lookbehind: PDF extraction glues words to numbers ("serving500+"), and the number
# must still be found there. Identifiers like "S3" yield "3" on both sides, which is harmless.
_NUMBER = re.compile(r"(?<![\d.,])\d+(?:[.,]\d+)*(?:\s?%)?")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-/']*[A-Za-z0-9+#]|[A-Za-z0-9]")
_CITATION = re.compile(r"\[(?:E\d+|JD)\]")
_SENTENCE_START = re.compile(r"(?:^|[.!?:;]\s+|\n\s*|[-•*]\s+|\(\s*|\"\s*)$")


def fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("’", "'").split())


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text).strip()


def numbers(text: str) -> set[str]:
    """'1,200' and '1200' are the same number; '35%' and '35 %' too."""
    return {m.group(0).replace(",", "").replace(" ", "") for m in _NUMBER.finditer(text)}


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9+#]*", fold(strip_citations(text)))
    return {_stem(w) for w in words if len(w) >= 3 and w not in _STOP}


@lru_cache(maxsize=4096)
def _term_pattern(term: str) -> re.Pattern[str]:
    # Word boundaries that respect C/C++/C# and Java/JavaScript, plus an optional plural.
    return re.compile(rf"(?<![\w+#]){re.escape(fold(term))}(?:e?s)?(?![\w+#])")


def present(term: str, text: str) -> bool:
    return bool(_term_pattern(term).search(fold(text)))


def entities(text: str) -> set[str]:
    """Specific names a sentence asserts: technologies, products, acronyms, proper nouns."""
    text = strip_citations(text)
    found: set[str] = set()
    folded = fold(text)
    for phrase in TECH_PHRASES:
        if _term_pattern(phrase).search(folded):
            found.add(phrase)
    for match in _TOKEN.finditer(text):
        token = match.group(0).rstrip(".'")
        low = token.casefold()
        if not token or low in _NOT_ENTITIES or not any(c.isalpha() for c in token):
            continue  # "500+" is a number (checked separately), not a name
        core = token[:-1] if token.endswith("s") and token[:-1].isupper() else token  # APIs -> API
        shaped = (
            any(c.isupper() for c in core[1:])            # FastAPI, GitHub, iOS, AWS, SQL
            or (any(c.isdigit() for c in core) and any(c.isalpha() for c in core))  # S3, GPT-4
            or any(c in core for c in "+#")               # C++, C#
            or ("." in core.strip(".") and core[0].isalpha())  # Node.js
        )
        sentence_start = bool(_SENTENCE_START.search(text[: match.start()]))
        proper = core[:1].isupper() and not sentence_start and core.isalpha() and len(core) > 2
        if shaped or proper or low in TECH_TERMS:
            found.add(core)
    return found


def unsupported_entities(text: str, support: str, allowed: str = "") -> list[str]:
    pool = support + "\n" + allowed
    return sorted(e for e in entities(text) if not present(e, pool))


def known_technology(name: str) -> bool:
    low = fold(name)
    return low in TECH_TERMS or low in TECH_PHRASES


def added_technologies(original: str, rewritten: str) -> set[str]:
    """Technologies a rewrite names that its source bullet does not."""
    return {fold(e) for e in entities(rewritten) if known_technology(e) and not present(e, original)}


_NUMBER_WORDS = {word: str(value) for value, word in enumerate(
    ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"], 1)}


def dropped_specifics(original: str, rewritten: str) -> list[str]:
    """Technologies and numbers of the source bullet that a rewrite lost. "Built a web app" says
    nothing false about "Built a React and Flask web app", and is a much weaker line."""
    lost = [e for e in entities(original) if known_technology(e) and not present(e, rewritten)]
    kept = numbers(rewritten) | {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", fold(rewritten)) if w in _NUMBER_WORDS}
    return sorted([*lost, *(n for n in numbers(original) if n not in kept)])


def changed_figures(original: str, rewritten: str) -> list[str]:
    """Measurements in brackets that a rewrite took apart. "An unseen country (France: 0.947 vs
    0.986)" became "an unseen country in France": every word was sourced, the meaning wasn't."""
    return [group for group in re.findall(r"\(([^()]*(?:\d\.\d|%)[^()]*)\)", original)
            if fold(group) not in fold(rewritten)]


def invented_means(original: str, rewritten: str) -> list[str]:
    """Separate achievements a rewrite joined as cause and effect. "Reverse-engineered the API
    contracts. Isolated a gateway 500 by proxy bisection." became "Resolved a gateway 500 by
    reverse-engineering the API contracts": every word is sourced, and it isn't what happened."""
    sentences = [s for s in re.split(r"(?<=[.;])\s+", fold(original)) if s]
    if len(sentences) < 2:
        return []
    found = []
    for sentence in sentences:
        verb = re.match(r"[a-z][a-z-]*ed\b", sentence)
        if not verb:
            continue
        doing = verb.group(0)[:-2] + "ing"
        means = re.compile(rf"\b(?:by|via|through)\s+(?:[a-z]+ly\s+)?{re.escape(doing)}\b")
        if means.search(fold(rewritten)) and not means.search(fold(original)):
            found.append(doing)
    return found


def widened_words(text: str, support: str) -> list[str]:
    """Scope words ("scalable", "production") the support never uses."""
    have = set(re.findall(r"[a-z-]+", fold(support)))
    return sorted({w for w in re.findall(r"[a-z-]+", fold(text)) if w in _SCOPE} - have)


def inflated_words(text: str, support: str) -> list[str]:
    """Ownership words ("led", "architected") the support never uses."""
    have = set(re.findall(r"[a-z]+", fold(support)))
    return sorted({w for w in re.findall(r"[a-z]+", fold(text)) if w in _INFLATION} - have)


def unsupported_numbers(text: str, support: str) -> list[str]:
    return sorted(numbers(strip_citations(text)) - numbers(support))


def support_ratio(text: str, support: str) -> float:
    words = {w for w in content_words(text) if w not in _META}
    if not words:
        return 1.0
    return len(words & content_words(support)) / len(words)


@dataclass
class Verdict:
    ok: bool
    reasons: list[str] = field(default_factory=list)


def check_answer_point(
    text: str, kind: str, cited: list[str], sources: dict[str, str], question: str,
) -> Verdict:
    """A chat answer point: real citations; numbers/entities from the cited sources.

    Names the user typed in their own question may appear in a NEGATIVE statement
    ("Your files don't mention C++") but never in a positive claim about the candidate.
    """
    reasons: list[str] = []
    if not cited or any(c not in sources for c in cited):
        return Verdict(False, ["missing or unknown citation"])
    support = "\n".join(sources[c] for c in cited)
    allowed = question if (_NEGATION.search(text) or _CONTRAST.search(text)) else ""
    if bad := unsupported_numbers(text, support + "\n" + allowed):
        reasons.append(f"numbers not in cited sources: {bad}")
    if bad := unsupported_entities(text, support, allowed):
        reasons.append(f"names not in cited sources: {bad}")
    # Word overlap is meaningless for a statement of absence ("no file mentions Docker"); its
    # names and numbers are still checked above.
    if kind == "fact" and not allowed and not _NEGATION.search(text) and support_ratio(text, support) < 0.5:
        reasons.append("most words are not in the cited sources")
    # A claim of ABSENCE about the candidate's files is checkable against all of them: "your
    # files don't mention C++" is false if any uploaded file does. Checked per clause, so
    # "your files list C++, but the JD does not ask for it" is not mistaken for one.
    candidate_text = "\n".join(v for k, v in sources.items() if k != "JD")
    for clause in re.split(r"[;,]|\bbut\b|\bwhile\b|\bwhereas\b", text):
        if _NEGATION.search(clause) and _ABOUT_FILES.search(clause):
            contradicted = sorted(e for e in entities(clause) if present(e, question) and present(e, candidate_text))
            if contradicted:
                reasons.append(f"says your files lack {contradicted}, but they mention it")
    # A "Yes" must be established by what it cites: most of the question's key terms have to
    # appear there. "Yes" to "LLM agent with tool calling?" citing "a LangGraph app" is not.
    if re.match(r"\s*yes\b", text, re.IGNORECASE):
        asked = {w for w in content_words(question) if w not in _META and w not in _GENERIC_VERBS}
        if asked and len(asked & content_words(support)) / len(asked) < 0.6:
            reasons.append(f"a 'yes' the cited sources don't establish (missing: {sorted(asked - content_words(support))})")
    # "The job requires you to…", "you'll need…", "you must have…" restate the posting; they are
    # not claims about what the candidate has done.
    about_job = _ADDRESSED_BY_JOB.sub(" ", text)
    about_candidate = re.search(r"\byou(?:'ve|'re)?\b|\byour\b", about_job, re.IGNORECASE)
    if kind == "fact" and about_candidate and not _NEGATION.search(text) and cited == ["JD"]:
        reasons.append("a claim about the candidate cites only the job description")
    return Verdict(not reasons, reasons)


def check_rewrite(original: str, rewritten: str, context: str = "") -> Verdict:
    """A reworded resume bullet must say the same thing as its source bullet, reordered."""
    reasons: list[str] = []
    rewritten = rewritten.strip()
    if not rewritten:
        return Verdict(False, ["empty"])
    if len(rewritten) > max(int(len(original) * 1.35), len(original) + 60, 120) or len(rewritten) > 320:
        reasons.append("much longer than the source")
    if bad := unsupported_numbers(rewritten, original):
        reasons.append(f"numbers not in source: {bad}")
    if bad := unsupported_entities(rewritten, original, context):
        reasons.append(f"names not in source: {bad}")
    added = {w for w in re.findall(r"[a-z]+", fold(rewritten)) if w in _INFLATION} - set(
        re.findall(r"[a-z]+", fold(original)))
    if added:
        reasons.append(f"ownership inflated: {sorted(added)}")
    source_words = set(re.findall(r"[a-z][a-z-]*", fold(original + " " + context)))
    widened = {w for w in re.findall(r"[a-z][a-z-]*", fold(rewritten)) if w in _SCOPE} - source_words
    if widened:
        reasons.append(f"scope widened: {sorted(widened)}")
    if _NEGATION.search(original) and not _NEGATION.search(rewritten):
        reasons.append("a negation was dropped")
    novel = content_words(rewritten) - content_words(original + "\n" + context)
    if len(novel) > max(3, len(content_words(rewritten)) // 4):
        reasons.append(f"too many new words: {sorted(novel)[:6]}")
    return Verdict(not reasons, reasons)


def check_extracted(text: str, document: str) -> Verdict:
    """An extracted bullet must be (nearly) copied from the document."""
    reasons: list[str] = []
    if bad := unsupported_numbers(text, document):
        reasons.append(f"numbers not in document: {bad}")
    if bad := unsupported_entities(text, document):
        reasons.append(f"names not in document: {bad}")
    if support_ratio(text, document) < 0.85:
        reasons.append("not copied from the document")
    return Verdict(not reasons, reasons)
