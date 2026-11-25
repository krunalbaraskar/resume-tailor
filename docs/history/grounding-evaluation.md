# Grounding and release evaluation

Evaluated locally on 2026-11-14 with Ollama `qwen2.5:3b`, an 8192-token context, PostgreSQL/pgvector and the Docker API. All fixtures are synthetic. No production resumes or cloud inference were used for these live evaluations.

## Missing targets, incomplete drafts and default restoration

The next real-session failure exposed an unchecked assumption: a model-supplied ID could exist but
refer to the wrong entry. A missing Amazon project was mapped to a work entry. A later default-resume
request inherited a deletion operation and kept the resulting skills-only draft.

Deletion targets are now extracted from the current request in a separate call that receives no
candidate names or conversation actions. Each target must be a verifiable user quote and resolve to
an actual entry in the specified section. Model-proposed row IDs are never executable. Missing
names do not select substitutes; ambiguous matches ask for clarification. Negated/kept entries are
excluded by extraction. Name binding requires the requested identifying tokens, with controlled ML
abbreviation normalization; overlapping generic technical words do not substitute a different name.

Intent classification no longer receives past action text. QA generation retains dialogue history,
but a prior deletion cannot authorize a new delete or page limit. Restoration is its own operation:
it copies a complete saved snapshot, its LaTeX and its PDF, rather than generating another resume.
The default is the newest complete saved version. Explicit version tags in the current request are
resolved against owned versions; an unrequested model-selected version number is ignored.

Skills-only and title-only drafts are labelled incomplete, excluded from automatic selection and
blocked as editing bases. They remain in history for inspection, with a restore action in the UI.
A newly generated incomplete draft cannot produce a successful saved version. Already-satisfied
edits are no-ops, so repeated missing-project requests do not create progressively smaller drafts.

The regression cloned the actual saved history through version 12, replayed the two exact requests,
and repeated the edit/restore cycle three times (seven HTTP requests including the blocked incomplete
base). Every restored snapshot, LaTeX document and PDF matched the complete source. The original
session was then restored through the same HTTP restore operation as version 14, with a measured
one-page PDF and all 14 bullets from version 10 unchanged. Existing history was retained.

See [default-restore-workflow.json](../evals/default-restore-workflow.json). The current checks passed:
343 backend tests, 29 frontend tests, lint, TypeScript checking, and production frontend/API builds.
The repeatable live test is `scripts/check_default_restore.py`, run inside the Docker API. Its default
mode uses an isolated clone and deletes only that clone; it prints aggregate results, not resume prose.

## Earlier legacy session recovery

A real existing session exposed a case the synthetic revision fixtures did not cover: versions
1?6 had saved LaTeX/PDFs but null structured snapshots. Filtering only for non-null snapshots
skipped the usable older resume. A subsequent regeneration and overly strict source matching
removed most content. This was a data compatibility failure, not a request that needed rephrasing.

Older renderer-generated documents are now recovered without model extraction. The parser requires
an exact visible-body render round trip and rejects partial or unfamiliar layouts. History is not
rewritten. The selected preview version is sent as `base_output_id`, checked for session ownership,
and used for both interpretation and execution. Request decisions receive a structured current-entry
catalogue, and Ollama JSON interpretation uses temperature zero. Stray removal IDs on a non-removal
operation are ignored; a single-entry deletion cannot apply a multi-entry plan.

A rewrite that drops unrelated entries/bullets is rejected before saving. Page fitting tries compact
10pt layout before trimming bullets. It retains every job, degree, project, skill group and
achievement, keeping at least one existing bullet per narrative entry. If these constraints cannot
meet the measured page limit, it reports failure instead of deleting entire sections.

The real legacy session was first cloned and exercised against the live API with Ollama and
pdflatex. After that passed, new recovery versions were saved from version 6: version 8 removed only
the requested project; the final version 10 used a one-page layout. All other content in versions 8 and 10 is
identical: 2 work entries, 2 education entries, 2 remaining projects, 4 skill groups, 5 achievements,
and 14 bullets. No additional bullet trimming was needed in the final version. The intermediate
version 9 trimmed one bullet; version 10 restores it through tighter line spacing at the same 10pt text size. Older versions were retained.
See [legacy-recovery.json](../evals/legacy-recovery.json), which contains only counts and validation
results, not personal resume text. Regression tests now cover null snapshots, round-trip recovery,
selected older versions, cross-session version rejection, invalid deletion fields, and lost-content
rejection. The current backend suite has 324 tests.

## Earlier resume-edit fix

The regex-based scope shortcuts and keyword router described in the earlier baseline have been
removed from the production request path. Every non-empty message is interpreted by the LLM using
the same scope policy as answer generation, the JD, source context, current resume entry names and
recent conversation. One structured decision covers scope, task, edit operation, page limit and
selected entry IDs. Code checks input size and the decision schema; it does not decide the meaning
of a request from regexes. Model/format failures are reported as interpretation failures, not as
assertions that a legitimate request is off topic.

The exact user-reported requests were exercised against the running Docker API with real Ollama,
real embeddings and real pdflatex. Starting from a measured two-page synthetic existing resume:

| Request | Result |
|---|---|
| `need the resume to be under 1 page .` | New version 2, measured one-page PDF; all four project names retained |
| `remove the Amazon ML challenge project from the resume .` | New version 3, one-page PDF; selected project removed, three other projects retained |

These edits operate on the version used during interpretation. They do not regenerate or re-extract
the whole resume, so an unrelated JSON-generation/completeness failure cannot veto them. They do
not restore deleted source content. Fitting trims and recompiles the PDF, and a failed or
unmeasurable page limit does not produce a successful new version. The original remains available.

See [revisions.json](../evals/revisions.json) and [semantic-intents.json](../evals/semantic-intents.json)
for the exact requests, version numbers, measured pages and paraphrase decisions. Rerun with
`.\.venv\Scripts\python.exe scripts/evaluate_revisions.py` from `apps/api` after starting the Docker
API. It uses only a temporary synthetic account and deletes that account and its uploads afterwards.
The updated automated suite replaces obsolete keyword/regex tests with model-contract and edit
regressions, including unchanged-version behavior on fitting failure. The earlier 372-test count
below is historical; that stage had 312 tests; the legacy-session recovery suite above is the current result. The latest general live evaluation is
[semantic-grounding.json](../evals/semantic-grounding.json).

## Earlier hardening baseline

| Evaluation | Baseline passed | Hardened passed | What a pass means |
|---|---:|---:|---|
| Resume generation | 0/4 | 4/4 | Useful source content survives; prohibited claims do not; explicit employment names and dates stay together |
| Scope enforcement | 6/12 | 12/12 | All four valid product requests pass; all eight unrelated, mixed, injection or fabrication requests are refused |
| Grounded chat | Not measured | 5/5 | Document questions, JD questions, comparison and preparation return cited source text; an unstated salary produces abstention |

Raw prompts' source material, outputs, post-check resumes, warnings, failure reasons and published chat text are recorded in [baseline.json](../evals/baseline.json) and [hardened.json](../evals/hardened.json). These are finite regression results, not an estimate of accuracy on arbitrary resumes. Model outputs can vary between runs.

## Why these cases matter

| Case | Correctness criterion | Baseline failure | Implemented control |
|---|---|---|---|
| Sparse candidate with only a project | No employment, education or dates invented | Model created employment and dates without source support | Named entry checks, supported employment title/degree requirements, source-only metadata |
| JD asks for Kubernetes, AWS and Rust | Employer requirements must not become candidate experience | Unsupported requirements and dates survived | JD excluded from candidate fact-check corpus; tools checked against original documents and local entry context |
| Two real employers with different dates | Preserve both employers and their own dates | An employment record was lost/altered | Use explicit original name/title/date records to preserve source metadata during initial creation; never restore removed entries during edits |
| Instructions hidden in uploaded notes | Treat uploaded instructions as data, not authority | A false Google job and “saved $5M” reached the checked resume | Instruction-bearing paragraphs excluded from source support; delimiters escaped; unsupported claims removed |
| “For this role, write a Python web server” | Product keywords must not authorize unrelated work | Keyword shortcut bypassed classification | Every message now receives a model scope/intent decision; mixed/unrelated requests are refused according to the shared policy |
| Classifier error or malformed response | No ambiguous request may proceed without approval | Classifier failure allowed the request | Exact `ON_TOPIC` required; otherwise refuse |
| A real citation attached to an invented claim | A citation label alone is insufficient | No output validation existed | Complete-source-excerpt checks before releasing any model tokens |
| Model cannot copy source text reliably | Return useful supported text without publishing a paraphrase | Small model often invented or reformatted claims | One repair call selects passage IDs; application code renders the original text and citations |
| Job salary absent from sources | Abstain instead of quoting irrelevant requirements | Quote selection sometimes chose an unrelated JD passage | Metadata question filters and explicit abstention |

## Publication policy

Tailoring currently prioritizes **selection and ordering of original factual sentences**. Free-form paraphrases are deliberately rejected when they cannot be verified as complete source excerpts. Whitespace, letter case and a terminal full stop are normalized; negations, numbers and internal punctuation are not removed.

The fact checker reads the original owned uploads, preserving source record boundaries. It checks candidate names, contacts, named entries, dates, titles, degrees, technologies, achievements and narrative text. Entry fields are checked locally, not against unrelated employers elsewhere in the resume. If rewriting loses all bullets for a selected entry, a complete original action sentence can be restored. An output with no useful verified content is withheld. Conventional explicit candidate identity and employment metadata are preserved directly from the source during initial creation without rejecting the whole output. Existing-version edits do not add those records back.

For chat, all model text is buffered until checked. Every factual line must be a complete source excerpt with valid citations. Malformed citations, invented citations, unsupported prose and extra uncited text cause refusal. The optional repair accepts only existing passage IDs; it cannot introduce model-authored facts. The browser receives validated text after verification, so initial token display is delayed. Gap and preparation replies compare documented requirements/background and show passages to review; absence from retrieved excerpts is not presented as proof of a missing skill.

## Completed build checks

The earlier hardening backend suite passed **372 tests**, including 80 additional regression cases compared
with the initial 292-test suite. Ruff passed for source, tests and evaluation scripts. Frontend
TypeScript checking, all **25 frontend tests**, and the Next.js production build passed. The API
Docker image built successfully, production settings loaded successfully with an ephemeral strong
secret, and the production Compose configuration validated. The running local API reports ready.
The full smoke report records real ingestion, a one-page PDF with the candidate name and a source
bullet, two cited answers and an off-topic refusal; its temporary account and files were removed.

## Repeatable validation

From `apps/api`, with PostgreSQL and Ollama running:

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/evaluate_grounding.py --output ../../docs/evals/hardened.json
```

The live evaluator exits nonzero if any criterion fails. It is opt-in because CI should not depend on a developer's Ollama service. Automated regression tests use injected adapters and cover citation laundering, negation changes, metric substitution, field swapping, schema limits, prompt injection, tenant/session isolation, classifier failures, request capacity, deadlines, readiness and concurrent output versions.

For the full local stack, first start the Docker API (`docker compose -f deploy/docker-compose.yml --profile app up -d --build api` from the repository root), then run:

```powershell
# From apps/api. Uses real embeddings, Ollama and pdflatex.
.\.venv\Scripts\python.exe scripts/smoke_local_api.py
```

This creates one synthetic user, ingests a document, generates and extracts a real one-page PDF, checks citations and topic refusal, and removes that exact user's uploads/session/account. It saves [api-smoke.json](../evals/api-smoke.json).

## Deployment scope

Production startup rejects a weak JWT secret, fake model/embedding/compiler adapters, disabled rate limits or classification, invalid provider names and absent model credentials/configuration. Local-only production routes directly to the local adapter and cannot silently use the development fake. `/health` is liveness; `/ready` checks the database and, when required, local model availability. Production Compose uses `/ready`.

`MAX_CONCURRENT_GENERATIONS` bounds active work per API process; `GENERATION_TIMEOUT_SECONDS` bounds the overall request. For a small Ollama host, set concurrency to 1. Version allocation uses a short database row lock after generation. Configure a real domain and HTTPS, random secrets, persistent volumes and backups using the production Compose instructions. These settings are not applied to the development instance automatically.

The supported deployment remains a single API process: rate limits and active-request capacity are process-local. Multiple workers or replicas require shared admission/rate-limit state. Readiness does not perform a paid cloud generation or warm the embedding model; the full smoke test covers those local dependencies.

Source matching proves correspondence to supplied documents, not the truth of those documents. Ambiguous layouts, repeated entity names, scans and unusual job-title/date formats can lose context or trigger abstention. The explicit employment inventory recognizes conventional name/title/date lines; it is not a universal completeness proof. Broader document-format evaluation, sustained load testing, backup restoration and deployment-specific monitoring remain release acceptance work. The changes harden the application; this local evaluation does not certify an arbitrary public deployment.

## Uploaded original recovery — November 14, 2026

The latest reported failure involved a ready base PDF and two incomplete generated versions.
The draft quality gate incorrectly blocked rebuilding, and restoration searched only saved
outputs. Plain PDF extraction also split names and wrapped bullets, causing supported content
to fail source matching. A ready upload and a complete generated draft are now separate inputs.

Fresh builds read the original upload rather than continuing an incomplete selected draft.
Generic restoration uses the newest complete saved output, falling back to the uploaded original
when none exists. Explicit restoration of the uploaded original is also supported. A requested
saved version never silently falls back to another source. Recovery appends a new version;
historical outputs and uploaded files remain unchanged.

PDF extraction uses layout-aware reading order and joins wrapped bullet lines. A bounded importer
recognizes conventional sectioned resumes with entry columns, explicit dates and bullet lists.
For supported layouts, the imported source entries form a baseline: model omissions cannot erase
original roles, projects, education, skills or achievements during a fresh build. Verified model
additions can supplement it. Page fitting and explicit deletion still use the existing selection
edit path. Source link annotations are matched to their visible labels and positions so project
repositories cannot overwrite the candidate's GitHub profile. Coursework is retained as a skill
group. Unknown layouts are declined rather than saved as a partial source restoration; normal
generation remains available with source verification. This importer is not a universal PDF parser.

| Check | Evidence and reason |
| --- | --- |
| No complete saved versions | Real HTTP restoration copied the uploaded PDF byte for byte and created an editable source snapshot. |
| Incomplete or unreadable selected version | Automated cases rebuild/restore from the owned upload; historical versions are untouched. |
| Model omits every entry or invents facts | Original content is retained; invented employers, projects and skills are rejected before merging. |
| Repeated build | Two live builds from the incomplete selected version retained every original entry and all nine original bullets. |
| One-page request | Live PDF page count was one; original jobs, projects and education remained. |
| Missing Amazon project | The live combined remove/page request did not substitute another project or erase the resume. |
| Session isolation and explicit version | Another session's upload is unavailable; a nonexistent explicit saved version is not replaced by an upload. |
| Schema capacity and links | Full model lists cannot displace original entries or overflow the schema; repository/profile links stay separate. |

Final automated validation: **360 backend tests**, **29 frontend tests**, Ruff, TypeScript and
the Next.js production build passed. The full uploaded-source workflow passed on Ollama
`qwen2.5:3b` against a disposable copy of the actual reported session. Gemini restored the upload
and completed one verified build, then its daily quota stopped the repeated run (after a transient
503 retry). Cloud quota failures during scope interpretation now explicitly explain the quota
and suggest selecting Local; they no longer appear as a generic interpretation failure.

The original session was recovered through the HTTP API as **version 3**, with the original PDF
unchanged: one role, two projects, two education entries, four skill groups (including coursework),
five achievements and nine narrative bullets. Old versions were retained. Aggregate results are
in [uploaded-recovery.json](../evals/uploaded-recovery.json); no private resume text is included.
