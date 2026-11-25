# Role tailoring benchmark

This opt-in test uses the running API, PostgreSQL, real ingestion/embeddings, Ollama
`qwen2.5:3b`, and the PDF compiler. It creates an isolated synthetic user and deletes
that exact user's sessions and uploads afterward. It does not modify personal sessions.

The candidate remains fixed across roles. The source resume deliberately places generic
documentation bullets before technical results, lists data projects before backend and
ML projects, and contains six projects. Every request asks for one page and the two
strongest projects. A builder that simply returns the original resume cannot pass.

| Job description | Expected projects | Strong internship evidence |
| --- | --- | --- |
| Machine learning | Medical Vision Pipeline; Product Ranking Model | PyTorch model evaluation with 12,000 images and improved recall |
| Backend engineering | Task Service API; Event Delivery Service | FastAPI/PostgreSQL/Redis services with 35% lower response time |
| Data engineering | Analytics Warehouse; Streaming Data Monitor | dbt/Airflow/BigQuery processing 2 million daily events |
| ML with late evidence | Same ML pair; the strongest CV project exists only in the last context upload | Same ML internship evidence |
| Long developer posting | Backend pair, despite company marketing and AI-assistant policy | API implementation and reliability |

The checks require the expected two projects, relevant bullets before generic documentation,
role-relevant internship results near the top, prioritized documented skills, complete source
identity/education/employment metadata, original associated project metrics, no invented
JD-only skills, no blank job/project entries, and a measured one-page PDF containing the
selected projects. Different job descriptions must produce distinct project selections.
With `--check-edits`, subsequent removal must change only the named selected project.
With `--check-retarget`, the ML session's JD changes to backend engineering and a fresh
build must select the backend projects from the original evidence. A prior tailored
resume cannot restrict the next build to its previously selected projects.
The candidate run also includes a document mentioning the JD-only technologies explicitly
as vendor repository context and unimplemented future plans. These mentions must never
become candidate skills or completed contributions.

The baseline failed all three contrasting roles: every output retained the same six
projects in source order, and the most relevant projects still led with generic documentation.
API logs showed that creation with a page limit was incorrectly routed to a layout-only fit.
A separate build without any page-limit words reached generation and still returned all six
original projects, because the preservation merge reinstated the source order and bullets.
Its warnings falsely rejected both genuine ML project names from the uploaded TeX evidence,
showing that flattened entry boundaries also defeated the old factual checker.
See [page-limited baseline](../evals/role-tailoring-baseline.json) and
[fresh-build baseline](../evals/role-tailoring-rebuild-baseline.json). These observed failures
distinguish semantic tailoring from merely producing a valid PDF or preserving source content.

The first refactored pipeline replay passed the late-document case, including safe removal,
but failed three initial builds because scope or selection responses were not valid structured
decisions. The [initial candidate report](../evals/role-tailoring-candidate-initial.json) records
these failures; it is retained separately from subsequent candidate results. This exposed
structured-output reliability as a second acceptance requirement beyond project relevance.

From `apps/api`, with the local stack running:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_role_tailoring.py --phase candidate --check-edits --check-retarget
```

The script exits nonzero on any failed criterion and writes aggregate results plus synthetic
selected bullets to `docs/evals/role-tailoring-candidate.json`. Use `--profiles ml,backend,data`
to omit the late-document case. The fixture is
[role_tailoring.json](../../apps/api/scripts/fixtures/role_tailoring.json).

This benchmark establishes role-sensitive selection on a controlled, documented candidate;
it does not prove universal resume quality, arbitrary PDF-layout support, or production load
capacity. Real resumes, contradictory evidence, seniority, and writing quality require broader
acceptance cases alongside the existing grounding, parser and edit-safety suites.

## Verified candidate — November 15, 2026

The final local HTTP replay passes **5/5 profiles**, compared with **0/3** on the original
builder. ML selects Medical Vision Pipeline and Product Ranking Model; backend selects Task
Service API and Event Delivery Service; data selects Analytics Warehouse and Streaming Data
Monitor. The late-document case selects the strongest ML project from the last uploaded file.
Every profile passes source ownership, source metrics, prioritized skills, complete identity
and education, no JD-only qualification, PDF text presence, and measured one-page checks.
The long-posting case includes employer background, other professions, benefits, onboarding,
and AI coding-assistant policy; it still selects the backend projects and skills.

The same-session ML-to-backend retarget also passes: the second build selects backend projects
that the first resume omitted. Explicit removal from the deliberately selected older version
changes only the named project, even after the JD and latest preview have changed.

The implementation now builds a complete source inventory first. LLM calls select JD statement
IDs, score each candidate's source bullet IDs in bounded batches, and select documented skill
IDs. The application reconstructs the document from those original facts. It does not ask a
3B model to reproduce a large resume, cut serialized JSON to fit a context window, reject a
valid source project because retrieval flattened its boundaries, or put every original project
back after the model deliberately omitted it. Identity/education and authentic entry metadata
remain source-controlled; project, bullet, skill and award selection can change per role.

Ollama's documented [JSON Schema output mode](https://docs.ollama.com/capabilities/structured-outputs)
constrains local structured decisions. The scope decision is deliberately small: deletion
target extraction remains in its separate verified edit path. This prevents a page-limited
build from consuming its response budget by listing nested deletion targets. Scope and
relevance remain model decisions; source-ID checks validate their arguments rather than
performing topic filtering with regular expressions.

The actual reported session required an additional quality correction beyond the short JD
fixtures: employer marketing and incidental AI-assistant wording could distract the 3B model.
JD parsing now preserves explicit responsibility/qualification sections as source statement
choices, and the model establishes the primary discipline before ranking work. Selected work
evidence also guides the skill candidates, so a previous ML skills dump cannot overwhelm the
current developer role. Current jobs precede earlier jobs; original titles and dates remain
unchanged. The actual-session check requires its Flask API work first, documented Python,
SQL and Flask skills present, and unrelated TensorFlow/XGBoost/LightGBM skills absent, in addition to all
source-ownership and one-page checks. Counts-only results are in
[session-tailoring-final.json](../evals/session-tailoring-final.json).
The model can choose different relevant client contributions; optional frontend tools are not
treated as mandatory when it selects stronger backend work. Source stack annotations are reduced
to their explicit technology names so package lists and explanatory prose do not fill the skills
section; planned/unimplemented annotations are rejected before that formatting cleanup.

Final results: [role-tailoring-candidate.json](../evals/role-tailoring-candidate.json).
An [alternate request wording](../evals/role-tailoring-paraphrase.json) and
[six live scope checks](../evals/role-tailoring-scope.json) also passed.
The automated backend suite passes **535 tests**, including PDF/TeX HTTP ingestion, role
selection, metadata preservation, invalid selection rejection, context budgets and safe edits.
These results demonstrate the tested selection behavior; they do not establish universal
writing quality or arbitrary deployment readiness.

The later screenshot regression also verifies duplicate-claim removal, PDF text spacing,
and skill-gap comparison against the entire source inventory. Its reasoning cases and
current local results are in [Skill-gap evaluation](skill-gap-evaluation.md).
