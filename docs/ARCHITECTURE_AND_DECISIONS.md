# Architecture and design decisions

Resume Tailor takes a candidate's own files (resume, project notes) and one job description, and
does four things: builds a tailored one-page resume PDF, analyses skill gaps, answers questions
about the fit, and prepares them for the interview. It must never put a claim in front of the
user that their files don't support.

This document explains how it is built and, for each important choice, what the alternatives were
and why this one won. Read it top to bottom once; afterwards the decision list (D1-D15) is a
reference. File paths are relative to `apps/api/src/resumepilot_api/` unless they start with
`apps/` or `docs/`.

---

## 1. The system in one picture

```
 Browser (Next.js 16, React)                      apps/web
    │  REST + Server-Sent Events (status, sources, token, output, done, error)
    ▼
 FastAPI                                          http/routers/*
    │  auth (JWT) · rate limits · per-user/session ownership on every query
    ▼
 LangGraph chat graph                             agent/graph.py
    guard ──► route ──► retrieve ──► generate          (questions, gap analysis, interview prep)
      │         │
      │         └──────► tailor                        (build / edit / restore a resume version)
      └──────────────────► canned                       (refusals, "paste the JD first", ...)
    │
    ├── LLM port ──► Gemini (JSON Schema, temp 0) ─► fallback models ─► local Ollama   adapters/*
    ├── Embedder port ──► all-MiniLM-L6-v2 (local, 384-d)
    └── Compiler port ──► pdflatex in a sandbox (or tectonic)
    ▼
 Postgres 16 + pgvector                           adapters/orm.py
    users · sessions · files · chunks(embedding, tsvector) · messages · outputs(versioned)
```

Every model call returns **typed JSON**. Everything the user sees (resume text, answer
sentences, gap evidence) is either copied from their files by code or checked against the exact
source it cites before release.

---

## 2. A request, end to end

### "Is my C++ relevant for this role?" (a question)

| Step | Where | What happens | Model calls |
|---|---|---|---|
| assistant | `services/assistant.py` | One structured decision. The model first labels `relevance` (`the_job`, `candidate_background`, `fit`, `the_resume`, `interview_for_this_job` or `unrelated`) and `job_text` (`job_posting`, `not_a_job_posting`, `missing`), then the action. `unrelated` → canned refusal. No regex decides scope. | 1 |
| route | `agent/graph.py` | Loads the session, checks ownership, needs a JD for tailor/gap/prep. | 0 |
| retrieve | `services/context.py` | Small corpus → every chunk ("full-context mode"). Large → hybrid search. | 0 |
| generate | `services/grounded_answer.py` | Model returns `{"status", "points": [{text, citations, kind}]}`. A second scope check: `status: "out_of_scope"` → canned refusal. | 1 (+1 retry if nothing verifies) |
| verify | `services/claims.py` | Each point checked against **its** cited sources; failures dropped. | 0 |
| reply | `agent/graph.py` | Verified text sent as SSE `token`, saved to `messages`. | 0 |

### "Tailor my resume for this JD and keep it to one page" (a build)

| Step | Where | What happens | Calls (cloud) |
|---|---|---|---|
| assistant | `services/assistant.py` | `{"relevance": "the_resume", "job_text": "job_posting", "action": "tailor", ...}`. If the JD box holds something that isn't a job posting (a recipe, an essay), tailor/gap/prep stop with a canned "paste the posting" message. | 1 |
| inventory | `services/tailoring_inventory.py` | Deterministic parse of every upload into entries → bullets with stable IDs (`W1.B3`, `P2.B1`), skills, education. | 0 |
| extraction | `services/source_extraction.py` | Notes the parser couldn't place are read by the model, copy-only, verified. Cached by content hash. | 1 per such file |
| requirements | `services/role_tailoring.py` | Model picks the JD's key requirement IDs and the primary discipline. | 1 |
| ranking | `services/role_tailoring.py` | Model scores every entry and orders its bullet IDs (one call for cloud models; repaired, not rejected, on small slips). | 1 |
| skills | `services/role_tailoring.py` | Model picks relevant skill IDs. | 1 |
| compose | `services/role_tailoring.py` | **Code** builds the resume from the chosen IDs: identity, education, titles and dates are copied, never generated. | 0 |
| rewrite | `services/bullet_rewrite.py` | Model rewords selected bullets to lead with what the job needs; **each** rewrite is checked against its original; failures keep the original. | 1 |
| emphasis | `services/answering.py` | Code finds documented skills the JD names; the renderer bolds them and lists them first. | 0 |
| render + compile | `domain/latex_render.py`, `adapters/pdflatex_compiler.py` | Escaped LaTeX in the user's own template (or the default), sandboxed pdflatex. | 0 |
| fit | `services/answering.py` | Page count measured on the real PDF; compact layout, then trim lowest-value bullets, recompile. | 0 |
| save | `adapters/orm.py` | Appended as version N with `.tex`, PDF, structured JSON and warnings. | 0 |

About 5-6 model calls for a full build. Measured live on a real session: 46 s end to end on
`gemini-3.5-flash-lite` (most of it model latency).

---

## 3. Decisions

### D1. Ports and adapters around every external dependency

**Context.** Three things are external and swappable: the LLM, the embedding model, the LaTeX
engine. Tests must run with no API key and no LaTeX installed.

**Decision.** `ports/` defines small protocols (`LLMPort.complete/stream`, `EmbedderPort`,
`CompilerPort`); `adapters/` implements them (Gemini, Claude, Ollama/OpenAI-compatible local,
a deterministic fake; MiniLM or hash embeddings; pdflatex, tectonic, fake). `core/providers.py`
wires them from settings.

**Why.** Provider changes touch one file. 474 backend tests run against fakes in ~40 s, and the
same code path runs against Gemini in production. Optional capabilities (`supports_json_schema`,
`input_char_budget`) are read with `getattr`, so a minimal fake stays minimal.

**Trade-off.** A thin protocol hides provider-specific features (e.g. Claude tool use); those are
added as optional capabilities, not new required methods.

### D2. A fixed LangGraph graph, not a free-roaming tool-calling agent

**Context.** The user's message decides which of four tasks runs. One option is a ReAct-style
agent that picks tools in a loop.

**Decision.** A fixed graph (`agent/graph.py`): `guard → route → retrieve → generate | tailor | canned`.
The LLM decides *what the user wants* (one structured decision); code decides *control flow*.

**Why.** Every path is enumerable and tested; a refusal can never accidentally call retrieval;
cost per request is bounded and predictable (important on a 20-requests/day free tier); latency
is predictable. Agentic flexibility isn't needed: the task set is closed.

**Trade-off.** Adding a new capability means adding a node and an intent value. For an open-ended
product (e.g. Elip's conversational preference learning) a tool-calling loop with the same
structured-output and verification discipline would be the next step.

### D3. Every model decision is structured output, through one helper

**Context.** The original pipeline parsed free text in several places, each with its own
retry and error handling. Small models returned "almost JSON" or wrong field types.

**Decision.** `services/structured.py::structured_call(llm, system, payload, model=PydanticModel, schema=..., check=...)`:

1. untrusted text goes in the **user message as JSON**, never in the system prompt;
2. if the adapter supports it, the reply is **constrained by JSON Schema** (Gemini
   `response_json_schema`, Ollama `format`), at **temperature 0**;
3. parse (tolerating code fences) → **Pydantic validation** → caller's **semantic check** (unknown
   IDs, unverifiable claims);
4. on failure, **one corrective retry** that tells the model exactly what was wrong.

Enums in the schema restrict ID fields to IDs that exist (`"enum": ["W1.B1", "W1.B2", ...]`), so
an invented ID usually can't even be produced.

**Why.** Constrained decoding removes the parse-failure class; temperature 0 makes the same
question give the same gap analysis (the old pipeline flipped "partial"/"not documented" between
runs); the semantic check + retry turns "invalid" into a specific instruction.

**Trade-off.** Some models reject schema features → the Gemini adapter retries in plain JSON mode
and the Pydantic validation still applies.

### D4. Scope: one model decision with a shared policy, not keyword rules

**Context.** Users must only get help with this job and their own background. Keyword rules
were tried and failed both ways: "remove the Python scraper project" looked like coding;
"for this role, write me a web server" contained "role".

**Decision.** `SCOPE_POLICY` in `agent/prompts.py` (in-scope: the JD, the candidate's files,
fit, the resume, interview prep for this role; out: general knowledge, coding help, unrelated
writing, fabrication, prompt overrides, mixed requests) is the first block of **every** system
prompt. The guard asks for `{"allowed", "task", "edit", "target_pages", ...}` in one call.

**Why.** Semantic judgement is the model's strength; consistency comes from one policy used
everywhere. Measured: **30/30** correct on the labelled scope set (14/14 refusals including
injection, fabrication and mixed requests; 16/16 correct routing).

**Failure mode handled.** A model error is reported as "couldn't interpret, try again", never
as "off topic": a legitimate user must not be told their request is invalid because a provider
had a bad minute.

### D5. Grounded answers: cited points, each verified against what it cites

**Context.** The first design demanded verbatim source lines with citations. Small models
couldn't copy reliably, so answers were either refused ("I couldn't verify...") or read like
search results. Users experienced this as "it doesn't follow instructions".

**Decision.** The model writes natural sentences as typed points:
`{"text", "citations": ["E2", "JD"], "kind": "fact" | "advice"}`. `services/claims.py` checks
each point **against the sources it cites**:

| Check | Catches |
|---|---|
| citations exist | invented `[E9]` |
| numbers ⊆ cited sources | "served 10,000 users", an unstated salary |
| technologies / proper nouns ⊆ cited sources | "deployed on Docker", "worked at Google" |
| ≥50% content-word support (facts) | free-floating prose |
| candidate claims need a candidate source | "you have Kafka experience [JD]" |
| absence claims checked against **all** files | "your files don't mention C++" when they do |
| "Yes" must be established by the citation | "Yes" to "tool calling?" citing "an LLM app" |

Failing points are dropped and counted ("I left out 1 statement..."); if none survive, the user
gets an honest refusal and the exchange is kept out of later context.

**Why deterministic, not an LLM judge?** It's free, instant, explainable (each rejection has a
reason string), and testable in CI. It targets what hallucination looks like here: invented
specifics. **Limit:** it can't judge entailment of vague wording; see "Known limitations".

### D6. Tailoring: select by ID, reword under verification, compose in code

**Context.** Two failure modes pull in opposite directions: free generation invents facts; pure
extraction (the earlier design) can't put the JD-relevant skill at the front of a bullet.

**Decision.** Three stages, each with a different trust level:

1. **Select** (`role_tailoring.py`): the model chooses IDs (requirements, entries, bullets,
   skills). Code composes the resume. Identity, education, employers, titles and dates are
   copied from the source, never generated.
2. **Reword** (`bullet_rewrite.py`): one call rewords all selected bullets. Each rewrite must
   pass `check_rewrite`: same numbers, no new technologies/names, no ownership inflation
   ("helped" ↛ "led"), no scope widening ("unit tests" ↛ "unit and integration tests"),
   negations kept, at most a few new words. Failure → the original bullet is kept.
3. **Emphasise** (code): skills that appear in both the candidate's inventory and the JD are
   always listed (even if the model's skill pick dropped one), listed first, and set in bold, in
   skills and bullets. A project's heading shows a one-line stack, JD-matched skills first.

Ranking robustness: entries the model skips in a batch get a follow-up ranking call of their own
(a skipped entry used to score 0, and the one skipped in a live run was the newest, most relevant
project). A cloud model sees a whole job on one card; when a small model's card limit splits a
long job, the cards' rankings are merged per entry (keying cards by id once kept only the last
card, so a 24-bullet job could only ever show its last 6 facts).

Page allocation (`_allocate_bullets`): one page offers about 16 bullets. Each job gets its best
bullet and each project two; the rest goes round-robin by score, capped per entry by how many
entries share the page (a single job can show 6), and short for weak entries. A bullet that
restates one already chosen (`bullet_diversity.restates`; notes often phrase one contribution
several ways) is skipped. Jobs use only bullets the model ranked relevant, plus, when the page
is clearly under-filled, their bullets that use a technology the JD names. The PDF is then
measured and the least relevant bullets trimmed until it fits.

Skills: a cloud model sees the whole documented catalogue (a literal-name prefilter dropped
TypeScript and Jest for a React job) and groups its picks under the candidate's own labels or a
fixed set; labels are layout, never claims. Skills from the candidate's labelled skills list
that the chosen bullets literally use are always listed.

**Why.** The worst case of every stage is the untailored original wording, never an invented
claim. The model does what it's good at (judging relevance, phrasing) and nothing it can't be
trusted with (facts, metadata, LaTeX).

**Live result.** On a real session with the Elip JD: 7 bullets reworded, 0 rejected after the
PDF-spacing fix; an earlier run correctly rejected 3 rewrites whose numbers didn't match.

### D6b. Any other change asked in chat: typed operations, every new word checked

**Context.** A live multi-turn run (`scripts/edit_e2e.py`) showed the line editor could only
choose and reword bullets. "Put projects above experience", "call it Experience", "rename the
Data skills group", "my internship ended in Aug 2024", "add a Certifications section" and "add a
summary" were all refused or misapplied, and "undo" restored the version already on screen.

**Decision.** The assistant routes those requests as `change: "details"` (and any fact the user
states about themselves as `new_claim`) to `services/resume_operations.py`. The model returns
typed operations against ids (`set_field W2 dates`, `order_sections`, `rename_skill_group S2`,
`add_section`, `set_summary`, ...), never a whole resume. Code applies them one by one:

- New text in a summary, bullet or section item passes the same number / name / ownership
  checks as a rewrite, against the candidate's files plus the resume.
- A short field (name, title, dates, location) may only gain words found in that entry's own
  material, so another entry's name or an invented month can't slip in.
- Links and contact details must appear in their message or files.

Anything that only the candidate's own recent messages support is accepted as **stated in
chat**. It is shown in the reply, noted on the version, and appended to `stated-in-chat.md`
among their uploads (`services/chat_facts.py`), so they can see it, delete it, and later builds
read it. Asking the model to invent ("make up some metrics") is still declined.

The resume model gained `summary`, `extra_sections`, `section_order`, `section_titles` and
`ordered_skill_groups`. All are empty by default, which renders byte-for-byte as before, so saved
versions still read back. The free-form builder can't set them. "Undo" with no version restores
the one before the version on screen. The profile fills the header and education of builds only,
so a detail changed in chat isn't overwritten by the next edit.

### D7. Retrieval: whole corpus when it fits, hybrid search when it doesn't

**Context.** Users reported "it can't find my project". A candidate's corpus is small (a resume
and a few notes, typically 10-40k characters). Top-8 retrieval over such a corpus mostly adds a
way to miss the chunk that matters.

**Decision.** `services/context.py`:
- **Full-context mode**: if every ready chunk fits the model's budget (60k chars for cloud), send
  them all in document order (resume first). Recall is 100% by construction.
- **Retrieval mode**: otherwise hybrid search (`services/retrieval.py`): pgvector cosine distance
  + Postgres full-text (`websearch_to_tsquery`), merged with **Reciprocal Rank Fusion**
  (k=60), then trimmed to the budget.

Chunks are ~150 words with 30-word overlap and never cross a section heading
(`domain/chunking.py`). Embeddings: `all-MiniLM-L6-v2`, run locally (free, 384-d). Each chunk is
embedded as `"<section>: <text>"`.

**Why 150, not 300.** MiniLM reads at most 256 tokens and silently drops the rest. A 300-word
chunk is ~430 tokens, so its second half had no effect on its vector: a question about the
end of a long project note could not find it by meaning. 150 words is ~200 tokens. Text that is
still too long (dense symbols, URLs) is split into windows that each fit, and the vector is their
normalised mean (`adapters/local_embedder.py`). Existing data: `python -m
resumepilot_api.reindex_chunks` (dry run) then `--apply` re-chunks and re-embeds every ready file.

Retrieval mode returns up to 40 chunks (`RETRIEVAL_TOP_K`), each search fetching at least that
many candidates. The JD sent to the model is capped at 20,000 chars (the API's limit) and, on
small local models, trimmed to a quarter of the budget by keeping its start and its end, so late
requirements are not cut off (`prompts.truncate_jd`).

**Why RRF.** Vector search finds paraphrases ("built an API" ↔ "backend services"); keyword search
finds exact names ("pgvector", "INT_AFR_041"). RRF combines ranks without tuning score scales.

**Trade-off.** Full-context costs more tokens per call; at this corpus size it's still cheap and
it removed a whole class of "not found" bugs. At Elip scale (millions of postings) retrieval is
mandatory; see the interview guide.

### D8. Ingestion: deterministic parsing first, verified LLM extraction second

**Context.** The tailoring inventory came only from a regex parser that understood specific
markdown shapes ("Employer:" lines, "## Project" under "# Projects"). A project write-up without
those markers silently produced nothing, which is how a real "Amazon ML Challenge" project never
reached the resume.

**Decision.** Keep the fast parser (resume import, structured notes). For every document it can't
place, `services/source_extraction.py` asks the model to extract entries **copy-only**:
- sections the author marked "Do not claim", "Planned", "Future", "Not done" are removed
  **before** the model sees the text and before validation;
- each bullet must be ≥85% copied from the remaining text, with numbers and names present;
- results are cached by content hash.

**Why.** Deterministic where the structure allows it, model where it doesn't, and the model still
cannot add a claim the author ruled out.

**The uploaded resume is never dropped whole.** The PDF importer parses each entry on its own
(one- or two-row entry headers, icon-font bullet glyphs, wrapped lines, layout gaps inside an
email address). Entries it can't place, and sections it doesn't model (leadership, research),
go to the same verified extractor; a .docx or an unreadable layout goes there entirely. Restore
and edit of "the original" still require a complete parse (`from_pdf_layout`), because a
partial one must never pose as the unchanged upload. Before this, one unexpected glyph made the
importer return nothing and the build silently lost the name, contacts, education, every job
and project in the resume.

**Any conventional LaTeX resume imports, not only our own renders.** `domain/latex_text.py`
expands the file's own `\newcommand` macros (never executing TeX, never following `\input`)
and writes the same rows the PDF path produces, so one entry parser serves both. Expansion is
bounded by depth, output size and total work (fuzzing found a branching recursive macro that
depth alone didn't stop). Before this, a Jake's-template `resume.tex` was rejected whole and the
model read raw LaTeX as notes. Cross-checked against every `.tex` the app had generated.

**Name, contacts, education and achievements are always on the resume** (a user rule). The
role builder copies header and education unchanged and keeps every achievement (the model only
orders them); the free-form builder gets them restored by `keep_essentials`. For a base file no
parser can read, the header is pattern-copied from the top of the file and education and
achievements come from the verified extractor (base-resume leftover only, every field verbatim).

**Builds read whole files, not retrieved chunks.** Retrieval (D7) serves questions and the
free-form fallback builder; the "sources used" list of a build names the files whose facts the
composed resume actually uses.

### D9. Skill gaps: two calls, fact IDs, evidence quoted by code

**Context.** The previous gap pipeline was ~650 lines of special cases tuned to one person's
files (hardcoded framework lists, a "Datadog" slot, Oracle-specific rules) and still produced
contradictory results between runs.

**Decision.** `services/skill_gaps.py`:
1. JD → statements (code) → the model picks 4-8 key requirement IDs with importance
   (must / preferred / learn-on-the-job).
2. Candidate facts (bullets with their owner, project stacks, skills, education, notes) →
   shortlisted per requirement by embedding similarity when the catalogue is large → one
   assessment call: `{requirement_id, evidence_ids, status, missing, advice}`.
3. Code repairs inconsistencies (never upgrades a status), drops advice that names technologies
   from neither the JD nor the files, and renders the evidence **text from the files**.

Wording is "not shown in your files", never "you lack": absence of documentation isn't absence of
skill.

### D10. Models: a quota-aware chain with a circuit breaker

**Context.** Free tiers are tiny (Gemini: 20 requests/day per model on this key) and models are
often overloaded (503). A local 3B model was used to work around quota, at the cost of
instruction following.

**Decision.** `adapters/gemini_llm.py` + `adapters/fallback_llm.py`:
- primary model, then `GEMINI_FALLBACK_MODELS` in order (each has its own quota);
- a daily-quota 429 blocks that model until reset and moves on immediately;
- a 404 (model retired for this key) is skipped like an outage;
- a 400 naming an unsupported thinking level is learned per model and retried without it;
- 503s are retried with backoff; after the last retry the model is **skipped for 5 minutes**
  (circuit breaker), so later calls don't each wait ~20 s;
- each attempt has a 75 s timeout that also trips the breaker, and a model that rejects the
  `minimal` thinking level steps down to `low` before its default (live, a fallback model's
  default thinking took ~2.5 min per call and timed the whole build out);
- the local model (Ollama) is the last fallback, used **only if the prompt fits its window**;
  prompts are sized for the primary model, never silently truncated.

**Why.** It made a quota-exhausted, overloaded day usable: the live check went from 137 s to
46 s for a full build once the breaker skipped the overloaded model.

### D11. The model never writes LaTeX

`domain/resume.py` is the typed resume; `domain/latex_render.py` turns it into LaTeX. Every value
goes through `esc()` (and URLs through `safe_url()`), so text can't become commands. Bold
emphasis is applied by splitting the raw text and escaping each piece. The user's own template
is reused when it defines the expected macros; otherwise the default template; if their template
fails to compile, the default is used and the user is told. pdflatex runs with no shell escape,
in a temp directory, with a time limit.

The default style is `assets/default_template.tex`: a preamble only, with no person's content in
it, so a user who uploads a PDF or no resume still gets a well-formatted LaTeX result built from
their own files. `DEFAULT_TEMPLATE_PATH` points at another one; an unusable file falls back to the
built-in preamble. Compile order: the user's template → the default style → the built-in one.
With no LaTeX engine the `.tex` is saved with a "No PDF" warning instead of failing the build.

### D12. Page limits are measured, not requested

A model asked for "one page" can't count pages. The PDF is compiled, pages counted with pypdf,
then: compact layout (10 pt, tighter spacing) → trim the lowest-value bullet (keeping at least one
per entry and every entry) → recompile, until it fits or it reports that it can't.

### D13. Security and isolation

- Every query filters by both `user_id` and `session_id` (tests cover cross-user and
  cross-session access).
- JWT auth; production refuses to start with a weak secret, fake adapters or disabled limits.
- Rate limits: auth 10/min/IP, chat 20/min/user, uploads 30/min/user.
- Uploads: extension allow-list, magic-byte checks, size limits, files stored under a hash name
  (no path traversal).
- Prompt injection: instruction-like paragraphs are dropped from uploads and JDs
  (`grounding.safe_source`), untrusted text travels as JSON data, and the scope policy tells
  every prompt to ignore embedded instructions.
- Deletion removes the bytes, not only the rows. Database rows go by `ON DELETE CASCADE`,
  which can't touch disk, so `DELETE /auth/me` (password re-confirmed) removes the user's whole
  upload folder, and deleting a session or file removes bytes no other upload shares. Uploads
  orphaned before this, or by a crash between the two steps, are found by
  `python -m resumepilot_api.purge_storage` (dry run by default, `--delete` to remove).

### D14. Evals are part of the build

- **Offline** (`apps/api/evals/run_offline_evals.py`, runs in CI): 39 labelled cases of
  faithful vs. hallucinated rewrites, answer points and extractions. Current: **20/20
  hallucinations caught, 0/19 faithful texts wrongly rejected**.
- **Live** (`apps/api/evals/run_live_evals.py`, opt-in): the real model on 30 scope cases and 10
  grounded-QA cases with trap strings. Current: **scope 30/30, QA 9/10, 0 traps published**.
- **Loop:** every failure seen in a live run becomes a labelled offline case (cases ans-15 to
  ans-20 came from live runs), so it can never silently regress.

Reports: [docs/evals/offline-claims.md](evals/offline-claims.md), [docs/evals/live-eval.md](evals/live-eval.md).

### D15. Observability

The API logs one INFO line per decision: scope (`allowed/task/edit`), context mode
(`full 45/45` or `retrieval 12/80`), every rejected claim with its reason, rewrite reverts,
ranking repairs, model fallbacks and breaker trips. Debugging "why did it say that?" starts with
`docker logs resumepilot_api | grep resumepilot_api`.

Rendering: every value goes through `esc()`, which also maps symbols from real notes (×, →, ≈,
≥, emoji, CJK) to LaTeX commands or ASCII; raw, several of them abort pdflatex (no PDF at all).
Checked by compiling U+0080-U+017F and those symbols in the API image.

---

## 4. Known limitations (say these before an interviewer finds them)

1. **Lexical verification can't judge vague overclaims.** "Highlight your LangGraph project to
   show direct experience with LLM agents" passes: no invented number or name. The live eval's one
   failure is this class. Next step: an entailment/judge check for `yes/no` and advice points,
   measured on the same eval set.
2. **The eval sets are small** (39 offline, 40 live). They are regression suites, not accuracy
   estimates. The checker was adjusted after the first runs, so its offline score is optimistic
   by construction; the live set is the honest signal.
3. **Single process.** Rate limits, the extraction cache and the model circuit breaker are
   in-memory. Multiple API replicas need Redis for these.
4. **PDF parsing is heuristic.** Unusual layouts lose structure; LaTeX or Markdown sources are
   more reliable.
5. **Free-tier latency.** 5-15 s per answer and ~45 s per build are dominated by the model; a paid
   tier or a smaller context would cut this.

---

## 5. Where the code is

| Concern | Files |
|---|---|
| HTTP API, SSE | `http/routers/{auth,sessions,files,chat,outputs,llm}.py`, `http/sse.py` |
| Chat graph | `agent/graph.py` |
| Prompts (all of them) | `agent/prompts.py` |
| Structured output | `services/structured.py` |
| Scope + intent | `services/assistant.py` (the `relevance` / `job_text` labels), `agent/prompts.py` (`ASSISTANT_SYSTEM`) |
| Stress test | `scripts/stress_test.py` (cases + fixtures in `scripts/stress/`) |
| Context / RAG | `services/context.py`, `services/retrieval.py`, `domain/chunking.py`, `services/ingestion.py` |
| Answers | `services/grounded_answer.py` |
| Hallucination checks | `services/claims.py` |
| Resume inventory | `services/tailoring_inventory.py`, `services/resume_import.py`, `services/source_extraction.py` |
| Selection / rewrite | `services/role_tailoring.py`, `services/bullet_rewrite.py` |
| Gap analysis | `services/skill_gaps.py` |
| Edits / restore / page fit | `services/answering.py`, `services/resume_edits.py`, `services/removal_targets.py` |
| Rendering | `domain/resume.py`, `domain/latex_render.py`, `adapters/*_compiler.py` |
| Models | `adapters/{gemini,anthropic,local,fallback,fake}_llm.py`, `core/providers.py` |
| Evals | `apps/api/evals/`, `apps/api/scripts/live_session_check.py` |
