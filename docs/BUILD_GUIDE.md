# Build guide: how this project is put together, phase by phase

This is a walkthrough you can follow to understand the whole codebase in the order it was
built, run each part, and prove to yourself it works. Each phase lists **what** was built,
**why**, the **files** to read, and a **check** you can run. The design reasoning behind each
choice is in [ARCHITECTURE_AND_DECISIONS.md](ARCHITECTURE_AND_DECISIONS.md) (referenced as D1-D15).

Paths are relative to `apps/api/src/resumepilot_api/` unless they start with `apps/`, `docs/`
or `deploy/`.

---

## 0. Run it first

```powershell
# Database + API (with pdflatex) in Docker
cd deploy
docker compose --profile app up -d --build
curl http://localhost:8000/ready            # {"status":"ready"}

# Web app
cd ..\apps\web
copy .env.local.example .env.local
npm install
npm run dev                                 # http://localhost:3000
```

`apps/api/.env` needs `JWT_SECRET` and `GEMINI_API_KEY`. With no key at all, the API uses the
deterministic fake model, so every screen still works offline. Recommended model settings:

```
LLM_MODE=auto
GEMINI_MODEL=gemini-3.6-flash
GEMINI_FALLBACK_MODELS=gemini-3.7-flash,gemini-3.5-flash-lite,gemma-4-31b-it
LOCAL_LLM_MODEL=qwen2.5:7b-instruct        # optional, needs Ollama running
```

Tests (Postgres must be up; `docker compose up -d` in `deploy/` starts only the DB):

```powershell
cd apps\api
python -m uv run ruff check src tests scripts evals
python -m uv run python evals/run_offline_evals.py     # hallucination-check eval, no network
python -m uv run pytest -q                              # 474 tests, ~40 s
cd ..\web; npm run typecheck; npm test
```

---

## Phase 1. Foundations: API, auth, data model

**What.** FastAPI app, JWT auth (argon2 password hashes), sessions (one job application each),
SQLAlchemy async models and Alembic migrations on Postgres 16 with pgvector.

**Why.** Everything else is per user and per session, so ownership has to be in the data model
from day one: every table that holds user data carries `user_id` (and `session_id`), and every
query filters by both (D13).

**Read.** `main.py`, `core/config.py`, `core/security.py`, `adapters/orm.py`,
`http/routers/auth.py`, `http/routers/sessions.py`, `apps/api/alembic/versions/`.

**Check.** `pytest tests/integration/test_sessions.py tests/integration/test_session_isolation.py`:
another user's session returns 404, not 403 (no existence leak).

---

## Phase 2. Ingestion: from an upload to searchable chunks

**What.** Upload → validate (extension allow-list, magic bytes, size) → store under
`storage/<user>/<sha256>.<ext>` → background job: parse (PDF, DOCX, LaTeX, Markdown, text) →
split into sections → chunk (~150 words, 30 overlap, never across a heading; MiniLM reads only 256 tokens) → embed (MiniLM,
local) → insert chunks with their vector and a `tsvector` → mark *Ready*.

**Why.** Hashed storage names make path traversal impossible and deduplicate re-uploads.
Committing chunks and the *Ready* flag in one transaction means a file is never "ready" with
half its chunks.

**Read.** `services/ingestion.py`, `services/parsing.py`, `domain/chunking.py`,
`domain/latex_strip.py`, `adapters/local_embedder.py`.

**Check.** `pytest tests/unit/test_chunking.py tests/integration/test_files.py`.

---

## Phase 3. Retrieval: hybrid search, then "send everything when it fits"

**What.** `services/retrieval.py` runs two searches over the session's chunks (pgvector cosine
and Postgres full-text) and merges them with Reciprocal Rank Fusion. `services/context.py`
decides whether retrieval is needed at all: if the whole corpus fits the model's budget it sends
every chunk (D7).

**Why.** The early version always retrieved top-8, and answers missed projects that were in the
files. For a corpus of one resume and a few notes, sending all of it is cheaper than being wrong.

**Read.** `services/retrieval.py` (`rrf_merge`, `keyword_query`), `services/context.py`.

**Check.** `pytest tests/unit/test_routing_and_retrieval_math.py`, and
`tests/integration/test_llm_choice.py::test_prompts_are_trimmed_to_fit_a_small_local_model`
(small window → retrieval mode; large window → every chunk).

---

## Phase 4. The model layer: ports, adapters, structured output

**What.** `ports/llm.py` defines `complete` / `stream`. Adapters: Gemini, Claude, local
(Ollama or any OpenAI-compatible server), and a fake. `services/structured.py` is the single
way to get typed JSON from any of them (D3).

**How `structured_call` works.**

```python
decision = await structured_call(
    llm,
    system=CLASSIFIER_SYSTEM,               # instructions only
    payload={"session": ctx, "request": text},  # untrusted text travels as data
    model=IntentDecision,                   # Pydantic model = the contract
    max_tokens=400,
    check=optional_semantic_check,          # raise ValueError("...") to trigger a retry
)
```

It sends a JSON Schema when the adapter supports it (Gemini, Ollama) at temperature 0, otherwise
JSON mode; validates; runs `check`; retries once with the exact error.

**Model chain (D10).** `adapters/gemini_llm.py` handles per-model quotas, retired models,
unsupported settings and a circuit breaker; `adapters/fallback_llm.py` falls back to the local
model only when the prompt fits it; `core/providers.py::select_llm` maps the user's picker choice
(auto / api / local).

**Check.** `pytest tests/unit/test_structured_and_rewrite.py tests/unit/test_gemini_llm.py tests/unit/test_fallback_and_budget.py`.

---

## Phase 5. The chat graph and the scope guard

**What.** `agent/graph.py` is a LangGraph `StateGraph`: `assistant → route → retrieve → generate`,
`route → tailor`, and a `canned` exit for fixed replies. Nodes push Server-Sent Events
(`status`, `sources`, `token`, `output`, `done`, `error`) through LangGraph's custom stream, and
`http/routers/chat.py` relays them to the browser. Per-request dependencies (user, model,
embedder, compiler) travel in the run config, not in graph state.

The assistant step (`services/assistant.py`) makes one structured decision (D4). The model labels
the request's `relevance` first (the job, the candidate's background, fit, the resume, interview
prep for this job, or `unrelated`) and whether the JD box holds a real `job_text`, then picks the
action, edit and page limit. Scope is the model's judgement, not a keyword list; the answer step
checks again (`status: "out_of_scope"`). A model failure is "couldn't interpret", never "off topic".

**Read.** `agent/graph.py`, `services/assistant.py`, `agent/prompts.py` (start with
`ASSISTANT_SYSTEM`'s SCOPE block), `http/routers/chat.py`, `http/sse.py`.

**Check.** `pytest tests/integration/test_chat.py tests/unit/test_assistant.py
tests/integration/test_grounding_guards.py`; live: `python evals/run_live_evals.py`, and
`python scripts/stress_test.py --llm api` (off-topic, fabrication, injection, odd JDs, long JDs,
retrieval and tailoring cases against a real model; writes a markdown report). For chat editing,
`python scripts/edit_e2e.py --llm api` holds one 26-turn conversation: it builds a resume, then
reorders and renames sections, edits bullets, skills and entry details, adds a summary and a
Certifications section, applies facts the user states, refuses invented ones, and undoes a change.
Each turn is checked against the saved version, not against the reply. Run either one inside the
API image (it has pdflatex), as `docs/evals/stress-test.md` shows.

---

## Phase 6. Grounded answers and the claim checker

**What.** For questions and interview prep, `services/grounded_answer.py` asks for
`{"status", "points": [{"text", "citations", "kind"}]}`; `services/claims.py` verifies each point
against the sources it cites; unverifiable points are dropped and counted (D5).

**Try it.** In a Python shell from `apps/api`:

```python
from resumepilot_api.services.claims import check_answer_point, check_rewrite
check_answer_point("You deployed it on Docker.", "fact", ["E1"], {"E1": "Built a Flask API."}, "q")
# Verdict(ok=False, reasons=["names not in cited sources: ['Docker']"])
check_rewrite("Wrote unit tests.", "Wrote unit and integration tests")
# Verdict(ok=False, reasons=["scope widened: ['integration']"])
```

**Check.** `pytest tests/unit/test_claims.py tests/integration/test_grounding_guards.py`;
`python evals/run_offline_evals.py` (39 labelled cases).

---

## Phase 7. The resume: typed model → LaTeX → PDF

**What.** `domain/resume.py` is the resume as Pydantic models (strict, bounded lengths).
`domain/latex_render.py` renders it, escaping every value, reusing the user's template when it
defines the expected macros, and bolding JD-matched skills (D11). Compilers run sandboxed.
`services/answering.py::tailor_events` measures pages on the real PDF and trims to fit (D12),
then saves an append-only version with `.tex`, PDF, JSON and warnings.

**Check.** `pytest tests/unit/test_tailoring.py tests/unit/test_page_limits.py tests/integration/test_tailor_and_outputs.py`.

---

## Phase 8. Tailoring for a specific role

**What.**
1. `services/tailoring_inventory.py` turns every upload into an inventory of entries with
   stable bullet IDs. `services/resume_import.py` imports the base resume (TeX or PDF).
2. `services/source_extraction.py` reads free-form notes the parser couldn't place (copy-only,
   "do not claim" sections removed, verified) (D8).
3. `services/role_tailoring.py`: requirement IDs → ranking of every entry (repaired, not
   rejected, on small slips) → skill IDs → code composes the resume (D6).
4. `services/bullet_rewrite.py` rewords the selected bullets; every rewrite is checked by
   `check_rewrite`; failures keep the original.
5. `services/answering.py::jd_skill_matches` picks the skills to emphasise.

Edits (`fit`, `remove`, `restore`) never regenerate the resume: they operate on the selected
version's JSON (`services/resume_edits.py`, `services/removal_targets.py`).

**Check.** `pytest tests/unit/test_role_tailoring.py tests/integration/test_role_tailoring_flow.py tests/integration/test_resume_revisions.py`.

---

## Phase 9. Skill-gap analysis

**What.** `services/skill_gaps.py`: two structured calls (pick requirement IDs; assess all
requirements against fact IDs), code-side repair and rendering (D9).

**Check.** `pytest tests/unit/test_skill_gaps.py tests/integration/test_skill_gaps.py`.

---

## Phase 10. Web app, deployment, CI

**What.** Next.js 16 / React 19 app (`apps/web`): session setup (JD, base resume, context
files), then the tailor workspace (chat on the left, PDF versions on the right, model picker).
`deploy/` has the API image (Python + TeX Live), the web image, a dev compose file and a
production compose file with Caddy for HTTPS. `.github/workflows/ci.yml` lints, runs the
offline eval, migrates, tests, type-checks, tests and builds the web app, and builds both images.

**Check.** `cd apps/web; npm run typecheck; npm test; npm run build`.

---

## Phase 11. Evaluate against the real model

```powershell
cd apps\api
# 1. Labelled scope decisions + grounded QA on a synthetic candidate (~45 model calls)
python -m uv run python evals/run_live_evals.py --llm api --markdown ..\..\docs\evals\live-eval.md

# 2. Your own session, unchanged: clones it, swaps in a JD, runs real messages, deletes the clone
python -m uv run python scripts/live_session_check.py --session-id <uuid> --jd-file elip.txt --pdf out.pdf
```

When a live run shows a failure, add it to `apps/api/evals/datasets/claims.jsonl` (if the
checker should catch it) or to `scope.jsonl` / `qa.json`, fix, and rerun both evals.

---

## Debugging recipes

| Symptom | Look at |
|---|---|
| "I couldn't interpret that request" | `docker logs resumepilot_api` → `scope_decision` / `structured_output_invalid`; usually quota or an overloaded model |
| An answer left statements out | log lines `answer_point_rejected reasons=[...]` |
| A project is missing from the resume | `source_extraction file=... proposed=N kept=M`, then `role_selection entries=...` |
| Bullets weren't reworded | `bullet_rewrite_rejected reasons=[...]` |
| Slow | `Gemini busy (503, model)`: the breaker skips that model for 5 minutes; set fallbacks |
| Daily limit messages | add models to `GEMINI_FALLBACK_MODELS`, or choose Local in the picker |

## Recipe: adding a new capability (e.g. a cover-letter outline)

1. Add an intent value to `Decision` in `services/assistant.py` and describe it in
   `CLASSIFIER_SYSTEM`; add examples to `evals/datasets/scope.jsonl`.
2. Write the prompt in `agent/prompts.py` starting with `SCOPE_POLICY`.
3. Define the output as a Pydantic model and call `structured_call` with a `check` that
   validates IDs and claims via `services/claims.py`.
4. Add a node (or a branch in `generate`) in `agent/graph.py`.
5. Unit tests with a scripted model; an integration test through `/messages`; a live eval case.
