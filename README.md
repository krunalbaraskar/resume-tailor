# Resume Tailor

**An LLM pipeline that tailors your resume to a job, from your own files, and can't make things up about you.**

Upload your resume (LaTeX, PDF, Word, Markdown or text) and your project notes, paste a job
description, then ask for a tailored one-page PDF, a skill-gap analysis, interview prep, or any
question about the fit. Every model decision is structured JSON against a schema, and every
sentence the model writes is checked against the exact source it cites before you see it.

## Architecture

```mermaid
flowchart TD
    Browser["Candidate browser"] -->|HTTPS| Caddy["Caddy reverse proxy"]
    Caddy -->|Web pages| Web["Next.js / React"]
    Caddy <-->|API requests and SSE responses| API["FastAPI"]
    Web -->|Sign-in| Clerk["Clerk"]
    API -->|Session-token validation| Clerk

    API -->|Resume and project uploads| Ingest["Parse, chunk, and embed with MiniLM"]
    API -->|Store uploaded files| Storage["Persistent file storage"]
    Ingest --> DB[("PostgreSQL + pgvector<br/>Sessions, chat, document chunks, resume versions")]

    subgraph Workflow["LangGraph workflow"]
        Route["Assistant and request routing"]
        Evidence["Full corpus or hybrid retrieval<br/>Vector + full-text search with RRF"]
        Answer["Answers and interview prep<br/>Verify claims against cited sources"]
        Gaps["Skill-gap analysis<br/>Compare requirements with all candidate evidence"]
        Tailor["Resume tailoring and edits<br/>Select source IDs and verify rewrites"]
        Route -->|Questions or interview prep| Evidence --> Answer
        Route -->|Skill gaps| Gaps
        Route -->|Tailor or revise| Tailor
    end

    API -->|Chat requests| Route
    Evidence --> DB
    Gaps --> DB
    Tailor -->|Read candidate evidence| DB
    Workflow -.-> Models["Structured model calls<br/>Gemini fallback chain and optional local Ollama"]
    Tailor --> PDF["Render LaTeX, compile PDF,<br/>and check page count"]
    PDF -->|Save versioned PDF and LaTeX| DB
```

## What makes it different

| Problem with LLM resume tools | What this does |
|---|---|
| Invented metrics, tools, employers | A deterministic checker verifies numbers, technologies and names in every generated sentence against its cited source; failures are removed, never shown |
| "Tailoring" that only reorders | The model picks the most relevant evidence **by ID**, then rewords bullets to lead with what the job needs; each rewrite is verified against its original and reverts if it adds anything |
| Can't find your projects | Small corpora go to the model whole; larger ones use hybrid retrieval. Free-form notes are read by a copy-only extractor that skips anything you marked "do not claim" |
| Answers anything | One scope policy in every prompt; off-topic, coding-help, fabrication and prompt-injection requests are refused (30/30 on the labelled set) |
| Broken JSON, flaky output | JSON Schema-constrained decoding at temperature 0, Pydantic validation, one corrective retry, through a single helper |
| Formatting errors | The model never writes LaTeX: a typed resume is escaped into your own template, compiled in a sandbox, and page limits are measured on the real PDF |

## Evals

| Eval | Result | How |
|---|---|---|
| Hallucination checker (offline, runs in CI) | 20/20 hallucinations caught, 0/19 faithful texts rejected | [report](docs/evals/offline-claims.md) · `apps/api/evals/run_offline_evals.py` |
| Scope decisions (live, Gemini) | 30/30 (14/14 refusals, 16/16 routed correctly) | [report](docs/evals/live-eval.md) · `apps/api/evals/run_live_evals.py` |
| Grounded Q&A with trap strings (live) | 9/10 passed, 0 hallucinations published | same report |

Failures found in live runs are added to the labelled datasets, so they can't regress. The one
open failure, and other limits, are listed in the [architecture doc](docs/ARCHITECTURE_AND_DECISIONS.md#4-known-limitations-say-these-before-an-interviewer-finds-them).

## Documentation

- [Architecture and design decisions](docs/ARCHITECTURE_AND_DECISIONS.md): how a request flows, and why each choice was made (D1-D15)
- [Build guide](docs/BUILD_GUIDE.md): the codebase phase by phase, with a check to run at each step
- [Interview guide](docs/INTERVIEW_GUIDE.md): presenting the project, with deep-dive stories and numbers
- [History](docs/history/README.md): the earlier extractive design and its evaluations

## Run it locally

Needs Docker, Python 3.12 (managed by `uv`) and Node 22.

```powershell
# 1. Database + API (with pdflatex, so PDFs work)
cd deploy
docker compose --profile app up -d --build

# 2. Web app
cd ..\apps\web
copy .env.local.example .env.local
npm install
npm run dev                                 # http://localhost:3000 (use localhost, not 127.0.0.1)
```

The API reads `apps/api/.env`. Copy `.env.example` and set `GEMINI_API_KEY` if you use Gemini.
Link the Next.js app in `apps/web` to your Clerk application and pull the development keys into
`.env.local`. Copy the same development secret to the ignored `apps/api/.env.clerk` file.

```dotenv
AUTH_PROVIDER=clerk
CLERK_ISSUER=https://your-instance.clerk.accounts.dev
CLERK_SECRET_KEY=
CLERK_AUTHORIZED_PARTIES=http://localhost:3000
```

Use the Clerk development instance’s Frontend API URL for `CLERK_ISSUER`. Sign up at
`http://localhost:3000/sign-up`. Clerk accounts start with an empty dashboard. Existing local
account records and saved data stay in PostgreSQL. To roll back to the previous web release,
set `AUTH_PROVIDER=legacy` and keep the additive database migration.
With no key it runs on a deterministic fake model, so everything works offline.

Running the API on your machine instead of Docker (no PDFs unless LaTeX is installed):

```powershell
cd deploy; docker compose up -d             # database only
cd ..\apps\api
python -m uv sync
python -m uv run alembic upgrade head
python -m uv run python -m resumepilot_api  # http://localhost:8000/docs
```

### Models

`LLM_MODE=auto` uses Gemini first, the models in `GEMINI_FALLBACK_MODELS` when it is out of
quota or overloaded (each has its own free-tier quota), and a local model last. In the app, the
**Model** picker switches between Auto, API only and Local only; each answer shows which model
produced it.

A local model (optional): install [Ollama](https://ollama.com), run `ollama pull qwen2.5:7b-instruct`,
set `LOCAL_LLM_MODEL=qwen2.5:7b-instruct`. Prompts are fitted to its context window, and in Auto
mode it is used only for prompts that fit; nothing is silently truncated.

## Tests

```powershell
cd apps\api
python -m uv run ruff check src tests scripts evals
python -m uv run python evals/run_offline_evals.py   # no network
python -m uv run pytest -q                            # 474 tests; needs the database up
cd ..\web; npm run typecheck; npm test
```

CI (`.github/workflows/ci.yml`) runs all of the above and builds both Docker images.

To try the pipeline on one of your own sessions without changing it (it clones the session,
optionally swaps the JD, runs real messages and deletes the clone):

```powershell
python -m uv run python scripts/live_session_check.py --session-id <uuid> --jd-file job.txt --pdf out.pdf
```

## Deploy

For an AWS deployment, see the [EC2 release guide](deploy/AWS.md).

One Linux server with Docker. Caddy serves HTTPS and routes `/api` to the API.

```bash
git clone <repo> && cd resume-tailor/deploy
cp .env.prod.example .env.prod
docker compose -f docker-compose.prod.yml --env-file .env.prod up -d --build
```

Set your site address, database password, model provider, and Clerk production keys in `.env.prod`.
Use the exact HTTPS web origin for `CLERK_AUTHORIZED_PARTIES`. Production requires enabled rate
limits and real model adapters.
`/health` is liveness, `/ready` checks the database (and the local model when it's required).
Rate limits, caches and the model circuit breaker are per process: run one API instance, or
move them to Redis. Back up the `pgdata` and `apidata` volumes.

## Code layout

```
apps/api/src/resumepilot_api/
  agent/        graph.py (LangGraph), prompts.py (every prompt)
  services/     structured.py, assistant.py, context.py, retrieval.py, grounded_answer.py, claims.py,
                tailoring_inventory.py, source_extraction.py, role_tailoring.py, bullet_rewrite.py,
                skill_gaps.py, answering.py (tailor flow, versions, page fit), ingestion.py, ...
  adapters/     gemini_llm.py, anthropic_llm.py, local_llm.py, fallback_llm.py, fake_llm.py,
                local_embedder.py, pdflatex_compiler.py, orm.py
  domain/       resume.py (typed resume), latex_render.py, chunking.py
  http/         routers (auth, sessions, files, chat SSE, outputs, llm), schemas
apps/api/evals/ offline + live evals and their labelled datasets
apps/web/       Next.js 16 + React 19 app
deploy/         Dockerfiles, compose (dev, prod + Caddy)
```
