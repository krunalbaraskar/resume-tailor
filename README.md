# Resume Tailor

Tailor your resume to a job description, using only what is in your own files.

Upload your resume (LaTeX, PDF, Word, Markdown or text) and project notes, paste a job description,
and ask for a tailored resume, a skill-gap analysis or interview prep. The model can only use your
files: every answer cites its sources, and unsupported facts, links and metrics are
removed before a PDF is built from your own LaTeX template.

## How it works

```
browser ── Next.js ──► FastAPI ──► Postgres + pgvector
                          │
                          ├─ LangGraph:  guard → route → retrieve → generate | tailor | canned
                          ├─ model:      Gemini or Claude (swappable adapters), or a fake for tests
                          └─ PDF:        structured JSON → your LaTeX template → pdflatex
```

Code layout: `apps/api` (FastAPI), `apps/web` (Next.js), `deploy` (Docker and compose files).

### 1. Set up a session, then tailor

Opening a session shows only the setup, in three parts:

- **Job description:** paste the posting you are applying to.
- **Your current resume:** your own resume as a PDF or a LaTeX (`.tex`) file. The new resume is built
  *on top of it*. A `.tex` file also supplies the exact style. There is one per session, and uploading
  another replaces it.
- **Project files and context:** notes, project write-ups, cover letters (`.md`, `.txt`, `.docx`, `.pdf`, `.tex`).

When the job description is saved and at least one file is *Ready*, **Start tailoring** opens the
tailor workspace: the chat on the left and the resume, as a PDF, on the right (40% of the screen). The
first visit starts by building the resume. Every version stays available as a tab, and the facts the
check removed ("not in your files") are shown as one slim bar above the preview.

When you upload a file, the API stores it under a safe name, checks it really is the type it claims
to be, extracts the text (a `.tex` file is stripped of its LaTeX commands) and cuts it into chunks of
about 300 words that never cross a section heading. Each chunk gets an embedding vector and a
full-text index entry in Postgres. The status goes from *Processing* to *Ready*. Your current resume is
searchable like every other file, and it is also given to the model whole as the starting point.

### 2. Every chat message runs through one graph

![How one chat message moves through the graph](docs/chat-graph.png)

The picture shows the path of one message. Each box is a step in the LangGraph graph
(`apps/api/src/resumepilot_api/agent/graph.py`) and each arrow says when that route is taken.
The diagram shows the graph paths. Scope and intent now use one model interpretation on every request; there are no keyword shortcuts.

| Step | What it does |
|---|---|
| **guard** | The LLM uses the shared system scope policy, JD, source context, current resume entries and recent conversation to decide whether the request is valid, which task it needs, its page limit and any entries to remove. Only empty/oversized input and invalid decision schemas are rejected by code. Model unavailability is reported separately from an off-topic decision. |
| **route** | Executes the task selected by the model: `tailor`, `gap`, `prep` or `qa`. No regex or keyword router overrides the decision. It checks session ownership and asks for a JD when the selected task needs one. |
| **retrieve** | QA and interview preparation use vector/full-text retrieval filtered by user and session. Skill-gap comparison instead reads the complete ready upload inventory; a missing search result cannot establish a skill gap. |
| **generate** | QA/preparation answers require verified source excerpts. Skill gaps use structured requirement-to-evidence assessments, validated source IDs, and separate documented, partial and preparation findings with citations. |
| **tailor** | Creates a new resume, or applies a selected edit to the existing version. Removing entries and fitting pages preserve the current content and skip whole-resume regeneration. Every accepted result becomes a new version. |
| **canned** | The single exit for fixed replies: refusals, "paste the job description first", "upload a file first" and "the model declined". It saves the exchange and answers without calling the model. |

Replies reach the browser as Server-Sent Events (`status`, `sources`, `token`, `output`, `done`,
`error`), which is how the chat shows "Searching your files…" and then the verified text.

A few example paths:

| Message | Path | Model calls |
|---|---|---|
| "Which of my projects used FastAPI?" | guard → route → retrieve → generate | 2 |
| "Tailor my resume for this JD" | guard → route → tailor | Bounded ranking calls across all source entries |
| "What skills am I missing and what should I study?" | guard → route → retrieve → generate | Bounded comparisons across selected JD requirements and all source facts |
| "Tailor my resume" with no job description | guard → route → canned | 1 |
| "Write me a poem" | guard → canned | 1 |

Deletion targets are extracted from the current request separately from the available entry list.
Model row IDs cannot authorize a deletion. If a named entry is absent, unrelated content stays intact.
"Restore my default good resume" copies the latest complete saved document and PDF without model
regeneration. Incomplete saved drafts remain viewable, but are flagged and skipped as automatic
editing bases; the preview offers a restore action. Already-satisfied edits do not create new versions.

Older versions without a structured snapshot are recovered from their saved generated LaTeX with
a lossless body check. Chat edits use the version selected in the PDF preview.

Page-limit and removal edits to an existing version use one interpretation call and then code
applies the selected operation. Page fitting measures the compiled PDF, trims and recompiles until
the limit is met, retaining all entries and at least one bullet per entry. It tries compact layout
before trimming bullets. If compilation, content preservation or verification fails, the previous version remains available and
no successful new version is reported. Answers may need one additional source-selection repair call.

### 3. How the tailored resume is built

1. **Gather evidence.** Read every ready original upload into an owned source inventory. Keep
   employer/project boundaries, metadata, metrics and source IDs. Collapse conservative duplicate
   variants of the same contribution within one entry.
2. **Select for the role.** The model chooses JD requirement IDs, ranks all source entries in small
   batches, and selects the strongest projects, work results and documented skills. Local Ollama
   decisions use JSON Schema. A new build selects from the originals, including projects omitted
   by an earlier generated version.
3. **Validate and compose.** Reconstruct the resume from selected source IDs. Identity, education,
   titles and dates remain original; selected bullets cannot move between owners. The JD cannot
   supply candidate experience. Unknown IDs, empty entries and failed plans are withheld.
4. **Render.** Our code escapes every value, so text can never become LaTeX commands, and fills your
   own template's styling (or a built-in default if yours doesn't fit).
5. **Compile.** `pdflatex` runs in a locked-down sandbox: no shell commands, no reading files outside
   its temporary folder, and a time limit. If your template fails to compile, the default style is
   used and you are told.
6. **Save a version.** Each run is stored as version 1, 2, 3… with its `.tex`, its PDF and any
   warnings. The PDF is served only to its owner.

### Why it is built this way

- **Grounded:** the model only sees your files, and the fact check removes what it can't prove.
- **Safe:** user input is always data, never instructions or LaTeX. Every database query is scoped to
  the signed-in user, and rate limits protect login, chat and uploads.
- **Swappable:** the model, the embedder and the LaTeX engine are adapters. Tests run with fakes, with
  no API key and no LaTeX installed.

## Run it locally

Needs Docker, Python (managed by `uv`) and Node 22.

```powershell
# 1. database (and, optionally, the API with LaTeX inside)
cd deploy
docker compose up -d                        # database only
docker compose --profile app up -d --build  # database + API with pdflatex (PDFs work)

# 2. API on your machine (skip if you started it in Docker above; no PDFs without LaTeX installed)
cd ../apps/api
copy ..\..\.env.example .env                # then set JWT_SECRET and GEMINI_API_KEY
python -m uv sync
python -m uv run alembic upgrade head
python -m uv run python -m resumepilot_api  # http://localhost:8000/docs

# 3. web app
cd ../web
copy .env.local.example .env.local
npm install
npm run dev                                 # http://localhost:3000  (use localhost, not 127.0.0.1)
```

With no API key set, the API uses a fake model so everything still runs end to end.

## Use a local model (optional)

The AI can run on your own computer instead of, or as a backup for, the cloud API. Cloud free tiers
have small daily limits (for example 20 requests a day per model), and a local model has none.

1. **Install Ollama** (https://ollama.com, or `winget install Ollama.Ollama`) and download a model.
   For a laptop GPU with 6 GB of video memory, a 7B model fits well:
   ```powershell
   ollama pull qwen2.5:7b-instruct
   ```
   (Smaller and faster: `llama3.2:3b` or `qwen2.5:3b`. More capable if you have 12 GB or more: `qwen2.5:14b-instruct`.)
2. **Turn it on** in `apps/api/.env`, then restart the API:
   ```
   LOCAL_LLM_MODEL=qwen2.5:7b-instruct
   LLM_MODE=auto
   ```
   Restart: `cd deploy; docker compose --profile app up -d --force-recreate` (or restart `python -m resumepilot_api`).
   Inside Docker, `localhost` is switched to your computer automatically, so the same setting works both ways.
3. **Choose in the app.** In the tailor workspace a **Model** picker appears:

   | Choice | What it does |
   |---|---|
   | **Auto** | Uses the cloud API; if it is out of quota, overloaded or down, the local model answers instead |
   | **API** | Cloud only |
   | **Local** | Your computer only (nothing leaves it) |

   Your choice is remembered. An option that can't be used right now is greyed out and says why (for
   example "Not running. Start Ollama."). Each answer shows which model produced it.

Things to know:
- A local model's context window is small, so the app fits each prompt to it automatically (fewer
  retrieved passages, a shorter job description). `LOCAL_LLM_NUM_CTX` sets the window (default 8192).
- Local 7B models are usually weaker than a large cloud model at following strict instructions. The
  fact check, the page-limit trimming and the JSON mode keep resume building reliable either way.
- Other servers work too: for LM Studio, llama.cpp's `llama-server` or vLLM, set
  `LOCAL_LLM_API=openai` and `LOCAL_LLM_BASE_URL=http://localhost:1234/v1` (use your server's address).

## Grounding and production checks

The live Ollama evaluation, before/after results, test rationale and deployment limits are in
[Grounding evaluation](docs/grounding-evaluation.md). Chat replies are checked before any model text
is displayed. When a small model cannot copy source text reliably, a bounded repair selects passage
IDs and the app renders the original text. Unsupported claims and ambiguous scope decisions are
withheld. Skill gaps use a separate cross-source comparison over the ready upload inventory;
missing documentation does not prove a missing ability. The real-model regression and its
reasoning checks are in [Skill-gap evaluation](docs/skill-gap-evaluation.md).

Production startup rejects fake adapters, missing model configuration, weak secrets and disabled
scope/rate controls. `/health` checks liveness; `/ready` checks database and required local-model
availability. Set `MAX_CONCURRENT_GENERATIONS=1` for a small Ollama host; the default is 4 per API
process. `GENERATION_TIMEOUT_SECONDS` defaults to 360.

## Tests

```powershell
cd apps/api; python -m uv run ruff check src tests; python -m uv run pytest   # needs the database up
cd apps/web; npm run typecheck; npm test
```

CI (`.github/workflows/ci.yml`) runs the same checks and builds both Docker images.

## Deploy to a server

One small Linux server with Docker is enough. Caddy serves the site over HTTPS and routes `/api` to the
API, so the browser only ever talks to one address.

1. Point a domain (for example `resume.example.com`) at the server and open ports 80 and 443.
2. On the server:
   ```bash
   git clone <your repo> && cd resume-tailor/deploy
   cp .env.prod.example .env.prod      # set SITE_ADDRESS, POSTGRES_PASSWORD, JWT_SECRET, GEMINI_API_KEY
   docker compose -f docker-compose.prod.yml --env-file .env.prod up -d --build
   ```
3. Open `https://resume.example.com`. Caddy fetches the certificate automatically.

Notes:
- The API refuses to start in production with a weak `JWT_SECRET` (under 32 characters).
- Rate limits: login/register 10 per minute per IP, chat 20 and uploads 30 per minute per user.
  The counters live in the API process; with more than one API instance, move them to Redis.
- Back up the `pgdata` (database) and `apidata` (uploaded files) volumes.
- Updating: `git pull`, then rerun the `up -d --build` command. Migrations run on API start.
- Embeddings use a local model (downloaded on first start, about 90 MB), so the first start is slow.
- Plan for about 2 GB of RAM for the API (PyTorch) plus the database and web app.
