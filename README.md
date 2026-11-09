# Resume Tailor

Tailor your resume to a job description, using only what is in your own files.

Upload your resume (LaTeX, PDF, Word, Markdown or text) and project notes, paste a job description,
and ask for a tailored resume, a skill-gap analysis or interview prep. The model can only use your
files: every answer cites its sources, and skills, links and numbers that are not in your files are
removed or flagged before a PDF is built from your own LaTeX template.

## How it works

```
browser ── Next.js ──► FastAPI ──► Postgres + pgvector
                          │
                          ├─ LangGraph:  guard → route → retrieve → generate | tailor | canned
                          ├─ model:      Gemini or Claude (swappable adapters), or a fake for tests
                          └─ PDF:        structured JSON → your LaTeX template → pdflatex
```

Code layout: `apps/api` (FastAPI), `apps/web` (Next.js), `deploy` (Docker and compose files).

### 1. Your files become searchable

When you upload a file, the API stores it under a safe name, checks it really is the type it claims
to be, extracts the text (a `.tex` file is stripped of its LaTeX commands) and cuts it into chunks of
about 300 words that never cross a section heading. Each chunk gets an embedding vector and a
full-text index entry in Postgres. The status goes from *Processing* to *Ready*. Your first `.tex`
file is also kept whole, as the style template for the tailored resume.

### 2. Every chat message runs through one graph

![How one chat message moves through the graph](docs/chat-graph.png)

The picture shows the path of one message. Each box is a step in the LangGraph graph
(`apps/api/src/resumepilot_api/agent/graph.py`) and each arrow says when that route is taken.
The outline of a box shows when it calls the model: solid teal always, dashed teal only for unclear
messages, plain never.

| Step | What it does |
|---|---|
| **guard** | Decides whether the message is about your resume or the job at all. Rules run first (length 5 to 4,000 characters, a blocklist of unrelated requests, prompt-injection phrases). A small model classifier is asked only when the rules can't tell. A refused message goes to `canned`. |
| **route** | Picks the task: `tailor`, `gap` (skill gaps), `prep` (interview preparation) or `qa` (a question about your experience). Keyword rules decide when exactly one task matches. Only a message that matches several, such as "what am I missing and what should I study?", costs one small model call. If that call fails, the keyword order is used. `route` also loads the session and sends tailor, gap and prep to `canned` when no job description has been saved. |
| **retrieve** | Searches your files with vector search and full-text search, merges the two rankings (Reciprocal Rank Fusion) and keeps the best chunks. Every query is filtered by user **and** session, so one person's files can never reach another's answer. No evidence found goes to `canned`. |
| **generate** | Streams the answer to the browser as it is written, citing the chunks it used (`[E1]`, `[E2]`, shown as "sources used"). The prompt tells the model to use only that evidence. If the model declines, the turn goes to `canned`. |
| **tailor** | Builds the resume (see below). |
| **canned** | The single exit for fixed replies: refusals, "paste the job description first", "upload a file first" and "the model declined". It saves the exchange and answers without calling the model. |

Replies reach the browser as Server-Sent Events (`status`, `sources`, `token`, `output`, `done`,
`error`), which is how the chat shows "Searching your files…" and then the live text.

A few example paths:

| Message | Path | Model calls |
|---|---|---|
| "Which of my projects used FastAPI?" | guard → route → retrieve → generate | 1 |
| "Tailor my resume for this JD" | guard → route → tailor | 1 |
| "What skills am I missing and what should I study?" | guard → route → retrieve → generate | 2 (the pick, then the answer) |
| "Tailor my resume" with no job description | guard → route → canned | 0 |
| "Write me a poem" | guard → canned | 0 |

### 3. How the tailored resume is built

1. **Gather evidence.** Search your files for the parts most relevant to the job description (24 chunks).
2. **Ask for JSON, never LaTeX.** The model fills a fixed structure (header, education, experience,
   projects, skills, achievements). If the reply isn't valid JSON, it gets one corrective retry.
3. **Fact check.** Skills, project technologies, contact details and links must appear in your own
   files, or they are removed and listed under "Please review". Numbers that aren't in your files are
   flagged. The model cannot invent a skill that ends up on your resume.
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
