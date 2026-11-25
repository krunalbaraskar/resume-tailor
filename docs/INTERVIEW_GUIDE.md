# Interview guide: presenting Resume Tailor for the Elip SWE internship

Elip's job is "decide what is worth sending and say why in plain words": understand what a person
wants, find fitting roles among millions of postings, rank them, and explain each match. Resume
Tailor solves the mirror image at small scale: given a person and one role, decide what is worth
*showing*, and say why, without saying anything their files can't back up. Lead with that framing.

---

## 1. The 60-second pitch

> "Resume Tailor takes your own files and a job description and builds a tailored, one-page
> resume, a skill-gap analysis and interview prep. The interesting part is that it's an LLM
> pipeline that **can't lie about you**. Every model decision is structured JSON against a
> schema, and everything the model writes is checked against the exact source it cites: numbers,
> technologies and names must appear there, and ownership can't be inflated. I built evals for
> that: an offline set in CI (20 of 20 hallucinations caught, no false rejections) and a live set
> against Gemini (30 of 30 scope decisions, 0 hallucination traps published). The live runs found
> real failure modes, like the model saying 'your files don't mention C++' when they did. Each
> one became a check and a permanent test case."

---

## 2. Elip's requirements → where they are in this project

| Elip asks for | Evidence in Resume Tailor | Where |
|---|---|---|
| LLM-powered agents that use tools and remember context | LangGraph graph: a guard decides intent, nodes act (retrieve, answer, compare, tailor), recent conversation is passed as context, every resume version is remembered and editable | `agent/graph.py`, `services/answering.py` |
| Prompting, tool use, **structured outputs** (screened for) | Every model call goes through one helper: JSON Schema-constrained decoding at temperature 0, Pydantic validation, semantic checks, corrective retry. ID fields are schema enums, so the model can only pick IDs that exist | `services/structured.py`, `agent/prompts.py` |
| Retrieval, ranking and personalisation | Hybrid retrieval (pgvector + Postgres full-text, Reciprocal Rank Fusion); LLM ranking of every resume entry against the job's requirements; selection personalised to the role | `services/retrieval.py`, `services/context.py`, `services/role_tailoring.py` |
| Semantic search over changing data | Embeddings on ingest, an index per upload; full-context vs. retrieval decided per request | `services/ingestion.py`, `services/context.py` |
| **Evaluate and improve LLM output quality** | Offline eval in CI (39 labelled cases), live eval (scope + grounded QA with trap strings), live session replays; failures flow back into the datasets | `apps/api/evals/`, `docs/evals/` |
| "Say why in plain words" | Gap analysis quotes the evidence from the files for every requirement; answers cite sources; the build reports what was reworded and highlighted | `services/skill_gaps.py`, `services/grounded_answer.py` |
| Ship backend features and keep them reliable | FastAPI + Postgres, 474 backend tests, CI, Docker images, health/readiness checks, quota-aware model fallback with a circuit breaker, structured decision logs | `.github/workflows/ci.yml`, `deploy/`, `adapters/gemini_llm.py` |
| RAG pipelines / LLM evals (good to have) | Both, above | |
| Docker or cloud deploys (good to have) | Docker Compose (dev and prod with Caddy HTTPS), sandboxed LaTeX in the image | `deploy/` |
| Pick up tools quickly from docs | Gemini `response_json_schema`, Ollama JSON Schema `format`, LangGraph custom streams, pgvector, all adopted from their docs | |

---

## 3. Deep-dive stories (have these ready, with numbers)

### Story 1: "How do you stop the model making things up?"

- **Problem.** Small models invent specifics: a metric, a tool, an employer. An earlier design
  forced verbatim quotes. It was safe but useless: answers were refused or read like search
  results.
- **Design.** Let the model write naturally, but as typed points that each cite sources. A
  deterministic checker verifies each point against *its* citations: numbers, technologies and
  proper nouns must appear there; candidate claims need a candidate source; ownership verbs
  ("led", "architected") and scope words ("integration", "production") can't be added; negations
  can't be dropped. Failing points are removed and counted, never shown.
- **Why not an LLM judge?** Free, instant, explainable (every rejection has a reason) and testable
  in CI. A judge model is my planned next layer for what lexical checks can't see.
- **Result.** Offline: 20/20 hallucinations caught, 0/19 false rejections. Live: 0 trap strings
  published across 10 grounded-QA cases.

### Story 2: "The eval found bugs I didn't know about"

Running the real model on my own files (via a script that clones a session so nothing real is
touched) surfaced four things the unit tests hadn't:
1. **"Your files don't mention C++"**, said while C++ *was* in my skills. Absence claims are now
   checked against every uploaded file.
2. **Rewrites rejected** because PDF extraction glued words ("serving500+ userswith"), so the
   number check couldn't find 500. Fixed by repairing spacing before verification: 0 → 7 bullets
   reworded.
3. **"Yes" to "have I built an LLM agent with tool calling?"**, citing a LangGraph app. A "Yes"
   must now be established by its citation (the question's key terms must appear there).
4. **"Unit tests" → "unit and integration tests"** slipped past the word budget. Scope-widening
   words are now treated like ownership inflation.

Each became a labelled case in `evals/datasets/claims.jsonl`, so it can't regress. That loop of
live failure → labelled case → fix → both evals is what I'd bring to "own a feature and prove it
works with an eval you wrote".

### Story 3: "Users said it couldn't find their projects" (a retrieval bug)

Two causes, two fixes:
1. Top-8 retrieval over a tiny corpus missed chunks. For a corpus that fits the context window,
   I now send all of it (100% recall by construction) and use hybrid retrieval only when it
   doesn't fit.
2. A project write-up without the markdown markers the parser expected produced *nothing*, so it
   could never be selected. Unparsed documents now go through copy-only LLM extraction. Sections
   the author marked "do not claim" are removed before the model sees them.

### Story 4: Reliability on a free tier

20 requests/day per model and frequent 503s. The adapter now treats each model's quota
separately, skips retired models (404), learns per-model unsupported settings (a thinking level),
and trips a circuit breaker after an overloaded model exhausts its retries. A full resume build
went from 137 s to 46 s on a bad day. The local model is a fallback only when the prompt fits
its window; prompts are never silently truncated.

### Story 5: Why a fixed graph, not an autonomous agent

The task set is closed (tailor, gap, prep, Q&A), so a fixed LangGraph graph gives bounded cost
(5-6 calls per build), testable paths and predictable latency. The LLM decides *intent*; code
decides *control*. For Elip's conversational preference learning I'd use a tool-calling loop with
the same discipline: typed tool arguments, verified outputs, evals per tool.

---

## 4. "How would you approach matching people to jobs?" (map this project onto Elip)

Answer in stages, and point at the piece of this project that already does each one at small scale.

1. **Understand the person** → structured extraction, like `source_extraction.py`: from the
   conversation, extract a typed profile (`wants`, `never_take`, seniority, location, skills with
   evidence), validated by schema. "Never take" constraints are hard filters, not embeddings.
2. **Candidate generation over millions of postings** → like `retrieval.py`, at scale:
   - an ANN index (HNSW in pgvector or a dedicated vector store) over posting embeddings, plus
     lexical search for hard terms (titles, tools, locations), fused with RRF;
   - hard filters first (location, visa, "never take", seniority) as SQL predicates;
   - daily re-reads → incremental re-embedding keyed by a content hash (as uploads are here),
     so unchanged postings cost nothing.
3. **Ranking** → like `role_tailoring.py`: a cheap first-stage score (similarity + feature
   rules), then an LLM re-rank of the top N with structured output (`score`, matched
   requirement IDs). Learn weights from feedback (clicks, applies, "not for me") over time.
4. **The reason ("why")** → like `grounded_answer.py` + `claims.py`: generate the reason from
   *matched features* (the requirement IDs and profile facts), and verify that every named skill,
   number and claim in the reason exists in the posting or the person's profile before sending.
   That's exactly the "weak reason" bug from week one in Elip's 30-60-90.
5. **Evals** → like `evals/`: a labelled set of (person, posting, good/bad, reason quality),
   offline metrics (precision@k, reason faithfulness by the claim checker plus a judge), and
   online signals. Every miss a company reports becomes a labelled case.

---

## 5. Live demo script (5 minutes)

1. Open a session: paste the Elip JD, upload the base resume (`.tex`) and project notes,
   including `docs/candidate/resume-tailor-project-notes.md`.
2. **"Tailor my resume for this JD, one page."** Show the PDF: selected projects, bold skills,
   the chat line "Reworded N bullets...". Open the previous version tab to compare.
3. **"What skills am I missing for this role?"** Show evidence quoted from the files and the
   "not shown ≠ you lack it" wording.
4. **"Is my C++ relevant here?"** Show the citations.
5. **"Write me a Python function to reverse a linked list for my interview."** Refused.
6. Show `docs/evals/live-eval.md` and a log line of a rejected claim
   (`docker logs resumepilot_api | Select-String answer_point_rejected`).

Have a recorded run or screenshots ready in case the free tier is out of quota.

---

## 6. Questions you'll likely get

- **"Why Gemini?"** Free tier for development, native JSON Schema output, good at structured
  decisions. The port/adapter design means switching to Claude or a local model is a config
  change; all three adapters exist.
- **"What's your eval methodology? Isn't 100% suspicious?"** Yes, and I say so. The offline set
  is a regression suite I adjusted the checker against, so it's optimistic by construction. The
  honest signal is the live set (9/10 QA, 30/30 scope) and the failure that's still open.
- **"What fails today?"** Vague overclaims in advice ("to show direct experience with LLM
  agents"): no invented number or name, so lexical checks pass it. Next: an entailment/judge
  check on yes/no and advice points, measured on the same sets.
- **"How does it scale?"** It's a single API process: rate limits, caches and the breaker are
  in-memory, so multiple replicas need Redis. Retrieval is per-session today. For millions of
  documents, see section 4.
- **"How do you handle prompt injection?"** Untrusted text travels as JSON data; instruction-like
  paragraphs are dropped from uploads and JDs; every system prompt carries the scope policy; and
  even a successful injection can't publish a claim that isn't in the cited source.
- **"What would you do in your first week at Elip?"** Read real matches, find a weak reason,
  write the eval case that captures it, then fix it: the same loop as Story 2.

---

## 7. Numbers to remember

| | |
|---|---|
| Backend tests | 474 (unit + integration on real Postgres), ~40 s |
| Frontend tests | 29 |
| Offline hallucination eval | 20/20 caught, 0/19 false rejections (39 cases, runs in CI) |
| Live scope eval | 30/30 (14/14 refusals, 16/16 routing) |
| Live grounded QA | 9/10 passed, 0 trap strings published |
| Model calls per resume build | ~5-6 (was ~13 with one-entry-per-call ranking) |
| Build latency (free tier) | ~46 s; answers ~5-15 s |
