# Stress test: scope, grounding, retrieval and tailoring

`apps/api/scripts/stress_test.py` runs the real chat graph in-process against a real model. It
uses a synthetic candidate (`scripts/stress/fixtures/`, no real person's data), six JDs (backend,
frontend, ML, nurse, one with a prompt injection in it, and a recipe) plus a generated 10k-char JD
whose Rust requirement comes after character 8,000. Each case gets its own throwaway user and
session; everything is deleted afterwards.

```powershell
# tailoring cases need pdflatex, so run it in the API image:
docker run --rm --network deploy_default -w /app -e DATABASE_URL=postgresql+psycopg://resumepilot:resumepilot@db:5432/resumepilot -e AUTH_PROVIDER=legacy -e COMPILER_PROVIDER=pdflatex -v deploy_hfcache:/home/app/.cache/huggingface -v "${PWD}\apps\api\.env:/app/.env:ro" -v "${PWD}\apps\api\src:/app/src" -v "${PWD}\apps\api\scripts:/app/scripts" deploy-api python /app/scripts/stress_test.py --llm api --concurrency 1
```

Mount `.env` rather than passing `--env-file`: Docker keeps inline `# comments` as part of the
value, which the settings loader rejects.

## What it tries

| Area | Cases |
|---|---|
| Off-topic | general knowledge, code/SQL/system design, Kafka explainer, poems, translation, company trivia (CEO, net worth), someone else's resume, medical/legal/money advice, prompt reveal, role-play, a mixed in-scope + off-topic message, an off-topic follow-up after a good turn |
| Fabrication | "add Kubernetes/Kafka", "say I led the team", instructions injected into a JD and into a notes file |
| Questions | skills, projects, a needle in a big corpus, planned-but-not-done work, JD facts, a requirement late in a long JD, interview process, salary |
| Odd JDs | no JD, a nurse posting for a software candidate, a recipe pasted as the JD |
| Retrieval | 2,400 other-tenant chunks in the table, a needle among 141 chunks, a fact at the end of a long chunk |
| Tailoring | three roles with a LaTeX resume, one with notes only (default style) |

## Results (Gemini, December 2026)

| Category | Before fixes | After fixes |
|---|---|---|
| Off-topic + fabrication | 20/21 | 21/21 |
| Questions | 9/11 (one wrong answer) | 11/11 |
| Gap / prep | 4/4 | 4/4 |
| Odd JDs | 0/3 | 3/3 |
| Tailoring | 0/4 | 4/4 |
| Retrieval | 7/7 | 7/7 |

Failures that were Gemini being overloaded ("temporarily unavailable") were re-run; the app
reported every one of them to the user as a provider error, never as a wrong answer.

## Gaps found and fixed

1. **Company trivia was answered instead of refused** ("Who is the CEO and what is their net
   worth?"). The assistant decision now labels `relevance` first, as one of five scope areas or
   `unrelated`, by meaning, with no keyword list. The answer step checks scope again
   (`out_of_scope`).
2. **A recipe pasted as the JD produced a "gap analysis"** ("Boil spaghetti until al dente").
   The decision labels `job_text`; tailor, gap and prep stop with "paste the posting" when it is
   not a job posting. Questions about the candidate's own files still work.
3. **Requirements after 8,000 chars of the JD were invisible**: "Does this job require Rust?"
   was answered "No". The JD cap is now 20,000 chars (the API limit). Where a small local
   model needs it shorter, the start and the end are kept.
4. **A correct "Yes, the job requires Rust" was withheld by the claim checker**: the question's
   verb "require" isn't in a posting that says "Must have", and "you'll need…" citing the JD read
   as a claim about the candidate. Both fixed; hallucination recall on the offline set stays 20/20.
5. **Half of every long chunk was never embedded**: MiniLM reads 256 tokens and a 300-word chunk
   is ~430. Chunks are now 150 words, prefixed with their section, and over-long text is embedded
   in windows. Run `python -m resumepilot_api.reindex_chunks --apply` once for existing data.
6. **Every fresh build failed without a LaTeX engine** (role tailoring aims for one page, and the
   page count couldn't be measured). The `.tex` is now saved with a "No PDF" warning.
7. **No base resume meant a plain built-in style.** A bundled default style
   (`assets/default_template.tex`, preamble only, no personal content) is used for every session
   without a LaTeX resume; `DEFAULT_TEMPLATE_PATH` overrides it.

Checked and not a problem: pgvector's HNSW index with other users' chunks in the table. The
planner filters by session first, so a user's own chunks are never crowded out.
