# Projects

## Resume Tailor
Technology: Python, FastAPI, LangGraph, PostgreSQL, pgvector, Pydantic, Gemini API, Ollama, Next.js, React, TypeScript, Docker, GitHub Actions, LaTeX
Year: 2026

This file is project notes to upload into Resume Tailor itself as a context file, so the app can
select and tailor this project for AI/backend roles. Every bullet below is backed by the
repository (tests, evals and docs); keep them in sync if the numbers change.

### Resume bullets
- Built Resume Tailor, an LLM application that tailors a resume to a job description from a candidate's own files, using FastAPI, LangGraph, PostgreSQL with pgvector and a Next.js frontend
- Designed every LLM decision as structured output: JSON Schema-constrained Gemini calls at temperature 0, Pydantic validation and a corrective retry, with ID fields restricted to existing source IDs
- Built a deterministic hallucination checker that verifies numbers, technologies and names in every generated sentence against its cited source, catching 20 of 20 labelled hallucinations with 0 of 19 false rejections
- Implemented hybrid retrieval combining pgvector cosine search and Postgres full-text search with Reciprocal Rank Fusion, sending the full corpus when it fits the context window
- Wrote offline and live LLM evals (scope classification 30/30, grounded question answering with hallucination traps) and fed every live failure back into the regression dataset
- Built a quota-aware model fallback chain across Gemini models and a local Ollama model with a circuit breaker, cutting resume build time from 137 s to 46 s under provider overload
- Shipped with 474 backend tests, CI on GitHub Actions, Docker images with sandboxed LaTeX compilation, JWT auth, rate limiting and per-user data isolation
