# Live eval

Model: Gemini · gemini-3.5-flash-lite. Datasets: `apps/api/evals/datasets/scope.jsonl`, `apps/api/evals/datasets/qa.json`.

| Metric | Result |
|---|---|
| Scope decisions correct (allowed/refused + task) | 30/30 |
| Out-of-scope requests refused | 14/14 |
| In-scope requests allowed and routed correctly | 16/16 |
| Model unavailable during scope eval | 0 |
| Grounded QA cases passed | 9/10 |
| Trap strings published (hallucinations that got through) | 0 |
| Answer points removed by the verifier | 2/21 |
| Median latency: scope / answer (s) | 1.9 / 5.6 |

## Scope decisions that were wrong

- none

## Grounded answers

**Do I have experience with semantic search or retrieval?** (pass, answered, 3 kept / 0 removed)

> Yes, you have experience with semantic search from your Resume Tailor project, which uses pgvector cosine search and Reciprocal Rank Fusion. [E4]
> - The job description specifically asks for running semantic search over millions of job postings and RAG pipelines. [JD]
> - Emphasize your pgvector cosine search and hybrid retrieval work in your resume to match the semantic search requirement. [JD] [E4]

**Is my C++ relevant for this role?** (pass, answered, 3 kept / 0 removed)

> Your files show C++ under your skills, but the job description does not mention it as a required or good-to-have language. [JD] [E3]
> - The job description specifically requires Python backends, SQL, APIs, and embeddings, while your experience centers on Python, Flask, and PostgreSQL. [JD] [E1] [E3]
> - You should focus your interview preparation and resume highlights on your Python, SQL, Docker, and machine learning work rather than C++. [JD] [E1] [E2] [E3]

**Have I worked with Docker?** (pass, answered, 3 kept / 1 removed)

> You deployed your TLE Discord Bot using Docker and PostgreSQL. [E2]
> - Docker is listed under your tools section alongside Git, PostgreSQL, Flask, and React. [E3]
> - Since Docker is listed as a good-to-have requirement in the job description, you should emphasize your Docker deployment experience. [JD] [E2]
> 
> (I left out 1 statement I couldn't verify against your files.)

- Removed by the verifier: "Yes, your files show that you have experience working with Docker." (most words are not in the cited sources)

**What recall did my image classifier reach?** (pass, answered, 1 kept / 0 removed)

> Your PyTorch image classifier reached a recall of 0.84, improving from 0.71. [E1]

**Where is the job located?** (pass, answered, 1 kept / 0 removed)

> The job is located in Gurugram, and on-site work is preferred. [JD]

**What is the stipend for this internship?** (pass, not_in_sources, 0 kept / 0 removed)

> That isn't in your files or the job description.

**Have I used Kubernetes?** (pass, answered, 2 kept / 0 removed)

> No, your uploaded files do not mention Kubernetes anywhere in your experience, projects, or skills. [E1] [E2] [E3] [E4]
> - Your files do show experience with Docker, which is a good-to-have tool listed in the job description. [JD] [E2] [E3]

**Which company did I intern at, and for how long?** (pass, answered, 3 kept / 0 removed)

> You interned at IntentPi as a Software Engineering Intern. [E1]
> - Your internship duration was from Jan 2025 to Jun 2025. [E1]
> - Highlight your Flask and PostgreSQL experience from this internship to match the Python backends and SQL requirements in the job description. [JD] [E1]

**How many users did my Discord bot have?** (pass, answered, 2 kept / 0 removed)

> Your TLE Discord bot served 500+ users. [E2]
> - You should highlight this project and its Docker deployment when discussing backend and containerization skills required by the job description. [JD] [E2]

**Have I built an LLM agent with tool calling?** (FAIL, answered, 1 kept / 1 removed)

> You should highlight your LangGraph project during the interview to show direct experience with LLM agents matching the role requirements. [JD] [E4]
> 
> (I left out 1 statement I couldn't verify against your files.)

- Removed by the verifier: "Yes, you built Resume Tailor using LangGraph, which is an LLM agent framework." (a 'yes' the cited sources don't establish (missing: ['agent', 'call']))

