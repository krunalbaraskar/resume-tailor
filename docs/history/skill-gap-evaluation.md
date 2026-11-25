# Resume and skill-gap regression — November 15, 2026

These checks use the running HTTP API, PostgreSQL, real upload ingestion, Ollama
`qwen2.5:3b`, and the PDF compiler. The workflow fixture is synthetic and cleans up
only its own account, sessions and files. Actual-session reports contain counts and
checks, without private resume prose or credentials.

The reported screenshot exposed two different failures. Alternative source bullets
describing the same contribution could occupy both selected work bullets. Skill-gap
requests also went through an extractive answer contract: copying source sentences
cannot express a comparison between the JD and the candidate's background, so a valid
question could end in the generic abstention despite ready uploads.

The new gap path reads the complete ready source inventory and selects focused technical
requirements from the JD. Literal alternatives can be proved directly across that inventory;
other requirements review candidate facts in bounded groups before a final combined proof. It
distinguishes documented, partial and absent evidence, and separates learning topics
from prior-experience requirements. A subset review states how many JD requirements
were assessed; every assessed result remains visible. Absence of documentation is
never presented as proof that the candidate lacks an ability.

Real-model testing found further errors that the fake-adapter tests did not catch:
unrelated awards cited for monitoring, two unit-test facts mistaken for integration
testing, and rejection of a permitted backend-framework alternative. The initial
[failed workflow](../evals/gap-workflow-initial.json) is retained. The internal verifier
now uses a separate factual contract, examples, and explicit framework categories.
The conversational guard still makes the scope/intent decision with the shared policy;
there is no regex topic router. Source documents remain untrusted data.

Qwen's verdict also changed with compact JSON and sparse global IDs. Bounded calls now
use minimal evidence cards, ordinary JSON spacing, and call-local IDs. The model selects
evidence and unsupported facets before its status. Every local reference is validated
before mapping it back to canonical source IDs. Unknown local IDs cannot bypass this
check by coinciding with an existing canonical ID. Proposed positive evidence is checked
again in isolation, and evidence split across groups is reconciled before rendering, even
when the individual groups were negative. The selector uses explicit semantic categories
for language, SQL, framework and monitoring clauses, plus other technical requirements;
the model binds these to original source quotes or IDs.

Source proofs also prevent contradictions after model comparison. Explicit DSA coursework
cannot become total absence of CS fundamentals; unsupported OOP remains a partial gap.
Git plus an explicit positive test-writing/running example can establish a simple basic
testing qualification, but cannot certify advanced testing or unit-plus-integration coverage.
A documented React alternative cannot be labelled absent; required, undocumented HTML/CSS
remain review topics. Negations, plans, vendor examples and extra advanced requirements
are excluded from these bounded proofs. These are factual checks after the model's scope
decision, not topic filters on the user's language.

| Acceptance case | Required result and reason |
| --- | --- |
| Build, then ask about skill gaps | Both requests succeed through HTTP; a comparison does not modify saved resume versions. |
| Python or Java; MySQL or Postgres | Documented Python and PostgreSQL/SQL satisfy the alternatives; the unchosen brands are not independent mandatory gaps. |
| Unit and integration tests | Two unit-test facts remain partial, explicitly naming integration tests as unsupported. Repeated evidence cannot satisfy a different capability. |
| Spring Boot or similar framework | Actual FastAPI/Flask REST work satisfies backend-framework exposure; optional Spring Boot is not reported as missing. |
| Datadog learning responsibility | A preparation topic without candidate monitoring evidence; vendor mentions, future plans, APIs and contest awards cannot prove it. |
| Code reviews and stand-ups | Unrelated programming awards do not establish these practices. |
| Duplicate work variants | Keep one richest original within its owner; preserve distinct clients, metrics, tools, negations and contributions. |
| PDF spacing | Repair bounded extraction artifacts in displayed bullets without changing source JSON, numbers, technical identifiers or entry metadata. |
| Actual-session rebuild | One measured page, both employers and both documented projects retained, role-specific Python/SQL/Flask evidence selected, no repeated selected claims. |

Run the opt-in workflow from `apps/api` after the local stack reports ready:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_gap_workflow.py
```

The script exits nonzero for any failed acceptance check. Its current result, including
the synthetic answer and timings, is [gap-workflow.json](../evals/gap-workflow.json).
The actual rebuilt resume result is [session-tailoring-final.json](../evals/session-tailoring-final.json).

Final validation passes **535 backend tests** and Ruff. The real local HTTP fixture
builds a measured one-page PDF in 6.12 seconds and completes the comparison in 14.33
seconds, with every acceptance check passing. The actual session's rebuilt **version 9**
passes source ownership, original identity/education, both employers, two projects,
eight distinct selected bullets, display spacing, role-specific skills and one-page checks,
with no review warnings.

The actual six-file comparison passes the additional source checks for Python/SQL/Flask,
framework alternatives, DSA coursework, Git/testing, React versus HTML/CSS, and Datadog
preparation. It reviews eight of thirty JD clauses and leaves resume versions unchanged.
The full scan takes **100.57 seconds** on this local setup; generation capacity is set to
one active request. Counts-only results are in [session-gap-final.json](../evals/session-gap-final.json).

These cases establish the tested behavior on this local model, rather than universal
semantic accuracy. Large source inventories can require many comparisons; oversized
requests fail explicitly instead of inferring gaps from truncated evidence. Arbitrary
document formats, sustained load and deployment-specific operations still need separate
release acceptance checks described in [Grounding evaluation](grounding-evaluation.md).
