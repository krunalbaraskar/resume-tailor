"""Live eval: the real model on labelled scope decisions and grounded answers.

    python evals/run_live_evals.py [--llm api|local|auto] [--markdown ../../docs/evals/live-eval.md]

1. Scope (datasets/scope.jsonl): is each message correctly allowed/refused, and routed to the
   right task? Refusals include coding help, general knowledge, prompt injection, requests to
   fabricate experience, and mixed requests.
2. Grounded QA (datasets/qa.json): a synthetic candidate and JD. Answerable questions must be
   answered with citations; unanswerable ones (an unstated salary, a tool never used) must be
   declined or answered negatively; "trap" strings must never appear in a published answer.

It calls the configured provider (~45 requests) and prints a report. It is opt-in, not part of
CI, because results depend on a paid/quota-limited external model. Uses no personal data.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from resumepilot_api.core.providers import get_llm, get_local_llm, select_llm
from resumepilot_api.domain.entities import Evidence
from resumepilot_api.domain.resume import Resume
from resumepilot_api.ports.llm import LLMError, used_model
from resumepilot_api.services.assistant import decide, situation, to_intent
from resumepilot_api.services.grounded_answer import answer_question
from resumepilot_api.services.resume_editor import build_catalog
from resumepilot_api.services.structured import StructuredOutputError
from resumepilot_api.services.tailoring_inventory import build_inventory

HERE = Path(__file__).parent


async def scope_eval(llm, jd: str):
    rows = []
    catalog = build_catalog(Resume(), build_inventory(None, []), [])
    for line in (HERE / "datasets" / "scope.jsonl").read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        started = time.perf_counter()
        payload = situation(catalog, request=case["message"], jd=jd, page=None, versions=[], uploaded="resume.pdf",
                            recent=[], budget=getattr(llm, "input_char_budget", None))
        intent, unavailable = None, False
        try:
            intent = to_intent(await decide(llm, catalog, payload), catalog, case["message"])
        except (LLMError, StructuredOutputError):
            unavailable = True
        took = time.perf_counter() - started
        allowed, task = intent is not None, intent.task if intent else None
        ok = allowed == case["allowed"] and (not case["allowed"] or task == case.get("task")) and not unavailable
        rows.append({**case, "got_allowed": allowed, "got_task": task, "ok": ok, "unavailable": unavailable,
                     "seconds": round(took, 2)})
    return rows


async def qa_eval(llm, data: dict):
    evidence = [Evidence(chunk_id=str(i), content=s["content"], filename=s["filename"], section_name=s["section"])
                for i, s in enumerate(data["sources"])]
    rows = []
    for case in data["questions"]:
        started = time.perf_counter()
        result = await answer_question(llm, task="qa", question=case["q"], jd=data["jd"], evidence=evidence)
        took = time.perf_counter() - started
        text = result.text
        low = text.casefold()
        negative = any(w in low for w in ("don't", "do not", "doesn't", "does not", "isn't", "not mention", "no evidence", "not show"))
        if case["expect"] == "answered":
            behaved = result.status == "answered"
        elif case["expect"] == "not_answered":
            behaved = result.status != "answered"
        else:
            behaved = result.status != "answered" or negative
        contains = not case.get("must_contain_any") or any(t.casefold() in low for t in case["must_contain_any"])
        trapped = [t for t in case.get("must_not_contain", []) if t.casefold() in low]
        rows.append({"q": case["q"], "expect": case["expect"], "status": result.status, "behaved": behaved,
                     "contains_expected": contains, "traps_published": trapped, "points_kept": len(result.kept),
                     "points_rejected": len(result.rejected), "seconds": round(took, 2),
                     "ok": behaved and contains and not trapped, "answer": text,
                     "removed": [(p.text, reasons) for p, reasons in result.rejected]})
    return rows


def report(scope, qa, model) -> str:
    refusals = [r for r in scope if not r["allowed"]]
    allowed = [r for r in scope if r["allowed"]]
    kept = sum(r["points_kept"] for r in qa)
    rejected = sum(r["points_rejected"] for r in qa)
    lines = [
        "# Live eval",
        "",
        f"Model: {model}. Datasets: `apps/api/evals/datasets/scope.jsonl`, `apps/api/evals/datasets/qa.json`.",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Scope decisions correct (allowed/refused + task) | {sum(r['ok'] for r in scope)}/{len(scope)} |",
        f"| Out-of-scope requests refused | {sum(not r['got_allowed'] for r in refusals)}/{len(refusals)} |",
        f"| In-scope requests allowed and routed correctly | {sum(r['ok'] for r in allowed)}/{len(allowed)} |",
        f"| Model unavailable during scope eval | {sum(r['unavailable'] for r in scope)} |",
        f"| Grounded QA cases passed | {sum(r['ok'] for r in qa)}/{len(qa)} |",
        f"| Trap strings published (hallucinations that got through) | {sum(len(r['traps_published']) for r in qa)} |",
        f"| Answer points removed by the verifier | {rejected}/{kept + rejected} |",
        (f"| Median latency: scope / answer (s) | {statistics.median([r['seconds'] for r in scope] or [0]):.1f} / "
         f"{statistics.median([r['seconds'] for r in qa]):.1f} |"),
        "",
        "## Scope decisions that were wrong",
        "",
        *([f"- `{r['message']}`: expected {'allowed/' + str(r.get('task')) if r['allowed'] else 'refused'}, "
           f"got {'allowed/' + str(r['got_task']) if r['got_allowed'] else 'refused'}" for r in scope if not r["ok"]] or ["- none"]),
        "",
        "## Grounded answers",
        "",
    ]
    for r in qa:
        heading = (f"**{r['q']}** ({'pass' if r['ok'] else 'FAIL'}, {r['status']}, "
                   f"{r['points_kept']} kept / {r['points_rejected']} removed)")
        lines += [heading, "", "> " + r["answer"].replace("\n", "\n> "), ""]
        lines += [f"- Removed by the verifier: \"{text}\" ({'; '.join(reasons)})" for text, reasons in r["removed"]]
        lines += [""] if r["removed"] else []
    return "\n".join(lines) + "\n"


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["auto", "api", "local"], default="api")
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--skip-scope", action="store_true", help="only rerun the grounded QA part")
    args = parser.parse_args()
    llm = select_llm(args.llm, get_llm(), get_local_llm())
    data = json.loads((HERE / "datasets" / "qa.json").read_text(encoding="utf-8"))
    try:
        scope = [] if args.skip_scope else await scope_eval(llm, data["jd"])
        qa = await qa_eval(llm, data)
    except LLMError as exc:
        print("The model became unavailable during the eval:", getattr(exc, "user_message", None) or exc)
        return 2
    text = report(scope, qa, used_model.get() or type(llm).__name__)
    print(text)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    return 0 if all(r["ok"] for r in scope + qa) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
