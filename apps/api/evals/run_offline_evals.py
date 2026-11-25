"""Offline eval: how well do the deterministic claim checks separate faithful from invented text?

    python evals/run_offline_evals.py            # prints a table; exits 1 if a threshold fails
    python evals/run_offline_evals.py --markdown ../../docs/evals/offline-claims.md

Each case in datasets/claims.jsonl is a realistic model output labelled "faithful" or
"hallucinated" (with the reason). The checker's job is to REJECT hallucinated text (recall) without
rejecting faithful text (false-rejection rate). Both matter: a missed hallucination reaches a resume;
a false rejection silently throws away a good rewrite or answer.

No model calls, no network: this runs in CI on every push.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from resumepilot_api.services.claims import (
    check_answer_point,
    check_extracted,
    check_rewrite,
)

HERE = Path(__file__).parent
MIN_RECALL = 1.0  # every labelled hallucination must be caught
MAX_FALSE_REJECTION = 0.10


def verdict(case: dict):
    if case["kind"] == "rewrite":
        return check_rewrite(case["source"], case["candidate"])
    if case["kind"] == "answer":
        return check_answer_point(case["text"], case["point_kind"], case["citations"], case["sources"], case["question"])
    return check_extracted(case["candidate"], case["document"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    cases = [json.loads(line) for line in (HERE / "datasets" / "claims.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    counts: Counter = Counter()
    rows = []
    for case in cases:
        v = verdict(case)
        rejected = not v.ok
        outcome = ("caught" if rejected else "MISSED") if case["label"] == "hallucinated" else ("FALSE REJECT" if rejected else "kept")
        counts[(case["kind"], outcome)] += 1
        counts[outcome] += 1
        rows.append((case["id"], case["kind"], case["label"], outcome, case.get("why", ""), "; ".join(v.reasons)))
    hallucinated = counts["caught"] + counts["MISSED"]
    faithful = counts["kept"] + counts["FALSE REJECT"]
    recall = counts["caught"] / hallucinated if hallucinated else 1.0
    false_rejection = counts["FALSE REJECT"] / faithful if faithful else 0.0

    lines = [
        "# Offline eval: claim verification",
        "",
        (f"{len(cases)} labelled cases ({hallucinated} hallucinated, {faithful} faithful) from "
         "`apps/api/evals/datasets/claims.jsonl`."),
        "",
        "| Metric | Value | Threshold |",
        "|---|---|---|",
        f"| Hallucinations caught (recall) | {counts['caught']}/{hallucinated} = {recall:.0%} | {MIN_RECALL:.0%} |",
        f"| Faithful text wrongly rejected | {counts['FALSE REJECT']}/{faithful} = {false_rejection:.0%} | ≤ {MAX_FALSE_REJECTION:.0%} |",
        "",
        "| Case | Kind | Label | Outcome | Injected error | Checker's reasons |",
        "|---|---|---|---|---|---|",
        *[f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |" for r in rows],
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    if args.markdown:
        args.markdown.write_text(report, encoding="utf-8")
    return 0 if recall >= MIN_RECALL and false_rejection <= MAX_FALSE_REJECTION else 1


if __name__ == "__main__":
    sys.exit(main())
