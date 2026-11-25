"""Fitting a prompt to the model that will answer it.

A cloud model reads a whole book; a local model has a context window of a few thousand tokens,
and anything beyond it is silently ignored. Silent loss is how a model "forgets" the job
description and writes nonsense. So when the model reports an `input_char_budget`, the
evidence is trimmed to fit, keeping the best-ranked chunks, and nothing is cut blindly.
"""

from collections.abc import Sequence

from resumepilot_api.domain.entities import Evidence

MIN_EVIDENCE_CHARS = 4_000  # always leave room for a few chunks, even in a tiny context
CHAT_PROMPT_OVERHEAD = 3_500  # the instructions around a chat question's job description and evidence
TAILOR_PROMPT_OVERHEAD = 6_000  # the longer rules and JSON shape of the resume prompt
PER_CHUNK_OVERHEAD = 120  # the "[E3] (file · section)" line in front of every chunk


def fit_evidence(
    evidence: Sequence[Evidence], budget_chars: int | None, fixed_chars: int
) -> list[Evidence]:
    """Keep the best-ranked evidence that fits.

    budget_chars: the model's `input_char_budget`, or None for a model with a huge window.
    fixed_chars: everything else in the prompt (instructions, job description, history...).
    """
    if budget_chars is None:
        return list(evidence)
    room = max(budget_chars - fixed_chars, MIN_EVIDENCE_CHARS)
    kept: list[Evidence] = []
    used = 0
    for item in evidence:  # already ranked best-first
        size = len(item.content) + PER_CHUNK_OVERHEAD
        if kept and used + size > room:
            break
        kept.append(item)
        used += size
    return kept
