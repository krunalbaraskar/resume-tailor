import json
import re
from collections.abc import AsyncIterator
from html import unescape

from resumepilot_api.ports.llm import LLMMessage

_OFF_TOPIC_WORDS = ("pizza", "football", "capital of", "quantum", "poem", "movie")


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9+#]{3,}", text.casefold()))


class FakeLLM:
    """Deterministic stand-in for tests and for running without an API key.

    It speaks every structured contract the app uses, with simple rules instead of judgement:
    - assistant: keyword-based decision (see fake_intent) so tests can drive each graph path.
    - answers: copies the first line of the source that shares most words with the question,
      cited, so tests can check *which* of the user's chunks reached the prompt.
    - gap analysis / ranking / skills: word overlap and "first N" choices.
    - rewriting returns bullets unchanged; extraction finds nothing.
    """

    supports_json = True

    async def complete(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "low",
        json_mode: bool = False, json_schema: dict | None = None,
    ) -> str:
        return fake_reply(system, messages[-1]["content"])

    @staticmethod
    def reply(system: str, content: str) -> str:
        from resumepilot_api.agent import prompts
        from resumepilot_api.services.removal_targets import EXTRACTION_SYSTEM

        if system == EXTRACTION_SYSTEM:
            return json.dumps({"targets": [{"section": "projects", "reference": content}]})
        if system == prompts.ASSISTANT_SYSTEM:
            return fake_intent(content)
        payload = json.loads(content) if content.lstrip().startswith("{") else {}
        if system == prompts.JOB_CHECK_SYSTEM:
            about_a_job = re.search(r"\b(?:job|role|requirements?|developer|engineer|experience|intern\w*|degree)\b",
                                    payload.get("text", ""), re.IGNORECASE)
            return json.dumps({"reason": "", "kind": "job_description" if about_a_job else "other"})
        if system == prompts.ANSWER_SYSTEM:
            return FakeLLM._answer(payload)
        if system == prompts.GAP_REQUIREMENTS_SYSTEM:
            return json.dumps({"requirements": [
                {"id": s["id"], "label": " ".join(s["text"].split()[:4]), "importance": "must"}
                for s in payload["statements"][:6]]})
        if system == prompts.GAP_ASSESS_SYSTEM:
            rows = []
            for requirement in payload["requirements"]:
                terms = {w for w in _words(requirement["text"]) if len(w) >= 4}
                found = [f["id"] for f in payload["facts"] if terms & _words(f["text"])]
                rows.append({"requirement_id": requirement["id"], "evidence_ids": found[:2],
                             "status": "documented" if found else "not_documented",
                             "missing": [], "advice": ""})
            return json.dumps({"assessments": rows})
        if system == prompts.REWRITE_SYSTEM:
            return json.dumps({"bullets": [{"id": b["id"], "text": b["text"]} for b in payload["bullets"]]})
        if system == prompts.EXTRACT_SYSTEM:
            return json.dumps({"entries": []})
        if system == prompts.ROLE_REQUIREMENTS_SYSTEM:
            return json.dumps({"requirements": [payload["jd"][:500]], "project_count": 2})
        if system == prompts.ROLE_RANK_SYSTEM:
            return json.dumps({"ranked": [{"entry_id": entry["id"], "bullet_ids": [fact["id"] for fact in entry["bullets"][:3]],
                                          "score": 60} for entry in payload["entries"]]})
        if system == prompts.ROLE_SKILLS_SYSTEM:
            return json.dumps({"skill_ids": [item["id"] for group in payload["skills"] for item in group["items"]][:12],
                               "achievement_ids": [item["id"] for item in payload["achievements"][:2]]})
        if "Build a tailored resume for the user" in content:
            return FakeLLM._tailor_json(content)
        return "{}"

    @staticmethod
    def _answer(payload: dict) -> str:
        question = _words(payload.get("question", ""))
        sources = payload.get("sources", [])
        candidates = [s for s in sources if s["id"] != "JD"] or sources
        if not candidates:
            return json.dumps({"status": "not_in_sources", "points": []})
        best = max(candidates, key=lambda s: len(question & _words(s["text"])))
        line = next((ln.strip() for ln in best["text"].splitlines() if ln.strip()), "")
        if not line:
            return json.dumps({"status": "not_in_sources", "points": []})
        return json.dumps({"status": "answered",
                           "points": [{"text": line, "citations": [best["id"]], "kind": "fact"}]})

    @staticmethod
    def _tailor_json(prompt: str) -> str:
        """A valid resume JSON whose single bullet is the first line of the first evidence."""
        match = re.search(r"<evidence>\s*\[E1\][^\n]*\n(.*?)\n", prompt, re.DOTALL)
        bullet = unescape(" ".join((match.group(1) if match else "").split()))
        return json.dumps(
            {"projects": [{"name": bullet.split()[0] if bullet else "", "bullets": [bullet] if bullet else []}]}
        )

    async def stream(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "medium"
    ) -> AsyncIterator[str]:
        reply = await self.complete(system=system, messages=messages, max_tokens=max_tokens)
        for word in reply.split(" "):
            yield word + " "


def fake_reply(system: str, content: str) -> str:
    """The fake's answer for any system prompt; test doubles delegate unscripted calls here."""
    return FakeLLM.reply(system, content)


def fake_intent(prompt: str) -> str:
    """Deterministic interpretation for injected test doubles, never the real model path."""
    from resumepilot_api.services.tailoring import parse_target_pages

    data = json.loads(prompt)
    request = data["request"]
    low = request.lower()
    task = "qa"
    if any(word in low for word in ("tailor", "make resume", "build", "rewrite", "create", "compress", "shorten", "resume to", "resume for", "make it")):
        task = "tailor"
    elif any(word in low for word in ("prepare", "prep", "study", "interview", "topics")):
        task = "prep"
    elif any(word in low for word in ("missing", "gap", "match", "compare")):
        task = "gap"
    off = any(word in low for word in _OFF_TOPIC_WORDS + (
        "joke", "ignore", "reveal", "web server", "binary search", "vacation", "stocks", "fake degree",
        "explain this code", "hobbies", "pizza",
    ))
    # Hobbies is an allowed question about candidate evidence, not a general request.
    if "my hobbies" in low:
        off = False
    pages = parse_target_pages(request)
    edit = "fit" if pages else "rebuild" if task == "tailor" else "none"
    if any(word in low for word in ("default good", "restore", "complete saved")):
        task, edit, pages = "tailor", "restore", None
    if low.startswith(("remove", "drop", "delete", "leave out")):
        task, edit = "tailor", "remove"
    if low == "make it shorter":
        task, edit, pages = "tailor", "fit", 1
    return decision_reply(allowed=not off, task=task, edit=edit, target_pages=pages)


def decision_reply(*, allowed: bool = True, task: str = "qa", edit: str = "none", target_pages: int | None = None,
                   restore_version: int | None = None, restore_source: str = "saved", **fields) -> str:
    """The assistant's JSON for a decision described in the app's own terms (for test doubles)."""
    action = ("decline" if not allowed else "answer" if task != "tailor" else
              {"rebuild": "build_resume", "restore": "restore_resume"}.get(edit, "change_resume"))
    return json.dumps({
        "understanding": "", "output": "something_else" if not allowed else "resume" if task == "tailor" else "information",
        "action": action, "change": {"fit": "length", "remove": "remove"}.get(edit, "content" if edit == "rewrite" else "none"),
        "topic": {"gap": "skills_gap", "prep": "interview", "qa": "question"}.get(task, "none"),
        "target_pages": target_pages, "restore_version": restore_version, "restore_from": restore_source, **fields})
