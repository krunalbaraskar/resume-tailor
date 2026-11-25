import json
import re
from collections.abc import AsyncIterator
from html import unescape

from resumepilot_api.ports.llm import LLMMessage

_OFF_TOPIC_WORDS = ("pizza", "football", "capital of", "quantum", "poem", "movie")


class FakeLLM:
    """Deterministic stand-in for tests and for running without an API key.

    - As a classifier: says OFF_TOPIC when the message contains an obviously unrelated word.
    - As an answerer: replies with the first line of the evidence it was given, so tests
      can check *which* of the user's chunks reached the prompt.
    """

    async def complete(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "low"
    ) -> str:
        from resumepilot_api.services.removal_targets import EXTRACTION_SYSTEM
        if system == EXTRACTION_SYSTEM:
            return json.dumps({"targets": [{"section": "projects", "reference": messages[-1]["content"]}]})
        from resumepilot_api.agent.prompts import (
            CLASSIFIER_SYSTEM,
            ROLE_RANK_SYSTEM,
            ROLE_REQUIREMENTS_SYSTEM,
            ROLE_SKILLS_SYSTEM,
            SKILL_GAP_SYSTEM,
        )
        if system == CLASSIFIER_SYSTEM:
            return fake_intent(messages[-1]["content"])
        if system == SKILL_GAP_SYSTEM:
            payload = json.loads(messages[-1]["content"])
            rows = []
            for requirement in payload["requirements"]:
                terms = set(re.findall(r"[a-z]{4,}", requirement["quote"].casefold()))
                found = [fact["id"] for fact in payload["facts"] if terms & set(re.findall(r"[a-z]{4,}", fact["text"].casefold()))]
                rows.append({"requirement_id": requirement["id"], "status": "documented" if found else "not_documented",
                             "evidence_ids": found[:2], "missing_terms": []})
            return json.dumps({"assessments": rows})
        if system == ROLE_REQUIREMENTS_SYSTEM:
            payload = json.loads(messages[-1]["content"])
            return json.dumps({"requirements": [payload["jd"][:500]], "project_count": 2})
        if system == ROLE_RANK_SYSTEM:
            payload = json.loads(messages[-1]["content"])
            return json.dumps({"ranked": [{"entry_id": entry["id"], "bullet_ids": [fact["id"] for fact in entry["bullets"][:3]],
                                          "score": 60} for entry in payload["entries"]]})
        if system == ROLE_SKILLS_SYSTEM:
            payload = json.loads(messages[-1]["content"])
            return json.dumps({"skill_ids": [item["id"] for group in payload["skills"] for item in group["items"]][:12],
                               "achievement_ids": [item["id"] for item in payload["achievements"][:2]]})
        if "Build a tailored resume for the user" in messages[-1]["content"]:
            return self._tailor_json(messages[-1]["content"])
        if system.startswith("You route a message"):
            # Pick the last-mentioned allowed task (deterministic, lets tests prove the LLM
            # was consulted: rules alone would pick the FIRST match).
            allowed = messages[-1]["content"].split("\n", 1)[0].removeprefix("Allowed: ")
            return allowed.split(", ")[-2] if allowed.count(",") else allowed
        last = messages[-1]["content"].lower().split("<message>")[-1]
        return "OFF_TOPIC" if any(w in last for w in _OFF_TOPIC_WORDS) else "ON_TOPIC"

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
        prompt = messages[-1]["content"]
        match = re.search(r"<evidence>\s*(.*?)\s*</evidence>", prompt, re.DOTALL)
        if match and match.group(1):
            first_block = match.group(1).split("\n\n")[0]
            lines = first_block.splitlines()
            citation = re.match(r"\[E\d+\]", lines[0]).group(0)
            excerpt = unescape(lines[1]) if len(lines) > 1 else ""
        else:
            jd = re.search(r"<jd>(.*?)</jd>", prompt, re.DOTALL)
            excerpt = unescape(jd.group(1).strip().splitlines()[-1]) if jd and jd.group(1).strip() else ""
            citation = "[JD]"
        reply = f"{excerpt} {citation}"
        for word in reply.split(" "):
            yield word + " "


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
    ids = []
    targets = []
    if any(word in low for word in ("default good", "restore", "complete saved")):
        task, edit, pages = "tailor", "restore", None
    if low.startswith(("remove", "drop", "delete", "leave out")):
        targets = [{"section": "projects", "reference": request}]
        task, edit = "tailor", "remove"
        context = data.get("session", "")
        if isinstance(context, dict):
            entries = context.get("current_resume_entries", [])
            ids = [e["id"] for e in entries if e["name"].lower() in low]
        elif "current_resume_entries: " in context:
            entries = json.loads(context.split("current_resume_entries: ", 1)[1].split("\n", 1)[0])
            ids = [e["id"] for e in entries if e["name"].lower() in low]
    if low == "make it shorter":
        task, edit, pages = "tailor", "fit", 1
    return json.dumps({"allowed": not off,"task": task,"edit": edit,"target_pages": pages,"remove_ids": ids,"remove_targets": targets,"clarification": None})
