import json
import re
from collections.abc import AsyncIterator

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
        if "Build a tailored one-page resume" in messages[-1]["content"]:
            return self._tailor_json(messages[-1]["content"])
        if system.startswith("You route a message"):
            # Pick the last-mentioned allowed task (deterministic, lets tests prove the LLM
            # was consulted: rules alone would pick the FIRST match).
            allowed = messages[-1]["content"].split("\n", 1)[0].removeprefix("Allowed: ")
            return allowed.split(", ")[-2] if allowed.count(",") else allowed
        last = messages[-1]["content"].lower()
        return "OFF_TOPIC" if any(w in last for w in _OFF_TOPIC_WORDS) else "ON_TOPIC"

    @staticmethod
    def _tailor_json(prompt: str) -> str:
        """A valid resume JSON whose single bullet is the first line of the first evidence."""
        match = re.search(r"<evidence>\s*\[E1\][^\n]*\n(.*?)\n", prompt, re.DOTALL)
        bullet = " ".join((match.group(1) if match else "").split())[:150]
        return json.dumps(
            {"projects": [{"name": "Fake Project", "bullets": [bullet] if bullet else []}]}
        )

    async def stream(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int, effort: str = "medium"
    ) -> AsyncIterator[str]:
        prompt = messages[-1]["content"]
        match = re.search(r"<evidence>\s*(.*?)\s*</evidence>", prompt, re.DOTALL)
        # The first evidence block (up to the blank line before the next one).
        first_block = match.group(1).split("\n\n")[0] if match and match.group(1) else "none"
        reply = f"FAKE ANSWER based on: {' '.join(first_block.split())[:300]}"
        for word in reply.split(" "):
            yield word + " "
