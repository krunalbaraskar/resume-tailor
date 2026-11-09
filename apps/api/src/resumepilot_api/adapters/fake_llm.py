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
        last = messages[-1]["content"].lower()
        return "OFF_TOPIC" if any(w in last for w in _OFF_TOPIC_WORDS) else "ON_TOPIC"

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
