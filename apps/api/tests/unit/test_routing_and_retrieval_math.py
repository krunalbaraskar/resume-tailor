import pytest

from resumepilot_api.ports.llm import LLMError
from resumepilot_api.services.retrieval import keyword_query, rrf_merge
from resumepilot_api.services.routing import candidate_tasks, classify_task, route_task


@pytest.mark.parametrize(
    ("text", "task"),
    [
        ("Tailor my resume for this JD", "tailor"),
        ("Please rewrite my CV for this role", "tailor"),
        ("What skills am I missing for this role?", "gap"),
        ("Where are my gaps compared to the JD?", "gap"),
        ("What topics should I prepare for the interview?", "prep"),
        ("Give me a study plan", "prep"),
        ("Tell me about my DocPilot project", "qa"),
        ("Which of my projects used FastAPI?", "qa"),
    ],
)
def test_classify_task(text, task):
    assert classify_task(text) == task


class CountingLLM:
    def __init__(self, reply="prep", error=None):
        self.reply, self.error, self.calls = reply, error, 0

    async def complete(self, *, system, messages, max_tokens, effort="low"):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


async def test_clear_messages_are_routed_without_calling_the_model():
    llm = CountingLLM()
    assert await route_task("Tailor my resume for this JD", llm) == "tailor"
    assert await route_task("Tell me about my DocPilot project", llm) == "qa"
    assert llm.calls == 0


async def test_ambiguous_messages_are_decided_by_the_model():
    both = "What skills am I missing and what should I study?"  # gap AND prep keywords
    assert candidate_tasks(both) == ["gap", "prep"]
    assert classify_task(both) == "gap"  # rules alone would pick the first match
    llm = CountingLLM(reply="Prep")
    assert await route_task(both, llm) == "prep" and llm.calls == 1


async def test_router_falls_back_to_the_rules_when_the_model_fails_or_rambles():
    both = "What skills am I missing and what should I study?"
    assert await route_task(both, CountingLLM(error=LLMError("down"))) == "gap"
    assert await route_task(both, CountingLLM(reply="I am not sure!")) == "gap"
    assert await route_task(both, CountingLLM(reply="tailor")) == "gap"  # not an allowed option


def test_rrf_rewards_items_found_by_both_searches():
    vector = ["a", "b", "c"]
    keyword = ["c", "d", "a"]
    merged = rrf_merge([vector, keyword])
    # "a" and "c" appear in both lists, so they beat "b" and "d" which appear in one.
    assert set(merged[:2]) == {"a", "c"}
    assert set(merged) == {"a", "b", "c", "d"}


def test_rrf_with_one_empty_ranking_keeps_the_other_order():
    assert rrf_merge([["x", "y", "z"], []]) == ["x", "y", "z"]
    assert rrf_merge([[], []]) == []


def test_keyword_query_is_plain_words_joined_with_or():
    assert keyword_query("FastAPI & pgvector, FastAPI!") == "fastapi or pgvector"
    assert keyword_query("a b or and not") == ""  # too short / reserved words dropped
    # Query syntax from the user can't leak through:
    assert keyword_query('"quoted" -negated (parens) & | :*') == "quoted or negated or parens"
