import pytest

from resumepilot_api.services.retrieval import keyword_query, rrf_merge
from resumepilot_api.services.routing import classify_task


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
