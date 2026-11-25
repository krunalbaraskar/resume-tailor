from resumepilot_api.services.retrieval import keyword_query, rrf_merge


def _ev(distance=None, keyword_hit=False):
    from resumepilot_api.domain.entities import Evidence

    return Evidence("id", "text", "notes.txt", distance=distance, keyword_hit=keyword_hit)


def test_relevance_needs_a_close_match_or_a_shared_word_in_a_short_question():
    from resumepilot_api.services.retrieval import is_relevant

    short = "Which of my projects used FastAPI?"
    assert is_relevant([_ev(distance=0.4)], short, 0.65)  # close in meaning
    assert not is_relevant([_ev(distance=0.9)], short, 0.65)  # far, no shared words
    assert is_relevant([_ev(distance=0.9, keyword_hit=True)], short, 0.65)  # shares words
    # A long message's words prove nothing: only meaning counts.
    long = "word " * 40
    assert not is_relevant([_ev(distance=0.9, keyword_hit=True)], long, 0.65)
    assert is_relevant([_ev(distance=0.5)], long, 0.65)
    assert not is_relevant([], short, 0.65)


def test_answer_prompts_are_short_and_plain():
    from resumepilot_api.agent import prompts
    from resumepilot_api.services.answering import build_prompt

    for task, words in (("qa", "120 words"), ("gap", "200 words"), ("prep", "300 words")):
        prompt, max_tokens = build_prompt(task, "q", "jd", [])
        assert words in prompt and "Formatting rules" in prompt and "No headings" in prompt
        assert max_tokens <= 900
    assert "code" in prompts.SYSTEM_PROMPT and "general knowledge" in prompts.SYSTEM_PROMPT


def test_qa_prompt_sends_resume_requests_to_the_tailor_flow():
    from resumepilot_api.agent.prompts import qa_prompt

    prompt = qa_prompt("make resume", "jd", [])
    assert "Do NOT write or rewrite a resume" in prompt and "Build resume" in prompt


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
