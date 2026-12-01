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


def test_every_model_prompt_carries_the_same_scope_policy():
    from resumepilot_api.agent import prompts

    for name in ("ANSWER_SYSTEM", "GAP_REQUIREMENTS_SYSTEM", "GAP_ASSESS_SYSTEM",
                 "ROLE_REQUIREMENTS_SYSTEM", "ROLE_RANK_SYSTEM", "ROLE_SKILLS_SYSTEM", "REWRITE_SYSTEM",
                 "EXTRACT_SYSTEM"):
        system = getattr(prompts, name)
        assert system.startswith(prompts.SCOPE_POLICY), name
    # The assistant decides scope itself, in its own words for a small model's window.
    assert "something_else" in prompts.ASSISTANT_SYSTEM and "decline" in prompts.ASSISTANT_SYSTEM
    policy = prompts.SCOPE_POLICY
    assert "code" in policy and "General knowledge" in policy and "never the candidate's experience" in policy


def test_prompts_contain_no_candidate_specific_examples():
    """Examples copied from one user's files overfit the model to that person (see docs)."""
    from resumepilot_api.agent import prompts

    text = " ".join(v for k, v in vars(prompts).items() if k.isupper() and isinstance(v, str))
    for leaked in ("Codeforces", "Datadog", "OIC", "Oracle SOA", "Amazon ML", "Landmark", "Cenomi"):
        assert leaked not in text


def test_answers_must_cite_and_may_not_add_specifics():
    from resumepilot_api.agent.prompts import ANSWER_SYSTEM

    assert '"citations"' in ANSWER_SYSTEM and "not_in_sources" in ANSWER_SYSTEM
    assert "Never add" in ANSWER_SYSTEM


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
