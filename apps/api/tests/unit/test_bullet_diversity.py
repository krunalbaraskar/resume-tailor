from dataclasses import dataclass

import pytest

from resumepilot_api.domain.resume import Resume
from resumepilot_api.services.bullet_diversity import (
    deduplicate_facts,
    redundant_bullets,
)
from resumepilot_api.services.tailoring_inventory import SourceDocument, build_inventory

RICH = (
    "Rewrote 3 features of Landmark Group's in-store retail app from Xamarin (C#) to React Native + "
    "TypeScript with exact API, business-rule and UI parity. Behaviour is pinned by Jest contract "
    "tests against captured live traffic."
)
SHORT = (
    "Rewrote 3 features of Landmark Group's retail app in React Native/TypeScript, verified "
    "against the legacy app's captured API traffic."
)


@dataclass(frozen=True)
class Fact:
    id: str
    text: str
    source: str


def test_same_contribution_role_variants_keep_the_richer_original_with_its_source_id():
    short, rich = Fact("W1.B1", SHORT, "overview"), Fact("W1.B8", RICH, "mobile")
    assert redundant_bullets(RICH, SHORT)
    assert deduplicate_facts([short, rich]) == [rich]
    assert deduplicate_facts([rich, short]) == [rich]
    assert short.text == SHORT and rich.text == RICH  # no synthesized or rewritten fact


@pytest.mark.parametrize("changed", [
    SHORT.replace("3 features", "4 features"),
    SHORT.replace("Landmark Group", "Acme Group"),
    SHORT.replace("React Native/TypeScript", "React Native/JavaScript"),
    SHORT.replace("Rewrote", "Did not rewrite"),
    SHORT.replace("Rewrote", "Planned to rewrite"),
])
def test_changed_metrics_clients_technologies_negation_or_plans_are_not_merged(changed):
    assert not redundant_bullets(RICH, changed)


def test_same_quantity_with_different_metric_units_is_not_a_duplicate():
    first = "Processed 2 million rows in the inventory pipeline using SQL validation and automated checks."
    second = first.replace("2 million", "2 thousand")
    assert not redundant_bullets(first, second)


def test_mid_sentence_negation_or_partial_completion_is_not_erased_by_a_richer_variant():
    assert not redundant_bullets(SHORT, SHORT.replace("verified", "partially verified"))
    assert not redundant_bullets(SHORT, SHORT.replace("verified", "not verified"))


def test_similar_technology_boilerplate_does_not_merge_different_early_targets():
    first = "Built a Python API for inventory records with input validation, integration tests and Docker deployment."
    second = first.replace("inventory records", "payroll records")
    assert not redundant_bullets(first, second)


def test_inventory_deduplicates_only_inside_an_owner_and_retains_other_distinct_work():
    base = Resume.model_validate({"experience": [
        {"company": "Example Labs", "title": "Developer", "bullets": [SHORT]},
        {"company": "Second Labs", "title": "Developer", "bullets": [SHORT]},
    ]})
    inventory = build_inventory(base, [SourceDocument("mobile", "mobile.md", f"""Company: Example Labs
Role: Developer
## Resume bullets
- {RICH}
- Built a Python API for 500 users with input validation.
""")])
    first, second = inventory.entries
    assert [fact.text for fact in first.bullets] == [RICH, "Built a Python API for 500 users with input validation."]
    assert first.bullets[0].id == "W1.B2" and first.bullets[0].source == "mobile"
    assert second.bullets[0].text == SHORT and second.bullets[0].id == "W2.B1"
    assert base.experience[0].bullets == [SHORT]
