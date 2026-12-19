"""The deterministic claim checks that stand between model text and the user.

Each case is a realistic model output. "Caught" cases are the hallucinations the checks exist
for; "allowed" cases guard against false rejections, which make answers needlessly withheld.
The same cases are scored as precision/recall by scripts/evals/run_offline_evals.py.
"""

import pytest

from resumepilot_api.services.claims import (
    check_answer_point,
    check_extracted,
    check_rewrite,
    entities,
    invented_means,
    numbers,
)

SOURCE = ("Rewrote 3 features of the in-store retail app from Xamarin (C#) to React Native + "
          "TypeScript, cutting API calls by 35%.")


def test_entities_cover_tech_shapes_and_known_terms():
    found = entities("Migrated features to React Native and TypeScript on AWS with python, C++ and Node.js.")
    assert {"react native", "TypeScript", "AWS", "python", "C++", "Node.js"} <= found


def test_numbers_are_normalized():
    assert numbers("1,200 users and 35 % faster") == {"1200", "35%"}


@pytest.mark.parametrize("rewrite", [
    "Migrated 3 retail-app features from Xamarin (C#) to React Native and TypeScript, cutting API calls by 35%",
    "Cut API calls by 35% by rewriting 3 retail app features from Xamarin (C#) in React Native + TypeScript",
])
def test_faithful_rewrites_are_allowed(rewrite):
    assert check_rewrite(SOURCE, rewrite).ok


@pytest.mark.parametrize(("rewrite", "reason"), [
    ("Rewrote 3 features to React Native, cutting API calls by 40%", "numbers"),
    ("Rewrote 3 features to React Native on AWS Lambda, cutting API calls by 35%", "names"),
    ("Led the rewrite of 3 features to React Native, cutting API calls by 35%", "ownership"),
    ("Rewrote 3 features to React Native + TypeScript and mentored 5 engineers, cutting API calls by 35%", "numbers"),
])
def test_unfaithful_rewrites_are_caught(rewrite, reason):
    verdict = check_rewrite(SOURCE, rewrite)
    assert not verdict.ok and any(reason in r for r in verdict.reasons)


def test_a_dropped_negation_is_caught():
    original = "Built feature 3 and verified it on a device; it was not merged."
    assert not check_rewrite(original, "Built and merged feature 3 after device verification").ok


SOURCES = {"E1": "Skills: Python, SQL, PostgreSQL. Built a Flask REST API.", "JD": "Need C++ and Kafka. Based in Gurugram."}


@pytest.mark.parametrize(("text", "kind", "cited"), [
    ("Your files don't mention C++; they show Python and SQL.", "fact", ["E1"]),
    ("You built a Flask REST API in Python.", "fact", ["E1"]),
    ("The role is based in Gurugram.", "fact", ["JD"]),
    ("Be ready to explain how your Flask REST API would change if it had to use Kafka.", "advice", ["E1", "JD"]),
])
def test_grounded_answer_points_are_allowed(text, kind, cited):
    assert check_answer_point(text, kind, cited, SOURCES, "is C++ a strong fit?").ok


@pytest.mark.parametrize(("text", "cited"), [
    ("You have strong C++ experience.", ["E1"]),            # the question's word, used positively
    ("You deployed the Flask API on Docker.", ["E1"]),     # a tool no source mentions
    ("You have Kafka experience.", ["JD"]),                 # candidate claim backed only by the JD
    ("You served 10,000 users with the Flask API.", ["E1"]),  # an invented metric
    ("You built a Flask REST API.", ["E7"]),                # a citation that doesn't exist
])
def test_hallucinated_answer_points_are_caught(text, cited):
    assert not check_answer_point(text, "fact", cited, SOURCES, "is C++ a strong fit?").ok


def test_extracted_bullets_must_be_copied():
    doc = "## Resume bullets\n- Reduced inference latency from 80 ms to 24 ms with ONNX."
    assert check_extracted("Reduced inference latency from 80 ms to 24 ms with ONNX.", doc).ok
    assert not check_extracted("Reduced inference latency by 70% using TensorRT.", doc).ok


JD_RUST = "Backend Engineer.\nMust have: 2+ years of production Rust experience writing async network services with tokio."


@pytest.mark.parametrize("text", [
    "Yes, this job requires 2+ years of production Rust experience writing async network services with tokio.",
    "Yes, the job requires you to have 2+ years of production Rust experience.",
    "Yes, you'll need 2+ years of production Rust experience with tokio.",
    "Yes, you must have 2+ years of production Rust experience.",
])
def test_a_yes_about_what_the_job_requires_is_allowed(text):
    # "require" is the question's verb, not something a posting must say; and "you'll need"
    # restates the posting, it isn't a claim about the candidate.
    verdict = check_answer_point(text, "fact", ["JD"], {"JD": JD_RUST, "E1": "Python and Go services."},
                                 "Does this job require Rust?")
    assert verdict.ok, verdict.reasons


def test_a_candidate_claim_citing_only_the_jd_is_still_caught():
    verdict = check_answer_point("Yes, you have 2+ years of production Rust experience.", "fact", ["JD"],
                                 {"JD": JD_RUST, "E1": "Python and Go services."}, "Do I know Rust?")
    assert not verdict.ok


def test_separate_achievements_are_not_joined_as_cause_and_effect():
    original = ("Reverse-engineered the legacy app's API contracts by intercepting its traffic. "
                "Isolated an API-gateway 500 to an implicit header by proxy bisection, then fixed it app-wide.")
    assert invented_means(original, "Resolved an API-gateway 500 by reverse-engineering legacy API contracts")
    assert not invented_means(original, "Reverse-engineered the legacy API contracts and isolated an API-gateway 500 by proxy bisection")
    assert not invented_means("Reduced load time by caching results.", "Cut load time by caching results")
