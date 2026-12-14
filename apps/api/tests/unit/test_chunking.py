import pytest

from resumepilot_api.domain.chunking import (
    DEFAULT_CHUNK_WORDS,
    chunk_sections,
    split_plain_sections,
)
from resumepilot_api.domain.entities import Section


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_empty_input_gives_no_chunks():
    assert chunk_sections([]) == []
    assert chunk_sections([Section(None, "   \n ")]) == []


def test_short_section_is_one_chunk():
    chunks = chunk_sections([Section("Skills", words(40))])
    assert len(chunks) == 1
    assert chunks[0].content == words(40)


def test_exactly_chunk_size_is_one_chunk_and_one_more_word_makes_two():
    assert len(chunk_sections([Section(None, words(DEFAULT_CHUNK_WORDS))])) == 1
    assert len(chunk_sections([Section(None, words(DEFAULT_CHUNK_WORDS + 1))])) == 2


def test_windows_are_150_words_with_30_word_overlap():
    chunks = chunk_sections([Section(None, words(390))])
    assert len(chunks) == 3  # windows start at word 0, 120, 240
    parts = [c.content.split() for c in chunks]
    assert len(parts[0]) == 150 and len(parts[1]) == 150 and len(parts[2]) == 150
    assert parts[0][-30:] == parts[1][:30]  # overlap
    assert parts[1][-30:] == parts[2][:30]
    covered = {w for p in parts for w in p}
    assert covered == set(words(390).split())  # nothing lost


def test_a_window_fits_the_embedding_models_256_token_input():
    """A chunk longer than the embedder's input is embedded without its end (invisible to search)."""
    tech = ("Reduced p95 latency from 820 ms to 210 ms with Redis caching, FastAPI, PostgreSQL 16, "
            "pgvector HNSW indexes and Celery ETL (1.2M rows/day); ")
    text = " ".join(tech.split() * 40)
    chunk = chunk_sections([Section(None, text)])[0].content
    # Word-piece tokenizers split numbers, units and punctuation: allow 1.7 tokens per word.
    assert len(chunk.split()) * 1.7 <= 256


def test_chunks_never_cross_section_boundaries():
    sections = [Section("Experience", words(100, "a")), Section("Education", words(100, "b"))]
    chunks = chunk_sections(sections)
    assert len(chunks) == 2
    assert all(w.startswith("a") for w in chunks[0].content.split())
    assert all(w.startswith("b") for w in chunks[1].content.split())


def test_metadata_and_sequential_index():
    sections = [
        Section("Experience", words(250, "a"), page_num=1),
        Section("Projects", words(10, "b"), page_num=2),
    ]
    chunks = chunk_sections(sections)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert [(c.section_name, c.page_num) for c in chunks] == [
        ("Experience", 1),
        ("Experience", 1),
        ("Projects", 2),
    ]


def test_bad_parameters_rejected():
    with pytest.raises(ValueError):
        chunk_sections([Section(None, "x")], size=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_sections([Section(None, "x")], size=0, overlap=0)


# --- heading detection for plain text / markdown / pdf text ---


def test_markdown_headings():
    text = "intro line\n# Experience\nbuilt things\n## Projects\nDocPilot"
    secs = split_plain_sections(text)
    assert [s.name for s in secs] == [None, "Experience", "Projects"]
    assert secs[1].text == "built things"


def test_all_caps_headings():
    text = "EDUCATION\nBSc Computer Science\nSKILLS\nPython, SQL"
    secs = split_plain_sections(text)
    assert [s.name for s in secs] == ["EDUCATION", "SKILLS"]


def test_underlined_headings():
    text = "Work History\n============\nDid stuff\n\nSkills\n------\nPython"
    secs = split_plain_sections(text)
    assert [s.name for s in secs] == ["Work History", "Skills"]
    assert secs[0].text == "Did stuff"


def test_normal_lines_are_not_headings():
    text = "I built an API using AWS and Docker.\nNLP\nShipped it."
    secs = split_plain_sections(text)
    assert len(secs) == 1 and secs[0].name is None


def test_page_num_is_passed_through():
    secs = split_plain_sections("SKILLS\nPython", page_num=3)
    assert secs[0].page_num == 3


def test_source_boundaries_are_preserved_for_fact_verification():
    source = "Acme Labs\nEngineer\n2021-2022\nBuilt an API.\n\nBeta Systems\nIntern\n2020-2021"
    assert chunk_sections([Section("Experience", source)])[0].content == source
