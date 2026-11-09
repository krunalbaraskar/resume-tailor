from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    """A heading-delimited part of a document. `name` is None for text before any heading."""

    name: str | None
    text: str
    page_num: int | None = None


@dataclass(frozen=True)
class Evidence:
    """A chunk retrieved for a question, with where it came from."""

    chunk_id: str
    content: str
    filename: str
    section_name: str | None = None
    page_num: int | None = None


@dataclass(frozen=True)
class TextChunk:
    """One retrievable piece of text, ready to be embedded and stored in `chunks`."""

    chunk_index: int
    content: str
    section_name: str | None = None
    page_num: int | None = None
