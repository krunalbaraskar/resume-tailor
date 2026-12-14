"""Texts longer than the embedding model's input are embedded whole, not cut off."""

import numpy as np

from resumepilot_api.adapters.local_embedder import LocalEmbedder


class StubModel:
    """One token per word, a 6-token input, and a vector that records which words it saw."""

    max_seq_length = 8  # 6 tokens + [CLS] + [SEP]
    vocabulary = ("alpha", "beta", "gamma", "fraud")

    def tokenizer(self, text, add_special_tokens=True):
        return {"input_ids": text.split()}

    def encode(self, texts, normalize_embeddings, batch_size):
        self.seen = list(texts)
        rows = []
        for text in texts:
            vec = np.array([text.split().count(word) for word in self.vocabulary], dtype=float) + 1e-9
            rows.append(vec / np.linalg.norm(vec))
        return np.array(rows)


def embedder() -> LocalEmbedder:
    e = LocalEmbedder()
    e._model = StubModel()
    return e


def test_a_short_text_is_one_window():
    assert embedder()._windows("alpha beta") == ["alpha beta"]


def test_a_long_text_is_split_into_windows_that_each_fit_and_cover_every_word():
    text = " ".join(["alpha"] * 10 + ["fraud"] * 3)
    windows = embedder()._windows(text)
    assert all(len(w.split()) <= 6 for w in windows)
    assert " ".join(windows) == text


async def test_the_end_of_a_long_text_still_shapes_its_vector():
    e = embedder()
    [vec] = await e.embed_many([" ".join(["alpha"] * 12 + ["fraud"] * 2)])
    assert vec[3] > 0.1  # "fraud" only appears after the first 6 tokens
    assert abs(np.linalg.norm(vec) - 1) < 1e-6
