import asyncio


class LocalEmbedder:
    """all-MiniLM-L6-v2 running on this machine (free, 384 dimensions).

    The model loads lazily on first use (a few seconds, ~90 MB download the first time).
    Encoding is CPU-heavy and blocking, so it runs in a worker thread to keep the
    API responsive.

    The model reads at most 256 tokens and silently drops the rest, so a text that is longer
    (dense technical lines can be, even inside a 150-word chunk) is embedded as the normalised
    mean of windows that each fit: every word counts towards the vector.
    """

    dim = 384
    _MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self) -> None:
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import (
                SentenceTransformer,  # heavy import, keep lazy
            )

            self._model = SentenceTransformer(self._MODEL_NAME)
        return self._model

    def _windows(self, text: str) -> list[str]:
        """The text as pieces of whole words that each fit the model's input."""
        model = self._load()
        limit = model.max_seq_length - 2  # [CLS] and [SEP]
        count = lambda piece: len(model.tokenizer(piece, add_special_tokens=False)["input_ids"])
        if count(text) <= limit:
            return [text]
        pieces, current = [], []
        for word in text.split():
            if current and count(" ".join([*current, word])) > limit:
                pieces.append(" ".join(current))
                current = []
            current.append(word)
        if current:
            pieces.append(" ".join(current))
        return pieces

    def _encode(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        windows = [self._windows(text) for text in texts]
        flat = [piece for pieces in windows for piece in pieces]
        vecs = self._load().encode(flat, normalize_embeddings=True, batch_size=32)
        out, at = [], 0
        for pieces in windows:
            vec = np.mean(vecs[at:at + len(pieces)], axis=0)
            at += len(pieces)
            out.append((vec / (np.linalg.norm(vec) or 1.0)).tolist())
        return out

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._encode, texts)

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_many([text]))[0]
