import asyncio


class LocalEmbedder:
    """all-MiniLM-L6-v2 running on this machine (free, 384 dimensions).

    The model loads lazily on first use (a few seconds, ~90 MB download the first time).
    Encoding is CPU-heavy and blocking, so it runs in a worker thread to keep the
    API responsive.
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

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self._load().encode(texts, normalize_embeddings=True, batch_size=32)
        return [v.tolist() for v in vecs]

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._encode, texts)

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_many([text]))[0]
