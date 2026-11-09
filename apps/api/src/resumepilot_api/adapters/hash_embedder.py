import hashlib
import math


class HashEmbedder:
    """Deterministic fake embedder for tests: a hashed bag-of-words, L2-normalised.

    Texts sharing words get similar vectors, but there is no real semantic quality.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in text.lower().split():
            idx = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % self.dim
            v[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def embed(self, text: str) -> list[float]:
        return self._vec(text)
