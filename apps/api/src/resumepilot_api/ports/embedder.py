from typing import Protocol


class EmbedderPort(Protocol):
    """Anything that turns text into fixed-size vectors. Swappable (local model, fake, API)."""

    dim: int

    async def embed_many(self, texts: list[str]) -> list[list[float]]: ...

    async def embed(self, text: str) -> list[float]: ...
