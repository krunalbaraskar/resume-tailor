"""Wiring: picks which concrete adapter to use for each port, based on settings."""

from functools import lru_cache

from resumepilot_api.core.config import settings
from resumepilot_api.ports.embedder import EmbedderPort


@lru_cache
def get_embedder() -> EmbedderPort:
    if settings.embedder_provider == "hash":
        from resumepilot_api.adapters.hash_embedder import HashEmbedder

        return HashEmbedder()
    from resumepilot_api.adapters.local_embedder import LocalEmbedder

    return LocalEmbedder()
