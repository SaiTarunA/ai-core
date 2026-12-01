"""The contract each embedding provider adapter implements."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ai_core.embeddings.catalog import EmbeddingModel
from ai_core.embeddings.types import EmbeddingResult, Purpose


class EmbeddingProvider(Protocol):
    name: str

    async def embed(self, model: EmbeddingModel, texts: Sequence[str], purpose: Purpose) -> EmbeddingResult:
        """One vector per text, in order, in one request (at most `model.max_texts` texts).
        `purpose`: applied as the model needs it (a prefix, an instruction), or ignored."""
        ...

    async def close(self) -> None: ...
