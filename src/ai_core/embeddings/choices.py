"""Which model each embedding operation uses: `embeddings/operations.toml`, committed and reviewed
with the code. Code only names an operation (`EmbeddingOperation("document_embedding")`)."""

from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path

from pydantic import BaseModel, ConfigDict

OPERATIONS_FILE = "operations.toml"


class EmbeddingChoice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str  # a key of catalog.EMBEDDING_MODELS


class EmbeddingChoices(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    operations: dict[str, EmbeddingChoice] = {}


def load_embedding_choices(path: Path | None = None) -> EmbeddingChoices:
    """The committed file (or another one, for tests). Invalid content fails at startup."""
    if path is None:
        text = resources.files("ai_core.embeddings").joinpath(OPERATIONS_FILE).read_text(encoding="utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    return EmbeddingChoices.model_validate(tomllib.loads(text))
