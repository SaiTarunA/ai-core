"""What embedding providers return, and what a text is embedded for."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# What the texts are: "document" (stored and searched over) or "query" (a search question). Many
# models need them told apart (e5: "query: " / "passage: " prefixes, bge: a query instruction);
# each provider applies what its model needs. OpenAI's models need nothing.
Purpose = Literal["document", "query"]


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """One vector per input text, in input order, and the input tokens the call used."""

    vectors: list[list[float]]
    input_tokens: int
