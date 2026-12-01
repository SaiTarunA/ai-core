"""The embedding models ai-core may use: provider, limits, vector size and price (for billing).

Prices are USD per 1M input tokens (embedding models have no output), from the provider's pricing
page (developers.openai.com/api/docs/pricing, checked 2026-11-26). Check them again whenever a
model is added or a price changes.

`billing_id` / `billing_name` / `billing_provider` are what `ai_billing_info` stores (`model_id`
varchar(20), `modelname` varchar(20), `model_provider` varchar(30)). The ids (100 and up) are
PLACEHOLDERS until `opensips.ai_model_details` lists these models.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

EmbeddingProviderName = Literal["openai"]

_BILLING_PROVIDERS = {"openai": "OpenAI"}


@dataclass(frozen=True, slots=True)
class EmbeddingModel:
    key: str  # the provider's model name, also the key in EMBEDDING_MODELS
    provider: EmbeddingProviderName
    billing_id: str
    billing_name: str
    dimensions: int  # vector size: an index is built for exactly one model and size
    max_input_tokens: int  # per text
    max_texts: int  # per request
    price: Decimal  # USD per 1M input tokens

    @property
    def billing_provider(self) -> str:
        return _BILLING_PROVIDERS[self.provider]


def _openai(key: str, billing_id: str, billing_name: str, price: str, *, dimensions: int) -> EmbeddingModel:
    """OpenAI: at most 8,191 tokens per text and 2,048 texts per request."""
    return EmbeddingModel(
        key=key,
        provider="openai",
        billing_id=billing_id,
        billing_name=billing_name,  # the full name does not fit ai_billing_info.modelname (20)
        dimensions=dimensions,
        max_input_tokens=8191,
        max_texts=2048,
        price=Decimal(price),
    )


_MODELS = (
    _openai("text-embedding-3-small", "140", "text-embed-3-small", "0.02", dimensions=1536),
    _openai("text-embedding-3-large", "141", "text-embed-3-large", "0.13", dimensions=3072),
)
EMBEDDING_MODELS: dict[str, EmbeddingModel] = {model.key: model for model in _MODELS}


def _check(models: tuple[EmbeddingModel, ...]) -> None:
    """Values must fit ai_billing_info's columns, or billing inserts would fail."""
    for model in models:
        if len(model.billing_id) > 20 or len(model.billing_name) > 20 or len(model.billing_provider) > 30:
            raise ValueError(f"{model.key}: billing values do not fit ai_billing_info")
    if len(EMBEDDING_MODELS) != len(models) or len({m.billing_id for m in models}) != len(models):
        raise ValueError("embedding model keys and billing ids must be unique")


_check(_MODELS)


def get_embedding_model(key: str) -> EmbeddingModel:
    try:
        return EMBEDDING_MODELS[key]
    except KeyError:
        raise ValueError(f"Unknown embedding model {key!r}; known: {sorted(EMBEDDING_MODELS)}") from None
