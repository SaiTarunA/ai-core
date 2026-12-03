"""The single entry point every feature uses to embed text.

A feature names an `EmbeddingOperation` ("document_embedding") and calls
`embedder.embed(ctx, operation, texts, purpose=...)`. Which model the operation uses is defined
only in `embeddings/operations.toml`. The embedder calls the provider and bills EVERY call
(`ai_billing_info`, like model calls). Features never import a provider SDK or
`embeddings/providers/`.

Never logged: the texts. Logged: operation, model, texts, tokens, duration.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from ai_core.context import RequestContext
from ai_core.embeddings.catalog import EmbeddingModel, get_embedding_model
from ai_core.embeddings.choices import EmbeddingChoices
from ai_core.embeddings.providers.base import EmbeddingProvider
from ai_core.embeddings.types import Purpose
from ai_core.errors import LLMError, UpstreamUnavailableError

log = logging.getLogger("ai_core.embeddings")

_OPERATION_NAME = re.compile(r"^[a-z][a-z0-9_]{0,29}$")  # ai_billing_info.ai_operation_type is 30 chars

# Every EmbeddingOperation created so far (features create theirs when imported, before startup).
DECLARED_EMBEDDING_OPERATIONS: set[str] = set()


@dataclass(frozen=True, slots=True)
class EmbeddingOperation:
    """One kind of embedding a feature makes. Only a name: its model is in
    embeddings/operations.toml. The name is also recorded on every billing row."""

    name: str

    def __post_init__(self) -> None:
        if not _OPERATION_NAME.match(self.name):
            raise ValueError(f"Operation name {self.name!r}: lowercase, digits, _; at most 30 chars.")
        DECLARED_EMBEDDING_OPERATIONS.add(self.name)


class EmbeddingUsageRecorder(Protocol):
    async def record_embedding(
        self, ctx: RequestContext, *, operation: str, model: EmbeddingModel, input_tokens: int
    ) -> None: ...


class Embedder:
    def __init__(
        self,
        providers: Mapping[str, EmbeddingProvider],
        recorder: EmbeddingUsageRecorder,
        choices: EmbeddingChoices,
    ) -> None:
        """A model whose provider has no API key here is logged at startup, and embedding calls for it
        answer 503 upstream_unavailable: the process starts with any one model key (decided
        2026-12-02), and features that need no embeddings keep working."""
        self._providers = dict(providers)
        self._recorder = recorder
        self._choices = choices
        self._check_settings()

    async def embed(
        self, ctx: RequestContext, operation: EmbeddingOperation, texts: Sequence[str], *, purpose: Purpose
    ) -> list[list[float]]:
        """One vector per text, in order: one provider request, billed to the caller. At most the
        model's `max_texts` per call. `purpose`: "document" for what is stored and searched over,
        "query" for a search question."""
        if not texts:
            return []
        model = self.model(operation)
        if len(texts) > model.max_texts:
            raise ValueError(f"At most {model.max_texts} texts per embed call, got {len(texts)}.")
        provider = self._provider(model)
        started = time.perf_counter()
        result = await provider.embed(model, texts, purpose)
        if len(result.vectors) != len(texts):
            log.error("embedding count mismatch", extra={"fields": {"operation": operation.name}})
            raise LLMError()
        log.info(
            "embedding call",
            extra={
                "fields": {
                    "operation": operation.name,
                    "provider": model.provider,
                    "model": model.key,
                    "purpose": purpose,
                    "texts": len(texts),
                    "input_tokens": result.input_tokens,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            },
        )
        await self._record(ctx, operation, model, result.input_tokens)
        return result.vectors

    def model(self, operation: EmbeddingOperation) -> EmbeddingModel:
        """The model an operation uses (also to check an index was built with the same one)."""
        entry = self._choices.operations.get(operation.name)
        if entry is None:
            log.error(
                "operation not in embeddings/operations.toml", extra={"fields": {"operation": operation.name}}
            )
            raise LLMError()
        return get_embedding_model(entry.model)

    async def close(self) -> None:
        for provider in self._providers.values():
            await provider.close()

    def _provider(self, model: EmbeddingModel) -> EmbeddingProvider:
        provider = self._providers.get(model.provider)
        if provider is None:
            log.error("embedding provider not configured", extra={"fields": {"provider": model.provider}})
            raise UpstreamUnavailableError("The AI service is not configured on this server.")
        return provider

    def _check_settings(self) -> None:
        """At startup: every operation the code declares has an entry in operations.toml, entry
        names are valid, every model named exists, and a model whose provider has no key is logged."""
        missing = sorted(DECLARED_EMBEDDING_OPERATIONS - self._choices.operations.keys())
        if missing:
            raise ValueError(f"embeddings/operations.toml has no entry for: {missing}")
        for name, entry in self._choices.operations.items():
            if not _OPERATION_NAME.match(name):
                raise ValueError(f"embeddings/operations.toml: invalid operation name {name!r}")
            model = get_embedding_model(entry.model)
            if model.provider not in self._providers:
                log.warning(
                    "embedding provider not configured; embedding calls answer 503",
                    extra={
                        "fields": {
                            "operation": name,
                            "model": model.key,
                            "key": f"AI_CORE_EMBEDDINGS__{model.provider.upper()}_API_KEY",
                        }
                    },
                )

    async def _record(
        self, ctx: RequestContext, operation: EmbeddingOperation, model: EmbeddingModel, input_tokens: int
    ) -> None:
        try:
            await self._recorder.record_embedding(
                ctx, operation=operation.name, model=model, input_tokens=input_tokens
            )
        except Exception:  # billing must never fail the user's request; the recorder logs details
            log.exception("embedding usage not recorded", extra={"fields": {"operation": operation.name}})
