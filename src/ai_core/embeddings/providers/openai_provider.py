"""OpenAI embeddings. With `llm/providers/openai_provider.py`, the only modules that import the
`openai` SDK; this one has its own client and API key (AI_CORE_EMBEDDINGS__OPENAI_API_KEY)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import openai

from ai_core.embeddings.catalog import EmbeddingModel
from ai_core.embeddings.types import EmbeddingResult, Purpose
from ai_core.errors import AICoreError, LLMError, UpstreamUnavailableError

log = logging.getLogger("ai_core.embeddings.openai")


class OpenAIEmbeddings:
    name = "openai"

    def __init__(self, client: openai.AsyncOpenAI) -> None:
        self._client = client

    @classmethod
    def from_settings(cls, api_key: str, *, timeout_seconds: float, max_retries: int) -> OpenAIEmbeddings:
        return cls(openai.AsyncOpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=max_retries))

    async def embed(self, model: EmbeddingModel, texts: Sequence[str], purpose: Purpose) -> EmbeddingResult:
        # `purpose` is not used: OpenAI's models embed documents and queries the same way.
        # No encoding_format: the SDK then asks for base64 vectors and decodes them, a response
        # ~3.6x smaller than JSON floats.
        try:
            response = await self._client.embeddings.create(model=model.key, input=list(texts))
        except openai.OpenAIError as exc:
            raise _mapped(exc) from None
        items = sorted(response.data, key=lambda item: item.index)
        if len(items) != len(texts):
            log.error(
                "openai embeddings count mismatch",
                extra={"fields": {"model": model.key, "sent": len(texts), "received": len(items)}},
            )
            raise LLMError()
        tokens = response.usage.prompt_tokens if response.usage else 0
        return EmbeddingResult([list(item.embedding) for item in items], tokens)

    async def close(self) -> None:
        await self._client.close()


def _mapped(exc: openai.OpenAIError) -> AICoreError:
    status = getattr(exc, "status_code", None)
    log.error("openai request failed", extra={"fields": {"error": type(exc).__name__, "status": status}})
    transient = (
        openai.APITimeoutError,
        openai.APIConnectionError,
        openai.RateLimitError,
        openai.InternalServerError,
    )
    if isinstance(exc, transient) or (isinstance(status, int) and status >= 500):
        return UpstreamUnavailableError("The AI service is temporarily unavailable.")
    return LLMError()
