"""How every operation calls a model: `llm/operations.toml`, committed and reviewed with the code.

The file is the full definition. Code only names an operation (`Operation("chat_summary")`).
`[defaults]` holds the values every operation starts from; `[operations.<name>]` lists only what
differs for that operation (an empty entry means exactly the defaults). Every operation the code
uses must have an entry. The only override from outside the file is `AI_CORE_LLM__FORCE_MODEL`
(env): an emergency switch for the model of every operation, e.g. during a provider outage.

`fallback_model`: the model used instead when `model`'s provider has no API key on this server, so
a server runs with one provider's key (generating operations only; never for embeddings).
"""

from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# "none": as little reasoning as the model allows (see catalog.ModelSpec.reasoning_for).
Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
OPERATIONS_FILE = "operations.toml"


class Defaults(BaseModel):
    """What every operation uses unless its own entry says otherwise."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str  # a key of catalog.MODELS
    fallback_model: str | None = None  # when `model`'s provider has no API key here
    max_output_tokens: int = Field(gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)  # non-reasoning OpenAI models only
    effort: Effort | None = None
    web_search: bool = False
    parallel_tool_calls: bool = True


class OperationChoice(BaseModel):
    """One operation's differences from the defaults. Every field is optional."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str | None = None
    fallback_model: str | None = None
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)
    effort: Effort | None = None
    web_search: bool | None = None
    parallel_tool_calls: bool | None = None


class ModelChoices(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    defaults: Defaults
    operations: dict[str, OperationChoice] = {}


def load_model_choices(path: Path | None = None) -> ModelChoices:
    """The committed file (or another one, for tests). Invalid content fails at startup."""
    if path is None:
        text = resources.files("ai_core.llm").joinpath(OPERATIONS_FILE).read_text(encoding="utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    return ModelChoices.model_validate(tomllib.loads(text))
