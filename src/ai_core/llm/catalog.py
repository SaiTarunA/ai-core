"""The models ai-core may use: provider, limits, capabilities and prices (for billing).

Prices are USD per 1M tokens, from the providers' pricing pages (checked 2026-11-26):
platform.claude.com/docs/en/about-claude/pricing and developers.openai.com/api/docs/pricing.
Check them again whenever a model is added or a price changes.

`billing_id` / `billing_name` / `billing_provider` are what `ai_billing_info` stores (`model_id`
varchar(20), `modelname` varchar(20), `model_provider` varchar(30)). Ids come from
`opensips.ai_model_details` where the model is listed there (gpt-4o-mini 4, gpt-4.1 5);
every other id (100 and up) is a PLACEHOLDER until that table has the model.

Reasoning effort: each model lists the levels it accepts. "none" means "as little reasoning as
the model allows", and `no_reasoning` says how each model does that; a level a model does not
accept becomes the nearest level it does (see `reasoning_for`).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

Provider = Literal["openai", "anthropic"]
ModelKind = Literal["llm", "embedding"]
NoReasoning = Literal[
    "not_a_reasoning_model",  # nothing to turn off
    "effort_none",  # OpenAI: reasoning.effort "none"
    "omit_thinking",  # Anthropic: thinking is off unless asked for
    "thinking_disabled",  # Anthropic: thinking {"type": "disabled"}
    "between_tools",  # Anthropic: thinking {"type": "between_tools"} (no disabled mode)
    "lowest_effort",  # thinking cannot be turned off: use the lowest effort
]
EFFORT_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max")
_PER_SEARCH = Decimal("0.01")  # web search: $10 per 1,000 searches (both providers)


@dataclass(frozen=True, slots=True)
class Prices:
    """USD per 1M tokens."""

    input: Decimal
    cached_input: Decimal  # prompt-cache reads
    cache_write: Decimal  # prompt-cache writes
    output: Decimal


@dataclass(frozen=True, slots=True)
class ReasoningPlan:
    """What to send for a requested effort: an effort level, or a way to turn reasoning down."""

    effort: str | None  # None: send no effort
    thinking: Literal["default", "disabled", "between_tools"] = "default"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str  # the provider's model name, also the key in MODELS
    provider: Provider
    billing_id: str
    billing_name: str
    max_input_tokens: int
    max_output_tokens: int
    prices: Prices
    # Prices for prompts above a size, where a model charges more for long prompts.
    long_prompt: tuple[int, Prices] | None = None
    efforts: tuple[str, ...] = ()  # accepted reasoning effort levels, lowest first
    no_reasoning: NoReasoning = "not_a_reasoning_model"
    supports_temperature: bool = False
    supports_forced_tool_choice: bool = True  # tool_choice "required"
    # Models that think by default count thinking against max output tokens: never ask for fewer.
    min_output_tokens: int = 1
    web_search_tool: str | None = None  # the provider's hosted web search tool type
    web_search_price: Decimal = _PER_SEARCH
    deprecated: bool = False
    # "embedding": turns text into vectors (`LLMGateway.embed`); it cannot generate, and an LLM
    # cannot embed. `max_input_tokens` is then per text, and `dimensions` the vector size.
    kind: ModelKind = "llm"
    dimensions: int | None = None

    @property
    def billing_provider(self) -> str:
        return "OpenAI" if self.provider == "openai" else "Anthropic"

    def prices_for(self, input_tokens: int) -> Prices:
        if self.long_prompt is not None and input_tokens > self.long_prompt[0]:
            return self.long_prompt[1]
        return self.prices

    def reasoning_for(self, effort: str | None) -> ReasoningPlan:
        """How to send a requested effort to this model."""
        if effort is None or not self.efforts and self.no_reasoning == "not_a_reasoning_model":
            return ReasoningPlan(effort=None)
        if effort == "none":
            if self.no_reasoning == "effort_none":
                return ReasoningPlan(effort="none")
            if self.no_reasoning == "thinking_disabled":
                return ReasoningPlan(effort=None, thinking="disabled")
            if self.no_reasoning == "between_tools":
                return ReasoningPlan(effort=None, thinking="between_tools")
            if self.no_reasoning == "lowest_effort":
                return ReasoningPlan(effort=self.efforts[0])
            return ReasoningPlan(effort=None)  # not_a_reasoning_model / omit_thinking
        if not self.efforts:
            return ReasoningPlan(effort=None)
        if effort in self.efforts:
            return ReasoningPlan(effort=effort)
        # The highest accepted level at or below the request, else the lowest accepted level.
        wanted = EFFORT_ORDER.index(effort)
        lower = [level for level in self.efforts if EFFORT_ORDER.index(level) <= wanted]
        return ReasoningPlan(effort=lower[-1] if lower else self.efforts[0])


def _d(value: str) -> Decimal:
    return Decimal(value)


def _p(inp: str, cached: str, write: str, out: str) -> Prices:
    return Prices(_d(inp), _d(cached), _d(write), _d(out))


# --- OpenAI -----------------------------------------------------------------------------------
_LOW_TO_MAX = ("low", "medium", "high", "xhigh", "max")
_NONE_TO_MAX = _LOW_TO_MAX  # "none" is handled by no_reasoning="effort_none"
_LOW_TO_XHIGH = ("low", "medium", "high", "xhigh")
_LONG = 272_000  # OpenAI: above this, the whole request is priced at the long-prompt rates


def _gpt(
    key: str,
    billing_id: str,
    prices: Prices,
    *,
    long_prices: Prices | None = None,
    efforts: tuple[str, ...] = (),
    accepts_none: bool = True,
    max_input: int = 922_000,
    max_output: int = 128_000,
    deprecated: bool = False,
) -> ModelSpec:
    reasoning = bool(efforts)
    return ModelSpec(
        key=key,
        provider="openai",
        billing_id=billing_id,
        billing_name=key,
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        prices=prices,
        long_prompt=(_LONG, long_prices) if long_prices else None,
        efforts=efforts,
        no_reasoning=("effort_none" if accepts_none else "lowest_effort")
        if reasoning
        else "not_a_reasoning_model",
        supports_temperature=not reasoning,  # not documented for reasoning models: never sent to them
        web_search_tool="web_search",
        deprecated=deprecated,
    )


_OPENAI = (
    # GPT-6 family
    _gpt(
        "gpt-6.2-astra",
        "101",
        _p("8", "0.40", "10", "40"),
        long_prices=_p("16", "0.80", "20", "60"),
        efforts=_LOW_TO_MAX,
        accepts_none=False,
    ),
    _gpt(
        "gpt-6.2-sol",
        "102",
        _p("2", "0.10", "2.50", "10"),
        long_prices=_p("4", "0.20", "5", "15"),
        efforts=_LOW_TO_MAX,
        accepts_none=False,
    ),
    _gpt(
        "gpt-6-astra",
        "103",
        _p("10", "1.00", "12.50", "50"),
        long_prices=_p("20", "2", "25", "75"),
        efforts=_LOW_TO_MAX,
        accepts_none=False,
    ),
    _gpt(
        "gpt-6.1-sol",
        "104",
        _p("2", "0.10", "2.50", "10"),
        long_prices=_p("4", "0.20", "5", "15"),
        efforts=_LOW_TO_MAX,
        accepts_none=False,
    ),
    _gpt(
        "gpt-6-sol",
        "105",
        _p("2", "0.20", "2.50", "10"),
        long_prices=_p("4", "0.40", "5", "15"),
        efforts=_NONE_TO_MAX,
    ),
    _gpt(
        "gpt-6.1-terra",
        "106",
        _p("1", "0.05", "1.25", "5"),
        long_prices=_p("2", "0.10", "2.50", "7.50"),
        efforts=_NONE_TO_MAX,
    ),
    _gpt(
        "gpt-6-luna",
        "107",
        _p("0.10", "0.01", "0.125", "0.50"),
        long_prices=_p("0.20", "0.02", "0.25", "0.75"),
        efforts=_NONE_TO_MAX,
    ),
    # GPT-5.6 / 5.5 / 5.4
    _gpt(
        "gpt-5.6-sol",
        "108",
        _p("4", "0.40", "5", "20"),
        long_prices=_p("8", "0.80", "10", "30"),
        efforts=_NONE_TO_MAX,
    ),
    _gpt(
        "gpt-5.6-terra",
        "109",
        _p("2", "0.20", "2.50", "12"),
        long_prices=_p("4", "0.40", "5", "18"),
        efforts=_NONE_TO_MAX,
    ),
    _gpt(
        "gpt-5.6-luna",
        "110",
        _p("0.20", "0.02", "0.25", "1.20"),
        long_prices=_p("0.40", "0.04", "0.50", "1.80"),
        efforts=_NONE_TO_MAX,
    ),
    _gpt(
        "gpt-5.5",
        "111",
        _p("5", "0.50", "5", "30"),
        long_prices=_p("10", "1.00", "10", "45"),
        efforts=_LOW_TO_XHIGH,
        max_input=1_050_000,
    ),
    _gpt(
        "gpt-5.4",
        "112",
        _p("2.50", "0.25", "2.50", "15"),
        long_prices=_p("5", "0.50", "5", "22.50"),
        efforts=_LOW_TO_XHIGH,
        max_input=1_050_000,
    ),
    _gpt(
        "gpt-5.4-mini", "113", _p("0.75", "0.075", "0.75", "4.50"), efforts=_LOW_TO_XHIGH, max_input=272_000
    ),
    # GPT-4 family (non-reasoning; used by the existing features; deprecated by OpenAI)
    _gpt("gpt-4.1", "5", _p("2", "0.50", "2", "8"), max_input=1_047_576, max_output=32_768, deprecated=True),
    _gpt(
        "gpt-4.1-mini",
        "114",
        _p("0.40", "0.10", "0.40", "1.60"),
        max_input=1_047_576,
        max_output=32_768,
        deprecated=True,
    ),
    _gpt(
        "gpt-4o-mini",
        "4",
        _p("0.15", "0.075", "0.15", "0.60"),
        max_input=128_000,
        max_output=16_384,
        deprecated=True,
    ),
)

# --- Anthropic --------------------------------------------------------------------------------
_CLAUDE_LOW_TO_MAX = ("low", "medium", "high", "xhigh", "max")
_DYNAMIC_SEARCH = "web_search_20260209"  # with dynamic filtering: Claude 4.6 and later
_BASIC_SEARCH = "web_search_20250305"


def _claude(
    key: str,
    billing_id: str,
    prices: Prices,
    *,
    efforts: tuple[str, ...],
    no_reasoning: NoReasoning,
    thinks_by_default: bool,
    billing_name: str | None = None,
    long_prices: tuple[int, Prices] | None = None,
    max_input: int = 1_000_000,
    max_output: int = 128_000,
    web_search_tool: str = _DYNAMIC_SEARCH,
) -> ModelSpec:
    return ModelSpec(
        key=key,
        provider="anthropic",
        billing_id=billing_id,
        billing_name=billing_name or key,
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        prices=prices,
        long_prompt=long_prices,
        efforts=efforts,
        no_reasoning=no_reasoning,
        supports_temperature=False,  # the API no longer takes sampling parameters
        # Forced tool use is rejected on the newest models and with thinking on.
        supports_forced_tool_choice=not thinks_by_default,
        min_output_tokens=4096 if thinks_by_default else 1,
        web_search_tool=web_search_tool,
    )


_ANTHROPIC = (
    # Claude Fable: thinking always on, cannot be disabled.
    _claude(
        "claude-fable-5-2",
        "120",
        _p("8", "0.20", "10", "40"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="lowest_effort",
        thinks_by_default=True,
    ),
    _claude(
        "claude-fable-5-1",
        "121",
        _p("10", "0.25", "12.50", "50"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="lowest_effort",
        thinks_by_default=True,
    ),
    _claude(
        "claude-fable-5",
        "122",
        _p("10", "1", "12.50", "50"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="lowest_effort",
        thinks_by_default=True,
    ),
    # Claude Opus
    _claude(
        "claude-opus-5-5",
        "123",
        _p("4", "0.20", "5", "20"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="lowest_effort",
        thinks_by_default=True,
    ),
    _claude(
        "claude-opus-5",
        "124",
        _p("5", "0.50", "6.25", "25"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="thinking_disabled",
        thinks_by_default=True,
    ),
    _claude(
        "claude-opus-4-8",
        "125",
        _p("5", "0.50", "6.25", "25"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="omit_thinking",
        thinks_by_default=False,
    ),
    _claude(
        "claude-opus-4-7",
        "126",
        _p("5", "0.50", "6.25", "25"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="omit_thinking",
        thinks_by_default=False,
    ),
    _claude(
        "claude-opus-4-6",
        "127",
        _p("5", "0.50", "6.25", "25"),
        efforts=("low", "medium", "high", "max"),
        no_reasoning="omit_thinking",
        thinks_by_default=False,
    ),
    _claude(
        "claude-opus-4-5-20251101",
        "128",
        _p("5", "0.50", "6.25", "25"),
        billing_name="claude-opus-4-5",
        efforts=("low", "medium", "high"),
        no_reasoning="omit_thinking",
        thinks_by_default=False,
        max_input=200_000,
        max_output=64_000,
        web_search_tool=_BASIC_SEARCH,
    ),
    # Claude Sonnet
    _claude(
        "claude-sonnet-5-5",
        "129",
        _p("2", "0.10", "2.50", "10"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="between_tools",
        thinks_by_default=True,
    ),
    _claude(
        "claude-sonnet-5",
        "130",
        _p("2", "0.20", "2.50", "10"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="thinking_disabled",
        thinks_by_default=True,
    ),
    _claude(
        "claude-sonnet-4-6",
        "131",
        _p("3", "0.30", "3.75", "15"),
        efforts=("low", "medium", "high", "max"),
        no_reasoning="omit_thinking",
        thinks_by_default=False,
    ),
    _claude(
        "claude-sonnet-4-5-20250929",
        "132",
        _p("3", "0.30", "3.75", "15"),
        billing_name="claude-sonnet-4-5",
        efforts=(),
        no_reasoning="omit_thinking",
        thinks_by_default=False,
        max_input=200_000,
        max_output=64_000,
        web_search_tool=_BASIC_SEARCH,
    ),
    # Claude Haiku
    _claude(
        "claude-haiku-5-5",
        "133",
        _p("0.10", "0.01", "0.125", "0.50"),
        efforts=_CLAUDE_LOW_TO_MAX,
        no_reasoning="thinking_disabled",
        thinks_by_default=True,
        long_prices=(100_000, _p("0.50", "0.05", "0.625", "2.50")),
    ),
    _claude(
        "claude-haiku-4-5-20251001",
        "134",
        _p("1", "0.10", "1.25", "5"),
        billing_name="claude-haiku-4-5",
        efforts=(),
        no_reasoning="omit_thinking",
        thinks_by_default=False,
        max_input=200_000,
        max_output=64_000,
        web_search_tool=_BASIC_SEARCH,
    ),
)


def _embedding(key: str, billing_id: str, billing_name: str, price: str, *, dimensions: int) -> ModelSpec:
    """An OpenAI embedding model: input tokens only (no output), at most 8,191 tokens per text."""
    return ModelSpec(
        key=key,
        provider="openai",
        billing_id=billing_id,
        billing_name=billing_name,  # the full name does not fit ai_billing_info.modelname (20)
        max_input_tokens=8191,
        max_output_tokens=0,
        prices=_p(price, price, price, "0"),
        kind="embedding",
        dimensions=dimensions,
    )


_EMBEDDINGS = (
    # opensips.ai_model_details once it is added there.
    _embedding("text-embedding-3-small", "140", "text-embed-3-small", "0.02", dimensions=1536),
    _embedding("text-embedding-3-large", "141", "text-embed-3-large", "0.13", dimensions=3072),
)

_MODELS = _OPENAI + _ANTHROPIC + _EMBEDDINGS
MODELS: dict[str, ModelSpec] = {model.key: model for model in _MODELS}


def _check(models: tuple[ModelSpec, ...]) -> None:
    """Values must fit ai_billing_info's columns, or billing inserts would fail."""
    for model in models:
        if len(model.billing_id) > 20 or len(model.billing_name) > 20 or len(model.billing_provider) > 30:
            raise ValueError(f"{model.key}: billing values do not fit ai_billing_info")
        if any(level not in EFFORT_ORDER for level in model.efforts):
            raise ValueError(f"{model.key}: unknown effort level")
    if len(MODELS) != len(models) or len({m.billing_id for m in models}) != len(models):
        raise ValueError("model keys and billing ids must be unique")


_check(_MODELS)


def get_model(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"Unknown model {key!r}; known: {sorted(MODELS)}") from None
