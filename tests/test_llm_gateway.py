"""The gateway: operations defined in operations.toml, billing on every call (also cut-off streams),
never failing on billing, input size checks."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from ai_core.config import LLMSettings
from ai_core.context import RequestContext
from ai_core.errors import InputSizeError, LLMError, UpstreamUnavailableError
from ai_core.llm.catalog import ModelSpec
from ai_core.llm.choices import Defaults, ModelChoices, OperationChoice, load_model_choices
from ai_core.llm.gateway import DECLARED_OPERATIONS, LLMGateway, Operation
from ai_core.llm.providers.base import ProviderRequest, UsageSink
from ai_core.llm.types import LLMResponse, Message, StreamCompleted, StreamEvent, TextDelta, Usage

CTX = RequestContext(
    site_id="7", archive_id="1001", agent_id="alice", site_name="Acme", client="streams-node"
)
USAGE = Usage(input_tokens=1000, cached_input_tokens=200, output_tokens=100)
DEFAULTS = Defaults(model="gpt-4.1-mini", max_output_tokens=500, temperature=0.3)


def _choices(defaults: Defaults = DEFAULTS, **operations: OperationChoice) -> ModelChoices:
    return ModelChoices(defaults=defaults, operations={"chat_summary": OperationChoice(), **operations})


class FakeProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.supports_files = name == "anthropic"
        self.requests: list[ProviderRequest] = []
        self.closed = False
        self.counted = ""

    def _response(self, request: ProviderRequest) -> LLMResponse:
        return LLMResponse(
            "Summary.", (), USAGE, "end", request.model.key, self.name, Message("assistant", "Summary.")
        )

    async def generate(self, request: ProviderRequest) -> LLMResponse:
        self.requests.append(request)
        return self._response(request)

    async def stream(self, request: ProviderRequest, usage_sink: UsageSink) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        usage_sink(Usage(input_tokens=1000))  # known at the start
        yield TextDelta("Sum")
        usage_sink(Usage(input_tokens=1000, output_tokens=40))
        yield TextDelta("mary.")
        usage_sink(USAGE)
        yield StreamCompleted(self._response(request))

    async def count_tokens(self, model: ModelSpec, text: str) -> int:
        self.counted = text
        return len(text.split())  # one token per word, for the tests

    async def close(self) -> None:
        self.closed = True


class RecordingRecorder:
    def __init__(self, fail: bool = False) -> None:
        self.records: list[dict[str, Any]] = []
        self.fail = fail

    async def record(
        self, ctx: RequestContext, *, operation: str, model: ModelSpec, usage: Usage, complete: bool
    ) -> None:
        if self.fail:
            raise RuntimeError("database down")
        self.records.append(
            {"ctx": ctx, "operation": operation, "model": model.key, "usage": usage, "complete": complete}
        )


def _gateway(
    choices: ModelChoices | None = None,
    settings: LLMSettings | None = None,
    recorder: RecordingRecorder | None = None,
):
    providers = {"openai": FakeProvider("openai"), "anthropic": FakeProvider("anthropic")}
    recorder = recorder or RecordingRecorder()
    gateway = LLMGateway(providers, recorder, settings or LLMSettings(), choices or _choices())
    return gateway, providers, recorder


SUMMARY = Operation("chat_summary")


# --- operations come from the file -----------------------------------------------------------


async def test_an_empty_entry_means_the_defaults_and_the_call_is_billed() -> None:
    gateway, providers, recorder = _gateway()
    response = await gateway.generate(CTX, SUMMARY, [Message.user("hi")], system="Summarise.")
    assert response.text == "Summary."
    request = providers["openai"].requests[0]
    assert (request.model.key, request.max_output_tokens, request.temperature) == ("gpt-4.1-mini", 500, 0.3)
    assert request.web_search is False and request.parallel_tool_calls is True
    assert recorder.records == [
        {"ctx": CTX, "operation": "chat_summary", "model": "gpt-4.1-mini", "usage": USAGE, "complete": True}
    ]


async def test_an_entry_overrides_only_what_it_sets() -> None:
    entry = OperationChoice(model="claude-opus-5-5", max_output_tokens=900, effort="high")
    gateway, providers, recorder = _gateway(_choices(chat_summary=entry))
    await gateway.generate(CTX, SUMMARY, [Message.user("hi")])
    request = providers["anthropic"].requests[-1]
    assert (request.model.key, request.max_output_tokens, request.reasoning.effort) == (
        "claude-opus-5-5",
        900,
        "high",
    )
    assert request.temperature == 0.3  # from the defaults (the adapter drops it for Claude)
    assert recorder.records[0]["model"] == "claude-opus-5-5"  # billed at the model actually used


async def test_one_model_for_everything_is_just_the_default_model() -> None:
    choices = _choices(
        Defaults(model="claude-sonnet-5-5", max_output_tokens=800), general_query=OperationChoice()
    )
    gateway, providers, _ = _gateway(choices)
    await gateway.generate(CTX, SUMMARY, [Message.user("hi")])
    await gateway.generate(CTX, Operation("general_query"), [Message.user("hi")])
    assert [r.model.key for r in providers["anthropic"].requests] == ["claude-sonnet-5-5"] * 2


async def test_force_model_overrides_every_model_choice() -> None:
    entry = OperationChoice(model="claude-opus-5-5", max_output_tokens=900)
    gateway, providers, _ = _gateway(_choices(chat_summary=entry), LLMSettings(force_model="gpt-6-luna"))
    await gateway.generate(CTX, SUMMARY, [Message.user("hi")])
    request = providers["openai"].requests[-1]
    assert (request.model.key, request.max_output_tokens) == ("gpt-6-luna", 900)  # limits stay


async def test_web_search_and_effort_from_the_file() -> None:
    general = OperationChoice(model="gpt-6-luna", web_search=True, effort="none")
    gateway, providers, _ = _gateway(_choices(general_query=general))
    await gateway.generate(CTX, SUMMARY, [Message.user("hi")])
    assert providers["openai"].requests[-1].web_search is False  # off unless the file says so
    await gateway.generate(CTX, Operation("general_query"), [Message.user("hi")])
    request = providers["openai"].requests[-1]
    assert request.web_search is True and request.reasoning.effort == "none"


async def test_output_tokens_capped_at_the_model_limit() -> None:
    big = OperationChoice(model="gpt-4o-mini", max_output_tokens=50_000)
    gateway, providers, _ = _gateway(_choices(big=big))
    await gateway.generate(CTX, Operation("big"), [Message.user("hi")])
    assert providers["openai"].requests[0].max_output_tokens == 16_384


# --- startup checks ------------------------------------------------------------------------------


def test_startup_fails_when_code_uses_an_operation_the_file_lacks() -> None:
    Operation("drive_answer")
    with pytest.raises(ValueError, match="drive_answer"):
        _gateway(_choices())


def test_operation_used_after_startup_without_an_entry() -> None:
    gateway, _, _ = _gateway()
    late = Operation("late_feature")
    with pytest.raises(LLMError):
        gateway._resolve(late)


@pytest.mark.parametrize(
    "choices",
    [
        pytest.param(
            ModelChoices(defaults=Defaults(model="gpt-9", max_output_tokens=1)), id="unknown-default"
        ),
        pytest.param(_choices(chat_summary=OperationChoice(model="gpt-9")), id="unknown-in-entry"),
        pytest.param(_choices(**{"Bad-Name": OperationChoice()}), id="bad-operation-name"),
    ],
)
def test_startup_rejects_bad_choices(choices: ModelChoices) -> None:
    with pytest.raises(ValueError):
        LLMGateway({}, RecordingRecorder(), LLMSettings(), choices, require_a_provider=False)


def test_startup_rejects_unknown_force_model() -> None:
    with pytest.raises(ValueError):
        LLMGateway(
            {}, RecordingRecorder(), LLMSettings(force_model="gpt-9"), _choices(), require_a_provider=False
        )


CLAUDE_FIRST = Defaults(model="claude-haiku-5-5", fallback_model="gpt-6-luna", max_output_tokens=500)


def test_one_provider_is_enough_to_start_outside_local(caplog: pytest.LogCaptureFixture) -> None:
    claude = _choices(Defaults(model="claude-opus-5-5", max_output_tokens=500))  # no fallback
    openai_only = {"openai": FakeProvider("openai")}

    LLMGateway(openai_only, RecordingRecorder(), LLMSettings(), claude, require_a_provider=True)

    assert "operation has no usable model on this server" in caplog.text  # said at startup


def test_no_provider_at_all_fails_outside_local_and_is_only_logged_locally(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ValueError):
        LLMGateway({}, RecordingRecorder(), LLMSettings(), _choices(), require_a_provider=True)
    LLMGateway({}, RecordingRecorder(), LLMSettings(), _choices(), require_a_provider=False)
    assert "no llm provider configured" in caplog.text


async def test_an_operation_without_a_usable_model_answers_503() -> None:
    claude = _choices(Defaults(model="claude-opus-5-5", max_output_tokens=500))
    gateway = LLMGateway({"openai": FakeProvider("openai")}, RecordingRecorder(), LLMSettings(), claude)

    with pytest.raises(UpstreamUnavailableError):
        await gateway.generate(CTX, SUMMARY, [Message.user("hi")])


async def test_the_fallback_model_is_used_when_the_models_provider_has_no_key() -> None:
    openai = FakeProvider("openai")
    gateway = LLMGateway({"openai": openai}, RecordingRecorder(), LLMSettings(), _choices(CLAUDE_FIRST))

    await gateway.generate(CTX, SUMMARY, [Message.user("hi")])

    assert openai.requests[0].model.key == "gpt-6-luna"
    assert gateway.accepts_files(SUMMARY) is False  # so features send text, not files
    assert gateway.max_input_tokens(SUMMARY) == openai.requests[0].model.max_input_tokens


async def test_the_model_itself_is_used_when_its_provider_has_a_key() -> None:
    openai, anthropic = FakeProvider("openai"), FakeProvider("anthropic")
    providers = {"openai": openai, "anthropic": anthropic}
    gateway = LLMGateway(providers, RecordingRecorder(), LLMSettings(), _choices(CLAUDE_FIRST))

    await gateway.generate(CTX, SUMMARY, [Message.user("hi")])

    assert anthropic.requests[0].model.key == "claude-haiku-5-5" and openai.requests == []


@pytest.mark.parametrize(
    "choices",
    [
        pytest.param(_choices(chat_summary=OperationChoice(fallback_model="gpt-9")), id="unknown-fallback"),
        pytest.param(
            _choices(chat_summary=OperationChoice(fallback_model="text-embedding-3-small")),
            id="fallback-embeds",
        ),
        pytest.param(
            _choices(
                chat_summary=OperationChoice(model="text-embedding-3-small", fallback_model="gpt-6-luna")
            ),
            id="embedding-with-fallback",  # other vectors than the index holds
        ),
    ],
)
def test_startup_rejects_bad_fallbacks(choices: ModelChoices) -> None:
    with pytest.raises((ValueError, KeyError)):
        LLMGateway({}, RecordingRecorder(), LLMSettings(), choices, require_a_provider=False)


@pytest.mark.parametrize("name", ["Chat-Summary", "x" * 31, "1summary"])
def test_operation_names_fit_the_billing_table(name: str) -> None:
    with pytest.raises(ValueError):
        Operation(name)
    assert name not in DECLARED_OPERATIONS


def test_committed_operations_file_loads_and_is_valid() -> None:
    providers = {"openai": FakeProvider("openai"), "anthropic": FakeProvider("anthropic")}
    LLMGateway(providers, RecordingRecorder(), LLMSettings(), load_model_choices())


def test_operations_file_is_validated(tmp_path) -> None:
    missing_defaults = tmp_path / "a.toml"
    missing_defaults.write_text("[operations.chat_summary]\nmax_output_tokens = 800\n")
    with pytest.raises(ValueError):
        load_model_choices(missing_defaults)
    typo = tmp_path / "b.toml"
    typo.write_text('[defaults]\nmodel = "gpt-6-luna"\nmax_output_tokens = 1\n[operations.x]\nmodle = "y"\n')
    with pytest.raises(ValueError):
        load_model_choices(typo)
    good = tmp_path / "c.toml"
    good.write_text('[defaults]\nmodel = "gpt-6-luna"\nmax_output_tokens = 900\n[operations.chat_summary]\n')
    choices = load_model_choices(good)
    assert (
        choices.defaults.max_output_tokens == 900 and choices.operations["chat_summary"] == OperationChoice()
    )


# --- streaming, billing ----------------------------------------------------------------------------


async def test_stream_bills_once_complete() -> None:
    gateway, _, recorder = _gateway()
    events = [e async for e in gateway.stream(CTX, SUMMARY, [Message.user("hi")])]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Sum", "mary."]
    assert recorder.records[0]["usage"] == USAGE and recorder.records[0]["complete"] is True


async def test_a_stream_stopped_early_is_still_billed() -> None:
    gateway, _, recorder = _gateway()
    stream = gateway.stream(CTX, SUMMARY, [Message.user("hi")])
    async for event in stream:
        if isinstance(event, TextDelta):
            break  # the user closed the app mid-answer
    await stream.aclose()
    assert recorder.records[0]["usage"] == Usage(input_tokens=1000)
    assert recorder.records[0]["complete"] is False


async def test_billing_failure_never_fails_the_request(caplog) -> None:
    gateway, _, _ = _gateway(recorder=RecordingRecorder(fail=True))
    assert (await gateway.generate(CTX, SUMMARY, [Message.user("hi")])).text == "Summary."
    assert "llm usage not recorded" in caplog.text


async def test_close_closes_providers() -> None:
    gateway, providers, _ = _gateway()
    await gateway.close()
    assert all(p.closed for p in providers.values())


# --- input size ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("words", "message"),
    [(5, "Insufficient Text found"), (1_047_577, "Too much Text found")],
)
async def test_input_size_rejected_with_422(words: int, message: str) -> None:
    gateway, _, _ = _gateway()
    with pytest.raises(InputSizeError) as raised:
        await gateway.check_input_size(SUMMARY, " ".join(["w"] * words))
    assert raised.value.message == message and raised.value.http_status == 422


async def test_input_size_accepted_and_counted_as_written() -> None:
    gateway, providers, _ = _gateway()
    content = [{"message": "नमस्ते " * 40, "author": "alice"}]
    assert await gateway.check_input_size(SUMMARY, content) >= 30
    assert "नमस्ते" in providers["openai"].counted  # not escaped to backslash-u sequences
