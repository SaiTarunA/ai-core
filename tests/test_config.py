"""Each process has its own settings: it requires only what it uses, and layers common + own files."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastmcp.server.auth.providers.jwt import RSAKeyPair
from pydantic import ValidationError

from ai_core.config import ApiSettings, env_files
from tests.conftest import NODE_KEY, public_pem

GOOGLE = {"client_id": "id", "client_secret": "s", "token_encryption_keys": ["k"]}


def _key(public_key: str, issuer: str = "streams-node") -> dict[str, str]:
    return {"issuer": issuer, "public_key": public_key}


def test_google_dev_tokens_are_allowed_locally() -> None:
    settings = ApiSettings(environment="local", google={**GOOGLE, "dev_access_token": "t"})
    assert settings.google is not None and settings.google.dev_override


def test_empty_google_dev_tokens_are_unset() -> None:  # `AI_CORE_GOOGLE__DEV_ACCESS_TOKEN=` lines
    empty = {**GOOGLE, "dev_access_token": "", "dev_refresh_token": " "}
    settings = ApiSettings(
        environment="production",
        user_token_keys={"k1": _key(public_pem(NODE_KEY))},
        opensearch={"hosts": ["https://search-1:9200"]},
        google=empty,
    )
    assert settings.google is not None and not settings.google.dev_override


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"user_token_keys": {}}, id="no-caller-key"),
        pytest.param({"enable_api_docs": True}, id="api-docs"),
        pytest.param({"user_token_max_lifetime_seconds": 300}, id="lifetime-over-60s"),
        pytest.param({"opensearch": None}, id="no-opensearch"),
        pytest.param({"google": None}, id="no-google"),
        pytest.param({"google": {**GOOGLE, "dev_access_token": "t"}}, id="google-dev-access-token"),
        pytest.param({"google": {**GOOGLE, "dev_refresh_token": "t"}}, id="google-dev-refresh-token"),
    ],
)
def test_api_settings_rules_outside_local(overrides: dict, monkeypatch) -> None:
    monkeypatch.delenv("AI_CORE_USER_TOKEN_KEYS")  # dict settings merge with env values
    valid = {
        "user_token_keys": {"k1": _key(public_pem(NODE_KEY))},
        "opensearch": {"hosts": ["https://search-1:9200"]},
        "google": GOOGLE,
    }
    ApiSettings(environment="production", **valid)  # the baseline is accepted
    with pytest.raises(ValidationError):
        ApiSettings(environment="production", **{**valid, **overrides})


def test_key_can_be_single_line_base64_der() -> None:
    der = NODE_KEY.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    ApiSettings(user_token_keys={"k1": _key(base64.b64encode(der).decode())})


@pytest.mark.parametrize(
    "key",
    [
        pytest.param("not a key", id="garbage"),
        pytest.param(RSAKeyPair.generate().public_key, id="rsa-key"),
        pytest.param(public_pem(ec.generate_private_key(ec.SECP384R1())), id="wrong-curve"),
    ],
)
def test_invalid_keys_rejected_at_startup(key: str) -> None:
    with pytest.raises(ValidationError):
        ApiSettings(user_token_keys={"k1": _key(key)})


@pytest.mark.parametrize(
    "issuer",
    [
        pytest.param("in-app-agent", id="reserved"),
        pytest.param("", id="empty"),
        pytest.param("Streams Node", id="not-a-name"),
    ],
)
def test_bad_issuer_names_rejected_at_startup(issuer: str) -> None:
    with pytest.raises(ValidationError):
        ApiSettings(user_token_keys={"k1": _key(public_pem(NODE_KEY), issuer=issuer)})


def test_private_key_by_mistake_is_rejected_and_never_echoed() -> None:
    private_pem = NODE_KEY.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ).decode()
    with pytest.raises(ValidationError) as raised:
        ApiSettings(user_token_keys={"k1": _key(private_pem)})
    assert "PRIVATE" not in str(raised.value)
    assert private_pem.splitlines()[1] not in str(raised.value)


def test_process_file_overrides_common_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CORE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("AI_CORE_USER_TOKEN_AUDIENCE", raising=False)
    monkeypatch.delenv("AI_CORE_LOG_LEVEL", raising=False)
    (tmp_path / ".env").write_text("AI_CORE_LOG_LEVEL=WARNING\nAI_CORE_USER_TOKEN_AUDIENCE=from-common\n")
    (tmp_path / ".env.api").write_text("AI_CORE_USER_TOKEN_AUDIENCE=from-api-file\n")

    settings = ApiSettings(_env_file=env_files(".env.api"))  # type: ignore[call-arg]

    assert settings.log_level == "WARNING"  # from the common file
    assert settings.user_token_audience == "from-api-file"  # the process file wins


def test_other_process_file_is_not_read(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_CORE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("AI_CORE_USER_TOKEN_AUDIENCE", raising=False)
    (tmp_path / ".env.worker").write_text("AI_CORE_USER_TOKEN_AUDIENCE=from-another-process-file\n")

    settings = ApiSettings(_env_file=env_files(".env.api"))  # type: ignore[call-arg]

    assert settings.user_token_audience == "ai-core"


@pytest.mark.parametrize("bind", ["10.0.1.5:8000", "127.0.0.1:8000", "[fd00::5]:8000"])
def test_bind_takes_an_ip_and_port(bind: str) -> None:
    assert ApiSettings(bind=bind).bind == bind


@pytest.mark.parametrize(
    "bind", ["ai-core.internal:8000", "10.0.1.5", ":8000", "unix:/run/x.sock", "10.0.1.5:80 "]
)
def test_bind_rejects_anything_else(bind: str) -> None:
    with pytest.raises(ValidationError):
        ApiSettings(bind=bind)


@pytest.mark.parametrize("workers", [0, 17])
def test_worker_count_is_bounded(workers: int) -> None:
    with pytest.raises(ValidationError):
        ApiSettings(workers=workers)


@pytest.mark.parametrize("environment", ["dev", "beta", "staging", "production"])
def test_every_server_environment_gets_the_strict_rules(environment: str, monkeypatch) -> None:
    monkeypatch.delenv("AI_CORE_USER_TOKEN_KEYS")
    with pytest.raises(ValidationError, match="AI_CORE_USER_TOKEN_KEYS must be set"):
        ApiSettings(environment=environment)
    with pytest.raises(ValidationError, match="AI_CORE_ENABLE_API_DOCS"):
        ApiSettings(
            environment=environment, enable_api_docs=True, user_token_keys={"k1": _key(public_pem(NODE_KEY))}
        )


def test_unknown_environment_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ApiSettings(environment="qa")
