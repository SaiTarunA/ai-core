"""Application settings, loaded from environment variables prefixed with AI_CORE_.

Each process has its own settings class, so it requires, and keeps, only what it uses: the api
process (:8000, `ApiSettings`) and the scheduled jobs (`JobSettings`). Both run on the api servers as
the same OS user and read the same file, `.env.api` (one copy of each secret; the jobs ignore the
fields they do not use). Phase-2 processes get their own class and file. Values are layered, later
sources winning:

1. `<config dir>/.env`: settings common to every process. No secrets.
2. `<config dir>/.env.api`: the api servers' settings and secrets, readable only by their OS user.
3. Real environment variables.

The config directory is `AI_CORE_CONFIG_DIR` (default: the working directory). Missing files
are skipped.
"""

from __future__ import annotations

import base64
import binascii
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["local", "dev", "beta", "staging", "production"]

COMMON_ENV_FILE = ".env"
API_ENV_FILE = ".env.api"


def env_files(process_env_file: str) -> tuple[Path, Path]:
    """The common file, then the process's own file (which overrides it)."""
    config_dir = Path(os.environ.get("AI_CORE_CONFIG_DIR", "."))
    return config_dir / COMMON_ENV_FILE, config_dir / process_env_file


class CommonSettings(BaseSettings):
    """Settings every process uses."""

    # hide_input_in_errors: a misconfigured value (say, a private key pasted by mistake) must
    # never be echoed into startup errors or logs.
    # env_nested_delimiter: nested values can be set one per line, e.g.
    # AI_CORE_MYSQL__STREAMS__PASSWORD=..., so secrets need not sit inside a JSON blob.
    model_config = SettingsConfigDict(
        env_prefix="AI_CORE_", env_nested_delimiter="__", extra="ignore", hide_input_in_errors=True
    )

    environment: Environment = "local"
    log_level: str = "INFO"
    # Folder for the log file. Unset: log to the console. Servers: set by the systemd unit.
    log_dir: Path | None = None


class UserTokenKey(BaseModel):
    """One public key of a caller allowed to sign user tokens, bound to that caller's issuer name.

    The binding means a key can only vouch for tokens of its own caller: Node's key can never
    sign a token claiming to come from another service, and the other way round.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    issuer: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")  # e.g. "streams-node"
    public_key: str  # PEM, or single-line base64 DER


class MySQLDatabase(BaseModel):
    """Connection settings for one named MySQL database (e.g. "streams").

    The same settings, and defaults, as the existing Streams projects' `DB_CONFIGS` entries:
    `master` -> primary_hosts, `slave` -> replica_hosts, `connectionLimit` -> connection_limit,
    `connectTimeout` -> connect_timeout. Reads go to the replicas, writes to the primaries,
    hosts tried in order. The password is a secret: `.env.api` only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    primary_hosts: list[str] = Field(min_length=1)
    replica_hosts: list[str] = Field(min_length=1)
    user: str = Field(min_length=1)
    password: SecretStr
    database: str = Field(pattern=r"^[A-Za-z0-9_]{1,64}$")  # the schema name, e.g. "streams"
    # As in the existing projects: the pool keeps max(connection_limit, 50) connections per
    # host (plus 20 overflow), and connect_timeout is how long (seconds) a query waits for one.
    connection_limit: int = Field(default=10, ge=1)
    connect_timeout: int = Field(default=30, gt=0)
    # TLS: path to the CA bundle that signed the servers' certificates. Set: every connection uses
    # TLS and checks the certificate and the host name. Required outside local.
    ssl_ca: str | None = None

    @field_validator("primary_hosts", "replica_hosts")
    @classmethod
    def _unique_hosts(cls, hosts: list[str]) -> list[str]:
        cleaned = [host.strip() for host in hosts]
        if any(not host or any(c in host for c in "/@?# ") for host in cleaned):
            raise ValueError("hosts must be plain host names or IP addresses")
        return list(dict.fromkeys(cleaned))  # keep order, drop repeats


class LLMSettings(BaseModel):
    """Model providers. API keys are secrets: `.env.api` only. Which model each operation uses
    is not here: it is in the committed `llm/operations.toml` (see llm/choices.py)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    timeout_seconds: float = Field(default=60, gt=0, le=600)  # per attempt
    max_retries: int = Field(default=2, ge=0, le=5)  # the SDKs retry 408/409/429/5xx and network errors
    # Emergency switch: every operation uses this model, whatever operations.toml says.
    force_model: str | None = None


class EmbeddingSettings(BaseModel):
    """Embedding providers (embeddings/). Their own API keys, separate from the language models': a
    separate OpenAI project keeps embedding spend and rate limits apart. Secrets: `.env.api` only.
    Which model each embedding operation uses is in the committed `embeddings/operations.toml`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    openai_api_key: SecretStr | None = None
    timeout_seconds: float = Field(default=60, gt=0, le=600)  # per attempt
    max_retries: int = Field(default=2, ge=0, le=5)  # the SDK retries 408/409/429/5xx and network errors


class OpenSearchSettings(BaseModel):
    """The OpenSearch cluster (vectors and keyword search). The password is a secret: the process env
    file (`.env.api`) only. Indexes and their tuning belong to the features (constants.py)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hosts: list[str] = Field(min_length=1)  # e.g. ["https://search-1:9200"]
    username: str | None = None
    password: SecretStr | None = None
    verify_certs: bool = True
    ca_certs: str | None = None  # path to the cluster's CA bundle
    timeout_seconds: float = Field(default=30, gt=0, le=300)
    max_retries: int = Field(default=3, ge=0, le=10)
    # Replicas of each index ai-core creates: at least 1 on a multi-node cluster, 0 on one node.
    number_of_replicas: int = Field(default=1, ge=0, le=5)


class GoogleSettings(BaseModel):
    """Google Drive. ai-core reads a user's Drive with the refresh token stored when they connected
    it (by the team that owns the Drive connection), so it needs the same OAuth client and the keys
    those tokens are encrypted with. All secrets: `.env.api` only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # TODO(external): all three come from the Drive-connection team. The keys assume they encrypt
    # refresh tokens with Fernet (newest key first; every key decrypts).
    client_id: str = Field(min_length=1)
    client_secret: SecretStr
    token_encryption_keys: list[SecretStr] = Field(min_length=1)

    # LOCAL ONLY (refused elsewhere): one Google account for EVERY caller, instead of each user's
    # stored connection, to try Drive without the connection table. An access token is used as is
    # (Google expires it after about an hour); a refresh token needs the real client_secret.
    dev_access_token: SecretStr | None = None
    dev_refresh_token: SecretStr | None = None

    @field_validator("dev_access_token", "dev_refresh_token", mode="before")
    @classmethod
    def _empty_is_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @property
    def dev_override(self) -> bool:
        return self.dev_access_token is not None or self.dev_refresh_token is not None


# Client name of the in-process agent (context.IN_APP_AGENT_CLIENT); no caller may take it.
_RESERVED_ISSUERS = frozenset({"in-app-agent"})
# Client names of scheduled jobs (context.SYSTEM_CLIENT_PREFIX); no caller may take one either.
_SYSTEM_CLIENT_PREFIX = "system:"


# An IPv4 address or a bracketed IPv6 address, then the port: never a host name.
_BIND = r"^(\d{1,3}(\.\d{1,3}){3}|\[[0-9A-Fa-f:]+\]):\d{1,5}$"


class DatastoreSettings(CommonSettings):
    """MySQL and OpenSearch, for the processes that use them (api, jobs). Outside local, both only
    over TLS (docs/DEPLOYMENT.md)."""

    # MySQL databases this process uses, by name (the name used in code, e.g. "streams").
    # Per value: AI_CORE_MYSQL__STREAMS__PRIMARY_HOSTS='["10.0.0.5"]', ...__PASSWORD=...
    mysql: dict[str, MySQLDatabase] = {}
    # Attempts per host before moving to the next one (DB_FAILOVER_RETRY_COUNT).
    mysql_failover_retry_count: int = Field(default=3, ge=1, le=10)

    # AI_CORE_OPENSEARCH__HOSTS='["https://search-1:9200"]', ... None when not configured; the env
    # lines fill it in. Never a default instance: that is built when this module loads, before any
    # env file is read, and fails (required fields).
    opensearch: OpenSearchSettings | None = None

    @field_validator("mysql")
    @classmethod
    def _database_names(cls, databases: dict[str, MySQLDatabase]) -> dict[str, MySQLDatabase]:
        for name in databases:
            if not name.isidentifier() or not name.islower():
                raise ValueError(f"MySQL database name {name!r} must be lowercase letters, digits, _")
        return databases

    @model_validator(mode="after")
    def _check_datastore_tls(self) -> DatastoreSettings:
        if self.environment != "local":
            for name, database in self.mysql.items():
                if not database.ssl_ca:
                    raise ValueError(f"AI_CORE_MYSQL__{name.upper()}__SSL_CA must be set outside local (TLS)")
            if self.opensearch is not None:
                if any(not host.lower().startswith("https://") for host in self.opensearch.hosts):
                    raise ValueError("AI_CORE_OPENSEARCH__HOSTS must all be https:// outside local")
                if not self.opensearch.verify_certs:
                    raise ValueError("AI_CORE_OPENSEARCH__VERIFY_CERTS=false is only allowed in local")
        return self


class ApiSettings(DatastoreSettings):
    """The api process (:8000): REST API for trusted callers (v1: the Node backend), in-app agent."""

    enable_api_docs: bool = False  # never enable outside local development

    # Server (read by deploy/gunicorn.conf.py). bind: the server's private IP and port; only the
    # Node servers may reach it (host firewall). Never a public address.
    bind: str = Field(default="127.0.0.1:8000", pattern=_BIND)
    # Worker processes. Each one handles many requests at once (async) and has its own MySQL
    # pools, so more workers mean more database connections (docs/DEPLOYMENT.md).
    workers: int = Field(default=2, ge=1, le=16)

    # User tokens (ES256, ARCHITECTURE §5): short-lived JWTs that a trusted caller (v1: the Node
    # backend) signs for the user it acts for. Public keys only: each private key exists only in
    # its caller. Key id (the token's `kid` header) -> {issuer, public_key}. During a rotation a
    # caller has two keys, otherwise one.
    user_token_keys: dict[str, UserTokenKey] = {}
    user_token_audience: str = "ai-core"
    user_token_max_lifetime_seconds: int = Field(default=60, gt=0, le=60)
    user_token_clock_skew_seconds: int = Field(default=5, ge=0, le=30)

    # Language models: AI_CORE_LLM__OPENAI_API_KEY=..., AI_CORE_LLM__FORCE_MODEL=...
    llm: LLMSettings = LLMSettings()
    # Embedding models, with their own keys: AI_CORE_EMBEDDINGS__OPENAI_API_KEY=...
    embeddings: EmbeddingSettings = EmbeddingSettings()

    # Google Drive: AI_CORE_GOOGLE__CLIENT_ID=... Required outside local, with AI_CORE_OPENSEARCH__...
    # (None when not configured, as `opensearch`).
    google: GoogleSettings | None = None

    @model_validator(mode="after")
    def _check_environment_rules(self) -> ApiSettings:
        for key_id, entry in self.user_token_keys.items():
            if entry.issuer in _RESERVED_ISSUERS or entry.issuer.startswith(_SYSTEM_CLIENT_PREFIX):
                raise ValueError(f"AI_CORE_USER_TOKEN_KEYS[{key_id!r}]: issuer name is reserved")
            try:
                load_es256_public_key(entry.public_key)
            except ValueError as exc:
                raise ValueError(f"AI_CORE_USER_TOKEN_KEYS[{key_id!r}]: {exc}") from None
        if self.environment != "local":
            if self.enable_api_docs:
                raise ValueError("AI_CORE_ENABLE_API_DOCS is only allowed when AI_CORE_ENVIRONMENT=local")
            if not self.user_token_keys:
                raise ValueError("AI_CORE_USER_TOKEN_KEYS must be set outside local")
            missing = [
                name
                for name, section in (
                    ("AI_CORE_OPENSEARCH__...", self.opensearch),
                    ("AI_CORE_GOOGLE__...", self.google),
                )
                if section is None
            ]
            if missing:
                raise ValueError(
                    f"{' and '.join(missing)} must be set outside local (Google Drive needs them)"
                )
            if self.google is not None and self.google.dev_override:
                raise ValueError(
                    "AI_CORE_GOOGLE__DEV_..._TOKEN is only allowed when AI_CORE_ENVIRONMENT=local"
                )
        return self


class JobSettings(DatastoreSettings):
    """The scheduled jobs (v1: Drive retention, entrypoints/drive_retention.py, started by a systemd
    timer on the api servers). They read `.env.api` too, but keep only these fields: MySQL,
    OpenSearch and the retention period; no model keys, no Google secrets, no user tokens."""

    # Google Drive data (a file's record, summary, text and embeddings) is deleted once the file
    # has not been used for this many days (docs/google_drive/README.md §5). The privacy policy states it.
    drive_retention_days: int = Field(default=30, ge=1, le=365)

    @model_validator(mode="after")
    def _check_job_rules(self) -> JobSettings:
        if not self.mysql or self.opensearch is None:
            raise ValueError("AI_CORE_MYSQL__... and AI_CORE_OPENSEARCH__... must be set: the jobs use both")
        return self


def load_es256_public_key(text: str) -> ec.EllipticCurvePublicKey:
    """Parse a P-256 public key given as PEM or as single-line base64 DER. Rejects anything else."""
    try:
        if text.lstrip().startswith("-----BEGIN"):
            key = serialization.load_pem_public_key(text.strip().encode())
        else:
            key = serialization.load_der_public_key(base64.b64decode(text.strip(), validate=True))
    except (ValueError, TypeError, binascii.Error, UnsupportedAlgorithm):
        raise ValueError("not a valid public key (PEM or base64 DER)") from None
    if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("must be an EC P-256 public key (ES256)")
    return key


@lru_cache
def get_api_settings() -> ApiSettings:
    return ApiSettings(_env_file=env_files(API_ENV_FILE))  # type: ignore[call-arg]


@lru_cache
def get_job_settings() -> JobSettings:
    return JobSettings(_env_file=env_files(API_ENV_FILE))  # type: ignore[call-arg]
