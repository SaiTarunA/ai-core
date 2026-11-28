"""Error framework shared by every layer.

Each error carries a stable `code`, a `retryable` flag and an optional `hint`, so both the
Streams apps and AI agents can react to it. The REST and MCP layers translate these errors;
features and the platform layer only raise them.
"""

from __future__ import annotations

from typing import Any


class AICoreError(Exception):
    code: str = "internal_error"
    http_status: int = 500
    retryable: bool = False
    default_message: str = "Something went wrong."
    default_hint: str | None = None

    def __init__(
        self,
        message: str | None = None,
        *,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.message = message or self.default_message
        self.hint = hint if hint is not None else self.default_hint
        self.details = details or {}
        super().__init__(self.message)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message, "retryable": self.retryable}
        if self.hint:
            payload["hint"] = self.hint
        if self.details:
            payload["details"] = self.details
        return payload


class InvalidInputError(AICoreError):
    code = "invalid_input"
    http_status = 400
    default_message = "The request is invalid."


class AuthenticationError(AICoreError):
    code = "unauthenticated"
    http_status = 401
    default_message = "Authentication is required."
    default_hint = "Sign in again to get a fresh token."


class PermissionDeniedError(AICoreError):
    code = "permission_denied"
    http_status = 403
    default_message = "You do not have access to this resource."


class NotFoundError(AICoreError):
    code = "not_found"
    http_status = 404
    default_message = "The requested resource was not found."


class RateLimitedError(AICoreError):
    code = "rate_limited"
    http_status = 429
    retryable = True
    default_message = "Too many requests."
    default_hint = "Wait a few seconds before retrying."


class QuotaExceededError(AICoreError):
    code = "quota_exceeded"
    http_status = 429
    default_message = "The AI usage quota for this workspace has been reached."
    default_hint = "Ask a workspace admin to review the plan's AI limits."


class UpstreamUnavailableError(AICoreError):
    code = "upstream_unavailable"
    http_status = 503
    retryable = True
    default_message = "A backing service is temporarily unavailable."
    default_hint = "Retry shortly."


class DatastoreError(AICoreError):
    """A query failed for a reason retrying will not fix (bad SQL, constraint violation).

    The details are logged; callers only ever see this generic message.
    """

    code = "internal_error"
    http_status = 500
    default_message = "A database operation failed."


class LLMError(AICoreError):
    """A model call failed for a reason retrying will not fix (bad request, wrong key or model).

    The details are logged; callers only ever see this generic message.
    """

    code = "internal_error"
    http_status = 500
    default_message = "The AI request failed."


class InputSizeError(AICoreError):
    """The content for a model call is too short or too long (as in the existing projects)."""

    code = "invalid_input"
    http_status = 422
    default_message = "The content is not a valid size."


class ConnectionRequiredError(AICoreError):
    """The user's connection to an outside account (e.g. Google Drive) is missing, revoked or
    expired: the user must connect it again in Streams before ai-core can read for them."""

    code = "connection_required"
    http_status = 403
    default_message = "The account is not connected."
    default_hint = "Connect the account again in Streams."


class UnsupportedFileTypeError(AICoreError):
    code = "unsupported_file_type"
    http_status = 415
    default_message = "This type of file is not supported."


class FileTooLargeError(AICoreError):
    code = "file_too_large"
    http_status = 413
    default_message = "The file is too large."


class ProcessingTimeoutError(AICoreError):
    """A file still being read when the request stopped waiting: the work goes on in the background."""

    code = "processing_timeout"
    http_status = 504
    retryable = True
    default_message = "The file is still being processed."
    default_hint = "Try again in a minute: processing continues in the background."


class UnreadableDocumentError(AICoreError):
    """A document that cannot be read: corrupt, password-protected, or without any text."""

    code = "unreadable_document"
    http_status = 422
    default_message = "The document could not be read."
