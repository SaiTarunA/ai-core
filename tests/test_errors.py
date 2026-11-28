from __future__ import annotations

from ai_core.errors import NotFoundError, UpstreamUnavailableError


def test_error_payload() -> None:
    payload = UpstreamUnavailableError().to_dict()
    assert payload["code"] == "upstream_unavailable" and payload["retryable"] is True and "hint" in payload


def test_custom_message_and_hint() -> None:
    payload = NotFoundError("Channel not found.", hint="Use list_channels.").to_dict()
    assert payload == {
        "code": "not_found",
        "message": "Channel not found.",
        "retryable": False,
        "hint": "Use list_channels.",
    }
