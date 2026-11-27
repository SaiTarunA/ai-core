"""Tools the model can call, defined once as a Pydantic model and sent in each provider's format.

Ported from the existing projects' `app/ai/tools.py`: the schema is derived from the model, in
"strict" form (every property required, optional ones nullable, no extra properties, at every
level), so what the model is told and what we validate can never drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from ai_core.llm.types import ToolCall

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class ToolSpec(Generic[T]):
    name: str
    description: str
    arguments: type[T]
    schema: dict[str, Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema", strict_json_schema(self.arguments))

    def parse(self, call: ToolCall) -> T:
        """The call's arguments, validated. Raises ValueError for invalid or missing arguments."""
        if call.name != self.name:
            raise ValueError(f"Tool call is for {call.name!r}, not {self.name!r}.")
        if call.arguments is None:
            raise ValueError("The model sent arguments that are not valid JSON.")
        try:
            return self.arguments.model_validate(call.arguments)
        except ValidationError as exc:
            raise ValueError(f"Invalid arguments for {self.name!r}: {exc.error_count()} error(s).") from exc

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.schema,
            "strict": True,
        }

    def to_anthropic(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.schema,
            "strict": True,
        }


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema.setdefault("type", "object")
    _apply_strict_object_rules(schema)
    _strip_titles(schema)
    return schema


def _apply_strict_object_rules(schema: Any) -> None:
    """additionalProperties false and every property required, on EVERY object: the root, nested
    models ($defs) and list items."""
    if not isinstance(schema, dict):
        return
    if schema.get("type") == "object":
        schema["additionalProperties"] = False
        schema["required"] = list(schema.get("properties", {}).keys())
    for value in schema.get("properties", {}).values():
        _apply_strict_object_rules(value)
    for value in schema.get("$defs", {}).values():
        _apply_strict_object_rules(value)
    _apply_strict_object_rules(schema.get("items"))
    for key in ("anyOf", "oneOf", "allOf"):
        for value in schema.get(key, []):
            _apply_strict_object_rules(value)


def _strip_titles(schema: Any) -> None:
    """Pydantic's "title" entries are noise for the model; drop them everywhere."""
    if not isinstance(schema, dict):
        return
    schema.pop("title", None)
    for value in schema.get("properties", {}).values():
        _strip_titles(value)
    for value in schema.get("$defs", {}).values():
        _strip_titles(value)
    _strip_titles(schema.get("items"))
    for key in ("anyOf", "oneOf", "allOf"):
        for value in schema.get(key, []):
            _strip_titles(value)
