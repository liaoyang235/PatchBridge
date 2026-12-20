"""Tool registry and JSON-schema helpers (lightweight version of
uni-robot-agent Toolkit / RoboNeuron schema generation)."""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


def dataclass_to_schema(cls) -> Dict[str, Any]:
    """Very small dataclass -> JSON Schema converter (basic types)."""
    if not dataclasses.is_dataclass(cls):
        return {"type": "object", "properties": {}, "additionalProperties": True}
    type_map = {
        str: "string", int: "integer", float: "number", bool: "boolean",
        list: "array", dict: "object",
    }
    try:
        hints = typing.get_type_hints(cls)
    except Exception:
        hints = {f.name: f.type for f in dataclasses.fields(cls)}
    props: Dict[str, Any] = {}
    required: List[str] = []
    def schema_for_type(t) -> Dict[str, Any]:
        origin = typing.get_origin(t)
        args = typing.get_args(t)
        if origin is Union:
            non_none = [a for a in args if a is not type(None)]
            if not non_none:
                return {}
            if len(non_none) == 1:
                return schema_for_type(non_none[0])
            return {"type": [schema_for_type(a).get("type", "string") for a in non_none]}
        if origin in (list, List, Sequence):
            inner = args[0] if args else Any
            return {"type": "array", "items": schema_for_type(inner) or {"type": "object"}}
        if origin in (tuple, Tuple):
            return {"type": "array"}
        if origin in (dict, Dict):
            return {"type": "object"}
        if dataclasses.is_dataclass(t):
            return dataclass_to_schema(t)
        if t is Any:
            return {}
        return {"type": type_map.get(t, "string")}
    for f in dataclasses.fields(cls):
        t = hints.get(f.name, f.type)
        default_missing = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        schema = schema_for_type(t)
        if f.default is not dataclasses.MISSING:
            props[f.name] = {**schema, "default": f.default}
        else:
            props[f.name] = schema
        if default_missing:
            required.append(f.name)
    out: Dict[str, Any] = {"type": "object", "properties": props}
    if required:
        out["required"] = required
    out["additionalProperties"] = False
    return out


@dataclass
class Tool:
    name: str
    description: str
    args_schema: Dict[str, Any]
    handler: Callable
    side_effect: str = "read"  # read | compute | physical | write
    resource: Optional[str] = None
    profiles: Tuple[str, ...] = ("full",)
    cost: Dict[str, str] = field(default_factory=dict)

    def to_llm_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.args_schema,
        }

    def validate_args(self, args: Dict[str, Any]) -> Optional[str]:
        if not isinstance(args, dict):
            return "arguments must be a JSON object"
        schema = self.args_schema or {}
        required = schema.get("required", [])
        for r in required:
            if r not in args:
                return f"missing required argument: {r}"
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = [k for k in args if k not in props]
            if extra:
                return f"unexpected arguments: {extra}"
        return None


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self, profile: str = "full") -> List[str]:
        return [t.name for t in self._tools.values() if profile in t.profiles]

    def list(self, profile: str = "full") -> List[Tool]:
        return [t for t in self._tools.values() if profile in t.profiles]

    def llm_schemas(self, profile: str = "full") -> List[Dict[str, Any]]:
        return [t.to_llm_schema() for t in self.list(profile)]
