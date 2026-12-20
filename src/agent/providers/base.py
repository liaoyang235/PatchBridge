"""Provider interface for the agent runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..contracts import ToolCall, ToolResult


@dataclass
class ProviderDecision:
    tool_name: str
    args: Dict[str, Any] = field(default_factory=dict)
    thought: str = ""
    call_id: Optional[str] = None


class AgentProvider:
    """A provider maps the current state/observation to the next tool call."""

    def reset(self, instruction: str, tools: List[Any], system_prompt: str, budget=None) -> None:
        raise NotImplementedError

    def decide(self, state: Dict[str, Any], last_result: Optional[ToolResult], step: int) -> ProviderDecision:
        raise NotImplementedError

    def record_result(self, call: ToolCall, result: ToolResult) -> None:
        pass
