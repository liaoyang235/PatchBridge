"""Shared data contracts for the agent harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolCall:
    call_id: str
    name: str
    args: Dict[str, Any] = field(default_factory=dict)
    thought: str = ""


@dataclass
class ToolResult:
    ok: bool
    code: str
    summary: str
    data: Dict[str, Any] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)
    state_delta: Dict[str, Any] = field(default_factory=dict)
    retryable: bool = False
    cost: Dict[str, Any] = field(default_factory=dict)
    images: List[str] = field(default_factory=list)

    def to_llm_text(self) -> str:
        """Compact text representation shown to the LLM (no large arrays)."""
        payload = {
            "ok": self.ok,
            "code": self.code,
            "summary": self.summary,
            "data": self.data,
            "artifacts": self.artifacts,
            "images_returned": len(self.images),
        }
        return repr(payload)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Budget:
    limits: Dict[str, float] = field(default_factory=lambda: {
        "max_tool_calls": 80,
        "max_probe_calls": 16,
        "max_verify_episodes": 180,
        "max_fallback_rounds": 20,
        "max_llm_calls": 40,
        "max_tokens": 300000,
    })
    used: Dict[str, float] = field(default_factory=dict)

    def remaining(self, key: str) -> float:
        return float(self.limits.get(key, 0) - self.used.get(key, 0))

    def check(self, key: str, amount: float = 1) -> bool:
        return self.remaining(key) >= amount

    def consume(self, key: str, amount: float = 1) -> None:
        self.used[key] = self.used.get(key, 0) + amount

    def snapshot(self) -> Dict[str, Any]:
        keys = sorted(set(self.limits) | set(self.used))
        return {
            k: {"used": self.used.get(k, 0), "limit": self.limits.get(k, 0),
                "remaining": self.remaining(k)}
            for k in keys
        }

    def exhausted(self) -> Optional[str]:
        # Only global loop budgets halt the agent loop. Sub-budgets (probe calls,
        # verify episodes, fallback rounds) are enforced per-tool and must not
        # prevent the agent from calling finish/reporting a limitation.
        global_keys = ("max_tool_calls", "max_llm_calls", "max_tokens")
        for k in global_keys:
            lim = self.limits.get(k, 0)
            if lim <= 0:
                continue
            if self.used.get(k, 0) >= lim:
                return k
        return None


@dataclass
class SafetyDecision:
    allowed: bool
    reason: str = ""
    policy: str = ""


def result_ok(summary: str, data: Optional[Dict[str, Any]] = None, **kwargs) -> ToolResult:
    return ToolResult(ok=True, code="OK", summary=summary, data=data or {}, **kwargs)


def result_err(code: str, summary: str, retryable: bool = False, data: Optional[Dict[str, Any]] = None) -> ToolResult:
    return ToolResult(ok=False, code=code, summary=summary, data=data or {}, retryable=retryable)
