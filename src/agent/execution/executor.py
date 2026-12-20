"""Serial executor with safety check, budget accounting, receipts and JSONL log."""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..artifacts import ArtifactStore
from ..contracts import Budget, ToolCall, ToolResult, result_err, result_ok
from ..safety import SafetyPolicy
from ..tools.registry import Tool


@dataclass
class ToolContext:
    workspace: Any
    budget: Budget
    safety: SafetyPolicy
    artifacts: ArtifactStore


class SerialExecutor:
    def __init__(self, safety: SafetyPolicy, budget: Budget, artifacts: ArtifactStore,
                 log_path: str | Path, workspace: Any):
        self.safety = safety
        self.budget = budget
        self.artifacts = artifacts
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.workspace = workspace
        self.receipts: List[Dict[str, Any]] = []
        self._idempotent: Dict[str, ToolResult] = {}
        self.ctx = ToolContext(workspace=workspace, budget=budget, safety=safety, artifacts=artifacts)

    def _log(self, event: Dict[str, Any]) -> None:
        event = {"time": time.time(), **event}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=str) + "\n")

    def execute(self, tool: Tool, args: Dict[str, Any], call_id: str = "") -> ToolResult:
        args = args or {}
        # 1) validate schema
        verr = tool.validate_args(args)
        if verr:
            res = result_err("BAD_ARGS", verr, retryable=True)
            self._log({"event": "tool_call", "call_id": call_id, "tool": tool.name,
                       "args": args, "result": res.to_dict()})
            return res
        # 2) budget
        if not self.budget.check("max_tool_calls", 1):
            res = result_err("BUDGET_EXCEEDED", "max_tool_calls budget exhausted")
            self._log({"event": "tool_call", "call_id": call_id, "tool": tool.name,
                       "args": args, "result": res.to_dict()})
            return res
        self.budget.consume("max_tool_calls", 1)
        # 3) safety
        try:
            decision = self.safety.check(tool.name, args, side_effect=tool.side_effect, budget=self.budget)
        except Exception as e:  # malformed args must not crash the runtime
            res = result_err("BAD_ARGS", f"invalid arguments: {type(e).__name__}: {e}", retryable=True)
            self._log({"event": "tool_call", "call_id": call_id, "tool": tool.name,
                       "args": args, "result": res.to_dict()})
            return res
        if not decision.allowed:
            res = result_err("SAFETY_DENIED", decision.reason)
            self._log({"event": "tool_call", "call_id": call_id, "tool": tool.name,
                       "args": args, "safety": "denied", "reason": decision.reason,
                       "result": res.to_dict()})
            return res
        # 4) idempotency for physical tools with explicit key
        idem_key = args.get("idempotency_key") if tool.side_effect == "physical" else None
        if idem_key and idem_key in self._idempotent:
            res = self._idempotent[idem_key]
            self._log({"event": "tool_call", "call_id": call_id, "tool": tool.name,
                       "args": args, "idempotent_replay": True})
            return res
        # 5) execute
        t0 = time.time()
        try:
            res = tool.handler(self.ctx, args)
            assert isinstance(res, ToolResult)
        except KeyError as e:
            res = result_err("NOT_FOUND", str(e), retryable=True)
        except PermissionError as e:
            res = result_err("SAFETY_DENIED", str(e))
        except ValueError as e:
            res = result_err("BAD_ARGS", str(e), retryable=True)
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc()
            res = result_err("EXEC_ERROR", f"{type(e).__name__}: {e}", retryable=True,
                             data={"traceback_tail": tb.splitlines()[-3:]})
        elapsed = time.time() - t0
        res.cost = {**res.cost, "elapsed_sec": round(elapsed, 4)}
        if idem_key:
            self._idempotent[idem_key] = res
        receipt = {
            "event": "tool_call",
            "call_id": call_id,
            "tool": tool.name,
            "side_effect": tool.side_effect,
            "resource": tool.resource,
            "args": args,
            "elapsed_sec": round(elapsed, 4),
            "result": res.to_dict(),
            "budget_after": self.budget.snapshot(),
        }
        self.receipts.append(receipt)
        self._log(receipt)
        return res

    def finalize(self) -> str:
        path = self.log_path.parent / "receipts.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.receipts, f, indent=2, default=str)
        return str(path)
