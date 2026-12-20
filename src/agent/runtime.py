"""Agent runtime loop: provider decision -> safety/executor -> observation -> repeat."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .contracts import ToolCall, ToolResult, result_err
from .context.prompt_builder import build_system_prompt
from .execution.executor import SerialExecutor
from .tools.registry import ToolRegistry


class AgentRuntime:
    def __init__(self, registry: ToolRegistry, provider, workspace, run_dir: str | Path,
                 profile: str = "full", max_steps: int = 120):
        self.registry = registry
        self.provider = provider
        self.workspace = workspace
        self.profile = profile
        self.max_steps = max_steps
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # start each run with a fresh trajectory file (avoid appending old runs)
        (self.run_dir / "trajectory.jsonl").write_text("", encoding="utf-8")
        self.executor = SerialExecutor(
            safety=workspace.safety,
            budget=workspace.budget,
            artifacts=workspace.artifacts,
            log_path=self.run_dir / "trajectory.jsonl",
            workspace=workspace,
        )
        self.tools = registry.list(profile)
        self.tool_names = {t.name for t in self.tools}

    def _log_traj(self, event: Dict[str, Any]) -> None:
        with open(self.run_dir / "trajectory.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), **event}, default=str) + "\n")

    def run(self, instruction: str = "") -> Dict[str, Any]:
        if not instruction:
            instruction = getattr(self.workspace.scenario, "instruction", "pick and place the object")
        system_prompt = build_system_prompt(self.tools, self.profile, instruction)
        (self.run_dir / "system_prompt.txt").write_text(system_prompt, encoding="utf-8")
        self.provider.reset(instruction, self.tools, system_prompt, budget=self.workspace.budget)
        if hasattr(self.provider, "is_llm") and getattr(self.provider, "is_llm"):
            self.workspace.budget.limits.setdefault("max_llm_calls", 40)
        last_result: Optional[ToolResult] = None
        steps = 0
        for step in range(self.max_steps):
            steps = step + 1
            if self.workspace.finished:
                break
            done_key = self.workspace.budget.exhausted()
            if done_key:
                self._log_traj({"event": "budget_exhausted", "key": done_key})
                break
            state = self.workspace.describe_state()
            decision = self.provider.decide(state, last_result, step)
            call_id = decision.call_id or f"c{step}"
            call = ToolCall(call_id=call_id, name=decision.tool_name, args=decision.args or {},
                            thought=decision.thought or "")
            tool = self.registry.get(decision.tool_name)
            if tool is None or decision.tool_name not in self.tool_names:
                res = result_err(
                    "BAD_ARGS",
                    f"tool '{decision.tool_name}' is not available in profile '{self.profile}'. "
                    f"Available: {sorted(self.tool_names)}",
                    retryable=True,
                )
            else:
                res = self.executor.execute(tool, decision.args or {}, call_id=call_id)
            self.provider.record_result(call, res)
            self._log_traj({
                "event": "step",
                "step": step,
                "thought": call.thought,
                "call_id": call_id,
                "tool": call.name,
                "args": call.args,
                "result": {
                    "ok": res.ok, "code": res.code, "summary": res.summary,
                    "data": res.data, "artifacts": res.artifacts,
                },
            })
            last_result = res
        receipts_path = self.executor.finalize()
        summary = {
            "finished": bool(self.workspace.finished),
            "finish_payload": self.workspace.finish_payload,
            "steps": steps,
            "tool_calls": len(self.executor.receipts),
            "active_policy_source": self.workspace.active_policy_source,
            "active_entry_id": self.workspace.active_entry_id,
            "space_calibrated": bool(self.workspace.space_calibrated),
            "theta_space_est": self.workspace.theta_space_est,
            "theta_group_est": self.workspace.theta_group_est,
            "budget": self.workspace.budget.snapshot(),
            "receipts_path": receipts_path,
            "trajectory_path": str(self.run_dir / "trajectory.jsonl"),
        }
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
        return summary
