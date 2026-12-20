"""Policy engine / safety gate for agent tools (inspired by armguard-mcp).

Checks run before every tool execution: argument ranges, workspace limits,
edit-spec whitelist and budget availability. All decisions are audited.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from .contracts import SafetyDecision
from .edit_utils import decode_edit_spec


class SafetyPolicy:
    def __init__(self, config: Dict[str, Any] | None = None):
        cfg = config or {}
        self.workspace_bounds = cfg.get("workspace_bounds", {
            "x": [0.25, 0.77], "y": [-0.32, 0.32], "z": [0.0, 0.5],
        })
        self.max_episodes_per_call = int(cfg.get("max_episodes_per_call", 30))
        self.max_edit_gain = float(cfg.get("max_edit_gain", 3.0))
        self.min_edit_gain = float(cfg.get("min_edit_gain", 0.5))
        self.max_edit_bias = float(cfg.get("max_edit_bias", 0.5))
        self.max_zero_offset = float(cfg.get("max_zero_offset", 0.3))
        self.allowed_edit_ops = set(cfg.get("allowed_edit_ops", [
            "output_row_gain", "output_bias_shift", "hidden_layer_gain",
            "obs_bias_correction",
        ]))
        self.allowed_tools = cfg.get("allowed_tools")  # None = all registered
        self.audit_log: List[Dict[str, Any]] = []

    def _audit(self, tool: str, args: Dict[str, Any], allowed: bool, reason: str):
        self.audit_log.append({
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tool": tool,
            "args_keys": sorted(args.keys()),
            "allowed": allowed,
            "reason": reason,
        })

    def check(self, tool_name: str, args: Dict[str, Any], side_effect: str = "read",
              budget=None) -> SafetyDecision:
        reason = ""
        allowed = True

        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            allowed, reason = False, f"tool '{tool_name}' not in allowed_tools"

        if allowed and side_effect in ("physical", "write"):
            # workspace bounds for box_pos-like args
            bp = args.get("box_pos")
            if bp is not None:
                try:
                    b = np.asarray(bp, dtype=float).reshape(3)
                    if not (self.workspace_bounds["x"][0] <= b[0] <= self.workspace_bounds["x"][1]
                            and self.workspace_bounds["y"][0] <= b[1] <= self.workspace_bounds["y"][1]
                            and self.workspace_bounds["z"][0] <= b[2] <= self.workspace_bounds["z"][1]):
                        allowed, reason = False, f"box_pos outside workspace bounds: {b.tolist()}"
                except Exception:
                    allowed, reason = False, "invalid box_pos"

        if allowed and tool_name in ("short_verify", "execute_episode", "reuse_or_calibrate_group"):
            n = int(args.get("episodes", 5))
            if n < 1 or n > self.max_episodes_per_call:
                allowed, reason = False, f"episodes {n} outside [1, {self.max_episodes_per_call}]"
        if allowed and tool_name in ("try_edit_and_verify", "verify_candidates_batch"):
            n = int(args.get("episodes", 5))
            if n < 1 or n > self.max_episodes_per_call:
                allowed, reason = False, f"episodes {n} outside [1, {self.max_episodes_per_call}]"
        if allowed and tool_name == "calibrate_observation":
            n = int(args.get("n_probes", 2))
            if n < 1 or n > 5:
                allowed, reason = False, f"n_probes {n} outside [1, 5]"
        if allowed and tool_name == "run_group_probe_bundle":
            kinds = args.get("kinds")
            if kinds is None:
                kinds = ["grasp_lift", "press", "push"]
            repeats = int(args.get("repeats", 1))
            if not isinstance(kinds, list) or not kinds or repeats < 1 or repeats > 3:
                allowed, reason = False, "invalid probe bundle kinds/repeats"
            elif any(k not in ("grasp_lift", "press", "push") for k in kinds):
                allowed, reason = False, "unknown probe kind in bundle"

        def _check_edit_ops(spec, label="edit_spec"):
            nonlocal allowed, reason
            try:
                spec = decode_edit_spec(spec)
            except Exception as e:
                allowed, reason = False, f"{label}: {e}"
                return False
            if isinstance(spec, dict):
                ops = spec.get("ops") if "ops" in spec else [spec]
            else:
                ops = [spec]
            if isinstance(ops, str):
                import json as _json
                try:
                    ops = _json.loads(ops)
                except Exception:
                    pass
            if not isinstance(ops, list) or len(ops) == 0:
                allowed, reason = False, f"{label} must contain at least one op"
                return False
            for op in ops:
                if not isinstance(op, dict):
                    allowed, reason = False, f"edit op must be an object, got {type(op).__name__}"
                    return False
                kind = (op or {}).get("op")
                if kind not in self.allowed_edit_ops:
                    allowed, reason = False, f"edit op '{kind}' not allowed"
                    return False
                if kind == "output_row_gain":
                    g = float(op.get("gain", 1.0))
                    if not (self.min_edit_gain <= g <= self.max_edit_gain):
                        allowed, reason = False, f"gain {g} outside [{self.min_edit_gain}, {self.max_edit_gain}]"
                        return False
                elif kind == "output_bias_shift":
                    d = float(op.get("bias_delta", 0.0))
                    if abs(d) > self.max_edit_bias:
                        allowed, reason = False, f"bias_delta {d} exceeds ±{self.max_edit_bias}"
                        return False
                elif kind == "hidden_layer_gain":
                    layer_idx = int(op.get("layer_index", 1))
                    g = float(op.get("gain", 1.0))
                    if layer_idx not in (1, 2, 3):
                        allowed, reason = False, f"hidden_layer_gain layer_index {layer_idx} outside 1..3"
                        return False
                    if not (0.6 <= g <= 1.6):
                        allowed, reason = False, f"hidden_layer_gain gain {g} outside [0.6, 1.6]"
                        return False
                elif kind == "obs_bias_correction":
                    arr = np.asarray(op.get("delta_raw", []), dtype=float)
                    if arr.size != 66 or np.max(np.abs(arr)) > self.max_zero_offset:
                        allowed, reason = False, "obs_bias_correction delta invalid / too large"
                        return False
            return True

        if allowed and tool_name == "apply_edit_spec":
            _check_edit_ops(args.get("edit_spec") or args)
        if allowed and tool_name == "try_edit_and_verify":
            _check_edit_ops(args.get("edit_spec") or args)
        if allowed and tool_name == "verify_candidates_batch":
            cands = args.get("candidates")
            if not isinstance(cands, list) or len(cands) == 0 or len(cands) > 8:
                allowed, reason = False, "candidates must be a list of 1..8 edit specs"
            else:
                for c in cands:
                    if not isinstance(c, dict):
                        allowed, reason = False, "candidate must be an object"
                        break
                    if not _check_edit_ops(c.get("edit_spec", c), "candidate edit_spec"):
                        break

        if allowed and budget is not None and side_effect in ("physical", "compute"):
            # disallow using physical tools when the core probe budget is exhausted
            if tool_name in ("run_space_probe", "run_group_probe", "prepare_space_patch") and not budget.check("max_probe_calls", 1):
                allowed, reason = False, "probe call budget exhausted"
            if tool_name == "calibrate_observation":
                n = int(args.get("n_probes", 2))
                if not budget.check("max_probe_calls", max(1, n)):
                    allowed, reason = False, "probe call budget exhausted"
            if tool_name == "run_group_probe_bundle":
                kinds = args.get("kinds")
                if kinds is None:
                    kinds = ["grasp_lift", "press", "push"]
                repeats = int(args.get("repeats", 1))
                need = (len(kinds) if isinstance(kinds, list) else 3) * max(1, repeats)
                if not budget.check("max_probe_calls", need):
                    allowed, reason = False, "probe call budget exhausted"
            if tool_name in ("short_verify", "execute_episode", "reuse_or_calibrate_group"):
                n = int(args.get("episodes", 5))
                if not budget.check("max_verify_episodes", n):
                    allowed, reason = False, "verify episode budget exhausted"
            if tool_name == "try_edit_and_verify":
                n = int(args.get("episodes", 5))
                if not budget.check("max_verify_episodes", n):
                    allowed, reason = False, "verify episode budget exhausted"
                if not budget.check("max_fallback_rounds", 1):
                    allowed, reason = False, "fallback repair round budget exhausted"
            if tool_name == "verify_candidates_batch":
                n = int(args.get("episodes", 5))
                nc = len(args.get("candidates") or [])
                if not budget.check("max_verify_episodes", n * nc):
                    allowed, reason = False, "verify episode budget exhausted"
                if args.get("commit_best") and not budget.check("max_fallback_rounds", 1):
                    allowed, reason = False, "fallback repair round budget exhausted"
            if tool_name == "apply_edit_spec" and not budget.check("max_fallback_rounds", 1):
                allowed, reason = False, "fallback repair round budget exhausted"

        self._audit(tool_name, args, allowed, reason)
        return SafetyDecision(allowed=allowed, reason=reason, policy="SafetyPolicy")
