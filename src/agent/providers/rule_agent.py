"""Deterministic rule-based agent baseline (offline, reproducible).

Implements the same workflow expected from the LLM: space calibration ->
perception -> probes -> estimate -> library lookup/verify/load or compile patch
-> verify -> bounded fallback repair -> library add/record -> finish.
It uses only tool results and `describe_state()` (no ground-truth labels).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..contracts import ToolCall, ToolResult
from .base import AgentProvider, ProviderDecision



def parse_rate(result: Optional[ToolResult], default: float = 0.0) -> float:
    if result is None or not isinstance(result.data, dict):
        return default
    summary = result.data.get("summary")
    if isinstance(summary, dict) and "success_final_0.05" in summary:
        try:
            return float(summary["success_final_0.05"])
        except Exception:
            return default
    return default


class RuleAgentProvider(AgentProvider):
    def __init__(self, reuse_threshold: float = 1.2, verify_episodes: int = 5):
        self.reuse_threshold = reuse_threshold
        self.verify_episodes = verify_episodes
        self.mem: Dict[str, Any] = {}
        self.last_name: Optional[str] = None
        self.last_result: Optional[ToolResult] = None
        self._call_counter = 0

    def reset(self, instruction: str, tools: List[Any], system_prompt: str, budget=None) -> None:
        self.mem = {"instruction": instruction}
        self.last_name = None
        self.last_result = None
        self._call_counter = 0

    def record_result(self, call: ToolCall, result: ToolResult) -> None:
        self.last_name = call.name
        self.last_result = result

    def _call(self, name: str, args: Optional[Dict[str, Any]] = None, thought: str = "") -> ProviderDecision:
        self._call_counter += 1
        return ProviderDecision(tool_name=name, args=args or {}, thought=thought)

    def _group_label(self, state: Dict[str, Any]) -> str:
        perc = state.get("perception") or {}
        objs = perc.get("objects") or []
        if objs:
            cands = objs[0].get("candidate_groups") or []
            if cands:
                return str(cands[0].get("group_id") or "new_group")
        return "new_group"

    def _acceptable(self, rate: float) -> bool:
        """Acceptance rule: absolute 0.5, or meaningful/non-inferior vs measured baseline."""
        if rate >= 0.5:
            return True
        baseline = self.mem.get("baseline_rate")
        if baseline is not None:
            if rate >= baseline + 0.02:
                return True
            if rate >= baseline - 0.05 and rate >= max(0.05, 0.8 * baseline):
                return True
        return False

    def _detect_box_pixel(self, last: Optional[ToolResult]):
        """Classical image processing on the returned RGB image: green-box centroid."""
        if last is None or not isinstance(last.data, dict):
            return None
        objs = last.data.get("objects") or []
        if not objs:
            return None
        img_info = objs[0].get("image_observation") or {}
        path = img_info.get("image_path")
        if not path:
            return None
        try:
            from PIL import Image
            arr = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
            r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
            mask = (g > 100) & (g > 1.4 * r + 10) & (g > 1.4 * b + 10)
            if mask.sum() < 4:
                return None
            ys, xs = np.nonzero(mask)
            return float(xs.mean()), float(ys.mean())
        except Exception:
            return None

    def decide(self, state: Dict[str, Any], last_result: Optional[ToolResult], step: int) -> ProviderDecision:
        m = self.mem
        last = last_result
        last_name = self.last_name

        if not m.get("state_seen"):
            m["state_seen"] = True
            return self._call("get_state", thought="inspect calibration state and budgets")

        if state.get("space_stale") and not m.get("invalidated"):
            m["invalidated"] = True
            return self._call("library_invalidate_space", {"reason": "space change detected"},
                              thought="space calibration stale; invalidate old entries")

        if not state.get("space_calibrated"):
            return self._space_step(state, last_name, last)

        if state.get("realistic_obs") and not state.get("observation_calibrated"):
            d = self._observation_step(state, last_name, last)
            if d is not None:
                return d
        else:
            if state.get("perception") is None:
                return self._call("perceive_scene", thought="observe object and candidate groups")

        # measure baseline success on the verify episodes (before any group patch)
        if not m.get("baseline_measured"):
            if not m.get("baseline_requested"):
                m["baseline_requested"] = True
                return self._call("short_verify", {"episodes": self.verify_episodes},
                                  thought="measure baseline verify success before group calibration")
            m["baseline_measured"] = True
            if last_name == "short_verify" and last is not None:
                m["baseline_rate"] = float(last.data.get("summary", {}).get("success_final_0.05", 0.0))
            else:
                m["baseline_rate"] = 0.0

        if not state.get("theta_group_estimate_available"):
            traces = set(state.get("trace_kinds_available", []))
            if not {"grasp_lift", "press", "push"}.issubset(traces):
                if last_name == "run_group_probe_bundle" and last is not None and not last.ok:
                    return self._call("finish", {"status": "failed",
                                                 "summary": f"group probe bundle failed: {last.summary}"})
                return self._call("run_group_probe_bundle", {
                    "kinds": ["grasp_lift", "press", "push"],
                    "repeats": 1,
                    "auto_estimate": True,
                }, thought="composite group probe bundle + estimate")
            if last_name == "estimate_group" and last is not None and not last.ok:
                return self._call("finish", {"status": "failed",
                                             "summary": f"estimate_group failed: {last.summary}"})
            return self._call("estimate_group", thought="estimate object group parameters")

        return self._group_step(state, last_name, last)

    def _observation_step(
        self, state: Dict[str, Any], last_name: Optional[str], last: Optional[ToolResult]
    ) -> Optional[ProviderDecision]:
        """Image -> pixel -> composite calibrate_observation (localize+probe+update)."""
        if last_name == "calibrate_observation" and last is not None:
            if not last.ok:
                return self._call("finish", {
                    "status": "failed",
                    "summary": f"observation calibration failed: {last.summary}",
                })
            if state.get("observation_calibrated"):
                return None
            return self._call("perceive_scene",
                              thought="observation residual high; re-observe scene image")
        if last_name == "perceive_scene" and last is not None:
            if not last.ok:
                return self._call("finish", {
                    "status": "failed",
                    "summary": f"perceive_scene failed: {last.summary}",
                })
            pixel = self._detect_box_pixel(last)
            if pixel is None:
                return self._call("finish", {
                    "status": "failed",
                    "summary": "could not detect the object in the returned image",
                })
            return self._call("calibrate_observation", {
                "u": pixel[0], "v": pixel[1], "n_probes": 2,
            }, thought="composite observation calibration from image pixel")
        return self._call("perceive_scene", thought="observe scene image")

    def _space_step(self, state: Dict[str, Any], last_name: Optional[str], last: Optional[ToolResult]) -> ProviderDecision:
        m = self.mem
        if last_name == "short_verify" and last is not None and not state.get("space_calibrated"):
            rate = float(last.data.get("summary", {}).get("success_final_0.05", 0.0))
            m["space_verify_rate"] = rate
            if rate < 0.5:
                return self._call("finish", {
                    "status": "failed",
                    "summary": f"space calibration verification failed (success={rate:.2f}); "
                               f"likely uncompensable by static weight edits",
                })
        traces = state.get("trace_kinds_available", [])
        if "space" not in traces:
            return self._call("run_space_probe", thought="calibrate workspace space parameters")
        if not state.get("theta_space_estimate_available"):
            return self._call("estimate_space", thought="estimate space shifts from probe")
        if state.get("active_policy_source") != "space_patch":
            return self._call("compile_patch", {"kind": "space", "method": "analytic"},
                              thought="compile space patch")
        # In realistic mode the observation model must be calibrated after space
        # patch compilation and before space verification (camera path is used).
        if state.get("realistic_obs") and not state.get("observation_calibrated"):
            d = self._observation_step(state, last_name, last)
            if d is not None:
                return d
        return self._call("short_verify", {"episodes": self.verify_episodes},
                          thought="verify compiled space patch")

    def _optimization_done(self, state: Dict[str, Any]) -> bool:
        m = self.mem
        rem = int(state.get("budget", {}).get("max_fallback_rounds", {}).get("remaining", 0))
        if rem <= 0:
            return True
        if int(m.get("opt_attempts", 0)) >= 10:
            return True
        if int(m.get("no_improve_rounds", 0)) >= 3:
            return True
        best = state.get("best_verify_rate")
        if best is not None and float(best) >= 0.95:
            return True
        return False

    def _stop_reason(self, state: Dict[str, Any]) -> str:
        m = self.mem
        rem = int(state.get("budget", {}).get("max_fallback_rounds", {}).get("remaining", 0))
        best = state.get("best_verify_rate")
        if int(m.get("opt_attempts", 0)) >= 10:
            return "max_10_rounds"
        if rem <= 0:
            return "fallback_budget_exhausted"
        if int(m.get("no_improve_rounds", 0)) >= 3:
            return "plateau_3_rounds_no_improvement"
        if best is not None and float(best) >= 0.95:
            return "target_0.95_reached"
        return "no_distinct_hypothesis"

    def _candidate_op(self, attempt: int, phase: str) -> Dict[str, Any]:
        if attempt == 0:
            if phase in ("grasp_or_contact_failed", "lift_failed"):
                return {"op": "output_row_gain", "action_index": 7, "gain": 1.25,
                        "description": "increase gripper squeeze gain after grip/lift failure"}
            return {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.15,
                    "description": "more closing bias after failure"}
        table = [
            {"op": "output_row_gain", "action_index": 7, "gain": 1.25,
             "description": "gripper logit gain 1.25"},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.15,
             "description": "gripper logit bias -0.15"},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.15,
             "description": "gripper logit bias +0.15"},
            {"op": "output_row_gain", "action_index": 7, "gain": 0.85,
             "description": "gripper logit gain 0.85"},
            {"op": "output_row_gain", "action_index": 7, "gain": 1.4,
             "description": "gripper logit gain 1.4"},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.25,
             "description": "gripper logit bias -0.25"},
            {"op": "output_row_gain", "action_index": 7, "gain": 1.1,
             "description": "gripper logit gain 1.1"},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.2,
             "description": "gripper logit bias +0.2"},
        ]
        if attempt == 5:
            # modest arm-row gain attempt encoded as ops list for all 7 joints
            return {"op": "multi_output_row_gain", "gain": 1.1,
                    "description": "arm logit gain 1.1 on joints 0-6"}
        return table[(attempt - 1) % len(table)]

    def _start_or_finalize(self, state: Dict[str, Any], group_label: str,
                           last_name: Optional[str], last: Optional[ToolResult]) -> ProviderDecision:
        m = self.mem
        # decide whether to continue optimization or stop
        if not m.get("restore_best_requested") and not self._optimization_done(state):
            best_rate = state.get("best_verify_rate")
            if best_rate is None:
                best_rate = parse_rate(last, default=0.0)
            m["opt_best_rate"] = float(best_rate)
            m["repair_mode"] = True
            m["no_improve_rounds"] = 0
            m["opt_attempts"] = 0
            return self._call("rollout_diagnostics", thought="start multi-round optimization loop")
        # finalize: restore best policy, then store/report
        if not m.get("restore_best_requested"):
            m["restore_best_requested"] = True
            m["repair_mode"] = True  # stay in repair/finalize state machine after restore
            return self._call("restore_best_policy", thought="optimization plateau/budget reached; restore best policy")
        best_rate = state.get("best_verify_rate")
        if best_rate is None:
            best_rate = m.get("opt_best_rate", parse_rate(last, default=0.0))
        m["repair_mode"] = False
        if self._acceptable(float(best_rate)):
            m["group_rate"] = float(best_rate)
            return self._call("library_add", {
                "group_id": group_label,
                "patch_kind": "group",
                "trials": self.verify_episodes,
                "successes": int(round(float(best_rate) * self.verify_episodes)),
                "notes": f"optimized patch for {group_label}: best verify={best_rate:.2f}, "
                         f"attempts={m.get('opt_attempts', 0)}, stop={self._stop_reason(state)}",
            }, thought="store best verified policy in library")
        return self._call("finish", {
            "status": "failed",
            "summary": f"optimization ended without acceptable policy (best verify={float(best_rate):.2f}, "
                       f"attempts={m.get('opt_attempts', 0)}, stop={self._stop_reason(state)})",
        })

    def _repair_step(self, state: Dict[str, Any], last_name: Optional[str], last: Optional[ToolResult]) -> ProviderDecision:
        m = self.mem
        group_label = self._group_label(state)
        if last_name == "rollout_diagnostics" and last is not None:
            phase = last.data.get("failure_phase", "unknown")
            m["last_failure_phase"] = phase
            if self._optimization_done(state):
                return self._start_or_finalize(state, group_label, last_name, last)
            attempt = int(m.get("opt_attempts", 0))
            op = self._candidate_op(attempt, phase)
            hyp = f"round {attempt + 1} failure_phase={phase}: {op.get('description', '')}"
            m["opt_attempts"] = attempt + 1
            if op.get("op") == "multi_output_row_gain":
                gain = op["gain"]
                ops = [{"op": "output_row_gain", "action_index": j, "gain": gain,
                        "description": op["description"]} for j in range(7)]
                edit_spec = {"ops": ops, "hypothesis": hyp}
            else:
                edit_spec = {"ops": [op], "hypothesis": hyp}
            return self._call("apply_edit_spec", {
                "edit_spec": edit_spec, "hypothesis": hyp,
            }, thought=hyp)
        if last_name == "apply_edit_spec" and last is not None:
            if not last.ok:
                if self._optimization_done(state):
                    return self._start_or_finalize(state, group_label, last_name, last)
                return self._call("rollout_diagnostics", thought="edit rejected; diagnose and try next candidate")
            return self._call("short_verify", {"episodes": self.verify_episodes},
                              thought="verify candidate edit")
        if last_name == "short_verify" and last is not None:
            rate = parse_rate(last, default=0.0)
            prev_best = float(m.get("opt_best_rate", -1.0))
            if rate > prev_best + 1e-6:
                m["opt_best_rate"] = rate
                m["no_improve_rounds"] = 0
                if self._optimization_done(state):
                    return self._start_or_finalize(state, group_label, last_name, last)
                return self._call("rollout_diagnostics", thought="improved; diagnose for next optimization round")
            m["no_improve_rounds"] = int(m.get("no_improve_rounds", 0)) + 1
            if self._optimization_done(state):
                return self._start_or_finalize(state, group_label, last_name, last)
            return self._call("restore_best_policy",
                              thought="no improvement; restore best policy and continue optimization")
        if last_name == "restore_best_policy":
            if self._optimization_done(state):
                return self._start_or_finalize(state, group_label, last_name, last)
            return self._call("rollout_diagnostics", thought="diagnose for next optimization round")
        return self._call("rollout_diagnostics", thought="diagnose policy")

    def _group_step(self, state: Dict[str, Any], last_name: Optional[str], last: Optional[ToolResult]) -> ProviderDecision:
        m = self.mem
        group_label = self._group_label(state)
        active_src = state.get("active_policy_source", "")

        if m.get("repair_mode"):
            return self._repair_step(state, last_name, last)

        # ---- active policy came from a library entry ----
        if active_src.startswith("library:"):
            if last_name == "library_load":
                return self._call("short_verify", {"episodes": self.verify_episodes},
                                  thought="verify reused library patch on this instance")
            if last_name == "short_verify" and not m.get("reuse_recorded"):
                rate = float(last.data.get("summary", {}).get("success_final_0.05", 0.0))
                m["reuse_rate"] = rate
                m["reuse_recorded"] = True
                entry_id = state.get("active_entry_id")
                trials = self.verify_episodes
                successes = int(round(rate * trials))
                return self._call("library_record_result", {
                    "entry_id": entry_id, "trials": trials, "successes": successes,
                }, thought="record reuse outcome in patch library")
            if last_name == "library_record_result":
                rate = m.get("reuse_rate", 0.0)
                if self._acceptable(rate):
                    return self._call("finish", {
                        "status": "success",
                        "summary": f"reused library patch {state.get('active_entry_id')} "
                                   f"with verify success {rate:.2f} (baseline {m.get('baseline_rate', 0):.2f})",
                    })
                m["reuse_failed"] = True
                # fall through to fresh compile using current theta_group estimate
                m["lookup_done"] = True
                m["verify_handled"] = True
                m["candidate_entry"] = None

        # ---- library lookup by current features ----
        if not m.get("lookup_done"):
            if last_name == "library_lookup" and last is not None:
                m["lookup_done"] = True
                cands = last.data.get("candidates", []) if last and last.ok else []
                if cands and not m.get("reuse_failed"):
                    m["candidate_entry"] = cands[0]["entry_id"]
                    return self._call("library_verify", {
                        "entry_id": m["candidate_entry"], "threshold": self.reuse_threshold,
                    }, thought="verify-before-reuse against nearest library entry")
                m["candidate_entry"] = None
            else:
                return self._call("library_lookup", {
                    "use_features": True, "patch_kind": "group", "threshold": self.reuse_threshold,
                }, thought="retrieve patch-library candidates by mechanical signature")

        # ---- verify candidate ----
        if m.get("candidate_entry") and not m.get("verify_handled") and last_name == "library_verify" and last is not None:
            m["verify_handled"] = True
            if last.data.get("ok"):
                return self._call("library_load", {"entry_id": m["candidate_entry"]},
                                  thought="feature distance within group -> load patch")
            # rejected: keep lookup_done, proceed to fresh compile
            m["candidate_entry"] = None

        # ---- compile group patch and verify ----
        if not m.get("group_compile_requested"):
            m["group_compile_requested"] = True
            return self._call("compile_patch", {"kind": "group", "method": "analytic"},
                              thought="compile analytic group patch")
        if last_name == "compile_patch" and last is not None and not last.ok:
            return self._call("finish", {"status": "failed",
                                         "summary": f"compile_patch failed: {last.summary}"})
        if last_name == "compile_patch":
            return self._call("short_verify", {"episodes": self.verify_episodes},
                              thought="verify analytic group patch")
        if last_name == "short_verify" and last is not None:
            rate = parse_rate(last, default=0.0)
            m["group_rate"] = rate
            # Allow multi-round optimization (up to 10 fallback rounds); stop early only
            # if the robot verifies near-perfect or no further improvement is possible.
            return self._start_or_finalize(state, group_label, last_name, last)
        if last_name == "library_add":
            return self._call("finish", {
                "status": "success",
                "summary": f"calibrated group '{group_label}', stored entry and verified success={m.get('group_rate', 0):.2f}",
            })
        # after repair success active source may still group_patch; handled via repair_mode library_add then last_name library_add
        return self._call("finish", {
            "status": "success",
            "summary": f"calibration complete for '{group_label}'",
        })
