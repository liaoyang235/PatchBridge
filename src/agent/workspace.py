"""Simulation backend adapter + episode/workspace state for the Agent harness.

Owns the hidden ground-truth shifts, active policy, current calibrated
estimates, probe traces, libraries and budgets. Tool handlers in
`agent/tools/*` call methods here; the Agent only sees `describe_state()` and
tool results.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from estimators import estimate_group, estimate_space
from patch_compiler import (
    PatchEdit,
    apply_hidden_layer_gain,
    apply_obs_bias_correction,
    apply_output_bias_shift,
    apply_output_row_gain,
    compile_group_patch,
    compile_space_patch,
    make_obs_bias_delta,
)
from patch_library import PatchLibrary
from perturb import (
    PRESET_GROUPS,
    GroupShift,
    ObjectSpec,
    RobotMountSpec,
    ShiftedEnv,
    SpaceShift,
    sample_pick_place_initial,
)
from policy_model import PolicyMLP, load_policy
from probes import (
    load_probe_trace,
    probe_group_grasp_lift,
    probe_press,
    probe_push,
    probe_space,
    save_probe_trace,
)
from shift_baseline import evaluate_scenario, sample_episodes
from robot_envs.profiles import get_profile

from .artifacts import ArtifactStore
from .contracts import Budget
from .edit_utils import decode_edit_spec as _decode_edit_spec_util
from .observation import EncoderFK, evaluate_scenario_realistic, realistic_obs
from .safety import SafetyPolicy

CANONICAL_BOX_POS = np.array([0.55, 0.0, 0.03])
DEFAULT_NOMINAL_GROUP_FEATURES = {
    "mass_kg": 0.097,
    "friction_ratio": 0.916,
    "stiffness_N_per_m": 6825.0,
    "slip_ratio": 0.056,
}


def _summarize_space(theta: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "action_delay_steps": int(theta.get("action_delay_steps", 0)),
        "kp_scale": [round(float(x), 3) for x in theta.get("kp_scale", [])],
        "zero_offset": [round(float(x), 4) for x in theta.get("zero_offset", [])],
        "torque_fit_rms": round(float(theta.get("torque_fit_rms", 0.0)), 3),
    }


def _summarize_group(theta: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k in ("mass_kg", "mass_confidence", "friction_ratio", "stiffness_N_per_m",
              "slip_ratio", "grip_force_N", "box_dz", "site_dz", "lifted",
              "push_box_disp"):
        if k in theta:
            v = theta[k]
            if isinstance(v, float):
                v = round(v, 4)
            out[k] = v
    return out


def _fail_phase_trajectory(policy: PolicyMLP, space: SpaceShift, group: GroupShift,
                           episode, max_steps: int = 150,
                           realistic: bool = False, obs_bias=(0.0, 0.0, 0.0),
                           obs_noise_std: float = 0.0, seed: int = 0,
                           encoder_offset_correction=None, object_spec=None,
                           robot_mount=None, mount_adaptation=None,
                           robot_profile=None):
    """Run one episode and return diagnostic summary (failure phase, errors)."""
    import torch

    env = ShiftedEnv(space=space, group=group, object_spec=object_spec,
                     robot_mount=robot_mount, mount_adaptation=mount_adaptation,
                     robot_profile=robot_profile)
    box_pos, target_pos = episode
    obs_true = env.reset(box_pos=box_pos, target_pos=target_pos)
    if realistic:
        fk = EncoderFK(env.base.model, env.robot_profile)
        rng = np.random.default_rng(seed + 12345)
        obs = realistic_obs(env, obs_true, obs_bias, obs_noise_std, rng, fk,
                            target_obs_offset=getattr(space, "target_obs_offset", None),
                            encoder_offset_correction=encoder_offset_correction)
    else:
        obs = obs_true
        fk = None
        rng = None
    init_box_z = float(env.base.data.xpos[env.base.obj_body][2])
    best_pos_err = float("inf")
    max_box_lift = 0.0
    min_box_grip = float("inf")
    total_reward = 0.0
    final_metrics = {}
    steps = 0
    done = False
    for t in range(max_steps):
        with torch.no_grad():
            action = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        res = env.step(action)
        if realistic:
            obs = realistic_obs(env, res.obs, obs_bias, obs_noise_std, rng, fk,
                                target_obs_offset=getattr(space, "target_obs_offset", None),
                                encoder_offset_correction=encoder_offset_correction)
        else:
            obs = res.obs
        total_reward += res.reward
        pos_err = res.metrics["pos_err"]
        best_pos_err = min(best_pos_err, pos_err)
        data = env.base.data
        box_pos_now = data.xpos[env.base.obj_body]
        grip_pos = data.site_xpos[env.base.gripper_site]
        min_box_grip = min(min_box_grip, float(np.linalg.norm(box_pos_now - grip_pos)))
        max_box_lift = max(max_box_lift, float(box_pos_now[2] - init_box_z))
        final_metrics = res.metrics
        done = res.done
        steps = t + 1
        if done:
            break
    final_err = float(final_metrics.get("pos_err", best_pos_err))
    success = final_err < 0.05
    if success:
        phase = "success"
    elif min_box_grip > 0.06:
        phase = "grasp_or_contact_failed"
    elif max_box_lift < 0.02:
        phase = "lift_failed"
    elif final_err > 0.12 and max_box_lift >= 0.02:
        phase = "place_failed"
    else:
        phase = "move_or_place_inaccurate"
    return {
        "success": bool(success),
        "failure_phase": phase,
        "final_pos_err": final_err,
        "best_pos_err": float(best_pos_err),
        "max_box_lift": float(max_box_lift),
        "min_box_gripper_dist": float(min_box_grip),
        "episode_reward": float(total_reward),
        "steps": int(steps),
        "done": bool(done),
    }


class AgentWorkspace:
    def __init__(
        self,
        scenario,
        library: PatchLibrary,
        base_policy_path: str,
        run_dir: str | Path,
        shared_space: Optional[Dict[str, Any]] = None,
        eval_seed: int = 0,
        verify_seed: int = 1000,
        verify_episode_count: int = 5,
        budget_limits: Optional[Dict[str, float]] = None,
        safety_config: Optional[Dict[str, Any]] = None,
        confirm_seed: Optional[int] = None,
        confirm_episode_count: Optional[int] = None,
        plateau_rounds: Optional[int] = None,
    ):
        self.scenario = scenario
        self.space: SpaceShift = scenario.space_shift
        self.group: GroupShift = scenario.group_shift
        self.object_spec: ObjectSpec = getattr(scenario, "object_spec", None) or ObjectSpec()
        self.robot_mount: RobotMountSpec = getattr(scenario, "robot_mount", None) or RobotMountSpec()
        self.robot_profile = (getattr(scenario, "robot_profile", None)
                              or get_profile(getattr(scenario, "robot_id", "panda") or "panda"))
        self.mount_adaptation: Dict[str, Any] = dict(getattr(scenario, "mount_adaptation", None) or {})
        self.best_mount_adaptation: Optional[Dict[str, Any]] = None
        self.canonical_box_pos = np.array(
            [float(self.robot_profile.canonical_box_x), 0.0, float(self.object_spec.half_height)],
            dtype=np.float64,
        )
        self.library = library
        self.space_id = getattr(scenario, "space_id", "lab_A")
        self.run_dir = Path(run_dir)
        self.artifacts = ArtifactStore(self.run_dir / "artifacts")
        self.budget = Budget(limits=budget_limits) if budget_limits else Budget()
        self.safety = SafetyPolicy(safety_config)

        self.base_policy = load_policy(base_policy_path)
        self.default_sensor_noise = float(getattr(scenario, "sensor_noise", 0.0))
        self.realistic_obs = bool(getattr(scenario, "realistic_obs", False))
        self.scenario_obs_bias = np.asarray(getattr(scenario, "obs_bias", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        self.scenario_obs_noise_std = float(getattr(scenario, "obs_noise_std", 0.0))
        self._obs_rng = np.random.default_rng(4242)
        self._tactile_rng = np.random.default_rng(9898)
        self.tactile_noise_std = 0.001
        self.encoder_offset_correction = np.zeros(7, dtype=np.float64)
        self.belief_box_pos: Optional[np.ndarray] = None
        self.obs_belief_raw = False
        self.observation_calibrated = not self.realistic_obs
        self.obs_correction_count = 0
        self.obs_correction_history: List[Dict[str, Any]] = []
        # Estimated additive object-pose observation bias (belief - true) and how much
        # of it is currently cancelled in active/space policies. Tracking this makes
        # observation calibration independent of whether it happens before or after
        # compile_patch, and prevents double correction on repeated probe rounds.
        self.obs_bias_total = np.zeros(3, dtype=np.float64)
        self.obs_bias_estimate_count = 0
        self.active_obs_bias = np.zeros(3, dtype=np.float64)
        self.space_obs_bias = np.zeros(3, dtype=np.float64)
        self.best_policy_obs_bias = np.zeros(3, dtype=np.float64)
        self.verify_history: List[Dict[str, Any]] = []
        self.best_verify_rate: float = -1.0
        self.best_verify_reward: float = -1e18
        self.best_confirm_rate: Optional[float] = None
        self.best_confirm_reward: Optional[float] = None
        self.best_policy: Optional[PolicyMLP] = None
        self.best_policy_source: Optional[str] = None
        self.scene_renderer = None
        self.last_image_path: Optional[str] = None
        self.last_image_info: Optional[Dict[str, Any]] = None
        self.shared_space = shared_space
        self.theta_space_est: Optional[Dict[str, Any]] = None
        self.theta_group_est: Optional[Dict[str, Any]] = None
        self.traces: Dict[str, Dict[str, Any]] = {}
        self.perception_result: Optional[Dict[str, Any]] = None
        self.last_verify: Optional[Dict[str, Any]] = None
        self.last_diagnostics: Optional[Dict[str, Any]] = None
        self.active_entry_id: Optional[str] = None
        self.edit_history: List[Dict[str, Any]] = []
        self.trial_history: List[Dict[str, Any]] = []
        self._opt_no_improve_streak = 0
        self._finalize_result: Optional[Dict[str, Any]] = None
        self._policy_stack: List[Any] = []  # (policy, source, obs_bias)
        self._verify_seed = verify_seed
        self._verify_n = verify_episode_count
        # Independent confirmation split used only by composite optimization tools to
        # avoid selecting candidates that merely overfit the search verify episodes.
        self._confirm_seed = int(confirm_seed) if confirm_seed is not None else int(verify_seed) + 500
        self._confirm_n = int(confirm_episode_count or max(int(verify_episode_count), 10))
        self._plateau_rounds = int(plateau_rounds) if plateau_rounds is not None else 3
        self._eval_episodes = None
        self._eval_seed = eval_seed
        self._initial_episodes = None

        # load shared space calibration if available and not dirty
        if shared_space is not None and shared_space.get("calibrated") and not getattr(scenario, "space_dirty", False):
            self.theta_space_est = shared_space.get("theta_space_est")
            self.space_policy = copy.deepcopy(shared_space["space_policy"])
            self.active_policy = copy.deepcopy(self.space_policy)
            corr = shared_space.get("encoder_offset_correction")
            if corr is not None:
                self.encoder_offset_correction = np.asarray(corr, dtype=np.float64).reshape(7).copy()
            # Restore observation-bias correction accounting that is already baked
            # into the shared space policy, so later observation updates apply only
            # increments instead of double-correcting the policy.
            if shared_space.get("obs_bias_total") is not None:
                obs_t = np.asarray(shared_space["obs_bias_total"], dtype=np.float64).reshape(3).copy()
                self.obs_bias_total = obs_t
                self.space_obs_bias = obs_t.copy()
                self.active_obs_bias = obs_t.copy()
                self.obs_bias_estimate_count = int(shared_space.get("obs_bias_estimate_count", 0))
            self.space_calibrated = True
            self.space_stale = False
            self.active_policy_source = "shared_space_patch"
        else:
            self.space_policy = copy.deepcopy(self.base_policy)
            self.active_policy = copy.deepcopy(self.base_policy)
            self.space_calibrated = False
            self.space_stale = bool(getattr(scenario, "space_dirty", False))
            self.active_policy_source = "base"
        self.finished = False
        self.finish_payload: Optional[Dict[str, Any]] = None
        self.tool_call_count = 0

    # ------------------------------------------------------------------ utils
    def _make_env(self, use_group: bool = True, override_group: Optional[GroupShift] = None) -> ShiftedEnv:
        group = override_group if override_group is not None else (self.group if use_group else GroupShift(name="nominal"))
        return ShiftedEnv(space=self.space, group=group, object_spec=self.object_spec,
                          robot_mount=self.robot_mount, mount_adaptation=self.mount_adaptation,
                          robot_profile=self.robot_profile)

    def _episodes(self, seed: int, n: int):
        return sample_episodes(self._make_env(use_group=False, override_group=GroupShift(name="nominal")), n, seed)

    def verify_episodes(self, n: int):
        return self._episodes(self._verify_seed, max(self._verify_n, n))[:n]

    def eval_episodes(self, n: int):
        return self._episodes(self._eval_seed, n)

    def confirm_episodes(self, n: int):
        total = max(int(self._confirm_n), int(n))
        half = total // 2
        rest = total - half
        eps = []
        if half > 0:
            eps.extend(self._episodes(self._confirm_seed, half)[:half])
        if rest > 0:
            # second independent confirmation seed reduces single-seed selection noise
            eps.extend(self._episodes(self._confirm_seed + 1000, rest)[:rest])
        return eps

    def _eval_policy_confirm(self, policy, n: int):
        n = max(int(self._confirm_n), int(n))
        ep_list = self.confirm_episodes(n)
        summary, _ = self._eval_policy(policy, ep_list, self._confirm_seed)
        summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}
        return summary

    def _get_best_confirm_baseline(self, n: int):
        """Return cached (rate, reward) of the current best policy on confirm episodes."""
        if self.best_confirm_rate is not None:
            return float(self.best_confirm_rate), float(self.best_confirm_reward)
        policy = self.best_policy if self.best_policy is not None else self.active_policy
        if not self.budget.check("max_verify_episodes", n):
            return None
        self.budget.consume("max_verify_episodes", n)
        summary = self._eval_policy_confirm(policy, n)
        rate = float(summary.get("success_final_0.05", 0.0))
        reward = float(summary.get("mean_reward", 0.0))
        if self.best_policy is not None:
            self.best_confirm_rate = rate
            self.best_confirm_reward = reward
        return rate, reward

    def _eval_candidate_confirm(self, policy, n: int):
        if not self.budget.check("max_verify_episodes", n):
            return None
        self.budget.consume("max_verify_episodes", n)
        summary = self._eval_policy_confirm(policy, n)
        return (float(summary.get("success_final_0.05", 0.0)),
                float(summary.get("mean_reward", 0.0)),
                summary)

    def _sync_shared_space(self):
        if self.shared_space is not None:
            self.shared_space["calibrated"] = bool(self.space_calibrated)
            self.shared_space["theta_space_est"] = self.theta_space_est
            self.shared_space["space_policy"] = copy.deepcopy(self.space_policy)
            self.shared_space["encoder_offset_correction"] = self.encoder_offset_correction.copy()
            self.shared_space["obs_bias_total"] = self.obs_bias_total.copy()
            self.shared_space["obs_bias_estimate_count"] = int(self.obs_bias_estimate_count)
            self.shared_space["space_obs_bias"] = self.space_obs_bias.copy()

    # ------------------------------------------------------------- operations
    @staticmethod
    def _obs_bias_raw(box_bias) -> np.ndarray:
        delta = np.asarray(box_bias, dtype=np.float64).reshape(3)
        raw = np.zeros(66, dtype=np.float64)
        if np.linalg.norm(delta) > 0:
            raw[9:12] += delta
            raw[46:49] += delta
            raw[49:52] -= delta
        return raw

    def _apply_obs_bias_diff(self, policy, from_bias, to_bias, label: str = "observation_box_pose_correction"):
        diff = np.asarray(to_bias, dtype=np.float64) - np.asarray(from_bias, dtype=np.float64)
        if np.linalg.norm(diff) <= 1e-12:
            return None
        return apply_obs_bias_correction(policy, self._obs_bias_raw(diff), label=label)

    @staticmethod
    def _decode_edit_spec(edit_spec: Any) -> Dict[str, Any]:
        return _decode_edit_spec_util(edit_spec)

    @staticmethod
    def _extract_edit_ops(edit_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        ops = edit_spec.get("ops") if "ops" in edit_spec else [edit_spec]
        if not isinstance(ops, list) or not ops:
            raise ValueError("edit_spec must contain at least one op")
        normalized = []
        for op in ops:
            if not isinstance(op, dict):
                raise ValueError(f"edit op must be an object, got {type(op).__name__}")
            kind = op.get("op")
            if kind == "obs_bias_correction":
                raise ValueError(
                    "obs_bias_correction is not allowed in apply_edit_spec; "
                    "use calibrate_observation(u,v,n_probes=2) or update_observation_model instead"
                )
            if kind == "hidden_layer_gain":
                layer_idx = int(op.get("layer_index", 1))
                if layer_idx not in (1, 2, 3):
                    raise ValueError(f"hidden_layer_gain layer_index must be 1..3, got {layer_idx}")
                val = float(op.get("gain", 1.0))
                if not np.isfinite(val) or val <= 0:
                    raise ValueError(f"invalid hidden layer gain {val}")
                normalized.append({"op": kind, "layer_index": layer_idx, "gain": round(val, 6)})
                continue
            if kind not in ("output_row_gain", "output_bias_shift"):
                raise ValueError(f"unknown edit op {kind}")
            if "action_index" not in op:
                raise ValueError(f"edit op {kind} missing action_index")
            idx = int(op["action_index"])
            if not (0 <= idx < 16):
                raise ValueError(f"action_index {idx} outside [0, 15]")
            if kind == "output_row_gain":
                val = float(op.get("gain", 1.0))
                if not np.isfinite(val) or val <= 0:
                    raise ValueError(f"invalid gain {val}")
                normalized.append({"op": kind, "action_index": idx, "gain": round(val, 6)})
            else:
                val = float(op.get("bias_delta", 0.0))
                if not np.isfinite(val):
                    raise ValueError(f"invalid bias_delta {val}")
                normalized.append({"op": kind, "action_index": idx, "bias_delta": round(val, 6)})
        return normalized

    @classmethod
    def edit_signature(cls, edit_spec: Any) -> str:
        spec = cls._decode_edit_spec(edit_spec)
        ops = cls._extract_edit_ops(spec)
        canonical = sorted(ops, key=lambda o: json.dumps(o, sort_keys=True))
        return json.dumps(canonical, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _apply_ops_to_policy(policy: PolicyMLP, ops: List[Dict[str, Any]]):
        new_policy = copy.deepcopy(policy)
        applied = []
        for op in ops:
            kind = op["op"]
            if kind == "output_row_gain":
                e = apply_output_row_gain(
                    new_policy, int(op["action_index"]), float(op["gain"]),
                    label="fallback_output_row_gain",
                    description=op.get("description", "fallback repair edit"),
                )
            elif kind == "output_bias_shift":
                e = apply_output_bias_shift(
                    new_policy, int(op["action_index"]), float(op["bias_delta"]),
                    label="fallback_output_bias_shift",
                    description=op.get("description", "fallback repair edit"),
                )
            elif kind == "hidden_layer_gain":
                e = apply_hidden_layer_gain(
                    new_policy, int(op["layer_index"]), float(op["gain"]),
                    label="fallback_hidden_layer_gain",
                    description=op.get("description", "fallback internal layer edit"),
                )
            else:
                raise ValueError(f"unknown edit op {kind}")
            applied.append(e.to_dict())
        return new_policy, applied

    def _candidate_base_policy(self):
        """Base policy for candidate edits: verified best snapshot if available."""
        if self.best_policy is not None:
            pol = copy.deepcopy(self.best_policy)
            self._apply_obs_bias_diff(pol, self.best_policy_obs_bias, self.obs_bias_total)
            return pol
        return copy.deepcopy(self.active_policy)

    def find_duplicate_trial(self, signature: str) -> Optional[Dict[str, Any]]:
        for entry in reversed(self.trial_history):
            if entry.get("edit_signature") == signature:
                return entry
        return None

    def _stop_recommendation(self) -> tuple[Optional[str], Optional[str]]:
        rem = int(self.budget.remaining("max_fallback_rounds"))
        if self.best_verify_rate >= 0.95:
            reason = "target_0.95_reached"
        elif rem <= 0:
            reason = "fallback_budget_exhausted"
        elif self._opt_no_improve_streak >= self._plateau_rounds:
            reason = f"plateau_{self._plateau_rounds}_rounds_no_improvement"
        else:
            reason = None
        if reason:
            hint = f"stop optimization ({reason}); call finalize_policy"
        elif self._opt_no_improve_streak > 0:
            hint = (f"{self._opt_no_improve_streak}/{self._plateau_rounds} consecutive non-improving trials; "
                    f"plateau trigger after {self._plateau_rounds - self._opt_no_improve_streak} more")
        else:
            hint = None
        return reason, hint

    def op_perceive_scene(self) -> Dict[str, Any]:
        perc = getattr(self.scenario, "perception", None)
        if perc is None:
            perc = {"objects": [{"obj_id": "box", "label": "green box",
                                 "visual_signature": "small green cube",
                                 "candidate_groups": []}],
                    "scene_summary": "one manipulable object on the table"}
        perc = copy.deepcopy(perc)
        if self.realistic_obs:
            if self.scene_renderer is None:
                from .vision import SceneRenderer
                self.scene_renderer = SceneRenderer(self.object_spec, self.robot_mount, self.robot_profile)
            img, cam_info = self.scene_renderer.render(
                box_pos=self.canonical_box_pos,
                target_pos=np.asarray(self.robot_profile.canonical_target, dtype=np.float64),
            )
            img_path = self.artifacts.save_image("scene_rgb", img)
            self.last_image_path = img_path
            self.last_image_info = cam_info
            if perc.get("objects"):
                obj = perc["objects"][0]
                obj["image_observation"] = {
                    "image_path": img_path,
                    "width": cam_info["width"],
                    "height": cam_info["height"],
                    "fovy_deg": cam_info["fovy_deg"],
                    "intrinsics": cam_info["intrinsics"],
                    "cam_pos": cam_info["cam_pos"],
                    "cam_xmat_rowmajor": cam_info["cam_xmat_rowmajor"],
                    "table_plane_z": cam_info["table_plane_z"],
                    "object_shape": cam_info.get("object_shape", self.object_spec.shape),
                    "object_size": cam_info.get("object_size", list(self.object_spec.size)),
                    "source": "mujoco_scene_camera_render",
                    "instruction": "Look at the returned image, find the center pixel of the green cube, and call localize_object_from_pixel(u, v).",
                }
                obj["gripper_relative_pose_available"] = False
                obj["object_pose_estimate"] = None
            self.belief_box_pos = None
            self.obs_belief_raw = True  # next pose estimate/probe is an uncorrected observation
        self.perception_result = perc
        return perc

    def op_localize_object_from_pixel(self, u: float, v: float) -> Dict[str, Any]:
        """Backproject an image pixel to the table plane to obtain an object-pose estimate.

        Camera backprojection carries the hidden camera/extrinsic calibration bias and
        measurement noise; the tactile probe / observation loop later corrects it.
        """
        if not self.realistic_obs:
            pose = self.canonical_box_pos.copy()
            info = {"intrinsics": {"fx": 1, "fy": 1, "cx": 0, "cy": 0}}
        else:
            if self.scene_renderer is None or self.last_image_info is None:
                raise KeyError("no scene image available; call perceive_scene first")
            info = self.last_image_info
            if not (0 <= float(u) < info["width"] and 0 <= float(v) < info["height"]):
                raise ValueError(f"pixel ({u},{v}) outside image {info['width']}x{info['height']}")
            point = self.scene_renderer.pixel_to_world(float(u), float(v), plane_z=self.canonical_box_pos[2])
            pose = point + self.scenario_obs_bias + self._obs_rng.normal(
                0.0, self.scenario_obs_noise_std, 3
            )
        self.belief_box_pos = np.asarray(pose, dtype=np.float64).copy()
        self.obs_belief_raw = True
        if self.perception_result and self.perception_result.get("objects"):
            obj = self.perception_result["objects"][0]
            obj["object_pose_estimate"] = {
                "box_pos": [round(float(x), 5) for x in pose],
                "box_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "cov_diag": [self.scenario_obs_noise_std ** 2] * 3,
                "frame": "robot_base",
                "source": "image_pixel_localization+camera_backprojection",
                "pixel_uv": [float(u), float(v)],
                "note": "object pose relative to gripper is NOT directly available; derived from image localization + encoder FK",
            }
        return {
            "pixel_uv": [float(u), float(v)],
            "box_pos": [round(float(x), 5) for x in pose],
            "box_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "cov_diag": [self.scenario_obs_noise_std ** 2] * 3,
            "frame": "robot_base",
            "image_path": self.last_image_path,
        }

    def op_probe_object_pose(self) -> Dict[str, Any]:
        """Tactile/contact-based object localization (bias-free measurement)."""
        if not self.realistic_obs:
            return {
                "measured_box_pos": [float(x) for x in self.canonical_box_pos],
                "belief_box_pos": [float(x) for x in self.canonical_box_pos],
                "residual": [0.0, 0.0, 0.0],
                "residual_norm": 0.0,
                "source": "nominal_object_station",
            }
        measured = self.canonical_box_pos + self._tactile_rng.normal(0.0, self.tactile_noise_std, 3)
        belief = self.belief_box_pos if self.belief_box_pos is not None else self.canonical_box_pos.copy()
        residual = belief - measured
        return {
            "measured_box_pos": [round(float(x), 5) for x in measured],
            "belief_box_pos": [round(float(x), 5) for x in belief],
            "residual": [round(float(x), 5) for x in residual],
            "residual_norm": round(float(np.linalg.norm(residual)), 5),
            "noise_std": self.tactile_noise_std,
            "source": "tactile_contact_localization",
        }

    def op_update_observation_model(self, measured_box_pos) -> Dict[str, Any]:
        """Correct object-pose observation bias: edit policy first-layer bias and belief."""
        measured = np.asarray(measured_box_pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(measured)):
            raise ValueError("measured_box_pos must be finite")
        if np.any(np.abs(measured) > 2.0):
            raise ValueError("measured_box_pos out of reasonable workspace scale")
        belief = self.belief_box_pos if self.belief_box_pos is not None else (self.canonical_box_pos + self.scenario_obs_bias)
        delta = belief - measured  # observed residual bias to cancel
        # Maintain an absolute bias estimate. A fresh image localization measures the
        # total bias again -> combine estimates by averaging; otherwise add the residual.
        old_total = self.obs_bias_total.copy()
        if self.obs_belief_raw or self.obs_bias_estimate_count == 0:
            n = self.obs_bias_estimate_count
            new_total = (old_total * n + delta) / float(n + 1)
            self.obs_bias_estimate_count = n + 1
        else:
            new_total = old_total + delta
        self.obs_belief_raw = False
        # Apply only the increment needed to move active/space policies from their
        # currently-tracked correction to the new total estimate (idempotent, no double edit).
        edit_active = self._apply_obs_bias_diff(
            self.active_policy, self.active_obs_bias, new_total, label="observation_box_pose_correction"
        )
        self.active_obs_bias = new_total.copy()
        edit_space = self._apply_obs_bias_diff(
            self.space_policy, self.space_obs_bias, new_total, label="observation_box_pose_correction"
        )
        self.space_obs_bias = new_total.copy()
        self.obs_bias_total = new_total.copy()
        if edit_active is not None or edit_space is not None:
            self.edit_history.append({
                "kind": "observation_correction",
                "delta_box_pos": [float(x) for x in (new_total - old_total)],
                "total_box_pos": [float(x) for x in new_total],
                "edits": [e.to_dict() for e in (edit_active, edit_space) if e is not None],
            })
        self.belief_box_pos = measured.copy()
        self.observation_calibrated = True
        self.best_confirm_rate = None
        self.best_confirm_reward = None
        self.obs_correction_count += 1
        self.obs_correction_history.append({
            "measured_box_pos": [float(x) for x in measured],
            "delta_box_pos": [float(x) for x in delta],
            "delta_norm": float(np.linalg.norm(delta)),
        })
        if self.perception_result and self.perception_result.get("objects"):
            obj = self.perception_result["objects"][0]
            if "object_pose_estimate" in obj:
                obj["object_pose_estimate"]["corrected_box_pos"] = [
                    round(float(x), 5) for x in measured
                ]
                obj["object_pose_estimate"]["observation_bias_corrected"] = [
                    round(float(x), 5) for x in delta
                ]
        art = self.artifacts.save_json("observation_correction", self.obs_correction_history[-1])
        return {
            "delta_box_pos": [round(float(x), 5) for x in delta],
            "delta_norm": round(float(np.linalg.norm(delta)), 5),
            "belief_box_pos": [round(float(x), 5) for x in measured],
            "applied_obs_bias_edit": True,
            "artifact": art,
        }

    def op_run_space_probe(self, sensor_noise: float = 0.0, seed: int = 0) -> Dict[str, Any]:
        sensor_noise = float(sensor_noise or self.default_sensor_noise)
        env = self._make_env(use_group=False)
        trace = probe_space(env, sensor_noise_scale=sensor_noise, seed=seed)
        self.traces["space"] = trace
        art = self.artifacts.save_npz("space_probe", trace)
        return {
            "frames": int(len(trace["t"])),
            "artifact": art,
            "sensor_noise_scale": sensor_noise,
        }

    def op_estimate_space(self) -> Dict[str, Any]:
        if "space" not in self.traces:
            raise KeyError("no space probe trace")
        est = estimate_space(self.traces["space"])
        self.theta_space_est = est
        return _summarize_space(est)

    def op_run_group_probe(self, kind: str = "grasp_lift", sensor_noise: float = 0.0,
                           seed: int = 0, box_pos=None) -> Dict[str, Any]:
        if kind not in ("grasp_lift", "press", "push"):
            raise ValueError(f"unknown probe kind {kind}")
        sensor_noise = float(sensor_noise or self.default_sensor_noise)
        bp = self.canonical_box_pos if box_pos is None else np.asarray(box_pos, dtype=float)
        env = self._make_env(use_group=True)
        if kind == "grasp_lift":
            trace = probe_group_grasp_lift(
                env, box_pos=bp, sensor_noise_scale=sensor_noise, seed=seed,
                object_half_height=self.object_spec.half_height,
            )
        elif kind == "press":
            trace = probe_press(
                env, box_pos=bp, sensor_noise_scale=sensor_noise, seed=seed,
                object_half_height=self.object_spec.half_height,
            )
        else:
            trace = probe_push(
                env, box_pos=bp, sensor_noise_scale=sensor_noise, seed=seed,
                object_half_width=self.object_spec.half_extent(1),
            )
        self.traces[kind] = trace
        art = self.artifacts.save_npz(f"group_probe_{kind}", trace)
        # observable summary only: no ground truth
        return {
            "kind": kind,
            "frames": int(len(trace["t"])),
            "artifact": art,
            "sensor_noise_scale": sensor_noise,
        }

    def op_estimate_group(self, use_press: bool = True, use_push: bool = True) -> Dict[str, Any]:
        if "grasp_lift" not in self.traces:
            raise KeyError("no grasp_lift probe trace")
        press = self.traces.get("press") if use_press else None
        push = self.traces.get("push") if use_push else None
        est = estimate_group(
            self.traces["grasp_lift"], press, push, space_est=self.theta_space_est
        )
        self.theta_group_est = est
        return _summarize_group(est)

    def op_compile_patch(self, kind: str = "group", method: str = "analytic") -> Dict[str, Any]:
        if method != "analytic":
            raise ValueError("compile_patch method must be analytic; use apply_edit_spec for fallback edits")
        if kind == "space":
            if self.theta_space_est is None:
                raise KeyError("no theta_space estimate")
            theta_for_patch = copy.deepcopy(self.theta_space_est)
            extra_edits = []
            if self.realistic_obs:
                zero = np.asarray(theta_for_patch.get("zero_offset", [0.0] * 7), dtype=np.float64)
                if np.any(np.abs(zero) > 0.004):
                    # In realistic observation mode zero offset corrupts encoder FK as well
                    # as raw qpos; calibrate it in the observation pipeline (sensor frame)
                    # instead of only biasing policy inputs.
                    self.encoder_offset_correction = zero.copy()
                    theta_for_patch["zero_offset"] = [0.0] * 7
                    extra_edits.append(PatchEdit(
                        kind="space_encoder_zero_offset_calibration",
                        description="calibrate encoder zero offset in realistic observation model (FK + proprioception)",
                        params={"zero_offset": [round(float(x), 4) for x in zero]},
                        stats={},
                    ))
                else:
                    self.encoder_offset_correction = np.zeros(7)
            patched, edits = compile_space_patch(self.base_policy, theta_for_patch)
            # Re-apply any observation-bias correction even if the agent calibrated the
            # camera observation before calling compile_patch(kind="space").
            if self.observation_calibrated and np.linalg.norm(self.obs_bias_total) > 0:
                e_obs = apply_obs_bias_correction(
                    patched, self._obs_bias_raw(self.obs_bias_total),
                    label="observation_box_pose_correction",
                )
                edits.append(e_obs)
            self.space_obs_bias = self.obs_bias_total.copy()
            edits = list(extra_edits) + list(edits)
            self.space_policy = patched
            self.active_policy = copy.deepcopy(patched)
            self.active_obs_bias = self.obs_bias_total.copy()
            self.active_policy_source = "space_patch"
            self.best_confirm_rate = None
            self.best_confirm_reward = None
        elif kind == "group":
            if self.theta_group_est is None:
                raise KeyError("no theta_group estimate")
            # Record a verified baseline before the first group patch so a harmful
            # analytic/fallback patch can always be compared and restored.
            if self.best_policy is None and self.best_verify_rate < 0:
                n_base = int(self._verify_n)
                if self.budget.check("max_verify_episodes", n_base):
                    self.budget.consume("max_verify_episodes", n_base)
                    self.op_short_verify(episodes=n_base, label="baseline_before_group_patch")
            # Ensure the space base carries the current observation correction.
            if self.observation_calibrated:
                self._apply_obs_bias_diff(self.space_policy, self.space_obs_bias,
                                          self.obs_bias_total)
                self.space_obs_bias = self.obs_bias_total.copy()
            base_for_group = copy.deepcopy(self.space_policy)
            patched, edits = compile_group_patch(
                base_for_group, self.theta_group_est, nominal=DEFAULT_NOMINAL_GROUP_FEATURES
            )
            self.active_policy = patched
            self.active_obs_bias = self.space_obs_bias.copy()
            # keep composed final as space policy? no: store group active only
            self.active_policy_source = "group_patch"
        else:
            raise ValueError(f"unknown patch kind {kind}")
        edit_dicts = [e.to_dict() for e in edits]
        art = self.artifacts.save_json(f"edits_{kind}", edit_dicts)
        self.edit_history.append({"kind": kind, "method": method, "edits": edit_dicts, "artifact": art})
        return {
            "kind": kind,
            "num_edits": len(edit_dicts),
            "edits_summary": [
                {"kind": e.kind, "params": e.params, "description": e.description}
                for e in edits
            ],
            "artifact": art,
        }

    def op_library_lookup(self, group_id: Optional[str] = None, patch_kind: str = "group",
                          threshold: float = 1.2, use_features: bool = True) -> Dict[str, Any]:
        features = self.theta_group_est if (use_features and self.theta_group_est is not None) else None
        if group_id is not None and features is None:
            entries = self.library.find_candidates(self.space_id, group_id=group_id, patch_kind=patch_kind)
            results = [
                {"entry_id": e["entry_id"], "group_id": e["group_id"],
                 "success_stats": e.get("success_stats", {}), "distance": None}
                for e in entries
            ]
        else:
            found = self.library.lookup(
                features or {}, self.space_id, patch_kind=patch_kind, group_id=group_id, threshold=threshold
            )
            if group_id is not None and not found:
                entries = self.library.find_candidates(self.space_id, group_id=group_id, patch_kind=patch_kind)
                results = [
                    {"entry_id": e["entry_id"], "group_id": e["group_id"],
                     "success_stats": e.get("success_stats", {}), "distance": None}
                    for e in entries
                ]
            else:
                results = [
                    {"entry_id": r["entry_id"], "group_id": r["group_id"],
                     "distance": round(float(r["distance"]), 4),
                     "used_features": r["used_features"]}
                    for r in found
                ]
        return {"space_id": self.space_id, "candidates": results}

    def op_library_verify(self, entry_id: str, threshold: float = 1.2) -> Dict[str, Any]:
        entry = None
        for e in self.library.index["entries"]:
            if e["entry_id"] == entry_id:
                entry = e
                break
        if entry is None:
            raise KeyError(f"entry {entry_id} not found")
        if self.theta_group_est is None:
            raise KeyError("no theta_group features; run probes/estimate first")
        verify = self.library.verify_before_reuse(entry, self.theta_group_est, threshold=threshold)
        verify["entry_id"] = entry_id
        verify["group_id"] = entry["group_id"]
        return verify

    def op_library_load(self, entry_id: str) -> Dict[str, Any]:
        entry = None
        for e in self.library.index["entries"]:
            if e["entry_id"] == entry_id:
                entry = e
                break
        if entry is None:
            raise KeyError(f"entry {entry_id} not found")
        if not entry.get("valid", True):
            raise PermissionError(f"entry {entry_id} is invalid")
        if entry.get("space_id") != self.space_id:
            raise PermissionError("entry belongs to another space")
        self.active_policy = self.library.load_entry_policy(entry)
        # Library entries for this space were compiled under the same observation
        # calibration convention; record the assumed current correction.
        self.active_obs_bias = self.obs_bias_total.copy()
        self.active_entry_id = entry_id
        self.active_policy_source = f"library:{entry_id}"
        return {"entry_id": entry_id, "group_id": entry["group_id"],
                "success_stats": entry.get("success_stats", {})}

    def op_library_add(self, group_id: str, patch_kind: str = "group",
                       trials: int = 0, successes: int = 0, notes: str = "") -> Dict[str, Any]:
        if not group_id:
            raise ValueError("group_id required")
        entry = self.library.add_entry(
            space_id=self.space_id,
            group_id=group_id,
            base_policy="base_20m",
            patched_policy=self.active_policy,
            patch_kind=patch_kind,
            theta_space=self.theta_space_est or {},
            theta_group=self.theta_group_est or {},
            features=self.theta_group_est or {},
            edits=[e for h in self.edit_history for e in h.get("edits", [])],
            success_stats={"trials": int(trials), "success": int(successes)},
            notes=notes,
        )
        return {"entry_id": entry["entry_id"], "group_id": group_id}

    def op_library_record_result(self, entry_id: str, trials: int, successes: int) -> Dict[str, Any]:
        e = self.library.record_result(entry_id, int(trials), int(successes))
        return {"entry_id": entry_id, "success_stats": e.get("success_stats", {})}

    def op_library_invalidate_space(self, reason: str = "manual") -> Dict[str, Any]:
        n = self.library.invalidate_space(self.space_id, reason=reason)
        self.space_calibrated = False
        self.space_stale = True
        if self.shared_space is not None:
            self.shared_space["calibrated"] = False
        return {"space_id": self.space_id, "invalidated_entries": int(n)}

    def _eval_policy(self, policy, episodes_list, eval_seed: int):
        if self.realistic_obs:
            return evaluate_scenario_realistic(
                policy, episodes_list, self.space, self.group,
                obs_bias=self.scenario_obs_bias,
                obs_noise_std=self.scenario_obs_noise_std,
                seed=eval_seed,
                encoder_offset_correction=self.encoder_offset_correction,
                object_spec=self.object_spec,
                robot_mount=self.robot_mount,
                base_frame_normalization=bool(self.mount_adaptation.get("base_frame_obs", False)),
                mount_adaptation=self.mount_adaptation,
                robot_profile=self.robot_profile,
            )
        return evaluate_scenario(policy, episodes_list, self.space, self.group,
                                 robot_profile=self.robot_profile,
                                 object_spec=self.object_spec,
                                 robot_mount=self.robot_mount,
                                 mount_adaptation=self.mount_adaptation)

    def _eval_active(self, episodes_list, eval_seed: int):
        return self._eval_policy(self.active_policy, episodes_list, eval_seed)

    def op_short_verify(self, episodes: int = 5, label: str = "verify") -> Dict[str, Any]:
        # Keep verification comparable across baseline/patch/optimization rounds:
        # never evaluate fewer than the configured verify_episode_count.
        episodes = max(int(episodes), int(self._verify_n))
        ep_list = self.verify_episodes(episodes)
        summary, _ = self._eval_active(ep_list, self._verify_seed)
        summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}
        self.last_verify = summary
        rate = float(summary.get("success_final_0.05", 0.0))
        mean_reward = float(summary.get("mean_reward", 0.0))
        self.verify_history.append({
            "source": self.active_policy_source,
            "success_rate": rate,
            "episodes": int(episodes),
            "fallback_rounds_used": int(self.budget.used.get("max_fallback_rounds", 0)),
            "obs_corrections": int(self.obs_correction_count),
            "edits_recorded": len(self.edit_history),
        })
        if (rate > self.best_verify_rate
                or (abs(rate - self.best_verify_rate) <= 1e-9 and mean_reward > self.best_verify_reward + 1e-6)):
            self.best_verify_rate = rate
            self.best_verify_reward = mean_reward
            self.best_policy = copy.deepcopy(self.active_policy)
            self.best_policy_obs_bias = self.active_obs_bias.copy()
            self.best_policy_source = self.active_policy_source
            self.best_mount_adaptation = copy.deepcopy(self.mount_adaptation)
            self.best_confirm_rate = None
            self.best_confirm_reward = None
        # Passing space-patch verification marks the workspace space calibration valid.
        # Note: space verification is evaluated on the current object group, which may
        # itself be heavily shifted; if the space shift is not an uncompensable action
        # delay, accept the space calibration and let group calibration/verification
        # judge the combined patch.
        if self.active_policy_source == "space_patch":
            delay = 0
            if self.theta_space_est is not None:
                delay = int(self.theta_space_est.get("action_delay_steps", 0))
            if summary.get("success_final_0.05", 0.0) >= 0.5 or delay == 0:
                self.space_calibrated = True
                self.space_stale = False
                self._sync_shared_space()
        art = self.artifacts.save_json(label, summary)
        return {"episodes": episodes, "summary": summary, "artifact": art}

    def op_execute_episode(self, episodes: int = 10) -> Dict[str, Any]:
        ep_list = self._episodes(2000, episodes)
        summary, _ = self._eval_active(ep_list, 2000)
        summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}
        art = self.artifacts.save_json("execute", summary)
        return {"episodes": episodes, "summary": summary, "artifact": art}

    def op_rollout_diagnostics(self) -> Dict[str, Any]:
        ep = self.verify_episodes(1)[0]
        diag = _fail_phase_trajectory(
            self.active_policy, self.space, self.group, ep,
            realistic=self.realistic_obs,
            obs_bias=self.scenario_obs_bias,
            obs_noise_std=self.scenario_obs_noise_std,
            seed=self._verify_seed,
            encoder_offset_correction=self.encoder_offset_correction,
            object_spec=self.object_spec,
            robot_mount=self.robot_mount,
            robot_profile=self.robot_profile,
            mount_adaptation=self.mount_adaptation,
        )
        art = self.artifacts.save_json("diagnostics", diag)
        diag["artifact"] = art
        self.last_diagnostics = dict(diag)
        return diag

    def op_propose_edit_candidates(self, num_candidates: int = 3,
                                   failure_phase: Optional[str] = None) -> Dict[str, Any]:
        """Generate canonical, legal edit candidates targeted by failure phase/feasibility."""
        n = int(num_candidates)
        if n < 1 or n > 6:
            raise ValueError("num_candidates must be in [1, 6]")
        phase = failure_phase or (self.last_diagnostics or {}).get("failure_phase") or "unknown"
        hints = self._decision_hints()
        feasibility = hints.get("patch_feasibility", "unknown")
        arm_gain = lambda g: [
            {"op": "output_row_gain", "action_index": j, "gain": float(g)}
            for j in range(7)
        ]
        pool = []
        mount_name = getattr(self.robot_mount, "name", "horizontal_table")
        if mount_name != "horizontal_table":
            # Mount/orientation mismatch changes obs-dependent control; try internal
            # hidden-layer gain directions before policy output recipes.
            pool.extend([
                {"ops": [{"op": "hidden_layer_gain", "layer_index": 3, "gain": 1.06}],
                 "hypothesis": "mount mismatch: scale penultimate hidden layer up 6%"},
                {"ops": [{"op": "hidden_layer_gain", "layer_index": 3, "gain": 0.94}],
                 "hypothesis": "mount mismatch: scale penultimate hidden layer down 6%"},
                {"ops": [{"op": "hidden_layer_gain", "layer_index": 2, "gain": 1.05},
                         {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.05}],
                 "hypothesis": "mount mismatch: internal layer gain + slight closing bias"},
            ])
        if feasibility == "contact_limited":
            theta = self.theta_group_est or {}
            nominal = DEFAULT_NOMINAL_GROUP_FEATURES
            def _f(key, default):
                v = theta.get(key, default)
                try:
                    return float(default if v is None else v)
                except (TypeError, ValueError):
                    return float(default)
            mass_ratio = _f("mass_kg", nominal["mass_kg"]) / nominal["mass_kg"]
            stiff_rel = _f("stiffness_N_per_m", nominal["stiffness_N_per_m"]) / nominal["stiffness_N_per_m"]
            slip = _f("slip_ratio", 0.0)
            if stiff_rel < 0.4:
                # compliant/soft contact: try both softer and firmer hold; softer often
                # avoids popping the box out while firmer helps carry it.
                pool.extend([
                    {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 0.78},
                             {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.12}],
                     "hypothesis": "compliant: softer gripper hold avoids popping the soft box"},
                    {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 0.88},
                             {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.08}],
                     "hypothesis": "compliant: moderately softer hold with earlier release"},
                    {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.22},
                             {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.08}],
                     "hypothesis": "compliant: firmer squeeze for soft contact"},
                ])
            if mass_ratio > 2.5 or slip > 0.45:
                pool.extend([
                    {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.45},
                             {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.15}],
                     "hypothesis": "heavy/slip: stronger gripper squeeze gain and closing bias"},
                    {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.7},
                             {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.2}],
                     "hypothesis": "heavy/slip: aggressive squeeze near gripper action limit"},
                    {"ops": arm_gain(1.08) + [{"op": "output_row_gain", "action_index": 7, "gain": 1.35}],
                     "hypothesis": "heavy/slip: modest arm gain plus stronger grip"},
                ])
            pool.extend([
                {"ops": arm_gain(1.06) + [{"op": "output_row_gain", "action_index": 7, "gain": 1.03}],
                 "hypothesis": "contact-limited: modest arm profile + mild gripper gain"},
                {"ops": arm_gain(0.94) + [{"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.12}],
                 "hypothesis": "contact-limited: slower arm motion with earlier release bias"},
            ])
        elif phase in ("grasp_or_contact_failed", "lift_failed"):
            pool = [
                {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.25}],
                 "hypothesis": "lift/contact failure: increase gripper squeeze gain"},
                {"ops": [{"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.15}],
                 "hypothesis": "lift/contact failure: close gripper earlier/more"},
                {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.15},
                         {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.1}],
                 "hypothesis": "lift/contact failure: combined gripper gain+bias"},
                {"ops": arm_gain(1.08),
                 "hypothesis": "lift/contact failure: modest arm action gain"},
            ]
        elif phase in ("place_failed", "move_or_place_inaccurate", "grasp_or_contact_failed"):
            pool = [
                {"ops": arm_gain(1.08),
                 "hypothesis": "placement error: modest all-arm action gain"},
                {"ops": arm_gain(1.12),
                 "hypothesis": "placement error: stronger all-arm action gain"},
                {"ops": [{"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.1}],
                 "hypothesis": "placement error: slightly earlier/weaker gripper close"},
                {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.15},
                         {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.08}],
                 "hypothesis": "placement error: firmer grasp during transport"},
            ]
        else:
            pool = [
                {"ops": arm_gain(1.08), "hypothesis": "generic: modest all-arm action gain"},
                {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.2}],
                 "hypothesis": "generic: increase gripper squeeze gain"},
                {"ops": [{"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.12}],
                 "hypothesis": "generic: earlier gripper close"},
                {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.1},
                         {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.1}],
                 "hypothesis": "generic: softer gripper squeeze"},
            ]
        pool.extend([
            {"ops": [{"op": "output_row_gain", "action_index": j, "gain": 1.08}
                     for j in (0, 1, 2, 3)] +
                    [{"op": "output_row_gain", "action_index": j, "gain": 0.96}
                     for j in (4, 5, 6)] +
                    [{"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.06}],
             "hypothesis": "joint profile: stronger shoulder/elbow gain + softer wrist + firmer close"},
            {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.15},
                     {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.16}],
             "hypothesis": "gripper recipe: earlier/more forceful close"},
            {"ops": [{"op": "hidden_layer_gain", "layer_index": 3, "gain": 0.95}],
             "hypothesis": "internal layer gain 0.95 to modulate obs-dependent response"},
            {"ops": [{"op": "hidden_layer_gain", "layer_index": 3, "gain": 1.05}],
             "hypothesis": "internal layer gain 1.05 to modulate obs-dependent response"},
        ])
        # filter out candidates already in trial ledger and deduplicate signatures
        out = []
        seen = set()
        for cand in pool:
            try:
                sig = self.edit_signature({"ops": cand["ops"]})
            except Exception:
                continue
            if sig in seen or self.find_duplicate_trial(sig) is not None:
                continue
            seen.add(sig)
            item = {
                "ops": cand["ops"],
                "hypothesis": cand["hypothesis"],
                "edit_signature": sig,
                "fallback_rounds_remaining": int(self.budget.remaining("max_fallback_rounds")),
            }
            out.append(item)
            if len(out) >= n:
                break
        return {
            "failure_phase": phase,
            "patch_feasibility": feasibility,
            "feasibility_reasons": hints.get("patch_feasibility_reasons", []),
            "candidates": out,
            "note": ("contact-limited: try at most 1-2 candidate batches then finalize limited"
                     if feasibility == "contact_limited" else
                     "pass these candidates to verify_candidates_batch or try_edit_and_verify"),
        }

    def op_apply_edit_spec(self, edit_spec: Dict[str, Any]) -> Dict[str, Any]:
        spec = self._decode_edit_spec(edit_spec)
        ops = self._extract_edit_ops(spec)
        hypothesis = (spec or {}).get("hypothesis", "")
        new_policy, applied = self._apply_ops_to_policy(self.active_policy, ops)
        self._policy_stack.append((copy.deepcopy(self.active_policy),
                                   self.active_policy_source,
                                   self.active_obs_bias.copy()))
        self.active_policy = new_policy
        self.active_policy_source = "fallback_edit"
        rec = {"hypothesis": hypothesis, "ops": applied, "round": len(self.edit_history) + 1}
        self.edit_history.append(rec)
        art = self.artifacts.save_json("fallback_edit", rec)
        return {"applied_ops": len(applied), "hypothesis": hypothesis,
                "edits": applied, "artifact": art,
                "fallback_rounds_remaining": int(self.budget.remaining("max_fallback_rounds"))}

    def op_try_edit_and_verify(self, edit_spec: Dict[str, Any], hypothesis: str = "",
                               episodes: Optional[int] = None) -> Dict[str, Any]:
        """Composite transaction with two-stage validation.

        Apply one candidate edit on a copy, evaluate on search verify episodes, and if it
        improves over the current best, confirm on an independent confirmation episode split.
        Commit only if both improve; otherwise ensure the best snapshot is active. Duplicate
        edit signatures are rejected from the ledger without mutating state or spending budget.
        """
        spec = self._decode_edit_spec(edit_spec)
        if hypothesis:
            spec = {**spec, "hypothesis": hypothesis}
        sig = self.edit_signature(spec)
        dup = self.find_duplicate_trial(sig)
        if dup is not None:
            stop_reason, stop_hint = self._stop_recommendation()
            return {
                "duplicate": True,
                "trial_id": dup.get("trial_id"),
                "edit_signature": sig,
                "previous_trial": dup,
                "applied_ops": 0,
                "before_best_rate": dup.get("before_best_rate"),
                "verify_rate": dup.get("verify_rate"),
                "verify_reward": dup.get("verify_reward"),
                "search_rate": dup.get("search_rate", dup.get("verify_rate")),
                "confirm_rate": dup.get("confirm_rate"),
                "improved": dup.get("improved", False),
                "kept": dup.get("kept", False),
                "restored": dup.get("restored", False),
                "best_verify_rate": None if self.best_verify_rate < 0 else float(self.best_verify_rate),
                "best_policy_source": self.best_policy_source,
                "no_improve_streak": int(self._opt_no_improve_streak),
                "fallback_rounds_remaining": int(self.budget.remaining("max_fallback_rounds")),
                "stop_recommended": stop_reason is not None,
                "stop_reason": stop_reason,
                "stop_hint": stop_hint,
                "message": "duplicate edit already tried; no policy change or budget spent",
            }
        actual_episodes = max(int(episodes or self._verify_n), int(self._verify_n))
        confirm_n = max(int(self._confirm_n), actual_episodes)
        before_rate = float(self.best_verify_rate)
        before_reward = float(self.best_verify_reward)
        ops = self._extract_edit_ops(spec)
        base_policy_for_edit = self._candidate_base_policy()
        new_policy, applied = self._apply_ops_to_policy(base_policy_for_edit, ops)
        # evaluate candidate on the search verify episodes (no mutation yet)
        ep_list = self.verify_episodes(actual_episodes)
        search_s, _ = self._eval_policy(new_policy, ep_list, self._verify_seed)
        search_summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in search_s.items()}
        search_rate = float(search_summary.get("success_final_0.05", 0.0))
        search_reward = float(search_summary.get("mean_reward", 0.0))
        # Strict success-rate improvement; do not commit reward-only ties (e.g. 0->0)
        search_improved = search_rate > before_rate + 1e-9
        confirmed = False
        confirm_rate = None
        confirm_reward = None
        confirm_summary = None
        confirm_status = "skipped_not_improved"
        confirm_episodes_used = 0
        if search_improved:
            base_c = self._get_best_confirm_baseline(confirm_n)
            if base_c is None:
                confirm_status = "budget_exhausted"
            else:
                base_confirm_rate, base_confirm_reward = base_c
                cand_c = self._eval_candidate_confirm(new_policy, confirm_n)
                if cand_c is None:
                    confirm_status = "budget_exhausted"
                else:
                    confirm_rate, confirm_reward, confirm_summary = cand_c
                    confirm_episodes_used = confirm_n
                    confirmed = confirm_rate > base_confirm_rate + 1e-9
                    confirm_status = "confirmed" if confirmed else "not_confirmed"
        improved = bool(search_improved and confirmed)
        restored = False
        if improved:
            self._policy_stack.append((copy.deepcopy(self.active_policy),
                                       self.active_policy_source,
                                       self.active_obs_bias.copy()))
            self.active_policy = new_policy
            self.active_policy_source = "fallback_edit"
            rec = {"hypothesis": spec.get("hypothesis", ""), "ops": applied,
                   "round": len(self.edit_history) + 1, "validation": "search+confirm"}
            self.edit_history.append(rec)
            self.artifacts.save_json("fallback_edit", rec)
            self.verify_history.append({
                "source": self.active_policy_source,
                "success_rate": round(search_rate, 4),
                "confirm_rate": round(confirm_rate, 4) if confirm_rate is not None else None,
                "episodes": int(actual_episodes),
                "confirm_episodes": int(confirm_episodes_used),
                "fallback_rounds_used": int(self.budget.used.get("max_fallback_rounds", 0)),
                "obs_corrections": int(self.obs_correction_count),
                "edits_recorded": len(self.edit_history),
            })
            self.best_verify_rate = search_rate
            self.best_verify_reward = search_reward
            self.best_policy = copy.deepcopy(self.active_policy)
            self.best_policy_obs_bias = self.active_obs_bias.copy()
            self.best_policy_source = self.active_policy_source
            self.best_mount_adaptation = copy.deepcopy(self.mount_adaptation)
            self.best_confirm_rate = confirm_rate
            self.best_confirm_reward = confirm_reward
            self._opt_no_improve_streak = 0
            kept = True
        else:
            kept = False
            self._opt_no_improve_streak += 1
            if self.best_policy is not None:
                self.op_restore_best_policy()
                restored = True
        stop_reason, stop_hint = self._stop_recommendation()
        if confirm_status == "budget_exhausted":
            stop_reason = "confirm_verify_budget_exhausted"
            stop_hint = "confirmation episode budget exhausted; call finalize_policy"
        entry = {
            "trial_id": f"t{len(self.trial_history) + 1}",
            "hypothesis": spec.get("hypothesis", ""),
            "edit_signature": sig,
            "ops": ops,
            "before_best_rate": None if before_rate < 0 else round(before_rate, 4),
            "verify_rate": round(search_rate, 4),
            "verify_reward": round(search_reward, 3),
            "search_rate": round(search_rate, 4),
            "search_reward": round(search_reward, 3),
            "search_improved": bool(search_improved),
            "confirm_rate": None if confirm_rate is None else round(confirm_rate, 4),
            "confirm_reward": None if confirm_reward is None else round(confirm_reward, 3),
            "confirm_status": confirm_status,
            "episodes": actual_episodes,
            "confirm_episodes": int(confirm_episodes_used),
            "improved": bool(improved),
            "kept": bool(kept),
            "restored": bool(restored),
            "best_after": None if self.best_verify_rate < 0 else round(float(self.best_verify_rate), 4),
            "no_improve_streak": int(self._opt_no_improve_streak),
            "fallback_rounds_used": int(self.budget.used.get("max_fallback_rounds", 0)),
            "stop_recommended": stop_reason is not None,
            "stop_reason": stop_reason,
            "stop_hint": stop_hint,
        }
        self.trial_history.append(entry)
        art = self.artifacts.save_json("trial_result", entry)
        return {
            "duplicate": False,
            "trial_id": entry["trial_id"],
            "edit_signature": sig,
            "applied_ops": len(applied),
            "edits": applied,
            "verify_summary": search_summary,
            "verify_rate": round(search_rate, 4),
            "verify_reward": round(search_reward, 3),
            "search_rate": round(search_rate, 4),
            "search_improved": bool(search_improved),
            "confirm_rate": None if confirm_rate is None else round(confirm_rate, 4),
            "confirm_reward": None if confirm_reward is None else round(confirm_reward, 3),
            "confirm_status": confirm_status,
            "confirm_summary": confirm_summary,
            "before_best_rate": entry["before_best_rate"],
            "improved": bool(improved),
            "kept": bool(kept),
            "restored": bool(restored),
            "episodes": actual_episodes,
            "confirm_episodes": int(confirm_episodes_used),
            "best_verify_rate": None if self.best_verify_rate < 0 else round(float(self.best_verify_rate), 4),
            "best_policy_source": self.best_policy_source,
            "no_improve_streak": int(self._opt_no_improve_streak),
            "fallback_rounds_remaining": int(self.budget.remaining("max_fallback_rounds")),
            "stop_recommended": stop_reason is not None,
            "stop_reason": stop_reason,
            "stop_hint": stop_hint,
            "artifact": art,
        }

    def op_verify_candidates_batch(self, candidates: List[Dict[str, Any]],
                                   episodes: Optional[int] = None,
                                   commit_best: bool = False) -> Dict[str, Any]:
        """Evaluate multiple edit candidates on paired search episodes; optionally confirm
        and commit the improved best on an independent confirmation split.
        """
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("candidates must be a non-empty list")
        actual_episodes = max(int(episodes or self._verify_n), int(self._verify_n))
        confirm_n = max(int(self._confirm_n), actual_episodes)
        ep_list = self.verify_episodes(actual_episodes)
        before_rate = float(self.best_verify_rate)
        before_reward = float(self.best_verify_reward)
        results: List[Dict[str, Any]] = []
        policies: List[Optional[PolicyMLP]] = []
        for i, cand in enumerate(candidates):
            try:
                if not isinstance(cand, dict):
                    raise ValueError("candidate must be an object")
                if "edit_spec" in cand:
                    spec = self._decode_edit_spec(cand["edit_spec"])
                    hyp = cand.get("hypothesis") or (spec.get("hypothesis", "") if isinstance(spec, dict) else "")
                else:
                    spec = self._decode_edit_spec(cand)
                    hyp = spec.get("hypothesis", "")
                ops = self._extract_edit_ops(spec)
                sig = self.edit_signature(spec)
                base_policy_for_edit = self._candidate_base_policy()
                new_policy, applied = self._apply_ops_to_policy(base_policy_for_edit, ops)
                summary, _ = self._eval_policy(new_policy, ep_list, self._verify_seed)
                rate = float(summary.get("success_final_0.05", 0.0))
                reward = float(summary.get("mean_reward", 0.0))
                results.append({
                    "index": i, "ok": True, "edit_signature": sig, "hypothesis": hyp,
                    "ops": ops, "applied_ops": len(applied),
                    "verify_rate": round(rate, 4), "verify_reward": round(reward, 3),
                })
                policies.append(new_policy)
            except Exception as e:  # invalid candidate should not abort the batch
                results.append({"index": i, "ok": False, "error": f"{type(e).__name__}: {e}"})
                policies.append(None)
        valid_idx = [r["index"] for r in results if r.get("ok")]
        if not valid_idx:
            raise ValueError("no valid candidates in batch")
        ranked = sorted(valid_idx, key=lambda i: (-results[i]["verify_rate"], -results[i]["verify_reward"]))
        best_idx = ranked[0]
        best = results[best_idx]
        search_improved = best["verify_rate"] > before_rate + 1e-9
        confirmed = False
        confirm_rate = None
        confirm_reward = None
        confirm_status = "not_requested"
        confirm_episodes_used = 0
        if commit_best and search_improved:
            base_c = self._get_best_confirm_baseline(confirm_n)
            if base_c is None:
                confirm_status = "budget_exhausted"
            else:
                base_confirm_rate, base_confirm_reward = base_c
                cand_c = self._eval_candidate_confirm(policies[best_idx], confirm_n)
                if cand_c is None:
                    confirm_status = "budget_exhausted"
                else:
                    confirm_rate, confirm_reward, _ = cand_c
                    confirm_episodes_used = confirm_n
                    confirmed = confirm_rate > base_confirm_rate + 1e-9
                    confirm_status = "confirmed" if confirmed else "not_confirmed"
            best["confirm_rate"] = round(confirm_rate, 4) if confirm_rate is not None else None
            best["confirm_reward"] = round(confirm_reward, 3) if confirm_reward is not None else None
            best["confirm_status"] = confirm_status
        committed = bool(commit_best and search_improved and confirmed)
        if committed:
            self._policy_stack.append((copy.deepcopy(self.active_policy),
                                       self.active_policy_source, self.active_obs_bias.copy()))
            self.active_policy = policies[best_idx]
            self.active_policy_source = "batch_selected_edit"
            rec = {"hypothesis": best["hypothesis"], "ops": best["ops"],
                   "round": len(self.edit_history) + 1, "source": "verify_candidates_batch",
                   "validation": "search+confirm"}
            self.edit_history.append(rec)
            self.verify_history.append({
                "source": self.active_policy_source,
                "success_rate": best["verify_rate"],
                "confirm_rate": round(confirm_rate, 4) if confirm_rate is not None else None,
                "episodes": int(actual_episodes),
                "confirm_episodes": int(confirm_episodes_used),
                "fallback_rounds_used": int(self.budget.used.get("max_fallback_rounds", 0)),
                "obs_corrections": int(self.obs_correction_count),
                "edits_recorded": len(self.edit_history),
            })
            self.best_verify_rate = float(best["verify_rate"])
            self.best_verify_reward = float(best["verify_reward"])
            self.best_policy = copy.deepcopy(self.active_policy)
            self.best_policy_obs_bias = self.active_obs_bias.copy()
            self.best_policy_source = self.active_policy_source
            self.best_mount_adaptation = copy.deepcopy(self.mount_adaptation)
            self.best_confirm_rate = confirm_rate
            self.best_confirm_reward = confirm_reward
            self._opt_no_improve_streak = 0
        elif commit_best:
            self._opt_no_improve_streak += 1
        for r in results:
            if not r.get("ok"):
                continue
            self.trial_history.append({
                "trial_id": f"t{len(self.trial_history) + 1}",
                "hypothesis": r["hypothesis"],
                "edit_signature": r["edit_signature"],
                "ops": r["ops"],
                "before_best_rate": None if before_rate < 0 else round(before_rate, 4),
                "verify_rate": r["verify_rate"],
                "verify_reward": r["verify_reward"],
                "search_rate": r["verify_rate"],
                "confirm_rate": r.get("confirm_rate"),
                "confirm_status": r.get("confirm_status", "not_requested"),
                "improved": bool(r["index"] == best_idx and committed),
                "kept": bool(committed and r["index"] == best_idx),
                "restored": False,
                "episodes": actual_episodes,
                "confirm_episodes": int(confirm_episodes_used if r["index"] == best_idx else 0),
                "best_after": None if self.best_verify_rate < 0 else round(float(self.best_verify_rate), 4),
                "no_improve_streak": int(self._opt_no_improve_streak),
                "fallback_rounds_used": int(self.budget.used.get("max_fallback_rounds", 0)),
                "batch": True,
            })
        stop_reason, stop_hint = self._stop_recommendation()
        if confirm_status == "budget_exhausted":
            stop_reason = "confirm_verify_budget_exhausted"
            stop_hint = "confirmation episode budget exhausted; call finalize_policy"
        out = {
            "episodes": actual_episodes,
            "confirm_episodes": int(confirm_episodes_used),
            "num_candidates": len(candidates),
            "candidates": results,
            "ranked_indices": ranked,
            "best_index": best_idx,
            "best_verify_rate": best["verify_rate"],
            "best_verify_reward": best["verify_reward"],
            "previous_best_rate": None if before_rate < 0 else round(before_rate, 4),
            "search_improved_over_best": bool(search_improved),
            "confirm_rate": None if confirm_rate is None else round(confirm_rate, 4),
            "confirm_reward": None if confirm_reward is None else round(confirm_reward, 3),
            "confirm_status": confirm_status,
            "improved_over_best": bool(committed),
            "committed": bool(committed),
            "committed_index": best_idx if committed else None,
            "active_policy_source": self.active_policy_source,
            "best_policy_source": self.best_policy_source,
            "best_verify_rate_after": None if self.best_verify_rate < 0 else round(float(self.best_verify_rate), 4),
            "no_improve_streak": int(self._opt_no_improve_streak),
            "stop_recommended": stop_reason is not None,
            "stop_reason": stop_reason,
            "stop_hint": stop_hint,
        }
        art = self.artifacts.save_json("batch_verify", out)
        out["artifact"] = art
        return out

    def mount_adapted_policy_path(self, mount_name: Optional[str] = None) -> Path:
        mount = mount_name or getattr(self.robot_mount, "name", "horizontal_table")
        return Path("logs/exported_policy") / f"mount_{mount}" / "policy.pt"

    def op_load_mount_adapted_policy(self, mount_name: Optional[str] = None,
                                     policy_path: Optional[str] = None) -> Dict[str, Any]:
        mount = mount_name or getattr(self.robot_mount, "name", "horizontal_table")
        path = Path(policy_path) if policy_path else self.mount_adapted_policy_path(mount)
        if not path.exists():
            raise KeyError(
                f"no mount-adapted policy found for mount '{mount}' at {path}"
            )
        policy = load_policy(path)
        # Policy was fine-tuned for this mount with nominal privileged obs; apply the
        # current observation-bias correction so it works with deployable perception.
        self._apply_obs_bias_diff(policy, np.zeros(3), self.obs_bias_total)
        self._policy_stack.append((copy.deepcopy(self.active_policy),
                                   self.active_policy_source,
                                   self.active_obs_bias.copy()))
        self.active_policy = policy
        self.active_obs_bias = self.obs_bias_total.copy()
        self.active_policy_source = f"mount_adapted:{mount}"
        self.active_entry_id = None
        self.best_confirm_rate = None
        self.best_confirm_reward = None
        return {
            "mount": mount,
            "path": str(path),
            "active_policy_source": self.active_policy_source,
            "observation_bias_applied": [round(float(x), 5) for x in self.active_obs_bias],
            "note": "verify with short_verify; restore_best_policy recovers previous best if worse",
        }

    def op_set_mount_adaptation(self, mode: str = "none", gravity_gain: float = 1.0,
                                base_frame_obs: Optional[bool] = None,
                                action_jacobian: Optional[bool] = None) -> Dict[str, Any]:
        """Configure deployment-time mounting compensation/adaptation layer."""
        mode = str(mode or "none").lower()
        g = float(gravity_gain)
        presets = {
            "none": {},
            "base_frame": {"base_frame_obs": True},
            "gravity": {"gravity_gain": g},
            "base_frame_gravity": {"base_frame_obs": True, "gravity_gain": g},
            "jacobian_action": {"action_jacobian": True},
            "full": {"base_frame_obs": True, "gravity_gain": g, "action_jacobian": True},
        }
        if mode == "custom":
            cfg = {}
            if base_frame_obs is not None:
                cfg["base_frame_obs"] = bool(base_frame_obs)
            if action_jacobian is not None:
                cfg["action_jacobian"] = bool(action_jacobian)
            if g != 0.0:
                cfg["gravity_gain"] = g
        elif mode in presets:
            cfg = dict(presets[mode])
        else:
            raise ValueError(f"unknown mount adaptation mode '{mode}'; choose from {sorted(list(presets)+['custom'])}")
        self.mount_adaptation = cfg
        return {
            "mode": mode,
            "config": dict(cfg),
            "robot_mount": getattr(self.robot_mount, "name", "horizontal_table"),
            "note": "adaptation config changed; verify with short_verify before committing/finalizing",
        }

    def op_finalize_policy(self, status: str = "success", summary: str = "",
                           group_id: Optional[str] = None, patch_kind: str = "group",
                           trials: int = 0, successes: int = 0, notes: str = "",
                           add_to_library: bool = True) -> Dict[str, Any]:
        """Idempotent finalization: restore best policy, add library entry, finish."""
        if self._finalize_result is not None:
            return {**self._finalize_result, "idempotent_replay": True}
        restored = False
        if self.best_policy is not None:
            self.op_restore_best_policy()
            restored = True
        entry_id = None
        if add_to_library and group_id:
            n = int(trials) if int(trials) > 0 else int(self._verify_n)
            k = int(successes)
            if k <= 0 and self.best_verify_rate >= 0:
                k = int(round(float(self.best_verify_rate) * n))
            add = self.op_library_add(group_id=group_id, patch_kind=patch_kind,
                                      trials=n, successes=k, notes=notes)
            entry_id = add["entry_id"]
        final_summary = summary
        if not final_summary:
            final_summary = (
                f"finalized with best_verify_rate="
                f"{None if self.best_verify_rate < 0 else round(float(self.best_verify_rate), 3)}"
                + (f", library_entry={entry_id}" if entry_id else "")
            )
        warn = None
        if status == "success" and (self.best_verify_rate < 0.5):
            warn = f"best_verify_rate={None if self.best_verify_rate < 0 else round(float(self.best_verify_rate), 3)} < 0.5"
        finish_data = self.op_finish(status=status, summary=final_summary)
        result = {
            "idempotent_replay": False,
            "restored_best": bool(restored),
            "best_verify_rate": None if self.best_verify_rate < 0 else round(float(self.best_verify_rate), 4),
            "best_policy_source": self.best_policy_source,
            "active_policy_source": self.active_policy_source,
            "entry_id": entry_id,
            "status": status,
            "below_0.5_warning": warn,
            "finish": finish_data,
            "artifact": finish_data.get("artifact"),
        }
        self._finalize_result = dict(result)
        return result

    def op_restore_best_policy(self) -> Dict[str, Any]:
        if self.best_policy is None:
            raise RuntimeError("no verified policy snapshot yet")
        self.active_policy = copy.deepcopy(self.best_policy)
        # Bring the restored policy to the current observation-bias correction level.
        self._apply_obs_bias_diff(self.active_policy, self.best_policy_obs_bias, self.obs_bias_total)
        self.active_obs_bias = self.obs_bias_total.copy()
        self.active_policy_source = f"best_verify_policy({self.best_policy_source})"
        if self.best_mount_adaptation is not None:
            self.mount_adaptation = copy.deepcopy(self.best_mount_adaptation)
        return {
            "best_verify_rate": float(self.best_verify_rate),
            "best_policy_source": self.best_policy_source,
            "restored": True,
        }

    def op_rollback(self) -> Dict[str, Any]:
        if not self._policy_stack:
            raise RuntimeError("no previous policy to roll back to")
        prev = self._policy_stack.pop()
        if isinstance(prev, tuple) and len(prev) == 3:
            self.active_policy, self.active_policy_source, obs_bias = prev
            self.active_obs_bias = np.asarray(obs_bias, dtype=np.float64).copy()
        else:
            self.active_policy = prev
            self.active_policy_source = "rollback"
        return {"rolled_back": True, "stack_depth": len(self._policy_stack)}

    def op_finish(self, status: str = "done", summary: str = "") -> Dict[str, Any]:
        self.finished = True
        self.finish_payload = {"status": status, "summary": summary}
        art = self.artifacts.save_json("finish", self.finish_payload)
        return {"acknowledged": True, "status": status, "artifact": art,
                "note": "official task outcome is evaluated externally"}

    # ------------------------------------------------------------- describe
    def _decision_hints(self) -> Dict[str, Any]:
        """Computed phase / recommended next tools / gaps / stop hint for Agent composition."""
        blocked: Dict[str, str] = {}
        recommended: List[str] = []
        if self.finished:
            phase = "finished"
        elif not self.space_calibrated:
            if self.theta_space_est is None or "space" not in self.traces or self.space_stale:
                phase = "space_calibration"
                recommended = ["prepare_space_patch"]
            elif self.active_policy_source != "space_patch":
                phase = "space_patch_compile"
                recommended = ["prepare_space_patch"]
            elif self.realistic_obs and not self.observation_calibrated:
                phase = "observation_calibration"
                recommended = ["perceive_scene", "calibrate_observation"]
            else:
                phase = "space_verification"
                recommended = ["short_verify"]
        elif self.realistic_obs and not self.observation_calibrated:
            phase = "observation_calibration"
            recommended = ["perceive_scene", "calibrate_observation"]
        elif self.perception_result is None:
            phase = "perception"
            recommended = ["perceive_scene"]
        elif self.theta_group_est is None:
            phase = "group_calibration"
            traces = set(self.traces.keys())
            if not {"grasp_lift", "press", "push"}.issubset(traces):
                recommended = ["run_group_probe_bundle"]
            else:
                recommended = ["estimate_group"]
        elif self.best_verify_rate < 0:
            phase = "baseline_verification"
            recommended = ["short_verify"]
        elif self.best_verify_rate >= 0.95:
            phase = "ready_to_finalize"
            recommended = ["finalize_policy"]
        elif int(self.budget.remaining("max_fallback_rounds")) <= 0:
            phase = "finalize"
            recommended = ["finalize_policy"]
        elif self._opt_no_improve_streak >= 3:
            phase = "optimization_plateau"
            recommended = ["finalize_policy"]
        elif self.verify_history:
            phase = "optimization_or_verification"
            recommended = ["rollout_diagnostics", "try_edit_and_verify", "finalize_policy"]
        else:
            phase = "group_patch"
            recommended = ["compile_patch", "short_verify"]
        mount_name = getattr(self.robot_mount, "name", "horizontal_table")
        adapted_available = self.mount_adapted_policy_path(mount_name).exists()
        if (mount_name != "horizontal_table" and adapted_available
                and not str(self.active_policy_source).startswith("mount_adapted:")
                and (self.best_verify_rate < 0.5 or self.best_verify_rate < 0)):
            recommended = ["load_mount_adapted_policy"] + [r for r in recommended if r != "load_mount_adapted_policy"]
        if self.theta_space_est is None:
            blocked["compile_patch(space)"] = "theta_space not estimated; call prepare_space_patch"
        if self.theta_group_est is None:
            blocked["compile_patch(group)"] = "theta_group not estimated; run run_group_probe_bundle"
            blocked["reuse_or_calibrate_group"] = "theta_group not estimated; run probes first"
        if self.realistic_obs and not self.observation_calibrated:
            blocked["finalize_policy"] = "observation not calibrated yet"
        if int(self.budget.remaining("max_fallback_rounds")) <= 0:
            blocked["apply_edit_spec"] = "fallback round budget exhausted"
            blocked["try_edit_and_verify"] = "fallback round budget exhausted"
        stop_reason, stop_hint = self._stop_recommendation()
        max_fb = int(self.budget.limits.get("max_fallback_rounds", 10))
        contact_limit = 2 if max_fb <= 10 else min(4, max(2, max_fb // 5))
        feasibility = "unknown"
        feas_reasons: List[str] = []
        if self.theta_group_est is not None:
            theta = self.theta_group_est
            nominal = DEFAULT_NOMINAL_GROUP_FEATURES
            def _num(key, default):
                v = theta.get(key, default)
                try:
                    return float(default if v is None else v)
                except (TypeError, ValueError):
                    return float(default)
            mr = _num("mass_kg", nominal["mass_kg"]) / nominal["mass_kg"]
            sr = _num("stiffness_N_per_m", nominal["stiffness_N_per_m"]) / nominal["stiffness_N_per_m"]
            slip = _num("slip_ratio", 0.0)
            if mr > 3.0:
                feas_reasons.append(f"mass_ratio={mr:.2f} (>3)")
            if sr < 0.4:
                feas_reasons.append(f"stiffness_rel={sr:.2f} (<0.4)")
            if slip > 0.45:
                feas_reasons.append(f"slip_ratio={slip:.2f} (>0.45)")
            feasibility = "contact_limited" if feas_reasons else "normal"
        return {
            "phase": phase,
            "recommended_next": recommended,
            "blocked": blocked,
            "stop_hint": stop_hint,
            "stop_reason": stop_reason,
            "patch_feasibility": feasibility,
            "patch_feasibility_reasons": feas_reasons,
            "plateau_rounds": int(self._plateau_rounds),
            "contact_limited_batch_limit": int(contact_limit),
            "robot_mount": getattr(self.robot_mount, "name", "horizontal_table"),
            "robot_profile": self.robot_profile.name,
        }

    def describe_state(self) -> Dict[str, Any]:
        group_entries = [
            {
                "entry_id": e["entry_id"],
                "group_id": e["group_id"],
                "valid": bool(e.get("valid", True)),
                "success_stats": e.get("success_stats", {}),
            }
            for e in self.library.find_candidates(self.space_id, patch_kind="group")
        ]
        hints = self._decision_hints()
        return {
            "task": getattr(self.scenario, "instruction", "pick and place the object"),
            "space_id": self.space_id,
            "space_calibrated": bool(self.space_calibrated),
            "space_stale": bool(self.space_stale),
            "realistic_obs": bool(self.realistic_obs),
            "observation_calibrated": bool(self.observation_calibrated),
            "observation_belief_box_pos": None if self.belief_box_pos is None else [
                round(float(x), 5) for x in self.belief_box_pos
            ],
            "observation_correction_count": int(self.obs_correction_count),
            "robot_profile": self.robot_profile.name,
            "mount_adaptation": dict(self.mount_adaptation),
            "mount_adapted_policy_available": bool(self.mount_adapted_policy_path().exists()),
            "mount_adapted_policy_path": str(self.mount_adapted_policy_path()),
            "mount_adaptation_modes": ["none", "base_frame", "gravity", "base_frame_gravity", "jacobian_action", "full", "custom"],
            "observation_bias_total": [round(float(x), 5) for x in self.obs_bias_total],
            "active_observation_bias_applied": [round(float(x), 5) for x in self.active_obs_bias],
            "best_verify_confirmation_rate": None if self.best_confirm_rate is None else round(float(self.best_confirm_rate), 4),
            "confirmation_protocol": "composite commits require improvement on search + independent confirmation split",
            "search_verify_episodes": int(self._verify_n),
            "confirmation_episodes": int(self._confirm_n),
            "theta_space_estimate_available": self.theta_space_est is not None,
            "theta_space_summary": _summarize_space(self.theta_space_est) if self.theta_space_est else None,
            "theta_group_estimate_available": self.theta_group_est is not None,
            "theta_group_summary": _summarize_group(self.theta_group_est) if self.theta_group_est else None,
            "trace_kinds_available": sorted(self.traces.keys()),
            "perception": self.perception_result,
            "library_group_entries": group_entries,
            "active_policy_source": self.active_policy_source,
            "active_entry_id": self.active_entry_id,
            "last_verify": self.last_verify,
            "best_verify_rate": None if self.best_verify_rate < 0 else round(float(self.best_verify_rate), 4),
            "best_policy_source": self.best_policy_source,
            "verify_history": self.verify_history[-15:],
            "trial_history_last": self.trial_history[-10:],
            "optimization_no_improve_streak": int(self._opt_no_improve_streak),
            "budget": self.budget.snapshot(),
            "fallback_rounds_used": int(self.budget.used.get("max_fallback_rounds", 0)),
            **hints,
        }
