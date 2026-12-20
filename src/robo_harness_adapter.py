#!/usr/bin/env python
"""Unified Robo-Harness K1 EnvironmentAdapter for our MuJoCo PickCube task.

The adapter exposes only sensor observations (calibrated RGB-D + arm/gripper
state).  It does not expose object positions, target coordinates or reward.
Cartesian motion is executed through the same resolved-rate servo for every
robot profile; no robot-specific fine-tuning or prompt overrides are used.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from perturb import ShiftedEnv
from robot_envs.profiles import get_profile

ROOT = Path(__file__).resolve().parents[1]

OBJECTIVE = (
    "Pick up the green cube and move it so the green cube's center coincides with "
    "the red target cube's center. The red cube is a non-colliding 3D target marker; "
    "the green cube should overlap it in 3D. Keep holding the green cube at the "
    "target until the task is reported complete; do not release it."
)


class PickCubeHarnessAdapter:
    """Robo-Harness K1 adapter over ShiftedEnv (Panda or any registered profile)."""

    def __init__(
        self,
        robot_profile: Optional[str] = None,
        scenario: Any = None,
        seed: int = 0,
        max_steps: int = 150,
        width: int = 384,
        height: int = 384,
        instruction: Optional[str] = None,
        box_pos: Optional[np.ndarray] = None,
        target_pos: Optional[np.ndarray] = None,
        initial_state_id: int = 0,
        camera: Optional[Dict[str, float]] = None,
        use_wrist_camera: bool = False,
    ):
        if robot_profile is None:
            robot_profile = getattr(scenario, "robot_id", None) if scenario is not None else None
            robot_profile = robot_profile or "panda"
        self.profile = get_profile(robot_profile)
        self.scenario = scenario
        space = getattr(scenario, "space_shift", None) if scenario is not None else None
        group = getattr(scenario, "group_shift", None) if scenario is not None else None
        object_spec = getattr(scenario, "object_spec", None) if scenario is not None else None
        robot_mount = getattr(scenario, "robot_mount", None) if scenario is not None else None
        self.env = ShiftedEnv(
            space=space,
            group=group,
            object_spec=object_spec,
            robot_mount=robot_mount,
            robot_profile=self.profile,
        )
        self.base = self.env.base
        self.model = self.base.model
        self.data = self.base.data
        # Make the MuJoCo target marker clearly visible as an opaque red cube
        # (the original MJCF uses a nearly transparent 0.2 alpha visualization).
        # This is a single unified sensor presentation for every robot profile.
        try:
            target_body = int(self.model.body("mocap_target").id)
            for gid in range(self.model.ngeom):
                if int(self.model.geom_bodyid[gid]) == target_body:
                    self.model.geom_rgba[gid] = np.array([1.0, 0.0, 0.0, 1.0])
        except Exception:
            pass
        self.horizon = int(max_steps)
        self.frame = 0
        self.delta_axis = 0.03
        self.on_step = None
        self.last_feedback: Dict[str, Any] = {}
        self.instruction = instruction or OBJECTIVE
        self.seed = int(seed)
        self.initial_state_id = int(initial_state_id)
        self.box_pos = None if box_pos is None else np.asarray(box_pos, dtype=np.float64)
        self.target_pos = None if target_pos is None else np.asarray(target_pos, dtype=np.float64)
        self.width = int(width)
        self.height = int(height)
        self.use_wrist_camera = bool(use_wrist_camera)
        self._closed = False
        self._cached = None

        self.model_dof = self.model.nu
        # Gripper state helpers (profile-driven, no robot-specific constants).
        self._arm_qposadr = np.array(
            [self.model.jnt_qposadr[self.model.joint(j).id] for j in self.profile.arm_joints],
            dtype=int,
        )
        self._finger_jnt_ids = [self.model.joint(j).id for j in self.profile.finger_joints]
        self._finger_qposadr = np.array(
            [self.model.jnt_qposadr[j] for j in self._finger_jnt_ids], dtype=int
        )
        self._finger_slide = all(
            int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE)
            for j in self._finger_jnt_ids
        )
        ranges = np.array([self.model.jnt_range[j] for j in self._finger_jnt_ids])
        self._finger_ranges = ranges
        if self._finger_slide:
            self._grip_limits = [
                0.0,
                float(np.max(np.abs(ranges), axis=1).sum()),
            ]
        else:
            self._grip_limits = [0.0, 1.0]
        self._grip_cmd = 1.0  # normalized 0 closed .. 1 open

        # Camera: one fixed calibrated RGB-D view framing the workspace.
        bx = float(self.profile.canonical_box_x)
        tx, ty, tz = [float(v) for v in self.profile.canonical_target]
        lookat = np.array([0.5 * (bx + tx), 0.5 * ty, max(0.06, 0.40 * tz)])
        distance = float(np.clip(1.7 * max(bx, tx) + 0.25, 0.75, 1.45)) * 0.9
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._cam.lookat[:] = lookat
        self._cam.distance = distance
        self._cam.azimuth = -150.0
        self._cam.elevation = -35.0
        if camera:
            for k, v in camera.items():
                if k == "lookat":
                    self._cam.lookat[:] = np.asarray(v, dtype=float)
                elif hasattr(self._cam, k):
                    setattr(self._cam, k, float(v))
        self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        fovy = float(self.model.vis.global_.fovy)
        f = 0.5 * self.height / np.tan(np.deg2rad(fovy) / 2.0)
        self._K = np.array(
            [[f, 0.0, self.width / 2.0], [0.0, f, self.height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._last_cam_pose = None
        self._wrist_cam = mujoco.MjvCamera()
        self._wrist_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.reset(self.initial_state_id)

    # ----- environment / control helpers -----
    def _ctrl_for_grip(self, grip: float) -> float:
        grip = float(np.clip(grip, 0.0, 1.0))
        closed = float(self.profile.gripper_closed_ctrl)
        opened = float(self.profile.gripper_open_ctrl)
        return closed + grip * (opened - closed)

    def _grip_cmd_from_ctrl(self) -> float:
        ctrl = float(self.base.ctrl_cmd[7])
        closed = float(self.profile.gripper_closed_ctrl)
        opened = float(self.profile.gripper_open_ctrl)
        denom = opened - closed
        if abs(denom) < 1e-12:
            return 0.0
        return float(np.clip((ctrl - closed) / denom, 0.0, 1.0))

    def reset(self, initial_state_id: int = 0) -> Dict[str, Any]:
        if self.box_pos is not None and self.target_pos is not None:
            bp = np.asarray(self.box_pos, dtype=np.float64).copy()
            tp = np.asarray(self.target_pos, dtype=np.float64).copy()
        else:
            rng = np.random.default_rng(self.seed * 1000 + int(initial_state_id))
            from robot_envs.profiles import sample_episode_for_profile

            bp, tp = sample_episode_for_profile(rng, self.base.init_obj_pos, self.profile)
        self.env.reset(box_pos=bp, target_pos=tp)
        self.frame = 0
        self._cached = None
        self.last_feedback = {}
        self._grip_cmd = 1.0
        # Open gripper at start (Panda home is already open; generic too).
        self.base.ctrl_cmd[7] = self._ctrl_for_grip(1.0)
        mujoco.mj_forward(self.model, self.base.data)
        return self.observe()

    @staticmethod
    def _set_cam_eye_target(cam, eye, target):
        eye = np.asarray(eye, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        f = target - eye
        dist = float(np.linalg.norm(f))
        f = f / max(dist, 1e-9)
        cam.lookat[:] = target
        cam.distance = max(dist, 0.02)
        cam.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        cam.elevation = float(np.degrees(np.arcsin(np.clip(f[2], -1.0, 1.0))))

    def _render_one_camera(self, cam) -> Tuple[Dict[str, Any], np.ndarray]:
        d = self.base.data
        self._renderer.update_scene(d, camera=cam)
        rgb = self._renderer.render().copy()
        self._renderer.enable_depth_rendering()
        depth = self._renderer.render().copy()
        self._renderer.disable_depth_rendering()
        # MuJoCo stores the mono view at the midpoint of its stereo pair.
        cams = self._renderer._scene.camera
        if len(cams) >= 2:
            pos = 0.5 * (np.asarray(cams[0].pos, float) + np.asarray(cams[1].pos, float))
        else:
            pos = np.asarray(cams[0].pos, float)
        forward = np.asarray(cams[0].forward, float)
        up = np.asarray(cams[0].up, float)
        right = np.cross(forward, up)
        right /= max(np.linalg.norm(right), 1e-12)
        up2 = np.cross(right, forward)
        up2 /= max(np.linalg.norm(up2), 1e-12)
        # OpenCV-style camera-to-world: x right, y down, z forward.
        R = np.column_stack([right, -up2, forward])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = pos
        cam_obs = {
            "color": rgb,
            "depth": depth.astype(np.float32),
            "intrinsic_matrix": self._K.copy(),
            "extrinsic_matrix": T,
        }
        return cam_obs, T

    def _render_camera(self) -> Tuple[Dict[str, Any], np.ndarray]:
        front, T = self._render_one_camera(self._cam)
        self._last_cam_pose = (T[:3, 3].copy(), T[:3, :3].copy())
        return front, T

    def _render_wrist_camera(self):
        """Eye-in-hand RGB-D view rigidly attached to the gripper site."""
        d = self.base.data
        site = self.base.gripper_site
        pos = np.asarray(d.site_xpos[site], dtype=np.float64)
        R = np.asarray(d.site_xmat[site], dtype=np.float64).reshape(3, 3)
        eye = pos + R @ np.array([0.0, 0.03, -0.10], dtype=np.float64)
        target = pos + R @ np.array([0.0, 0.0, 0.08], dtype=np.float64)
        self._set_cam_eye_target(self._wrist_cam, eye, target)
        return self._render_one_camera(self._wrist_cam)[0]

    def _arm_state(self) -> Dict[str, Any]:
        d = self.base.data
        site = self.base.gripper_site
        pos = np.asarray(d.site_xpos[site], dtype=np.float64)
        mat = np.asarray(d.site_xmat[site], dtype=np.float64).reshape(3, 3)
        quat = Rotation.from_matrix(mat).as_quat()
        qf = np.asarray(d.qpos[self._finger_qposadr], dtype=np.float64)
        if self._finger_slide:
            opening = float(np.sum(np.abs(qf)))
            limits = list(self._grip_limits)
            measurement = {
                "valid": True,
                "value": opening,
                "unit": "m",
                "source": "measured_prismatic_finger_joints",
                "limits": limits,
            }
        else:
            # Hinge-driver hand: report a normalized opening fraction.
            hi = float(np.max(np.abs(self._finger_ranges[:, 1])))
            opening = float(np.clip(1.0 - np.mean(np.abs(qf)) / max(hi, 1e-9), 0.0, 1.0))
            limits = list(self._grip_limits)
            measurement = {
                "valid": True,
                "value": opening,
                "unit": "normalized",
                "source": "measured_driver_joint_fraction",
                "limits": limits,
            }
        arm_q = [float(d.qpos[a]) for a in self._arm_qposadr]
        return {
            "xyz_world_m": pos.tolist(),
            "quaternion_xyzw": quat.tolist(),
            "axes_world": mat.tolist(),
            "gripper_opening_m": opening,
            "gripper_opening_measured": True,
            "gripper_limits_m": limits,
            "gripper_command_open": self._grip_cmd_from_ctrl(),
            "gripper_command_mode": "position",
            "gripper_measurement": measurement,
            "joint_positions_rad": arm_q,
            "gripper_actuated": True,
        }

    def observe(self) -> Dict[str, Any]:
        if self._cached is not None:
            return self._cached
        cam_obs, _ = self._render_camera()
        vision = {"front": cam_obs}
        if self.use_wrist_camera:
            vision["wrist"] = self._render_wrist_camera()
        arms = {"arm": self._arm_state()}
        self._cached = {
            "frame_id": int(self.frame),
            "instruction": self.instruction,
            "vision": vision,
            "arms": arms,
            "feedback": self.last_feedback,
            "capabilities": {
                "metric_depth": True,
                "arms": ["arm"],
                "control_hz": 50,
                "world_axes": "MuJoCo world XYZ, Z up",
                "rotation": "world-axis rotation vector degrees",
                "simultaneous_effectors": False,
            },
        }
        return self._cached

    def _resolved_rate_action(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        grip_cmd: Optional[float],
        max_joint_step: float = 0.020,
        kp_pos: float = 1.2,
        kd_pos: float = 0.10,
        kp_rot: float = 0.9,
        kd_rot: float = 0.08,
    ) -> np.ndarray:
        d = self.base.data
        m = self.model
        site = self.base.gripper_site
        sp = np.asarray(d.site_xpos[site], dtype=np.float64)
        sr = np.asarray(d.site_xmat[site], dtype=np.float64).reshape(3, 3)
        ep = target_pos - sp
        er = Rotation.from_matrix(target_rot @ sr.T).as_rotvec()
        jacp = np.zeros((3, m.nv), dtype=np.float64)
        jacr = np.zeros((3, m.nv), dtype=np.float64)
        mujoco.mj_jacSite(m, d, jacp, jacr, site)
        Jp, Jr = jacp[:, :7], jacr[:, :7]
        qv = np.asarray(d.qvel[:7], dtype=np.float64)
        vd = kp_pos * ep - kd_pos * (Jp @ qv)
        wd = kp_rot * er - kd_rot * (Jr @ qv)
        J = np.vstack([Jp, 0.4 * Jr])
        tw = np.concatenate([vd, 0.4 * wd])
        dq = J.T @ np.linalg.solve(J @ J.T + (0.05 ** 2) * np.eye(6), tw)
        mx = float(np.max(np.abs(dq))) if dq.size else 0.0
        if mx > max_joint_step:
            dq = dq * (max_joint_step / mx)
        action = np.zeros(8, dtype=np.float64)
        action[:7] = np.clip(dq / float(self.profile.action_scale), -1.0, 1.0)
        if grip_cmd is not None:
            self._grip_cmd = float(np.clip(grip_cmd, 0.0, 1.0))
        gripper_target = self._ctrl_for_grip(self._grip_cmd)
        action[7] = float(
            np.clip(
                (gripper_target - self.base.ctrl_cmd[7])
                / float(self.profile.gripper_action_scale),
                -1.0,
                1.0,
            )
        ) * 0.8
        return action

    def _native(self, action: np.ndarray) -> None:
        if self.frame >= self.horizon:
            return
        self.env.step(np.asarray(action, dtype=np.float64))
        self.frame += 1
        self._cached = None
        if self.on_step is not None:
            self.on_step(self.observe(), action)

    @staticmethod
    def _finite_vec(x, n):
        a = np.asarray(x, dtype=np.float64).reshape(-1)
        if a.shape != (n,) or not np.all(np.isfinite(a)):
            raise ValueError(f"Expected finite vector of length {n}")
        return a

    def move(
        self,
        arm: str,
        delta: List[float],
        rotation_deg: Optional[List[float]] = None,
        gripper: Optional[float] = None,
        steps: int = 8,
    ) -> Dict[str, Any]:
        if arm != "arm":
            raise ValueError("Unknown arm")
        state = self.observe()["arms"][arm]
        delta = self._finite_vec(delta, 3)
        if np.any(np.abs(delta) > self.delta_axis + 1e-9):
            raise ValueError("delta exceeds configured transport envelope")
        dr = self._finite_vec(rotation_deg if rotation_deg is not None else [0, 0, 0], 3)
        if np.linalg.norm(dr) > 15.00001:
            raise ValueError("rotation exceeds 15 degrees")
        target = np.asarray(state["xyz_world_m"], dtype=np.float64) + delta
        q0 = Rotation.from_quat(state["quaternion_xyzw"])
        q1 = Rotation.from_rotvec(np.radians(dr)) * q0
        return self.move_to_position(
            arm, target.tolist(), q1.as_quat().tolist(), gripper=gripper, steps=steps
        )

    def move_to_position(
        self,
        arm: str,
        target_xyz_world_m: List[float],
        target_quaternion_xyzw: List[float],
        gripper: Optional[float] = None,
        steps: int = 1,
    ) -> Dict[str, Any]:
        if arm != "arm":
            raise ValueError("Unknown arm")
        target = self._finite_vec(target_xyz_world_m, 3)
        q = self._finite_vec(target_quaternion_xyzw, 4)
        qn = float(np.linalg.norm(q))
        if qn < 1e-8:
            raise ValueError("Zero quaternion")
        q = q / qn
        if gripper is not None:
            g = float(gripper)
            if not np.isfinite(g) or not 0.0 <= g <= 1.0:
                raise ValueError("gripper must be in 0..1")
        target_rot = Rotation.from_quat(q).as_matrix()
        obs0 = self.observe()
        start = np.asarray(obs0["arms"][arm]["xyz_world_m"], dtype=np.float64)
        n_steps = int(steps)
        if n_steps < 1 or n_steps > 120:
            raise ValueError("steps must be 1..120")
        n_steps = min(n_steps, max(0, self.horizon - int(self.frame)))
        for _ in range(n_steps):
            action = self._resolved_rate_action(target, target_rot, gripper)
            self._native(action)
        now = self.observe()["arms"][arm]
        actual = np.asarray(now["xyz_world_m"], dtype=np.float64)
        q_now = Rotation.from_quat(now["quaternion_xyzw"])
        command = target - start
        achieved = actual - start
        length = float(np.linalg.norm(command))
        ratio = float(achieved @ command / length ** 2) if length > 1e-5 else None
        report = {
            "commanded_translation_m": command.tolist(),
            "actual_translation_m": achieved.tolist(),
            "actual_minus_target_m": (actual - target).tolist(),
            "axial_progress_ratio": ratio,
            "lateral_displacement_m": float(
                np.linalg.norm(achieved - command * (ratio or 0.0))
            ),
            "status": "no_translation"
            if ratio is None
            else "undertracking"
            if ratio < 0.5
            else "tracked",
            "rotation_residual_deg": float(
                np.degrees((Rotation.from_quat(q) * q_now.inv()).magnitude())
            ),
            "native_steps": int(n_steps),
            "frame_id": int(self.frame),
            "execution_contract": {
                "version": 1,
                "command_unit": "adapter_step",
                "planner_status": "ok",
            },
            "meaning": "Kinematic evidence only; undertracking does not prove contact",
        }
        self.last_feedback = {"arms": {arm: report}, "native_frame": int(self.frame)}
        return report

    def move_effectors(self, targets: List[Dict[str, Any]], steps: int = 12) -> Dict[str, Any]:
        if len(targets) != 1:
            raise ValueError("This adapter is single-arm")
        t = targets[0]
        if t.get("arm") != "arm":
            raise ValueError("Unknown arm")
        obs = self.observe()["arms"]["arm"]
        state = obs
        return {
            "arms": {
                "arm": self.move_to_position(
                    "arm",
                    t.get("position", state["xyz_world_m"]),
                    t.get("quaternion_xyzw", state["quaternion_xyzw"]),
                    gripper=t.get("gripper"),
                    steps=steps,
                )
            },
            "simultaneous": True,
            "native_frame": int(self.frame),
        }

    def hold_effectors(
        self, targets: List[Dict[str, Any]], steps: int = 1
    ) -> Dict[str, Any]:
        return self.move_effectors(targets, steps=steps)

    # ----- evaluator hooks (never exposed to the actor observation) -----
    def success(self) -> bool:
        box_pos = np.asarray(self.base.data.xpos[self.base.obj_body], dtype=np.float64)
        target = getattr(self.env, "target_pos_true", None)
        if target is None:
            target = self.base.target_pos
        return bool(np.linalg.norm(np.asarray(target) - box_pos) < 0.05)

    def episode_ended(self) -> bool:
        box_pos = np.asarray(self.base.data.xpos[self.base.obj_body], dtype=np.float64)
        if not np.all(np.isfinite(self.base.data.qpos)):
            return True
        if np.any(np.abs(box_pos) > 1.0) or box_pos[2] < 0.0:
            return True
        return bool(self.frame >= self.horizon)

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._renderer.close()
        except Exception:
            pass
        self._closed = True
        self._cached = None
