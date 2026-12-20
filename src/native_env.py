"""Native (non-MJX) MuJoCo replica of MuJoCo Playground PandaPickCube.

Loads the exact same XML + Menagerie assets as the Playground environment
(`mjx_single_cube.xml`) and reproduces its observation vector (66-d),
delta-joint action transform, substep timing (50 Hz control / 4x 200 Hz sim),
reset distribution, reward and success metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import mujoco
import numpy as np

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
FINGER_JOINTS = ["finger_joint1", "finger_joint2"]

CTRL_DT = 0.02
SIM_DT = 0.005
N_SUBSTEPS = 4
ACTION_SCALE = 0.04
EPISODE_LENGTH = 150
SUCCESS_THRESHOLD = 0.05
SUCCESS_THRESHOLD_TIGHT = 0.025

REWARD_SCALES = {
    "gripper_box": 4.0,
    "box_target": 8.0,
    "no_floor_collision": 0.25,
    "robot_target_qpos": 0.3,
}


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """MuJoCo quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def default_xml_path() -> Path:
    import mujoco_playground

    root = Path(mujoco_playground.__file__).resolve().parent
    return root / "_src" / "manipulation" / "franka_emika_panda" / "xmls" / "mjx_single_cube.xml"


def load_mj_model(xml_path: str | Path | None = None) -> mujoco.MjModel:
    from mujoco_playground._src.manipulation.franka_emika_panda import panda

    if xml_path is None:
        xml_path = default_xml_path()
    xml_path = Path(xml_path)
    assets = panda.get_assets()
    model = mujoco.MjModel.from_xml_string(xml_path.read_text(), assets=assets)
    model.opt.timestep = SIM_DT
    return model


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    done: bool
    metrics: Dict[str, float] = field(default_factory=dict)


class NativePandaPickCube:
    def __init__(self, model: Optional[mujoco.MjModel] = None, xml_path: str | Path | None = None):
        self.model = model if model is not None else load_mj_model(xml_path)
        m = self.model

        self.robot_arm_qposadr = np.array(
            [m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS], dtype=int
        )
        self.robot_qposadr = np.array(
            [m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS + FINGER_JOINTS], dtype=int
        )
        self.gripper_site = m.site("gripper").id
        self.obj_body = m.body("box").id
        self.obj_qposadr = int(m.jnt_qposadr[m.body("box").jntadr[0]])
        self.mocap_target = int(np.asarray(m.body("mocap_target").mocapid).ravel()[0])
        self.floor_sensor_ids = [
            m.sensor(f"{geom}_floor_found").id
            for geom in ["left_finger_pad", "right_finger_pad", "hand_capsule"]
        ]
        self.ctrl_low = m.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = m.actuator_ctrlrange[:, 1].copy()

        home = m.keyframe("home")
        self.init_qpos = np.array(home.qpos, dtype=np.float64).copy()
        self.init_ctrl = np.array(home.ctrl, dtype=np.float64).copy()
        self.init_obj_pos = self.init_qpos[self.obj_qposadr : self.obj_qposadr + 3].copy()

        self.data: mujoco.MjData | None = None
        self.target_pos: np.ndarray | None = None
        self.target_quat: np.ndarray | None = None
        self.reached_box: float = 0.0
        self.step_count: int = 0

        # Joint-zero calibration error: commanded target (encoder frame) minus
        # actuator target used by the physics. See `src/perturb.py`.
        self.ctrl_offset = np.zeros(m.nu, dtype=np.float64)
        self.ctrl_cmd = self.init_ctrl.copy()

    # ----- reset -----
    def reset(
        self,
        box_pos: Optional[np.ndarray] = None,
        target_pos: Optional[np.ndarray] = None,
        target_quat: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng()
        if box_pos is None:
            box_pos = self.init_obj_pos + rng.uniform([-0.2, -0.2, 0.0], [0.2, 0.2, 0.0])
        if target_pos is None:
            target_pos = self.init_obj_pos + rng.uniform([-0.2, -0.2, 0.2], [0.2, 0.2, 0.4])
        if target_quat is None:
            target_quat = np.array([1.0, 0.0, 0.0, 0.0])

        data = mujoco.MjData(self.model)
        qpos = self.init_qpos.copy()
        qpos[self.obj_qposadr : self.obj_qposadr + 3] = box_pos
        data.qpos[:] = qpos
        data.qvel[:] = 0.0
        self.ctrl_cmd = self.init_ctrl.copy()
        data.ctrl[:] = self.ctrl_cmd - self.ctrl_offset
        data.mocap_pos[self.mocap_target] = np.asarray(target_pos, dtype=np.float64)
        data.mocap_quat[self.mocap_target] = np.asarray(target_quat, dtype=np.float64)
        mujoco.mj_forward(self.model, data)

        self.data = data
        self.target_pos = np.asarray(target_pos, dtype=np.float64).copy()
        self.target_quat = np.asarray(target_quat, dtype=np.float64).copy()
        self.reached_box = 0.0
        self.step_count = 0
        return self.get_obs()

    # ----- obs -----
    def get_obs(self) -> np.ndarray:
        data = self.data
        gripper_pos = data.site_xpos[self.gripper_site]
        gripper_mat = data.site_xmat[self.gripper_site].reshape(-1)
        target_mat = quat_to_mat(self.target_quat)
        obj_xmat = data.xmat[self.obj_body].reshape(-1)
        obs = np.concatenate(
            [
                data.qpos,
                data.qvel,
                gripper_pos,
                gripper_mat[3:],
                obj_xmat[3:],
                data.xpos[self.obj_body] - gripper_pos,
                self.target_pos - data.xpos[self.obj_body],
                target_mat.reshape(-1)[:6] - obj_xmat[:6],
                self.ctrl_cmd - data.qpos[self.robot_qposadr[:-1]],
            ]
        )
        return obs.astype(np.float32)

    # ----- rewards -----
    def _reward_terms(self) -> Dict[str, float]:
        data = self.data
        target_mat = quat_to_mat(self.target_quat)
        box_pos = data.xpos[self.obj_body]
        gripper_pos = data.site_xpos[self.gripper_site]
        pos_err = np.linalg.norm(self.target_pos - box_pos)
        rot_err = np.linalg.norm(
            target_mat.reshape(-1)[:6] - data.xmat[self.obj_body].reshape(-1)[:6]
        )
        box_target = 1.0 - np.tanh(5.0 * (0.9 * pos_err + 0.1 * rot_err))
        gripper_box = 1.0 - np.tanh(5.0 * np.linalg.norm(box_pos - gripper_pos))
        robot_target_qpos = 1.0 - np.tanh(
            np.linalg.norm(
                data.qpos[self.robot_arm_qposadr]
                - self.init_qpos[self.robot_arm_qposadr]
            )
        )
        floor_collision = any(
            data.sensordata[self.model.sensor_adr[sid]] > 0 for sid in self.floor_sensor_ids
        )
        no_floor_collision = 0.0 if floor_collision else 1.0
        self.reached_box = max(
            self.reached_box, 1.0 if np.linalg.norm(box_pos - gripper_pos) < 0.012 else 0.0
        )
        return {
            "gripper_box": float(gripper_box),
            "box_target": float(box_target * self.reached_box),
            "no_floor_collision": float(no_floor_collision),
            "robot_target_qpos": float(robot_target_qpos),
            "_pos_err": float(pos_err),
            "_rot_err": float(rot_err),
            "_raw_box_target": float(box_target),
        }

    # ----- step -----
    def step(self, action: np.ndarray, extra_ctrl: Optional[np.ndarray] = None) -> StepResult:
        assert self.data is not None, "call reset() first"
        data = self.data
        action = np.asarray(action, dtype=np.float64)
        assert action.shape == (8,), action.shape
        ctrl = self.ctrl_cmd + action * ACTION_SCALE
        ctrl = np.clip(ctrl, self.ctrl_low, self.ctrl_high)
        self.ctrl_cmd = ctrl
        data.ctrl[:] = ctrl - self.ctrl_offset
        if extra_ctrl is not None:
            ec = np.asarray(extra_ctrl, dtype=np.float64).reshape(-1)
            data.ctrl[:] += ec[:data.ctrl.shape[0]]
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(self.model, data)
        self.step_count += 1

        terms = self._reward_terms()
        reward = sum(terms[k] * REWARD_SCALES[k] for k in REWARD_SCALES)
        reward = float(np.clip(reward, -1e4, 1e4))
        box_pos = data.xpos[self.obj_body]
        out_of_bounds = bool(
            np.any(np.abs(box_pos) > 1.0)
            or box_pos[2] < 0.0
            or not np.all(np.isfinite(data.qpos))
            or not np.all(np.isfinite(data.qvel))
        )
        obs = self.get_obs()
        return StepResult(
            obs=obs,
            reward=reward,
            done=out_of_bounds,
            metrics={
                **{k: v for k, v in terms.items() if not k.startswith("_")},
                "pos_err": terms["_pos_err"],
                "rot_err": terms["_rot_err"],
                "raw_box_target": terms["_raw_box_target"],
            },
        )
