"""Physics / sensing shift injection for native MuJoCo PandaPickCube.

Two levels (see design doc):
  SpaceShift  (theta_space, once per fixed space):
      actuator kp / kv scales, action delay, joint zero offset,
      observation noise, target-coordinate observation offset.
  GroupShift  (theta_group, once per object group):
      object mass / inertia scale, COM offset, friction scale,
      contact compliance (solref time-constant scale), gripper force limit
      scale, physical placement-goal offset.

`ShiftedEnv` wraps `NativePandaPickCube`, mutates its MjModel at init (fresh
model per env), and applies sensing/actuation shifts at runtime.

True applied parameters are stored on the objects (for calibration-error
evaluation); the Agent-side estimator should only see probe/observation data.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np

from native_env import (
    ACTION_SCALE,
    EPISODE_LENGTH,
    NativePandaPickCube,
    StepResult,
)
from robot_envs.profiles import get_profile, sample_episode_for_profile

Vec3 = Tuple[float, float, float]


@dataclass
class ObjectSpec:
    """Physical/visual specification of the manipulated single rigid object.

    Supported primitive shapes keep the same 66-d observation semantics (box body
    xpos/xquat/xmat are shape-agnostic):
      box      : size = (half_x, half_y, half_z)
      cylinder : size = (radius, half_height, 0)
      sphere   : size = (radius, 0, 0)
    Mass is computed from primitive volume * density; inertia is analytic.
    """

    name: str = "green_cube"
    shape: str = "box"  # box | cylinder | sphere
    size: Tuple[float, float, float] = (0.02, 0.02, 0.03)
    rgba: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    density: float = 1000.0

    def __post_init__(self):
        shape = str(self.shape).lower()
        if shape not in ("box", "cylinder", "sphere"):
            raise ValueError(f"unsupported object shape: {self.shape}")
        self.shape = shape
        vals = list(self.size) + [0.0, 0.0, 0.0]
        self.size = (float(vals[0]), float(vals[1]), float(vals[2]))
        self.rgba = tuple(float(x) for x in self.rgba)
        if len(self.rgba) != 4:
            raise ValueError("rgba must have 4 components")
        if self.shape == "box" and min(self.size) <= 0:
            raise ValueError(f"invalid box half extents: {self.size}")
        if self.shape == "cylinder" and (self.size[0] <= 0 or self.size[1] <= 0):
            raise ValueError(f"invalid cylinder radius/height: {self.size}")
        if self.shape == "sphere" and self.size[0] <= 0:
            raise ValueError(f"invalid sphere radius: {self.size}")
        if self.density <= 0:
            raise ValueError("density must be positive")

    @property
    def half_height(self) -> float:
        if self.shape == "box":
            return self.size[2]
        if self.shape == "cylinder":
            return self.size[1]
        return self.size[0]

    def half_extent(self, axis: int) -> float:
        if self.shape == "box":
            return self.size[axis]
        if self.shape == "cylinder":
            return self.size[0] if axis in (0, 1) else self.size[1]
        return self.size[0]

    @property
    def mass(self) -> float:
        if self.shape == "box":
            sx, sy, sz = self.size
            vol = 8.0 * sx * sy * sz
        elif self.shape == "cylinder":
            r, h = self.size[0], self.size[1]
            vol = np.pi * r * r * (2.0 * h)
        else:
            r = self.size[0]
            vol = (4.0 / 3.0) * np.pi * r ** 3
        return float(self.density * vol)

    @property
    def inertia(self) -> np.ndarray:
        m = self.mass
        if self.shape == "box":
            sx, sy, sz = self.size
            return m / 3.0 * np.array([sy * sy + sz * sz,
                                        sx * sx + sz * sz,
                                        sx * sx + sy * sy], dtype=np.float64)
        if self.shape == "cylinder":
            r, h = self.size[0], self.size[1]
            ixx = m * (3.0 * r * r + (2.0 * h) ** 2) / 12.0
            izz = 0.5 * m * r * r
            return np.array([ixx, ixx, izz], dtype=np.float64)
        r = self.size[0]
        ii = 0.4 * m * r * r
        return np.array([ii, ii, ii], dtype=np.float64)

    def geom_size(self) -> np.ndarray:
        if self.shape == "box":
            return np.array(self.size, dtype=np.float64)
        if self.shape == "cylinder":
            return np.array([self.size[0], self.size[1], 0.0], dtype=np.float64)
        return np.array([self.size[0], 0.0, 0.0], dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RobotMountSpec:
    """Mounting pose of the 7-DOF robot base ('link0') in the world frame.

    Supports testing horizontal table mount, tilted mounts, and vertical
    wall/side mounts as different robot embodiments with the same joints.
    """

    name: str = "horizontal_table"
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    notes: str = ""

    def __post_init__(self):
        self.pos = tuple(float(x) for x in self.pos)
        self.quat_wxyz = tuple(float(x) for x in self.quat_wxyz)
        if len(self.pos) != 3 or len(self.quat_wxyz) != 4:
            raise ValueError("robot mount requires pos(3) and quat_wxyz(4)")
        norm = float(np.linalg.norm(np.asarray(self.quat_wxyz)))
        if norm <= 1e-9:
            raise ValueError("robot mount quaternion must be non-zero")
        self.quat_wxyz = tuple(v / norm for v in self.quat_wxyz)

    @staticmethod
    def quat_from_euler_deg(rx=0.0, ry=0.0, rz=0.0):
        from scipy.spatial.transform import Rotation
        xyzw = Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_quat()
        return (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


ROBOT_MOUNTS: Dict[str, RobotMountSpec] = {
    "horizontal_table": RobotMountSpec(
        "horizontal_table", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0),
        "nominal tabletop horizontal mount",
    ),
    "tilted_x45": RobotMountSpec(
        "tilted_x45", (0.0, 0.0, 0.15),
        RobotMountSpec.quat_from_euler_deg(rx=45.0),
        "base tilted 45 deg about world x",
    ),
    "vertical_x90": RobotMountSpec(
        "vertical_x90", (0.0, 0.0, 0.30),
        RobotMountSpec.quat_from_euler_deg(rx=90.0),
        "base vertical, +90 deg about world x",
    ),
    "vertical_x-90": RobotMountSpec(
        "vertical_x-90", (0.0, 0.0, 0.30),
        RobotMountSpec.quat_from_euler_deg(rx=-90.0),
        "base vertical, -90 deg about world x",
    ),
}


def apply_robot_mount_to_model(model, mount: RobotMountSpec, body_name: str = "link0") -> None:
    """Rotate/translate the fixed robot base body in the world frame."""
    bid = int(model.body(body_name).id)
    model.body_pos[bid] = np.asarray(mount.pos, dtype=np.float64)
    model.body_quat[bid] = np.asarray(mount.quat_wxyz, dtype=np.float64)


def apply_object_to_model(model, obj: ObjectSpec) -> None:
    """Apply primitive shape/size/color/density to the free body named 'box'."""
    bid = int(model.body("box").id)
    gid = int(model.geom("box").id)
    type_map = {
        "box": int(mujoco.mjtGeom.mjGEOM_BOX),
        "cylinder": int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        "sphere": int(mujoco.mjtGeom.mjGEOM_SPHERE),
    }
    model.geom_type[gid] = type_map[obj.shape]
    model.geom_size[gid, :] = obj.geom_size()
    model.geom_rgba[gid, :] = np.asarray(obj.rgba, dtype=np.float64)
    model.body_mass[bid] = obj.mass
    model.body_inertia[bid] = obj.inertia
    if hasattr(model, "body_simple"):
        model.body_simple[bid] = 0


def _vec(values: Union[float, Sequence[float]], n: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    arr = arr.reshape(-1)
    assert arr.shape == (n,), f"expected scalar or length {n}, got {arr.shape}"
    return arr


@dataclass
class SpaceShift:
    """theta_space perturbations."""

    name: str = "space_nominal"
    actuator_kp_scale: Union[float, Sequence[float]] = 1.0  # per actuator (8,) or scalar
    actuator_kv_scale: Union[float, Sequence[float]] = 1.0
    action_delay_steps: int = 0
    zero_offset: Union[float, Sequence[float]] = (0.0,) * 7  # arm joints, rad
    obs_noise_std: float = 0.0  # additive gaussian on the 66-d obs vector
    target_obs_offset: Vec3 = (0.0, 0.0, 0.0)  # perception bias on target xyz
    seed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class GroupShift:
    """theta_group perturbations for the manipulated object ('box')."""

    name: str = "nominal"
    mass_scale: float = 1.0  # scales body_mass and body_inertia of box
    com_offset: Vec3 = (0.0, 0.0, 0.0)  # added to box body_ipos (local frame, m)
    friction_scale: Union[float, Sequence[float]] = 1.0  # scales box geom_friction
    solref_scale: float = 1.0  # scales box contact time constant (solref[0]); >1 softer
    gripper_force_scale: float = 1.0  # scales gripper actuator forcerange
    goal_offset: Vec3 = (0.0, 0.0, 0.0)  # physical placement goal offset (m)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Predefined object groups. Nominal box: 0.096 kg, sliding/torsional/rolling
# friction (1.0, 0.03, 0.003), contact solref time constant 0.01 s.
PRESET_GROUPS: Dict[str, GroupShift] = {
    "nominal": GroupShift(name="nominal"),
    "light_slippery": GroupShift(
        name="light_slippery",
        mass_scale=0.5,  # ~0.05 kg
        friction_scale=0.5,
        solref_scale=1.0,
    ),
    "heavy_rough": GroupShift(
        name="heavy_rough",
        mass_scale=5.0,  # ~0.48 kg
        friction_scale=1.5,
        solref_scale=1.0,
    ),
    "compliant": GroupShift(
        name="compliant",
        mass_scale=2.0,  # ~0.19 kg
        com_offset=(0.004, 0.0, 0.004),
        friction_scale=0.8,
        solref_scale=8.0,
    ),
}


def apply_space_to_model(model, space: SpaceShift) -> None:
    """Scale actuator kp/kv in-place on an MjModel (position actuators)."""
    nu = model.nu
    kp_scale = _vec(space.actuator_kp_scale, nu)
    kv_scale = _vec(space.actuator_kv_scale, nu)
    # For MuJoCo affine position actuators: gainprm[:,0] = kp,
    # biasprm[:,1] = -kp, biasprm[:,2] = -kv.
    model.actuator_gainprm[:, 0] *= kp_scale
    model.actuator_biasprm[:, 1] *= kp_scale
    model.actuator_biasprm[:, 2] *= kv_scale


def apply_group_to_model(model, group: GroupShift) -> None:
    """Apply object-property shifts in-place on an MjModel."""
    box_body = int(model.body("box").id)
    if group.mass_scale != 1.0:
        model.body_mass[box_body] *= group.mass_scale
        model.body_inertia[box_body] *= group.mass_scale
    com = np.asarray(group.com_offset, dtype=np.float64)
    if np.any(com != 0.0):
        model.body_ipos[box_body] = model.body_ipos[box_body] + com
        # Moving COM breaks MuJoCo's "simple body" assumption; allow mj_setConst.
        if hasattr(model, "body_simple"):
            model.body_simple[box_body] = 0
    box_geom = int(model.geom("box").id)
    f_scale = _vec(group.friction_scale, 3)
    if np.any(f_scale != 1.0):
        # MuJoCo combines contact friction as the element-wise MAX of both
        # geoms, so scaling only the box has no effect when the floor / finger
        # pads keep nominal friction. Scale the interacting surfaces together.
        for gname in ("box", "floor", "left_finger_pad", "right_finger_pad",
                      "left_finger_pad_1", "left_finger_pad_2",
                      "right_finger_pad_1", "right_finger_pad_2"):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                model.geom_friction[gid] = model.geom_friction[gid] * f_scale
    if group.solref_scale != 1.0:
        model.geom_solref[box_geom, 0] *= group.solref_scale
    if group.gripper_force_scale != 1.0:
        # actuator8 is the gripper (8th actuator, index 7)
        model.actuator_forcerange[7] *= group.gripper_force_scale


def sample_pick_place_initial(rng: np.random.Generator, init_obj_pos: np.ndarray):
    """Same reset distribution as PandaPickCube: box & target positions."""
    box_pos = init_obj_pos + rng.uniform([-0.2, -0.2, 0.0], [0.2, 0.2, 0.0])
    target_pos = init_obj_pos + rng.uniform([-0.2, -0.2, 0.2], [0.2, 0.2, 0.4])
    return box_pos, target_pos


class ShiftedEnv:
    """NativePandaPickCube + theta_space / theta_group shift injection."""

    def __init__(
        self,
        space: Optional[SpaceShift] = None,
        group: Optional[GroupShift] = None,
        base_env: Optional[NativePandaPickCube] = None,
        seed: int = 0,
        object_spec: Optional[ObjectSpec] = None,
        robot_mount: Optional[RobotMountSpec] = None,
        mount_adaptation: Optional[Dict[str, Any]] = None,
        robot_profile: Optional[Any] = None,
    ):
        self.space = space if space is not None else SpaceShift()
        self.group = group if group is not None else GroupShift()
        self.object_spec = object_spec if object_spec is not None else ObjectSpec()
        self.robot_mount = robot_mount if robot_mount is not None else RobotMountSpec()
        self.mount_adaptation = dict(mount_adaptation or {})
        self.robot_profile = robot_profile or getattr(base_env, "robot_profile", None) or get_profile("panda")
        self.base = base_env if base_env is not None else self.robot_profile.make_env()
        self.base.robot_profile = self.robot_profile
        self.model = self.base.model

        apply_object_to_model(self.model, self.object_spec)
        if self.robot_profile.supports_mount_adaptation:
            apply_robot_mount_to_model(self.model, self.robot_mount,
                                       body_name=self.robot_profile.base_body)
        elif self.robot_mount.name != "horizontal_table":
            raise ValueError(f"robot profile {self.robot_profile.name} does not support mount variants")
        self.base.init_obj_pos[2] = self.object_spec.half_height
        self.base.init_qpos[self.base.obj_qposadr + 2] = self.object_spec.half_height
        apply_space_to_model(self.model, self.space)
        apply_group_to_model(self.model, self.group)
        # Recompute derived constants (body invweight etc.) after model edits.
        _dummy = mujoco.MjData(self.model)
        mujoco.mj_setConst(self.model, _dummy)

        zero = _vec(self.space.zero_offset, 7)
        # Zero offset is a joint-encoder calibration error (sensing side):
        # the encoder reports q_true + offset; the actuator tracks the
        # commanded physical target normally. The policy sees the shifted
        # qpos block and the shifted (ctrl - qpos) block.
        self.base.ctrl_offset = np.zeros(self.model.nu, dtype=np.float64)
        self._zero_offset_obs = zero.copy()
        self._target_obs_offset = np.asarray(self.space.target_obs_offset, dtype=np.float64)

        self._delay = int(self.space.action_delay_steps)
        assert self._delay >= 0
        self._delay_buf: deque = deque()
        self._obs_rng = np.random.default_rng(self.space.seed)
        self._adapt_scratch_mount = None
        self._adapt_scratch_nom = None
        self._adapt_nom_model = None
        if self.mount_adaptation.get("gravity_gain", 0) or self.mount_adaptation.get("action_jacobian", False):
            self._adapt_scratch_mount = mujoco.MjData(self.model)
            nom_base = self.robot_profile.make_env()
            self._adapt_nom_model = nom_base.model
            self._adapt_scratch_nom = mujoco.MjData(self._adapt_nom_model)
        self._goal_offset = np.asarray(self.group.goal_offset, dtype=np.float64)
        # effective target position after group goal offset (set on reset)
        self.target_pos_true: Optional[np.ndarray] = None

    # ----- observations -----
    def _transform_obs(self, obs: np.ndarray) -> np.ndarray:
        out = np.asarray(obs, dtype=np.float32).copy()
        if np.any(self._zero_offset_obs != 0.0):
            # Encoder reads q_true + zero_offset for arm joints 1..7.
            out[0:7] += self._zero_offset_obs.astype(np.float32)
            # obs block 58:65 = ctrl - qpos[arm] -> uses encoder qpos.
            out[58:65] -= self._zero_offset_obs.astype(np.float32)
        if np.any(self._target_obs_offset != 0.0):
            # obs block 49:52 = target_pos - obj_pos (perceived target bias)
            out[49:52] += self._target_obs_offset.astype(np.float32)
        if self.space.obs_noise_std > 0.0:
            out += self._obs_rng.normal(
                0.0, self.space.obs_noise_std, size=out.shape
            ).astype(np.float32)
        return out

    # ----- reset / step -----
    def reset(
        self,
        box_pos: Optional[np.ndarray] = None,
        target_pos: Optional[np.ndarray] = None,
        target_quat: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if box_pos is None or target_pos is None:
            rng = rng if rng is not None else np.random.default_rng()
            sb, st = sample_episode_for_profile(rng, self.base.init_obj_pos, self.robot_profile)
            if box_pos is None:
                box_pos = sb
            if target_pos is None:
                target_pos = st
        target_pos_eff = np.asarray(target_pos, dtype=np.float64) + self._goal_offset
        box_pos_rest = np.asarray(box_pos, dtype=np.float64).copy()
        # Episode samplers may reuse nominal-z initial states across object sizes;
        # place the object's center at its resting half-height on the table.
        box_pos_rest[2] = self.object_spec.half_height
        base_obs = self.base.reset(
            box_pos=box_pos_rest,
            target_pos=target_pos_eff,
            target_quat=target_quat,
        )
        self.target_pos_true = target_pos_eff.copy()
        if self._delay > 0:
            self._delay_buf = deque([np.zeros(8, dtype=np.float64)] * self._delay)
        else:
            self._delay_buf = deque()
        return self._transform_obs(base_obs)

    def _jacobian_arm(self, model, data, site_id):
        mujoco.mj_forward(model, data)
        jp = np.zeros((3, model.nv))
        jr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, site_id)
        return np.vstack([jp[:, :7], 0.3 * jr[:, :7]])

    def _mount_action_compensation(self, action: np.ndarray):
        """Optional controller-level mount adaptation (Jacobian action remap + gravity FF)."""
        action = np.asarray(action, dtype=np.float64).copy()
        data = self.base.data
        extra = None
        need_jac = bool(self.mount_adaptation.get("action_jacobian", False))
        grav = float(self.mount_adaptation.get("gravity_gain", 0.0) or 0.0)
        if need_jac and self._adapt_scratch_mount is not None:
            q = data.qpos.copy()
            qv = data.qvel.copy()
            self._adapt_scratch_mount.qpos[:] = q
            self._adapt_scratch_mount.qvel[:] = qv
            Jm = self._jacobian_arm(self.model, self._adapt_scratch_mount, self.base.gripper_site)
            self._adapt_scratch_nom.qpos[:] = q
            self._adapt_scratch_nom.qvel[:] = qv
            site_n = self._adapt_nom_model.site("gripper").id
            Jn = self._jacobian_arm(self._adapt_nom_model, self._adapt_scratch_nom, site_n)
            dq_h = action[:7] * ACTION_SCALE
            twist = Jn @ dq_h
            dq_a = Jm.T @ np.linalg.solve(Jm @ Jm.T + (0.05 ** 2) * np.eye(6), twist)
            scaled = dq_a / ACTION_SCALE
            mx = float(np.max(np.abs(scaled)))
            if mx > 1.0:
                scaled = scaled / mx
            action[:7] = np.clip(scaled, -1.0, 1.0)
        if grav != 0.0 and self._adapt_scratch_mount is not None:
            q = data.qpos.copy()
            qv = data.qvel.copy()
            self._adapt_scratch_mount.qpos[:] = q
            self._adapt_scratch_mount.qvel[:] = qv
            mujoco.mj_forward(self.model, self._adapt_scratch_mount)
            self._adapt_scratch_nom.qpos[:] = q
            self._adapt_scratch_nom.qvel[:] = qv
            mujoco.mj_forward(self._adapt_nom_model, self._adapt_scratch_nom)
            diff = self._adapt_scratch_nom.qfrc_bias[:7] - self._adapt_scratch_mount.qfrc_bias[:7]
            kp_arm = self.model.actuator_gainprm[:7, 0]
            extra = np.zeros(self.model.nu, dtype=np.float64)
            extra[:7] = grav * diff / np.maximum(kp_arm, 1e-6)
        return action, extra

    def step(self, action: np.ndarray) -> StepResult:
        action = np.asarray(action, dtype=np.float64)
        if self._delay > 0:
            self._delay_buf.append(action.copy())
            action_exec = self._delay_buf.popleft()
        else:
            action_exec = action
        extra = None
        if self.mount_adaptation:
            action_exec, extra = self._mount_action_compensation(action_exec)
        res = self.base.step(action_exec, extra_ctrl=extra)
        return StepResult(
            obs=self._transform_obs(res.obs),
            reward=res.reward,
            done=res.done,
            metrics=res.metrics,
        )

    # convenience passthroughs
    @property
    def data(self):
        return self.base.data

    @property
    def step_count(self) -> int:
        return self.base.step_count

    def get_obs(self) -> np.ndarray:
        return self._transform_obs(self.base.get_obs())
