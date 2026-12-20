#!/usr/bin/env python
"""Cross-engine sim2sim: evaluate MuJoCo-trained policies in Genesis Physics.

Run inside the Genesis venv:
  /data1/ly/venv_genesis/bin/python src/cross_engine_genesis.py --robot xarm7 --episodes 20
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import torch

from policy_model import load_policy
from robot_envs.profiles import get_profile, sample_episode_for_profile


def quat_to_mat(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class GenesisPickCubeEnv:
    """Genesis replica of the xArm7 MuJoCo PickCube task (66-d obs / 8-d act)."""

    def __init__(self, robot_profile="xarm7", xml_path=None, space_shift=None, sim_dt=0.002,
                 group_shift=None, object_spec=None):
        import genesis as gs
        self.gs = gs
        self.profile = get_profile(robot_profile)
        self.xml_path = str(xml_path or self.profile.xml_path)
        self.space_shift = space_shift
        self.group_shift = group_shift
        self.object_spec = object_spec
        # Parse the same MJCF with MuJoCo only for metadata (home qpos/ctrl, ctrl ranges).
        try:
            self.mj_model = mujoco.MjModel.from_xml_path(self.xml_path)
        except Exception:
            # Same MJCF compiled through the Playground asset loader (include files live in
            # the Menagerie asset dict rather than next to the task XML).
            from native_env import load_mj_model
            self.mj_model = load_mj_model(self.xml_path)
        # Nominal arm actuator parameters from the unshifted MJCF (used by the
        # online system-ID estimator so it is not Panda-specific).
        self.nominal_arm_kp = np.array(self.mj_model.actuator_gainprm[:7, 0], dtype=np.float64)
        self.nominal_arm_kv = -np.array(self.mj_model.actuator_biasprm[:7, 2], dtype=np.float64)
        _fr = np.array(self.mj_model.actuator_forcerange[:7], dtype=np.float64)
        self.nominal_arm_force_limits = np.maximum(np.abs(_fr[:, 0]), np.abs(_fr[:, 1]))
        self.nominal_arm_force_limits[self.nominal_arm_force_limits <= 0] = 1e9
        # Apply actuator gain/kv shifts through the same MjModel field scaling as
        # MuJoCo's apply_space_to_model (observation zero-offset is applied in get_obs).
        self.zero_offset = np.zeros(7, dtype=np.float64)
        self.target_obs_offset = np.zeros(3, dtype=np.float64)
        if space_shift is not None:
            nu = int(self.mj_model.nu)
            def _vec(v, n):
                a = np.asarray(v, dtype=np.float64)
                return np.full(n, float(a)) if a.ndim == 0 else a.reshape(-1)
            kp = _vec(getattr(space_shift, "actuator_kp_scale", 1.0), nu)
            kv = _vec(getattr(space_shift, "actuator_kv_scale", 1.0), nu)
            self.mj_model.actuator_gainprm[:, 0] *= kp
            self.mj_model.actuator_biasprm[:, 1] *= kp
            self.mj_model.actuator_biasprm[:, 2] *= kv
            self.zero_offset = _vec(getattr(space_shift, "zero_offset", np.zeros(7)), 7)
            self.target_obs_offset = np.asarray(
                getattr(space_shift, "target_obs_offset", (0.0, 0.0, 0.0)), dtype=np.float64
            ).reshape(3)
        # Object and object-group physical shifts: mirror ShiftedEnv's in-place
        # MjModel edits and persist them to a standalone MJCF for Genesis.
        physical_model_changed = False
        if object_spec is not None:
            from perturb import apply_object_to_model
            apply_object_to_model(self.mj_model, object_spec)
            physical_model_changed = True
        if group_shift is not None:
            from perturb import apply_group_to_model
            apply_group_to_model(self.mj_model, group_shift)
            # goal_offset is handled in reset(); force/friction/mass/etc. persist.
            g_nominal = (
                float(getattr(group_shift, "mass_scale", 1.0)) == 1.0
                and not np.any(np.asarray(getattr(group_shift, "com_offset", (0.0, 0.0, 0.0)), dtype=float) != 0.0)
                and np.allclose(np.asarray(getattr(group_shift, "friction_scale", 1.0), dtype=float) if np.ndim(getattr(group_shift, "friction_scale", 1.0)) else float(getattr(group_shift, "friction_scale", 1.0)), 1.0)
                and float(getattr(group_shift, "solref_scale", 1.0)) == 1.0
                and float(getattr(group_shift, "gripper_force_scale", 1.0)) == 1.0
            )
            physical_model_changed = physical_model_changed or (not g_nominal)
        # Genesis' MJCF parser does not resolve MuJoCo include files. Use MuJoCo's own
        # compiler to write an equivalent standalone MJCF when includes or physical
        # model edits are present.
        self.genesis_xml_path = self._standalone_xml(
            self.xml_path, self.mj_model,
            force_save=physical_model_changed,
            object_shape=getattr(object_spec, "shape", None),
        )
        home = self.mj_model.keyframe("home")
        self.init_qpos = np.array(home.qpos, dtype=np.float64).copy()
        self.init_ctrl = np.array(home.ctrl, dtype=np.float64).copy()
        self.ctrl_low = self.mj_model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.mj_model.actuator_ctrlrange[:, 1].copy()
        self.obj_body = self.mj_model.body("box").id
        self.gripper_site = self.mj_model.site("gripper").id
        self.obj_qposadr = int(self.mj_model.jnt_qposadr[self.mj_model.body("box").jntadr[0]])
        self.obj_dofadr = int(self.mj_model.jnt_dofadr[self.mj_model.body("box").jntadr[0]])
        if object_spec is not None:
            self.init_qpos[self.obj_qposadr + 2] = float(object_spec.half_height)
        self.arm_jnt_qposadr = np.array(
            [self.mj_model.jnt_qposadr[self.mj_model.joint(j).id] for j in self.profile.arm_joints],
            dtype=int,
        )
        self.arm_dofadr = np.array(
            [self.mj_model.jnt_dofadr[self.mj_model.joint(j).id] for j in self.profile.arm_joints],
            dtype=int,
        )
        self.drv_qposadr = np.array(
            [self.mj_model.jnt_qposadr[self.mj_model.joint(j).id] for j in self.profile.finger_joints],
            dtype=int,
        )
        # gripper site local offset in its parent body frame (profile-agnostic)
        self.hand_body = int(self.mj_model.site_bodyid[self.gripper_site])
        self.hand_body_name = self.mj_model.body(self.hand_body).name
        self.site_local_pos = np.array(self.mj_model.site_pos[self.gripper_site], dtype=np.float64).copy()
        self.arm_joints = list(self.profile.arm_joints)
        self.finger_joints = list(self.profile.finger_joints)

        # Build Genesis scene (CPU backend; one environment; dt=0.005 = MuJoCo sim_dt)
        if not getattr(self, "_gs_inited", False):
            try:
                gs.init(backend=gs.cpu, logging_level="error")
            except Exception:
                pass
            self._gs_inited = True
        self.sim_dt = float(sim_dt)
        self.n_substeps = max(1, int(round(0.02 / self.sim_dt)))
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.sim_dt),
            show_viewer=False,
        )
        self.entity = self.scene.add_entity(
            gs.morphs.MJCF(file=self.genesis_xml_path, default_armature=None, convexify=False)
        )
        self.scene.build()
        self.links = {l.name: l for l in self.entity.links}
        self.link_list = list(self.entity.links)
        # Actuator parameters: use MuJoCo-compiled arm servo params (handles dampratio,
        # unlimited force ranges, etc. identically to the training/sim task).
        self.act_gain = np.asarray(self.entity.get_dofs_act_gain())
        bias = self.entity.get_dofs_act_bias()
        self.act_bias0 = np.asarray(bias[0])
        self.act_bias1 = np.asarray(bias[1])
        self.act_bias2 = np.asarray(bias[2])
        fr = self.entity.get_dofs_force_range()
        self.force_lo = np.asarray(fr[0])
        self.force_hi = np.asarray(fr[1])
        self.n_dofs = int(self.entity.n_dofs)
        self.n_qpos = int(self.entity.n_qs)
        self.drv_dofadr = np.array(
            [self.mj_model.jnt_dofadr[self.mj_model.joint(j).id] for j in self.profile.finger_joints],
            dtype=int,
        )
        # Generic MuJoCo affine actuator -> torque map for all 8 actuators.
        # Handles both direct joint actuators and fixed-tendon actuators via MjModel metadata.
        m = self.mj_model
        self.act_specs = []
        for i in range(m.nu):
            trntype = int(m.actuator_trntype[i])
            trnid = int(m.actuator_trnid[i, 0])
            gain = float(m.actuator_gainprm[i, 0])
            b1 = float(m.actuator_biasprm[i, 1])
            b2 = float(m.actuator_biasprm[i, 2])
            flo, fhi = [float(v) for v in m.actuator_forcerange[i]]
            if flo == 0.0 and fhi == 0.0:
                flo, fhi = -1e9, 1e9
            if trntype == 0:  # mjTRN_JOINT
                jid = m.actuator_trnid[i, 0]
                spec = {
                    "kind": "joint",
                    "qadr": int(m.jnt_qposadr[jid]),
                    "vadr": int(m.jnt_dofadr[jid]),
                    "dof": int(m.jnt_dofadr[jid]),
                    "gain": gain, "b1": b1, "b2": b2, "flo": flo, "fhi": fhi,
                    "gear": float(m.actuator_gear[i, 0]),
                }
            elif trntype == 3:  # mjTRN_TENDON
                tid = trnid
                start = int(m.tendon_adr[tid])
                n = int(m.tendon_num[tid])
                wraps = []
                for w in range(start, start + n):
                    dof = int(m.wrap_objid[w])
                    coef = float(m.wrap_prm[w])
                    # map dof -> qpos address via reverse lookup
                    hit = [j for j in range(m.njnt) if int(m.jnt_dofadr[j]) == dof and m.jnt_type[j] != 0]
                    qadr = int(m.jnt_qposadr[hit[0]]) if hit else dof
                    wraps.append((qadr, dof, coef))
                spec = {
                    "kind": "tendon",
                    "wraps": wraps,
                    "gain": gain, "b1": b1, "b2": b2, "flo": flo, "fhi": fhi,
                    "gear": float(m.actuator_gear[i, 0]),
                }
            else:
                raise NotImplementedError(f"unsupported actuator transmission {trntype}")
            self.act_specs.append(spec)

        self.data = None
        self.target_pos = None
        self.target_quat = None
        self.goal_offset = np.asarray(
            getattr(group_shift, "goal_offset", (0.0, 0.0, 0.0)) if group_shift is not None else (0.0, 0.0, 0.0),
            dtype=np.float64,
        ).reshape(3)
        self.ctrl_cmd = self.init_ctrl.copy()
        self._act_force = np.zeros(int(self.mj_model.nu), dtype=np.float64)
        self.last_actuator_force = self._act_force.copy()
        self._last_substep_q = None
        self._last_substep_v = None
        self._last_substep_qpos = None
        self.record_full_qpos = False
        self.step_count = 0

    @staticmethod
    def _standalone_xml(xml_path, mj_model, force_save=False, object_shape=None):
        src = Path(xml_path).read_text()
        if not force_save and "<include" not in src:
            return xml_path
        out_dir = ROOT / "third_party" / "mujoco_menagerie" / "_flattened"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Unique per-process path avoids races when several scenarios flatten in parallel.
        dest = out_dir / f"{Path(xml_path).stem}_flat_{os.getpid()}_{id(mj_model)}.xml"
        mujoco.mj_saveLastXML(str(dest), mj_model)
        txt = dest.read_text()
        # Resolve meshdir to the assets directory that shipped with the source XML.
        if 'meshdir="assets"' in txt:
            assets = None
            cands = [Path(xml_path).parent / "assets"]
            cands += list(ROOT.rglob("franka_emika_panda/assets"))
            for cand in cands:
                if cand.is_dir():
                    assets = cand
                    break
            if assets is not None:
                txt = txt.replace('meshdir="assets"', f'meshdir="{assets}"')
        # mj_saveLastXML does not persist geom type changes from primitive objects.
        if object_shape and object_shape != "box":
            txt = re.sub(
                r'(<geom name="box"[^>]*?)type="box"',
                lambda m: m.group(1) + f'type="{object_shape}"',
                txt, count=1,
            )
        # Genesis MJCF port: curved primitive objects (cylinder/sphere) do not
        # collide reliably against the plane geom in this backend; use a large
        # static box tabletop with the same top surface z=0 for those objects.
        if object_shape in ("cylinder", "sphere"):
            def _floor_box(match):
                tag = match.group(0)
                tag = tag.replace('type="plane"', 'type="box"')
                tag = re.sub(r'size="[^"]*"', 'size="5 5 0.05"', tag)
                selfclose = tag.endswith("/>")
                if 'pos=' in tag:
                    tag = re.sub(r'pos="[^"]*"', 'pos="0 0 -0.05"', tag)
                else:
                    body = tag[:-2].rstrip() if selfclose else tag[:-1].rstrip()
                    tag = body + ' pos="0 0 -0.05"' + ("/>" if selfclose else ">")
                return tag
            txt = re.sub(r'<geom name="floor"[^>]*>', _floor_box, txt, count=1)
        dest.write_text(txt)
        return str(dest)

    @staticmethod
    def _arr(x):
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        return np.asarray(x)

    def _set_state(self, qpos):
        self.entity.set_qpos(np.asarray(qpos, dtype=np.float32))
        self.entity.zero_all_dofs_velocity()

    def reset(self, box_pos=None, target_pos=None, target_quat=None):
        if box_pos is None:
            box_pos = self.init_qpos[self.obj_qposadr:self.obj_qposadr + 3]
        if target_pos is None:
            target_pos = np.asarray(self.init_qpos[self.obj_qposadr:self.obj_qposadr + 3]) + np.array([0.0, 0.0, 0.22])
        if target_quat is None:
            target_quat = np.array([1.0, 0.0, 0.0, 0.0])
        q = self.init_qpos.copy()
        box_pos_arr = np.asarray(box_pos, dtype=np.float64).copy()
        if self.object_spec is not None:
            box_pos_arr[2] = float(self.object_spec.half_height)
        q[self.obj_qposadr:self.obj_qposadr + 3] = box_pos_arr
        q[self.obj_qposadr + 3:self.obj_qposadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self._set_state(q)
        self.ctrl_cmd = self.init_ctrl.copy()
        self.target_pos = np.asarray(target_pos, dtype=np.float64).copy() + self.goal_offset
        self.target_quat = np.asarray(target_quat, dtype=np.float64).copy()
        self.step_count = 0
        self._last_substep_q = self._arr(self.entity.get_dofs_position()).astype(np.float64)
        self._last_substep_v = self._arr(self.entity.get_dofs_velocity()).astype(np.float64)
        if self.record_full_qpos:
            self._last_substep_qpos = self._arr(self.entity.get_qpos()).astype(np.float64)
        return self.get_obs()

    def _hand_pose(self):
        hand = self.links[self.hand_body_name]
        pos = self._arr(hand.get_pos()).astype(np.float64)
        quat = self._arr(hand.get_quat()).astype(np.float64)
        R = quat_to_mat(quat)
        site_pos = pos + R @ self.site_local_pos
        return site_pos, R

    def get_obs(self):
        q = self._arr(self.entity.get_dofs_position()).astype(np.float64)
        v = self._arr(self.entity.get_dofs_velocity()).astype(np.float64)
        arm_q = q[self.arm_dofadr]
        drv_q = q[self.drv_dofadr]
        box_link = self.links["box"]
        box_pos = self._arr(box_link.get_pos()).astype(np.float64)
        box_quat = self._arr(box_link.get_quat()).astype(np.float64)
        arm_v = v[self.arm_dofadr]
        drv_v = v[self.drv_dofadr]
        # free-joint dofs 13..18: linear (world) + angular (world/local; same as qvel order here)
        box_dof = self.obj_dofadr
        box_lin = v[box_dof:box_dof + 3]
        box_ang = v[box_dof + 3:box_dof + 6]
        gripper_pos, gripper_mat = self._hand_pose()
        obj_mat = quat_to_mat(box_quat)
        target_mat = quat_to_mat(self.target_quat)
        ctrl_minus = np.concatenate([
            self.ctrl_cmd[:7] - arm_q,
            np.array([self.ctrl_cmd[7] / self.profile.gripper_ctrl_scale - drv_q[0]]),
        ])
        obs = np.concatenate([
            arm_q, drv_q, box_pos, box_quat,
            arm_v, drv_v, box_lin, box_ang,
            gripper_pos, gripper_mat.reshape(-1)[3:], obj_mat.reshape(-1)[3:],
            box_pos - gripper_pos,
            self.target_pos - box_pos,
            target_mat.reshape(-1)[:6] - obj_mat.reshape(-1)[:6],
            ctrl_minus,
        ]).astype(np.float32)
        if np.any(self.zero_offset != 0.0):
            obs[0:7] += self.zero_offset.astype(np.float32)
            obs[58:65] -= self.zero_offset.astype(np.float32)
        if np.any(self.target_obs_offset != 0.0):
            obs[49:52] += self.target_obs_offset.astype(np.float32)
        return obs

    def _apply_control_for_substep(self):
        q = self._arr(self.entity.get_dofs_position()).astype(np.float64)
        v = self._arr(self.entity.get_dofs_velocity()).astype(np.float64)
        self._last_substep_q = q.copy()
        self._last_substep_v = v.copy()
        if self.record_full_qpos:
            self._last_substep_qpos = self._arr(self.entity.get_qpos()).astype(np.float64).copy()
        tau = np.zeros(self.n_dofs, dtype=np.float64)
        # Reconstruct MuJoCo actuator forces from compiled params (joint or fixed tendon).
        for i, spec in enumerate(self.act_specs):
            if spec["kind"] == "joint":
                length = q[spec["qadr"]]
                lvel = v[spec["vadr"]]
                f = spec["gain"] * self.ctrl_cmd[i] + spec["b1"] * length + spec["b2"] * lvel
                f = float(np.clip(f, spec["flo"], spec["fhi"]))
                self._act_force[i] = f
                tau[spec["dof"]] += f * spec["gear"]
            else:
                length = 0.0
                lvel = 0.0
                for qadr, dof, coef in spec["wraps"]:
                    length += coef * q[qadr]
                    lvel += coef * v[dof]
                f = spec["gain"] * self.ctrl_cmd[i] + spec["b1"] * length + spec["b2"] * lvel
                f = float(np.clip(f, spec["flo"], spec["fhi"]))
                self._act_force[i] = f
                for qadr, dof, coef in spec["wraps"]:
                    tau[dof] += coef * f * spec["gear"]
        self.last_actuator_force = self._act_force.copy()
        self.entity.control_dofs_force(tau.astype(np.float32), np.arange(self.n_dofs))

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        assert action.shape == (8,), action.shape
        ctrl = self.ctrl_cmd.copy()
        ctrl[:7] = np.clip(
            ctrl[:7] + action[:7] * self.profile.action_scale,
            self.ctrl_low[:7], self.ctrl_high[:7],
        )
        ctrl[7] = np.clip(
            ctrl[7] + action[7] * self.profile.gripper_action_scale,
            self.ctrl_low[7], self.ctrl_high[7],
        )
        self.ctrl_cmd = ctrl
        for _ in range(self.n_substeps):
            self._apply_control_for_substep()
            self.scene.step()
        self.step_count += 1
        box_pos = self._arr(self.links["box"].get_pos()).astype(np.float64)
        pos_err = float(np.linalg.norm(self.target_pos - box_pos))
        return pos_err, self.get_obs()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="xarm7")
    ap.add_argument("--policy", default="logs/exported_policy/xarm7_base/policy.pt")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default=None, help="optional comma-separated seeds")
    ap.add_argument("--max_steps", type=int, default=150)
    ap.add_argument("--check-obs", action="store_true")
    ap.add_argument("--out", default="logs/cross_engine_genesis_xarm7.json")
    args = ap.parse_args()
    prof = get_profile(args.robot)
    policy_path = Path(args.policy)
    if not policy_path.is_absolute():
        policy_path = ROOT / policy_path
    policy = load_policy(policy_path)
    t0 = time.time()
    env = GenesisPickCubeEnv(robot_profile=args.robot)
    print(f"[genesis] scene built in {time.time()-t0:.1f}s")
    if args.check_obs:
        # compare reset obs to MuJoCo native env
        native = prof.make_env()
        init_p = env.init_qpos[env.obj_qposadr:env.obj_qposadr + 3]
        bp = np.asarray(init_p, dtype=np.float64).copy()
        tp = bp + np.array([0.03, 0.03, 0.16])
        obs_g = env.reset(box_pos=bp, target_pos=tp)
        obs_m = native.reset(box_pos=bp, target_pos=tp)
        diff = np.abs(obs_g - obs_m)
        print("[obs parity reset] max", float(diff.max()), "component", int(diff.argmax()))
        for i in range(0, 66, 8):
            print(i, np.round(obs_g[i:i+8], 3), np.round(obs_m[i:i+8], 3))
    seeds = ([int(x) for x in args.seeds.split(",") if x.strip()]
             if args.seeds else [args.seed])
    init_pos = env.init_qpos[env.obj_qposadr:env.obj_qposadr + 3].copy()
    all_seed_stats = []
    all_results = []
    t1 = time.time()
    for seed in seeds:
        rng = np.random.default_rng(seed)
        episodes = [sample_episode_for_profile(rng, init_pos, prof) for _ in range(args.episodes)]
        for ep_i, (bp, tp) in enumerate(episodes):
            obs = env.reset(box_pos=bp, target_pos=tp)
            best_err = 1e9
            done = False
            steps = 0
            err = 99.0
            for t in range(args.max_steps):
                with torch.no_grad():
                    a = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
                err, obs = env.step(a)
                best_err = min(best_err, err)
                steps = t + 1
                if err > 1.0 or not np.all(np.isfinite(obs)):
                    done = True
                    break
            all_results.append({
                "seed": seed,
                "episode": ep_i,
                "final_err": float(err),
                "best_err": float(best_err),
                "steps": steps,
                "done": done,
                "success": bool(err < 0.05),
            })
            if (ep_i + 1) % 10 == 0 or ep_i == 0:
                print(f"[genesis:{args.robot}] seed={seed} ep={ep_i+1} err={err:.3f} "
                      f"best={best_err:.3f} success={err<0.05} elapsed={time.time()-t1:.1f}s")
        sr = [r for r in all_results if r["seed"] == seed]
        all_seed_stats.append({
            "seed": seed,
            "success_final_0.05": float(np.mean([r["success"] for r in sr])),
            "mean_final_err": float(np.mean([r["final_err"] for r in sr])),
        })
    results = all_results
    succ = float(np.mean([r["success"] for r in results]))
    summary = {
        "engine": "genesis_cpu",
        "robot": args.robot,
        "policy": str(policy_path),
        "episodes": args.episodes,
        "seeds": seeds,
        "success_final_0.05": succ,
        "success_episodes": int(sum(r["success"] for r in results)),
        "mean_final_err": float(np.mean([r["final_err"] for r in results])),
        "mean_best_err": float(np.mean([r["best_err"] for r in results])),
        "mean_steps": float(np.mean([r["steps"] for r in results])),
        "per_seed": all_seed_stats,
        "results": results,
        "elapsed_sec": round(time.time() - t1, 2),
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"[genesis] success={succ:.3f} mean_err={summary['mean_final_err']:.3f} saved={out}")


if __name__ == "__main__":
    main()
