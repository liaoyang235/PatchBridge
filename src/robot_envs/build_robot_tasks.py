"""Assemble PickCube task XMLs for additional 7-DOF Menagerie robot arms.

Each generated XML reuses the UFactory xArm7 gripper hand (meshes, tendon,
equality constraints, actuator) attached to the target robot flange, plus the
same table/box/mocap target as xarm7_pickcube.xml.  A ready-to-grasp home pose
is solved with damped least-squares IK for a canonical downward gripper.
"""
from __future__ import annotations

import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
MEN = ROOT / "third_party" / "mujoco_menagerie"
XARM_TASK = MEN / "ufactory_xarm7" / "xarm7_pickcube.xml"
XARM_ASSETS = MEN / "ufactory_xarm7" / "assets"

HAND_MESHES = [
    "base_link", "left_outer_knuckle", "left_finger", "left_inner_knuckle",
    "right_outer_knuckle", "right_finger", "right_inner_knuckle",
]

G1_DIR = "unitree_g1"
G1_SRC = "g1.xml"
G1_OUT = "g1_pickcube.xml"
G1_ARM_JOINTS = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

ROBOT_SPECS = {
    "kinova_gen3": dict(
        dir="kinova_gen3", src="gen3.xml", out="gen3_pickcube.xml",
        arm_joints=[f"joint_{i}" for i in range(1, 8)],
        site="pinch_site", base_body="base_link",
    ),
    "kuka_iiwa_14": dict(
        dir="kuka_iiwa_14", src="iiwa14.xml", out="iiwa14_pickcube.xml",
        arm_joints=[f"joint{i}" for i in range(1, 8)],
        site="attachment_site", base_body="base",
    ),
    "flexiv_rizon4": dict(
        dir="flexiv_rizon4", src="flexiv_rizon4.xml", out="rizon4_pickcube.xml",
        arm_joints=[f"joint{i}" for i in range(1, 8)],
        site=None, parent_body="link7",
        attach_pos=(0.0, 0.0, 0.09), attach_quat=(1.0, 0.0, 0.0, 0.0),
        base_body="base",
    ),
    "franka_fr3": dict(
        dir="franka_fr3", src="fr3.xml", out="fr3_pickcube.xml",
        arm_joints=[f"fr3_joint{i}" for i in range(1, 8)],
        site="attachment_site", base_body="base",
    ),
}

R_DOWN = np.diag([-1.0, 1.0, -1.0])


def _quat_mul_wxyz(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = Rotation.from_quat([a[1], a[2], a[3], a[0]])
    rb = Rotation.from_quat([b[1], b[2], b[3], b[0]])
    q = (ra * rb).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], float)


def _find_parent_map(root):
    parent = {c: p for p in root.iter() for c in p}
    return parent


def _find_body_with_child(root, tag_names: List[str], attr_val=None, child_attr=None):
    for body in root.iter("body"):
        if body.attrib.get("name") in tag_names:
            return body
        for c in body:
            if c.tag in tag_names:
                if child_attr is None or (attr_val is not None and c.attrib.get(child_attr) == attr_val):
                    return body
    return None


def _transform_hand(hand_el: ET.Element) -> ET.Element:
    hand = copy.deepcopy(hand_el)
    pad_params = {
        "pad_box1": dict(friction="0.7", rgba="0.0 0.1 0.7 1"),
        "pad_box2": dict(friction="0.6", rgba="0.0 0.5 0.5 1"),
    }
    for el in hand.iter():
        cls = el.attrib.pop("class", None)
        if el.tag == "geom":
            if "mesh" in el.attrib:
                old = el.attrib["mesh"]
                el.attrib["mesh"] = f"xg_{old}"
                el.attrib.setdefault("type", "mesh")
                el.attrib["material"] = "xg_black"
            if cls == "visual":
                el.attrib.update(dict(type="mesh", contype="0", conaffinity="0", group="2"))
            elif cls in pad_params:
                p = pad_params[cls]
                el.attrib.update(dict(
                    type="box", friction=p["friction"], solimp="0.9 0.95 0.005",
                    solref="0.01 1", mass="0", priority="1",
                    size="0.015 0.002 0.0095", rgba=p["rgba"],
                ))
        elif el.tag == "joint":
            if cls == "driver":
                el.attrib.update(dict(range="0 0.85", armature="0.005", damping="0.1",
                                      solreflimit="0.005 1"))
            elif cls == "follower":
                el.attrib.update(dict(range="0 0.85", solreflimit="0.005 1"))
            elif cls == "spring_link":
                el.attrib.update(dict(range="0 0.85", stiffness="0.05",
                                      springref="2.62", damping="0.00125"))
    # Make sure geometry attributes that were inherited from the xArm defaults exist.
    for g in hand.iter("geom"):
        if "mesh" not in g.attrib and "type" not in g.attrib:
            g.attrib["type"] = "box"
    return hand


def _ik_solve(model, arm_qadr, site_id, target_pos, target_rot, q_init, lo, hi,
              max_iter=150, lam=2e-2, rot_weight=0.35):
    """Damped least-squares IK on a scratch MjData (model copy not needed)."""
    d = mujoco.MjData(model)
    q = np.asarray(q_init, dtype=float).copy()
    eps = 1e-5

    def fk(qv):
        d.qpos[:] = 0.0
        d.qpos[arm_qadr] = qv
        mujoco.mj_kinematics(model, d)
        return d.site_xpos[site_id].copy(), d.site_xmat[site_id].reshape(3, 3).copy()

    for _ in range(max_iter):
        pos, rot = fk(q)
        ep = target_pos - pos
        er = Rotation.from_matrix(target_rot @ rot.T).as_rotvec()
        if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 2e-3:
            break
        err = np.concatenate([ep, rot_weight * er])
        J = np.zeros((6, len(q)))
        for j in range(len(q)):
            q2 = q.copy(); q2[j] += eps
            p2, r2 = fk(q2)
            J[:3, j] = (p2 - pos) / eps
            J[3:, j] = Rotation.from_matrix(r2 @ rot.T).as_rotvec() / eps
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), err)
        n = np.linalg.norm(dq)
        if n > 0.25:
            dq *= 0.25 / n
        q = np.clip(q + dq, lo, hi)
    pos, rot = fk(q)
    ep = float(np.linalg.norm(target_pos - pos))
    er = float(np.linalg.norm(Rotation.from_matrix(target_rot @ rot.T).as_rotvec()))
    return q, ep, er


def _ik_with_restarts(model, arm_qadr, site_id, target_pos, target_rot, seeds):
    lo = np.array([model.jnt_range[model.joint(j).id][0] for j in []])
    arm_names = None
    n = len(arm_qadr)
    lo = np.full(n, -6.28319); hi = np.full(n, 6.28319)
    for jid in range(model.njnt):
        adr = model.jnt_qposadr[jid]
        for k, a in enumerate(arm_qadr):
            if adr == a:
                if model.jnt_limited[jid] and model.jnt_range[jid][1] > model.jnt_range[jid][0]:
                    lo[k], hi[k] = model.jnt_range[jid]
                else:
                    lo[k], hi[k] = -6.28319, 6.28319
    for k in range(n):
        clo, chi = model.actuator_ctrlrange[k]
        if chi > clo:
            lo[k] = max(lo[k], clo); hi[k] = min(hi[k], chi)
    best = None
    for s in seeds:
        q, ep, er = _ik_solve(model, arm_qadr, site_id, target_pos, target_rot, s, lo, hi)
        score = ep + 0.1 * er
        if best is None or score < best[0]:
            best = (score, q, ep, er)
        if ep < 1e-3 and er < 1e-2:
            break
    return best[1], best[2], best[3]


def build_task(profile_name: str, box_x: float = 0.5, home_x: float = 0.40,
               home_z: float = 0.38):
    spec = ROBOT_SPECS[profile_name]
    robot_dir = MEN / spec["dir"]
    src_path = robot_dir / spec["src"]
    assets_dir = robot_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    out_path = robot_dir / spec["out"]

    # original model metadata (home qpos, attachment site)
    orig_model = mujoco.MjModel.from_xml_path(str(src_path))
    orig_home = np.array(orig_model.keyframe("home").qpos, dtype=float)
    if len(orig_home) != 7:
        raise RuntimeError(f"{profile_name}: expected 7 arm qpos in home, got {len(orig_home)}")

    if spec.get("site"):
        sid = orig_model.site(spec["site"]).id
        parent_bid = int(orig_model.site_bodyid[sid])
        parent_body_name = orig_model.body(parent_bid).name
        att_pos = np.array(orig_model.site_pos[sid], dtype=float)
        site_quat = np.array(orig_model.site_quat[sid], dtype=float)
    else:
        parent_body_name = spec["parent_body"]
        att_pos = np.array(spec["attach_pos"], dtype=float)
        site_quat = np.array(spec["attach_quat"], dtype=float)

    # copy hand mesh assets with xg_ prefix
    for m in HAND_MESHES:
        src = XARM_ASSETS / f"{m}.stl"
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copyfile(src, assets_dir / f"xg_{m}.stl")

    # parse target XML and source hand
    tree = ET.parse(src_path)
    root = tree.getroot()
    src_tree = ET.parse(XARM_TASK)
    src_root = src_tree.getroot()
    hand_src = None
    for b in src_root.iter("body"):
        if b.attrib.get("name") == "xarm_gripper_base_link":
            hand_src = b
            break
    assert hand_src is not None
    hand = _transform_hand(hand_src)
    hand_quat = _quat_mul_wxyz(site_quat, np.array([0.0, 0.0, 0.0, 1.0]))
    hand.attrib["pos"] = " ".join(f"{v:.6f}" for v in att_pos)
    hand.attrib["quat"] = " ".join(f"{v:.8f}" for v in hand_quat)

    # attach under parent body
    parent_el = None
    for b in root.iter("body"):
        if b.attrib.get("name") == parent_body_name:
            parent_el = b
            break
    if parent_el is None:
        raise RuntimeError(f"parent body {parent_body_name} not found in {src_path}")
    parent_el.append(hand)

    # assets: materials + meshes
    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")
    ET.SubElement(asset_el, "material", name="xg_black", rgba="0.149 0.149 0.149 1")
    ET.SubElement(asset_el, "material", name="xg_white", rgba="1 1 1 1")
    for m in HAND_MESHES:
        ET.SubElement(asset_el, "mesh", name=f"xg_{m}", file=f"xg_{m}.stl")

    # option timestep/solver settings
    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option"); root.insert(0, opt)
    opt.attrib["timestep"] = "0.005"
    opt.attrib.setdefault("integrator", "implicitfast")
    opt.attrib["iterations"] = "5"
    opt.attrib["ls_iterations"] = "8"

    # worldbody extras: floor, box, mocap target, light
    wb = root.find("worldbody")
    if wb is None:
        raise RuntimeError("no worldbody")
    ET.SubElement(wb, "light", name="xg_top", pos="0 0 2", mode="trackcom")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="0 0 0.05",
                  rgba="0.8 0.8 0.8 1", contype="1", conaffinity="1",
                  friction="1 .03 .003")
    box_el = ET.SubElement(wb, "body", name="box", pos=f"{box_x:.4f} 0 0.03")
    ET.SubElement(box_el, "freejoint")
    ET.SubElement(box_el, "geom", name="box", type="box", size="0.02 0.02 0.03",
                  condim="3", friction="1 .03 .003", rgba="0 1 0 1",
                  contype="2", conaffinity="1", solref="0.01 1")
    mocap_el = ET.SubElement(wb, "body", name="mocap_target", mocap="true")
    ET.SubElement(mocap_el, "geom", type="box", size="0.02 0.02 0.03",
                  rgba="1 0 0 0.2", contype="0", conaffinity="0")

    # contact excludes for hand linkages
    contact_el = root.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(root, "contact")
    for a, b in [
        ("right_inner_knuckle", "right_outer_knuckle"),
        ("right_inner_knuckle", "right_finger"),
        ("left_inner_knuckle", "left_outer_knuckle"),
        ("left_inner_knuckle", "left_finger"),
    ]:
        ET.SubElement(contact_el, "exclude", body1=a, body2=b)
    if profile_name == "kinova_gen3":
        ET.SubElement(contact_el, "exclude", body1="base_link", body2="shoulder_link")

    # tendon / equality / actuator
    tendon_el = root.find("tendon")
    if tendon_el is None:
        tendon_el = ET.SubElement(root, "tendon")
    fixed = ET.SubElement(tendon_el, "fixed", name="split")
    ET.SubElement(fixed, "joint", joint="right_driver_joint", coef="0.5")
    ET.SubElement(fixed, "joint", joint="left_driver_joint", coef="0.5")
    eq_el = root.find("equality")
    if eq_el is None:
        eq_el = ET.SubElement(root, "equality")
    ET.SubElement(eq_el, "connect", anchor="0 0.015 0.015",
                  body1="right_finger", body2="right_inner_knuckle", solref="0.005 1")
    ET.SubElement(eq_el, "connect", anchor="0 -0.015 0.015",
                  body1="left_finger", body2="left_inner_knuckle", solref="0.005 1")
    ET.SubElement(eq_el, "joint", joint1="left_driver_joint", joint2="right_driver_joint",
                  polycoef="0 1 0 0 0", solref="0.005 1")
    act_el = root.find("actuator")
    if act_el is None:
        act_el = ET.SubElement(root, "actuator")
    ET.SubElement(act_el, "general", name="gripper", tendon="split",
                  forcerange="-50 50", ctrlrange="0 255", biastype="affine",
                  gainprm="0.333", biasprm="0 -100 -10")

    # KUKA iiwa14: add armature/damping and finite torque limits so random
    # exploration near contacts does not trigger solver instability.
    if profile_name == "kuka_iiwa_14":
        for el in root.iter("joint"):
            cls = el.attrib.get("class", "")
            if cls.startswith("joint"):
                el.attrib["damping"] = "2.0"
                el.attrib["armature"] = "0.1"
        for d in root.iter("default"):
            if d.attrib.get("class") == "iiwa":
                for c in d:
                    if c.tag == "joint":
                        c.attrib["damping"] = "2.0"
                        c.attrib["armature"] = "0.1"
        for a in act_el:
            if a.attrib.get("joint"):
                a.attrib["forcerange"] = "-120 120"

    # placeholder keyframe (arm home + hand zeros + box)
    kf_el = root.find("keyframe")
    if kf_el is not None:
        root.remove(kf_el)
    kf_el = ET.SubElement(root, "keyframe")
    qpos_arm = orig_home[:7].copy()
    hand_q = np.zeros(6)
    box_q = np.array([box_x, 0.0, 0.03, 1.0, 0.0, 0.0, 0.0])
    qpos_full = np.concatenate([qpos_arm, hand_q, box_q])
    ctrl_full = np.concatenate([qpos_arm, [0.0]])
    ET.SubElement(kf_el, "key", name="home",
                  qpos=" ".join(f"{v:.8f}" for v in qpos_full),
                  ctrl=" ".join(f"{v:.8f}" for v in ctrl_full))

    # ensure unbounded arm joints have a usable actuator ctrlrange
    for act in act_el.findall("position") + act_el.findall("general"):
        cr = act.attrib.get("ctrlrange")
        if cr is None:
            # only patch arm actuators (joint attribute present), not the tendon gripper
            if "joint" in act.attrib:
                act.attrib["ctrlrange"] = "-6.28319 6.28319"
        else:
            vals = [float(x) for x in cr.split()]
            if len(vals) == 2 and vals[1] <= vals[0] and "joint" in act.attrib:
                act.attrib["ctrlrange"] = "-6.28319 6.28319"

    # write temp and load to solve IK
    tmp_path = robot_dir / f"_tmp_{spec['out']}"
    tree.write(tmp_path, encoding="unicode")
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp_path))
        d = mujoco.MjData(m)
        arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in spec["arm_joints"]])
        site_id = m.site("gripper").id
        seeds = []
        # seeds: original home, zeros, plus deterministic offsets
        seeds.append(orig_home[:7])
        seeds.append(np.zeros(7))
        rng = np.random.default_rng(0)
        for _ in range(12):
            seeds.append(rng.uniform(-1.2, 1.2, 7))
        # solve home pose; try downward-gripper yaw rotations around world z
        target_home = np.array([home_x, 0.0, home_z])
        best_home = None
        for yaw in (0.0, 90.0, 180.0, 270.0):
            R_try = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ R_DOWN
            qq, ep, er = _ik_with_restarts(
                m, arm_qadr, site_id, target_home, R_try, seeds
            )
            score = ep + 0.05 * er
            if best_home is None or score < best_home[0]:
                best_home = (score, yaw, R_try, qq, ep, er)
            if ep < 1e-3 and er < 1e-2:
                break
        _, best_yaw, R_target, q_home, ep_home, er_home = best_home
        # verify reachability of grasp center near box
        test_targets = [
            np.array([box_x, 0.0, 0.045]),
            np.array([box_x + 0.12, 0.10, 0.05]),
            np.array([box_x - 0.12, -0.10, 0.05]),
        ]
        reach = []
        for tt in test_targets:
            qq, ep, er = _ik_with_restarts(m, arm_qadr, site_id, tt, R_target,
                                           [q_home] + seeds[:4])
            reach.append((round(ep, 4), round(er, 4)))
        # update keyframe with solved home
        d = mujoco.MjData(m)
        d.qpos[:] = qpos_full.copy()
        d.qpos[arm_qadr] = q_home
        mujoco.mj_forward(m, d)
        # collisions at home with floor?
        floor_contacts = 0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = m.geom(c.geom1).name, m.geom(c.geom2).name
            if "floor" in (g1, g2):
                floor_contacts += 1
        print(f"[{profile_name}] yaw={best_yaw} home ep={ep_home:.4f} er={er_home:.4f} "
              f"reach={reach} floor_contacts={floor_contacts} q={np.round(q_home,3)}")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    # final XML rewrite with solved q_home
    new_qpos = np.concatenate([q_home, hand_q, box_q])
    new_ctrl = np.concatenate([q_home, [0.0]])
    for key in kf_el.findall("key"):
        kf_el.remove(key)
    ET.SubElement(kf_el, "key", name="home",
                  qpos=" ".join(f"{v:.8f}" for v in new_qpos),
                  ctrl=" ".join(f"{v:.8f}" for v in new_ctrl))
    tree.write(out_path, encoding="unicode")
    print("wrote", out_path)
    return out_path


def build_g1_task(box_x: float = 0.35, torso_pos=(0.18, 0.0, 0.17),
                  home_x: float = 0.25, home_z: float = 0.30):
    """Build a fixed-base Unitree G1 right-arm PickCube task.

    Keeps the G1 torso + right 7-DOF arm (29-DoF humanoid reduced to its right
    manipulation arm with a fixed torso mount), attaches the shared xArm hand at
    the right wrist, and solves a downward-parking home pose with IK.
    """
    robot_dir = MEN / G1_DIR
    src_path = robot_dir / G1_SRC
    assets_dir = robot_dir / "assets"
    out_path = robot_dir / G1_OUT

    orig_tree = ET.parse(src_path)
    orig_root = orig_tree.getroot()
    torso_src = None
    for b in orig_root.iter("body"):
        if b.attrib.get("name") == "torso_link":
            torso_src = b
            break
    assert torso_src is not None

    # Build a new minimal MJCF root reusing G1 defaults/assets
    root = ET.Element("mujoco", model="g1_pickcube")
    for tag in ("compiler", "default", "asset"):
        el = orig_root.find(tag)
        if el is not None:
            root.append(copy.deepcopy(el))
    opt = ET.SubElement(root, "option")
    opt.attrib.update(dict(timestep="0.005", integrator="implicitfast",
                           iterations="5", ls_iterations="8"))
    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", name="xg_top", pos="0 0 2", mode="trackcom")

    # torso becomes a fixed root body; keep only its right arm child
    torso = copy.deepcopy(torso_src)
    torso.attrib["name"] = "torso_link"
    torso.attrib["pos"] = " ".join(f"{v:.6f}" for v in torso_pos)
    torso.attrib["quat"] = "1 0 0 0"
    torso.attrib["childclass"] = "g1"
    for c in list(torso):
        if c.tag in ("joint", "freejoint"):
            torso.remove(c)
        elif c.tag == "body" and c.attrib.get("name") != "right_shoulder_pitch_link":
            torso.remove(c)
    wb.append(torso)

    # copy hand meshes
    for m in HAND_MESHES:
        shutil.copyfile(XARM_ASSETS / f"{m}.stl", assets_dir / f"xg_{m}.stl")
    asset_el = root.find("asset")
    ET.SubElement(asset_el, "material", name="xg_black", rgba="0.149 0.149 0.149 1")
    ET.SubElement(asset_el, "material", name="xg_white", rgba="1 1 1 1")
    for m in HAND_MESHES:
        ET.SubElement(asset_el, "mesh", name=f"xg_{m}", file=f"xg_{m}.stl")

    # attach hand at right wrist (mesh extends along local +x)
    wrist = None
    for b in torso.iter("body"):
        if b.attrib.get("name") == "right_wrist_yaw_link":
            wrist = b
            break
    assert wrist is not None
    src_tree = ET.parse(XARM_TASK)
    hand_src = None
    for b in src_tree.getroot().iter("body"):
        if b.attrib.get("name") == "xarm_gripper_base_link":
            hand_src = b
            break
    hand = _transform_hand(hand_src)
    # rotate hand local +z (approach) to wrist local +x; compose with hand's own 180z
    R_att = Rotation.from_euler("y", 90.0, degrees=True).as_matrix()
    q_att_xyzw = Rotation.from_matrix(R_att).as_quat()
    q_att = np.array([q_att_xyzw[3], q_att_xyzw[0], q_att_xyzw[1], q_att_xyzw[2]])
    q_hand = _quat_mul_wxyz(q_att, np.array([0.0, 0.0, 0.0, 1.0]))
    hand.attrib["pos"] = "0.100 0 0"
    hand.attrib["quat"] = " ".join(f"{v:.8f}" for v in q_hand)
    wrist.append(hand)

    # floor/box/mocap
    ET.SubElement(wb, "geom", name="floor", type="plane", size="0 0 0.05",
                  rgba="0.8 0.8 0.8 1", contype="1", conaffinity="1",
                  friction="1 .03 .003")
    box_el = ET.SubElement(wb, "body", name="box", pos=f"{box_x:.4f} 0 0.03")
    ET.SubElement(box_el, "freejoint")
    ET.SubElement(box_el, "geom", name="box", type="box", size="0.02 0.02 0.03",
                  condim="3", friction="1 .03 .003", rgba="0 1 0 1",
                  contype="2", conaffinity="1", solref="0.01 1")
    mocap_el = ET.SubElement(wb, "body", name="mocap_target", mocap="true")
    ET.SubElement(mocap_el, "geom", type="box", size="0.02 0.02 0.03",
                  rgba="1 0 0 0.2", contype="0", conaffinity="0")

    # contact excludes
    contact_el = ET.SubElement(root, "contact")
    for a, b in [
        ("right_inner_knuckle", "right_outer_knuckle"),
        ("right_inner_knuckle", "right_finger"),
        ("left_inner_knuckle", "left_outer_knuckle"),
        ("left_inner_knuckle", "left_finger"),
    ]:
        ET.SubElement(contact_el, "exclude", body1=a, body2=b)

    # tendons/equalities/actuators
    tendon_el = ET.SubElement(root, "tendon")
    fixed = ET.SubElement(tendon_el, "fixed", name="split")
    ET.SubElement(fixed, "joint", joint="right_driver_joint", coef="0.5")
    ET.SubElement(fixed, "joint", joint="left_driver_joint", coef="0.5")
    eq_el = ET.SubElement(root, "equality")
    ET.SubElement(eq_el, "connect", anchor="0 0.015 0.015",
                  body1="right_finger", body2="right_inner_knuckle", solref="0.005 1")
    ET.SubElement(eq_el, "connect", anchor="0 -0.015 0.015",
                  body1="left_finger", body2="left_inner_knuckle", solref="0.005 1")
    ET.SubElement(eq_el, "joint", joint1="left_driver_joint", joint2="right_driver_joint",
                  polycoef="0 1 0 0 0", solref="0.005 1")

    act_el = ET.SubElement(root, "actuator")
    g1_act = orig_root.find("actuator")
    by_name = {a.attrib.get("name"): a for a in g1_act}
    for jn in G1_ARM_JOINTS:
        act_el.append(copy.deepcopy(by_name[jn]))
    ET.SubElement(act_el, "general", name="gripper", tendon="split",
                  forcerange="-50 50", ctrlrange="0 255", biastype="affine",
                  gainprm="0.333", biasprm="0 -100 -10")

    # placeholder keyframe: arm zeros + hand zeros + box
    kf_el = ET.SubElement(root, "keyframe")
    hand_q = np.zeros(6)
    box_q = np.array([box_x, 0.0, 0.03, 1.0, 0.0, 0.0, 0.0])
    orig_q = np.zeros(7)
    new_q = np.concatenate([orig_q, hand_q, box_q])
    new_c = np.concatenate([orig_q, [0.0]])
    ET.SubElement(kf_el, "key", name="home",
                  qpos=" ".join(f"{v:.8f}" for v in new_q),
                  ctrl=" ".join(f"{v:.8f}" for v in new_c))

    tree = ET.ElementTree(root)
    tmp_path = robot_dir / "_tmp_g1_pickcube.xml"
    tree.write(tmp_path, encoding="unicode")
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp_path))
        arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in G1_ARM_JOINTS])
        site_id = m.site("gripper").id
        rng = np.random.default_rng(0)
        seeds = [np.zeros(7)] + [rng.uniform(-1.2, 1.2, 7) for _ in range(25)]
        target_home = np.array([home_x, 0.0, home_z])
        best_home = None
        for yaw in (0.0, 90.0, 180.0, 270.0):
            R_try = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ R_DOWN
            qq, ep, er = _ik_with_restarts(m, arm_qadr, site_id, target_home, R_try, seeds)
            # reject solutions violating joint limits (helper clips anyway)
            score = ep + 0.05 * er
            if best_home is None or score < best_home[0]:
                best_home = (score, yaw, R_try, qq, ep, er)
            if ep < 1e-3 and er < 1e-2:
                break
        _, best_yaw, R_target, q_home, ep_home, er_home = best_home
        test_targets = [
            np.array([box_x, 0.0, 0.045]),
            np.array([box_x + 0.08, 0.08, 0.05]),
            np.array([box_x - 0.08, -0.08, 0.05]),
        ]
        reach = []
        for tt in test_targets:
            qq, ep, er = _ik_with_restarts(m, arm_qadr, site_id, tt, R_target,
                                           [q_home] + seeds[:4])
            reach.append((round(ep, 4), round(er, 4)))
        print(f"[unitree_g1] yaw={best_yaw} home ep={ep_home:.4f} er={er_home:.4f} "
              f"reach={reach} q={np.round(q_home,3)}")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    new_q = np.concatenate([q_home, hand_q, box_q])
    new_c = np.concatenate([q_home, [0.0]])
    for key in kf_el.findall("key"):
        kf_el.remove(key)
    ET.SubElement(kf_el, "key", name="home",
                  qpos=" ".join(f"{v:.8f}" for v in new_q),
                  ctrl=" ".join(f"{v:.8f}" for v in new_c))
    tree.write(out_path, encoding="unicode")
    print("wrote", out_path)
    return out_path

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", default="kinova_gen3,kuka_iiwa_14,flexiv_rizon4,franka_fr3")
    ap.add_argument("--box_x", type=float, default=0.5)
    ap.add_argument("--home_x", type=float, default=0.40)
    ap.add_argument("--home_z", type=float, default=0.38)
    args = ap.parse_args()
    for name in [x.strip() for x in args.robots.split(",") if x.strip()]:
        if name == "unitree_g1":
            build_g1_task()
        else:
            build_task(name, box_x=args.box_x, home_x=args.home_x, home_z=args.home_z)

