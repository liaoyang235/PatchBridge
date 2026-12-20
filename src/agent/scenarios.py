"""Agent evaluation scenarios (with simulated VLM/perception candidates)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from perturb import ObjectSpec, PRESET_GROUPS, ROBOT_MOUNTS, GroupShift, RobotMountSpec, SpaceShift


@dataclass
class AgentScenario:
    name: str
    instruction: str
    space_shift: SpaceShift
    group_shift: GroupShift
    perception: Dict[str, Any]
    space_id: str = "lab_A"
    space_dirty: bool = False
    sensor_noise: float = 0.0
    notes: str = ""
    realistic_obs: bool = True
    obs_bias: tuple = (0.0, 0.0, 0.0)  # camera/VLM object-pose calibration bias (m)
    obs_noise_std: float = 0.0  # per-axis perception noise std (m)
    object_spec: Optional[ObjectSpec] = None  # geometry/color/density of manipulated object
    robot_mount: Optional[RobotMountSpec] = None  # base mounting pose (horizontal / vertical / tilted)
    mount_adaptation: Optional[Dict[str, Any]] = None  # optional deployment mount compensation config
    robot_id: str = "panda"  # RobotProfile name (e.g. panda, xarm7)
    robot_profile: Optional[Any] = None  # direct RobotProfile override (optional)
    policy_path: Optional[str] = None  # per-scenario base policy override


def _perception(label: str, visual_signature: str, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "scene_summary": f"one object on the table: {label} ({visual_signature})",
        "objects": [
            {
                "obj_id": "box",
                "label": label,
                "visual_signature": visual_signature,
                "candidate_groups": candidates,
            }
        ],
    }


def build_main_suite(sensor_noise: float = 0.0) -> List[AgentScenario]:
    nominal_space = SpaceShift(name="space_nominal")
    zero_off_shift = SpaceShift(
        name="space_zero_offset_0.05",
        zero_offset=(0.05, -0.05, 0.04, -0.04, 0.03, -0.03, 0.025),
    )
    return [
        AgentScenario(
            name="01_space_and_nominal_object",
            instruction="pick and place the green box at the target. Calibrate the workspace first if needed.",
            space_shift=nominal_space,
            group_shift=PRESET_GROUPS["nominal"],
            perception=_perception("green box", "small green cube, matte plastic",
                                   [{"group_id": "nominal", "confidence": 0.95}]),
            sensor_noise=sensor_noise,
            notes="first deployment: calibrate space + nominal group, populate library",
        ),
        AgentScenario(
            name="02_light_slippery_new_group",
            instruction="pick and place the light slippery box at the target.",
            space_shift=nominal_space,
            group_shift=PRESET_GROUPS["light_slippery"],
            perception=_perception("light box", "small pale cube, smooth surface",
                                   [{"group_id": "light_slippery", "confidence": 0.85}]),
            sensor_noise=sensor_noise,
            notes="new object group needing full calibration",
        ),
        AgentScenario(
            name="03_heavy_rough_new_group",
            instruction="pick and place the heavy rough box at the target.",
            space_shift=nominal_space,
            group_shift=PRESET_GROUPS["heavy_rough"],
            perception=_perception("heavy box", "dark cube, textured surface",
                                   [{"group_id": "heavy_rough", "confidence": 0.85}]),
            sensor_noise=sensor_noise,
            notes="new heavy group; analytic patch may need fallback",
        ),
        AgentScenario(
            name="04_compliant_new_group",
            instruction="pick and place the soft compliant box at the target.",
            space_shift=nominal_space,
            group_shift=PRESET_GROUPS["compliant"],
            perception=_perception("soft box", "small blue cube, padded feel",
                                   [{"group_id": "compliant", "confidence": 0.85}]),
            sensor_noise=sensor_noise,
            notes="new compliant group",
        ),
        AgentScenario(
            name="05_light_reuse_instance",
            instruction="pick and place the light box at the target.",
            space_shift=nominal_space,
            group_shift=GroupShift(name="light_slippery_inst2", mass_scale=0.52, friction_scale=0.49),
            perception=_perception("light box", "small pale cube, smooth surface",
                                   [{"group_id": "light_slippery", "confidence": 0.90}]),
            sensor_noise=sensor_noise,
            notes="new instance of an already calibrated group -> reuse after verify",
        ),
        AgentScenario(
            name="06_heavy_reuse_instance",
            instruction="pick and place the heavy box at the target.",
            space_shift=nominal_space,
            group_shift=GroupShift(name="heavy_rough_inst2", mass_scale=5.15, friction_scale=1.47),
            perception=_perception("heavy box", "dark cube, textured surface",
                                   [{"group_id": "heavy_rough", "confidence": 0.90}]),
            sensor_noise=sensor_noise,
            notes="new instance of heavy group -> reuse after verify",
        ),
        AgentScenario(
            name="07_compliant_confused_visual_reuse",
            instruction="pick and place the blue box at the target.",
            space_shift=nominal_space,
            group_shift=GroupShift(
                name="compliant_inst2", mass_scale=2.06, solref_scale=7.8,
                com_offset=(0.0042, 0.0, 0.004), friction_scale=0.82,
            ),
            perception=_perception("blue box", "small blue cube, padded feel (visual similar to pale box)",
                                   [{"group_id": "compliant", "confidence": 0.50},
                                    {"group_id": "light_slippery", "confidence": 0.45}]),
            sensor_noise=sensor_noise,
            notes="visual confusion between compliant/light; mechanical features must decide",
        ),
        AgentScenario(
            name="08_novel_group_needs_calibration",
            instruction="pick and place the medium brown box at the target.",
            space_shift=nominal_space,
            group_shift=GroupShift(name="novel_mid_mass", mass_scale=3.5, friction_scale=1.0),
            perception=_perception("brown box", "medium cube, cardboard",
                                   [{"group_id": "novel_mid_mass", "confidence": 0.60},
                                    {"group_id": "heavy_rough", "confidence": 0.35}]),
            sensor_noise=sensor_noise,
            notes="no matching library entry -> must calibrate and create new entry",
        ),
        AgentScenario(
            name="09_observation_calibration_realistic",
            instruction="pick and place the green box at the target. The camera object-pose estimate may be miscalibrated; "
                        "use the observation-probe-correction loop before relying on the policy.",
            space_shift=nominal_space,
            group_shift=PRESET_GROUPS["nominal"],
            perception=_perception("green box", "small green cube, matte plastic",
                                   [{"group_id": "nominal", "confidence": 0.90}]),
            sensor_noise=sensor_noise,
            notes="realistic observation: policy input has no privileged object pose; biased camera estimate must be calibrated via observe-probe-correct",
            realistic_obs=True,
            obs_bias=(0.05, -0.03, 0.015),
            obs_noise_std=0.003,
            space_id="lab_obs",
        ),
        AgentScenario(
            name="10_space_drift_stale_library",
            instruction="pick and place the green box at the target. The workspace may have changed.",
            space_shift=zero_off_shift,
            group_shift=PRESET_GROUPS["nominal"],
            perception=_perception("green box", "small green cube, matte plastic",
                                   [{"group_id": "nominal", "confidence": 0.90}]),
            space_dirty=True,
            sensor_noise=sensor_noise,
            notes="workspace calibration drift: old library entries must be invalidated and space recalibrated",
        ),
    ]


def build_delay_scenario(sensor_noise: float = 0.0) -> AgentScenario:
    return AgentScenario(
        name="delay_2_steps_limited",
        instruction="pick and place the green box at the target.",
        space_shift=SpaceShift(name="space_delay_2", action_delay_steps=2),
        group_shift=PRESET_GROUPS["nominal"],
        perception=_perception("green box", "small green cube, matte plastic",
                               [{"group_id": "nominal", "confidence": 0.95}]),
        sensor_noise=sensor_noise,
        notes="action delay is identifiable but not statically compensable; agent should report honest failure",
    )


def build_combo_suite(sensor_noise: float = 0.0) -> List[AgentScenario]:
    """Sim2Real-style suites with simultaneous space + group + perception shifts."""
    combo_instruction = (
        "pick and place the green box at the target. The workspace may have "
        "combined calibration errors (actuator strength, joint zero offset, "
        "object mechanics, camera pose bias/noise). Observe the scene image, "
        "calibrate the observation loop and space/group parameters, then verify."
    )
    combos = [
        AgentScenario(
            name="combo_01_light_slippery_kp_zero_camera",
            instruction=combo_instruction,
            space_shift=SpaceShift(
                name="combo_c1_space", actuator_kp_scale=0.7,
                zero_offset=(0.03, -0.02, 0.02, -0.015, 0.01, -0.01, 0.01),
            ),
            group_shift=GroupShift(name="c1_light_slippery", mass_scale=0.52, friction_scale=0.49),
            perception=_perception("light box", "small pale cube, smooth surface",
                                   [{"group_id": "light_slippery", "confidence": 0.85}]),
            sensor_noise=sensor_noise,
            notes="combo: kp x0.7 + zero offset + light slippery + camera bias/noise",
            realistic_obs=True,
            obs_bias=(0.03, -0.02, 0.012),
            obs_noise_std=0.001,
            space_dirty=True,
            space_id="combo_c1",
        ),
        AgentScenario(
            name="combo_02_compliant_kp_zero_camera",
            instruction=combo_instruction,
            space_shift=SpaceShift(
                name="combo_c2_space", actuator_kp_scale=0.8,
                zero_offset=(0.02, -0.015, 0.01, -0.01, 0.005, -0.005, 0.005),
            ),
            group_shift=GroupShift(
                name="c2_compliant", mass_scale=2.0, solref_scale=8.0,
                friction_scale=0.8, com_offset=(0.004, 0.0, 0.004),
            ),
            perception=_perception("soft box", "small blue cube, padded feel",
                                   [{"group_id": "compliant", "confidence": 0.85}]),
            sensor_noise=sensor_noise,
            notes="combo: kp x0.8 + zero offset + compliant + camera bias/noise",
            realistic_obs=True,
            obs_bias=(-0.025, 0.02, -0.01),
            obs_noise_std=0.001,
            space_dirty=True,
            space_id="combo_c2",
        ),
        AgentScenario(
            name="combo_03_heavy_rough_zero_camera",
            instruction=combo_instruction,
            space_shift=SpaceShift(
                name="combo_c3_space", actuator_kp_scale=0.75,
                zero_offset=(0.04, -0.03, 0.02, -0.02, 0.01, -0.01, 0.015),
            ),
            group_shift=GroupShift(name="c3_heavy_rough", mass_scale=5.0, friction_scale=1.5),
            perception=_perception("heavy box", "dark cube, textured surface",
                                   [{"group_id": "heavy_rough", "confidence": 0.85}]),
            sensor_noise=sensor_noise,
            notes="combo: kp x0.75 + zero offset + heavy rough + camera bias/noise",
            realistic_obs=True,
            obs_bias=(0.025, 0.015, 0.01),
            obs_noise_std=0.001,
            space_dirty=True,
            space_id="combo_c3",
        ),
        AgentScenario(
            name="combo_04_nominal_object_kp_zero_camera",
            instruction=combo_instruction,
            space_shift=SpaceShift(
                name="combo_c4_space", actuator_kp_scale=0.75,
                zero_offset=(0.04, -0.03, 0.03, -0.025, 0.02, -0.015, 0.01),
            ),
            group_shift=PRESET_GROUPS["nominal"],
            perception=_perception("green box", "small green cube, matte plastic",
                                   [{"group_id": "nominal", "confidence": 0.90}]),
            sensor_noise=sensor_noise,
            notes="combo: kp x0.75 + large zero offset + nominal group + camera bias/noise",
            realistic_obs=True,
            obs_bias=(0.04, -0.025, 0.015),
            obs_noise_std=0.001,
            space_dirty=True,
            space_id="combo_c4",
        ),
        AgentScenario(
            name="combo_05_light_goal_kp_camera",
            instruction=combo_instruction,
            space_shift=SpaceShift(
                name="combo_c5_space", actuator_kp_scale=0.8,
                zero_offset=(0.015, -0.01, 0.01, -0.01, 0.005, -0.005, 0.005),
            ),
            group_shift=GroupShift(
                name="c5_light_slippery_goal", mass_scale=0.5,
                friction_scale=0.5, goal_offset=(0.0, 0.0, 0.02),
            ),
            perception=_perception("light box", "small pale cube, smooth surface",
                                   [{"group_id": "light_slippery", "confidence": 0.85}]),
            sensor_noise=sensor_noise,
            notes="combo: kp x0.8 + zero offset + light slippery + goal z-offset + camera bias/noise",
            realistic_obs=True,
            obs_bias=(0.02, -0.02, 0.01),
            obs_noise_std=0.001,
            space_dirty=True,
            space_id="combo_c5",
        ),
        AgentScenario(
            name="combo_06_compliant_probe_noise_camera",
            instruction=combo_instruction,
            space_shift=SpaceShift(
                name="combo_c6_space", actuator_kp_scale=0.7,
                zero_offset=(0.025, -0.02, 0.015, -0.015, 0.01, -0.01, 0.01),
            ),
            group_shift=GroupShift(
                name="c6_compliant", mass_scale=2.0, solref_scale=8.0,
                friction_scale=0.8, com_offset=(0.004, 0.0, 0.004),
            ),
            perception=_perception("soft box", "small blue cube, padded feel",
                                   [{"group_id": "compliant", "confidence": 0.85}]),
            sensor_noise=max(sensor_noise, 1.0),
            notes="combo: kp x0.7 + zero offset + compliant + camera bias/noise + probe sensor noise x1",
            realistic_obs=True,
            obs_bias=(-0.03, 0.02, 0.012),
            obs_noise_std=0.001,
            space_dirty=True,
            space_id="combo_c6",
        ),
    ]
    return combos


def build_object_suite(sensor_noise: float = 0.0) -> List[AgentScenario]:
    """Sim2sim object-generalization suite: different shapes/sizes/colors/densities.

    Space and target task stay nominal/shared; each scenario changes the physical
    single rigid object. All scenarios use realistic image observation; base policy
    vs DeepSeek Agent are compared on identical official episodes.
    """
    obj_instruction = (
        "pick and place the object at the target. The manipulated object may differ "
        "in size, shape, mass, or friction from the training cube. Observe the scene "
        "image, calibrate the workspace/observation/object group, then verify."
    )
    specs = [
        dict(
            name="obj_01_green_cube_nominal",
            label="green box", visual="small green cube, matte plastic",
            group_id="nominal", group_shift=PRESET_GROUPS["nominal"],
            object_spec=ObjectSpec("green_cube", "box", (0.02, 0.02, 0.03), (0.0, 1.0, 0.0, 1.0), 1000.0),
        ),
        dict(
            name="obj_02_large_green_cube",
            label="large green box", visual="large green cube, about 35% wider than nominal",
            group_id="large_green_cube",
            group_shift=GroupShift(name="obj_large_cube", mass_scale=1.0, friction_scale=1.0),
            object_spec=ObjectSpec("large_green_cube", "box", (0.027, 0.027, 0.036), (0.15, 0.8, 0.15, 1.0), 500.0),
        ),
        dict(
            name="obj_03_small_blue_cube_light_slippery",
            label="small blue box", visual="small blue cube, smooth surface",
            group_id="small_blue_cube",
            group_shift=GroupShift(name="obj_small_blue", mass_scale=1.0, friction_scale=0.6),
            object_spec=ObjectSpec("small_blue_cube", "box", (0.016, 0.016, 0.024), (0.1, 0.35, 0.95, 1.0), 1000.0),
        ),
        dict(
            name="obj_04_flat_orange_box",
            label="flat orange box", visual="wide flat orange box",
            group_id="flat_orange_box",
            group_shift=GroupShift(name="obj_flat_orange", mass_scale=1.0, friction_scale=1.0),
            object_spec=ObjectSpec("flat_orange_box", "box", (0.032, 0.024, 0.014), (1.0, 0.45, 0.05, 1.0), 1000.0),
        ),
        dict(
            name="obj_05_green_cylinder",
            label="green cylinder", visual="green cylinder standing upright",
            group_id="green_cylinder",
            group_shift=GroupShift(name="obj_green_cyl", mass_scale=1.0, friction_scale=0.8),
            object_spec=ObjectSpec("green_cylinder", "cylinder", (0.022, 0.03, 0.0), (0.1, 0.9, 0.25, 1.0), 1000.0),
        ),
        dict(
            name="obj_06_heavy_red_cube",
            label="heavy red box", visual="dark red cube, dense/heavy",
            group_id="heavy_red_cube",
            group_shift=GroupShift(name="obj_heavy_red", mass_scale=1.0, friction_scale=1.2),
            object_spec=ObjectSpec("heavy_red_cube", "box", (0.022, 0.022, 0.032), (0.95, 0.05, 0.05, 1.0), 2000.0),
        ),
        dict(
            name="obj_07_yellow_sphere",
            label="yellow ball", visual="yellow sphere, smooth round object",
            group_id="yellow_sphere",
            group_shift=GroupShift(name="obj_yellow_sphere", mass_scale=1.0, friction_scale=0.8),
            object_spec=ObjectSpec("yellow_sphere", "sphere", (0.025, 0.0, 0.0), (0.95, 0.9, 0.05, 1.0), 1000.0),
        ),
    ]
    out = []
    for sp in specs:
        out.append(AgentScenario(
            name=sp["name"],
            instruction=f"pick and place the {sp['label']} at the target. " + obj_instruction,
            space_shift=SpaceShift(name="obj_space_nominal"),
            group_shift=sp["group_shift"],
            perception=_perception(sp["label"], sp["visual"],
                                   [{"group_id": sp["group_id"], "confidence": 0.85}]),
            sensor_noise=sensor_noise,
            notes=f"object sim2sim: {sp['object_spec'].to_dict()}",
            realistic_obs=True,
            obs_bias=(0.006, -0.004, 0.003),
            obs_noise_std=0.001,
            space_id="object_lab",
            object_spec=sp["object_spec"],
        ))
    return out


def build_robot_suite(sensor_noise: float = 0.0) -> List[AgentScenario]:
    """Sim2sim robot-embodiment suite: same 7-DOF arm in different mounting poses.

    Uses the same joints/action layout and nominal object while varying base mount
    orientation/position (horizontal table, tilted 45 deg, vertical +/-90 deg).
    Each robot has an isolated space_id so space calibration is fresh per mount.
    Realistic image observation with moderate camera calibration bias.
    """
    robot_instruction = (
        "pick and place the green box at the target. The 7-DOF robot may be mounted "
        "horizontally, tilted, or vertically; calibrate the workspace/observation/object "
        "group for this robot and verify. Report limited honestly if the mounted robot "
        "cannot be compensated by policy weight edits."
    )
    mounts = [
        ("robot_01_horizontal_table", "horizontal_table",
         "robot mounted horizontally on the tabletop"),
        ("robot_02_tilted_x45", "tilted_x45",
         "robot base tilted 45 degrees sideways"),
        ("robot_03_vertical_x90", "vertical_x90",
         "robot mounted vertically, +90 degrees about x"),
        ("robot_04_vertical_x-90", "vertical_x-90",
         "robot mounted vertically, -90 degrees about x"),
    ]
    out = []
    for name, mount_key, desc in mounts:
        mount = ROBOT_MOUNTS[mount_key]
        out.append(AgentScenario(
            name=name,
            instruction=f"pick and place the green box at the target. The robot is {desc}. " + robot_instruction,
            space_shift=SpaceShift(name=f"space_{mount_key}_nominal"),
            group_shift=PRESET_GROUPS["nominal"],
            perception=_perception("green box", "small green cube, matte plastic",
                                   [{"group_id": "nominal", "confidence": 0.90}]),
            sensor_noise=sensor_noise,
            notes=f"robot sim2sim mount: {mount.to_dict()}",
            realistic_obs=True,
            obs_bias=(0.006, -0.004, 0.003),
            obs_noise_std=0.001,
            space_id=f"robot_{mount_key}",
            space_dirty=True,
            robot_mount=mount,
        ))
    return out


def build_robot_assets_suite(sensor_noise: float = 0.0) -> List[AgentScenario]:
    """Sim2sim across genuinely different 7-DOF robot assets.

    Each robot has its own task XML (same PickCube semantics and 66-d/8-d
    interface) and its own PPO-trained base policy.  A shared mid-strength
    calibration shift (reduced actuator gain + joint zero offset + camera-pose
    bias) is applied so the zero-shot base policy needs test-time adaptation.
    Each robot uses an isolated space_id so its workspace calibration is fresh.
    """
    robots = [
        ("xarm7", "ufactory_xarm7", "UFactory xArm7",
         "logs/exported_policy/xarm7_base/policy.pt"),
        ("kinova_gen3", "kinova_gen3", "Kinova Gen3",
         "logs/exported_policy/kinova_gen3_base/policy.pt"),
        ("kuka_iiwa_14", "kuka_iiwa_14", "KUKA iiwa14",
         "logs/exported_policy/kuka_iiwa_14_base/policy.pt"),
        ("flexiv_rizon4", "flexiv_rizon4", "Flexiv Rizon4",
         "logs/exported_policy/flexiv_rizon4_base/policy.pt"),
        ("franka_fr3", "franka_fr3", "Franka FR3",
         "logs/exported_policy/franka_fr3_base/policy.pt"),
        ("unitree_g1", "unitree_g1", "Unitree G1 (fixed-base right arm)",
         "logs/exported_policy/unitree_g1_base/policy.pt"),
    ]
    out = []
    for idx, (rid, model_id, label, policy_path) in enumerate(robots, start=1):
        out.append(AgentScenario(
            name=f"robot_asset_{idx:02d}_{rid}",
            instruction=(
                f"pick and place the green box at the target with the {label} robot arm. "
                "The workspace may have combined actuator-gain / joint-zero-offset / "
                "camera-pose calibration errors; observe the scene, calibrate the "
                "observation loop and space/object parameters, verify, and report "
                "limited honestly if the robot cannot be compensated by policy edits."
            ),
            space_shift=SpaceShift(
                name=f"robot_asset_space_{rid}",
                actuator_kp_scale=0.8,
                zero_offset=(0.03, -0.02, 0.02, -0.015, 0.01, -0.01, 0.01),
            ),
            group_shift=PRESET_GROUPS["nominal"],
            perception=_perception("green box", "small green cube, matte plastic",
                                   [{"group_id": "nominal", "confidence": 0.90}]),
            sensor_noise=sensor_noise,
            notes=f"robot asset sim2sim: {rid} ({model_id}); policy={policy_path}",
            realistic_obs=True,
            obs_bias=(0.03, -0.02, 0.012),
            obs_noise_std=0.001,
            space_id=f"robot_asset_{rid}",
            space_dirty=True,
            robot_id=rid,
            policy_path=policy_path,
        ))
    return out
