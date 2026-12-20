# MuJoCo Menagerie robot assets (subset)

Downloaded from `https://github.com/google-deepmind/mujoco_menagerie` (main snapshot
2026-12-18; exact commit in `MANIFEST.json`). Image/video files were skipped; all MJCF XML,
meshes, README/LICENSE files are present.

| Directory | Robot | DoF / actuators | End-effector / gripper | License |
|---|---|---|---|---|
| `kinova_gen3/` | Kinova Gen3 | 7 arm joints, 7 position actuators | `pinch_site`; no gripper attached (attach Robotiq 2F-85) | BSD-3-Clause |
| `ufactory_xarm7/` | UFactory xArm7 | 7 arm + gripper hand (13 qpos, 8 actuators) | includes xArm gripper (`hand.xml`), `link_tcp` | BSD-3-Clause |
| `kuka_iiwa_14/` | KUKA LBR iiwa 14 | 7 arm joints, 7 actuators | `attachment_site`; no gripper attached | BSD-3-Clause |
| `flexiv_rizon4/` | Flexiv Rizon 4 | 7 arm joints, 7 actuators | flange only; no gripper attached | Apache-2.0 |
| `franka_fr3/` | Franka FR3 | 7 arm joints, 7 actuators | `attachment_site`; no gripper attached | Apache-2.0 |
| `unitree_g1/` | Unitree G1 humanoid | 29 DoF (6 free base + 23 hinge: 7-DoF arms, 3 waist, 6 per leg; 29 actuators) | `g1.xml`; `g1_with_hands.xml` has 43 actuators with articulated hands | BSD-3-Clause |

Exact joints, actuators, sites, keyframes and mesh counts are in `MANIFEST.json`.

Integration notes for sim2sim:
- For arms without a gripper (`kinova_gen3`, `kuka_iiwa_14`, `flexiv_rizon4`, `franka_fr3`),
  attach a parallel-jaw gripper (e.g. Menagerie `robotiq_2f85` or Franka hand) before
  running Panda-style pick-and-place; for Kinova follow the README mount pose.
- xArm7 already includes a gripper hand; load `xarm7.xml`/`scene.xml`. A custom PickCube
  task wrapper `xarm7_pickcube.xml` (adds floor/box/mocap target/gripper site) is generated
  locally from `xarm7.xml` for sim2sim.
- Custom xArm7 task envs live in `src/robot_envs/xarm7_pick.py` (MJX/Playground) and
  `src/robot_envs/xarm7_native.py` (native MuJoCo); train via `src/train_robot_ppo.py`.
- Unitree G1 is a floating-base humanoid (nq=36, nv=35, nu=29, key `stand`), not a fixed
  7-DOF table arm; for 7-DOF arm sim2sim use its left/right arm joints or a fixed-base
  arm-only variant.
