# PatchBridge: Zero-Retraining Robot Policy Adaptation via Active Calibration-to-Weight Patch Compilation

**Technical Report**  
**PatchBridge Project**  
Repository: <https://github.com/liaoyang235/PatchBridge>  
Date: December 2026

---

## Abstract

Learned robot manipulation policies are brittle under changes in actuator dynamics, joint encoder calibration, object mechanics, robot embodiment, and simulation engine. Retraining or fine-tuning a policy for every deployment condition is expensive and often impossible. We present **PatchBridge**, a unified zero-retraining test-time adaptation framework for a state-based 66-dimensional observation / 8-dimensional action MLP PickCube policy. PatchBridge combines active system identification, calibration-to-weight patch compilation, verify-before-reuse policy repair, and an LLM Agent (DeepSeek tool calling) that orchestrates probing, candidate editing, verification, and fallback. We evaluate the framework in native MuJoCo across single and combined perturbations, object variations, robot mounting variants, and six distinct robot assets, and we port the policy and evaluation stack to the Genesis Physics engine for cross-engine sim2sim on seven robot profiles. Under strict pooled confirmation (60 episodes), a DeepSeek Agent recovers MuJoCo robot-asset success from 0.047 to 0.942. In Genesis, zero-shot nominal transfer reaches 0.971 mean success, and online Genesis-side adaptation raises shifted robot-asset success from 0.106 base to 0.950 (0.925 with MuJoCo-transferred Agent policies). A paired bootstrap over 120 episodes shows that the large gain over unadapted base policies is statistically significant (robot assets +83.3 percentage points, 95% CI [80.6, 86.0]; cross-robot matrix +33.3 pp, CI [31.1, 35.6]), whereas the online-over-transfer advantage is small and not significant on combo/object scenes (+0.7 pp, CI [-1.0, +2.4]) and moderate/significant on robot assets (+3.5 pp, CI [+1.3, +5.7]). Component ablations reveal strong interaction between observation bias and actuator/encoder compensation. Finally, a unified contact-aware arm-speed and slip-response controller yields the first positive hard-case result (heavy-rough combo 120-episode success 0.025 to 0.158). We also report negative and boundary results—including active group probing and holdout variants—to delineate the capability limits of static weight patches.

**Keywords:** test-time adaptation, sim-to-sim, weight-space programming, active system identification, robot manipulation, LLM agents, MuJoCo, Genesis.

---

## 1. Introduction

A robot policy trained in one nominal simulator or embodiment is typically deployed into a different physical or numerical environment. Mismatch can arise from actuator gain and damping changes, joint zero offsets, latency, camera or object-pose observation bias, object mass/friction/contact compliance, robot mounting pose, robot morphology, or a different physics engine. Domain randomization and robust training reduce this gap [10], [11], but they require access to training and may not cover deployment-time shifts discovered after release.

This work studies a complementary question: given a frozen, already trained MLP policy, how far can we adapt it at test time **without changing its weights through gradient-based retraining**? We use a compact PickCube policy (66-d observation, 8-d action; MLP 66→32→32→32→32→16 with SiLU activations and deterministic action $\tanh(\text{logits}_{:8})$) as a white-box testbed. PatchBridge introduces a pipeline that (i) actively probes the environment to estimate physical and observation calibration parameters, (ii) compiles those parameters into small, auditable weight edits, and (iii) verifies candidate edits on independent episodes before committing them. An LLM Agent coordinates the workflow through tool calls and enforces budget and safety constraints.

Our contributions are:
1. A two-level active calibration and calibration-to-weight patch compiler for space/encoder shifts ($\theta_{\text{space}}$) and observation bias, integrated with verify-before-reuse patch search.
2. A unified multi-robot, object-variation, mount-variation, and LLM Agent evaluation suite, with strict pooled confirmation and statistical analysis.
3. A validated MuJoCo → Genesis cross-engine port (stable explicit servo integration, actuator/tendon reconstruction, curved-primitive collision fix, and per-robot policy mapping) and Genesis-side online adaptation.
4. A systematic ablation and negative-result study covering active group probing, adaptive group candidates, holdout validation, and action-layer heuristics.
5. A contact-aware closed-loop controller (`hold_arm_scale` and slip pause/reclose) that provides a positive hard-case gain, together with a public repository containing code, summaries, policies, and result videos.

---

## 2. Related Work

### 2.1 Simulation, benchmarks, and sim-to-sim

MuJoCo [1] is a widely used rigid-body physics engine; MuJoCo Playground [2] provides the PickCube training task and the MLP architecture we use, while MuJoCo Menagerie [3] supplies robot assets. Genesis [4] is a newer generative/multi-physics engine used here as the cross-engine target. Other simulator stacks surveyed during design include ManiSkill/SAPIEN [5], panda-gym [6], robosuite/LIBERO [7], and Isaac Lab [8]. Domain randomization and dynamics randomization [10], [11] are the standard training-time alternatives to test-time adaptation; reference Franka sim-to-sim adapters (e.g., Isaac Lab to MuJoCo Menagerie) illustrate the practical difficulty of observation/action alignment [12].

### 2.2 LLM agents and code-as-policies

LLM-driven manipulation includes Code as Policies [13], VoxPoser [14], ReKep [15], OmniManip [17], and the Robo-Harness K1 perception-as-tools harness [16], alongside skill/agent frameworks such as Unitree RobotSkills [18], OpenSauce [19], and the Lento/RPent line [9]. These methods typically use language models to write control code, compose skills, or plan with perception tools; PatchBridge differs by using an LLM Agent to orchestrate **low-level weight edits** under explicit physical calibration and strict verification, rather than replacing the low-level policy with generated code.

### 2.3 Weight-space programming, policy libraries, and active calibration

Weight-space programming (WSP) modifies policy weights from deployment rollouts [21], with variants for VLA or JEPA-style representations [22], [23] and community tooling [24]–[26]. Policy/skill libraries such as SRSA [27], APPL [28], and recovery libraries [29] store reusable policies or skills, often requiring fine-tuning after retrieval. Active calibration and physical estimation lines—AP-SysID/VIP-Bench [30], ForceHarness [31], Phys2Real [32], Real2Worlds2Real [33], D&A [34], and WBC-AGILE [35]—estimate physical quantities for planning or conditioning. PatchBridge differs by decomposing calibration into $\theta_{\text{space}}$ and object-group parameters, compiling them into a verifiable patch, caching/verifying reusable patches, and validating cross-engine transfer rather than only within one simulator. We also surveyed Unitree G1 stack components [36] during scoping.

---

## 3. Problem Formulation

Let $\pi_\theta$ be a frozen MLP policy mapping observation $o_t \in \mathbb{R}^{66}$ to action $a_t \in [-1,1]^8$:

$$
a_t = \tanh\!\left(f_\theta(o_t)_{1:8}\right),
\qquad
o_t = \big[q_{\text{arm}}, q_{\text{drv}}, p_{\text{box}}, q_{\text{box}}, \dot q, p_{\text{grip}}, R_{\text{grip}}, R_{\text{box}}, p_{\text{box}}-p_{\text{grip}}, p_{\text{target}}-p_{\text{box}}, \text{ctrl}-q\big].
$$

The environment applies delta joint-position and gripper actions at 50 Hz (control period 0.02 s, 150 steps per episode). Success is defined as the target-object center distance below 0.05 m at the end of the episode. A deployment condition introduces a perturbation $\delta$, producing an environment $E_\delta$ and observation pipeline $O_\delta$. The objective of zero-retraining test-time adaptation is to construct an edited policy $\tilde\pi$ and/or lightweight action transform from a small budget of interactions with $E_\delta$, such that success under $E_\delta$ is maximized without gradient updates to the original policy weights.

We decompose the unknown condition into:
- **Space/embodiment shift** $\theta_{\text{space}}$: actuator kp/kv scale, encoder zero offset, action delay;
- **Observation shift** $b_{\text{obs}}$: object/camera pose bias and observation noise;
- **Object-group shift** $\theta_{\text{group}}$: mass, friction, COM offset, contact compliance, gripper force, goal offset;
- **Embodiment/engine shift**: robot morphology, mounting pose, or simulator dynamics.

---

## 4. Method

### 4.1 Active Space Calibration

We apply small step and chirp perturbations to the arm joints and a gripper open/close cycle. For each joint $j$, the applied torque is modeled as

$$
\tau_j \approx k_{p,j}(u_j - q_j) - k_{v,j}\dot q_j,
$$

where $u_j$ is the commanded actuator target, $q_j$ the encoder reading, and $\dot q_j$ the velocity. Ordinary least squares estimates $k_{p,j}$, $k_{v,j}$, and the encoder zero offset (absorbed into the residual term). We form $\theta_{\text{space}}$ containing `kp_scale`, `kv_scale`, `zero_offset`, `action_delay_steps`, and torque fit residual. To compensate actuator gain scale, the compiler edits the action logit row of each arm output channel:

$$
g_j = \operatorname{clip}\!\left(\left(\frac{1}{\hat k_{p,j}}\right)^{0.75}, 0.5, 3.0\right),
$$

and applies an output-row gain edit when $|\hat k_{p,j} - 1| > 0.15$. Encoder zero-offset compensation is applied in the realistic observation pipeline rather than only as a policy input bias.

### 4.2 Observation Calibration

At a canonical station with known box/target poses, we render the scene and run pixel localization and tactile probes to estimate object-pose bias $\hat b_{\text{obs}} \in \mathbb{R}^3$. We compile a raw observation bias edit affecting object-position, box–gripper relative-position, and target–box relative-position blocks:

$$
\Delta o[9:12] \mathrel{+}= \hat b,\qquad
\Delta o[46:49] \mathrel{+}= \hat b,\qquad
\Delta o[49:52] \mathrel{-}= \hat b.
$$

The realistic observation layer also applies encoder forward-kinematics corrections and observation noise matching the deployment setting.

### 4.3 Active Group Probing and Patch Compilation

When enabled (`--group-calibration`), we run grasp-lift, press, and push probes in the target engine. We estimate object mass from the static torque residual during lift:

$$
\hat m = \frac{|\tau_{\text{hold}} - \tau_{\text{bias}}|}{\text{term}},\qquad
\text{term} = -J_{p,z}^\top,
$$

slip ratio from the box–site displacement discrepancy during lift, friction ratio from push force normalized by $\hat m g$, and contact stiffness from the force–displacement slope during press. The group patch compiler maps relative mass/friction/stiffness/slip features to gripper gain/bias and arm gain edits. We also implemented `theta_group`-conditioned adaptive candidates that add up to eight continuous parameterized edits to the unified search pool; both variants are reported as neutral/negative results in Section 6.6 and remain opt-in.

### 4.4 Strict Confirmation and Patch Search

Patch candidates are evaluated on two disjoint splits: a **search split** (3 seeds × 8 episodes = 24 episodes) used only for ranking candidates, and a **confirmation split** (3 seeds × 20 episodes = 60 episodes) used for acceptance. The search score is

$$
J(\tilde\pi) = \mathrm{SR}(\tilde\pi) + 0.05 \cdot \frac{1}{N}\sum_{i=1}^{N}\exp\!\left(-\frac{e_i}{0.05}\right),
$$

where $\mathrm{SR}$ is final-success rate and $e_i$ is final position error. A candidate is accepted on the confirmation split iff it either:
1. increases success by at least 5% with at least $n_{\min} = \max(2, \lceil 0.05N\rceil)$ net winning episodes and does not worsen mean final error by more than 1 cm; or
2. keeps success non-decreasing, achieves success $\ge 0.25$, and reduces mean final error by at least 2 cm.

The unified edit family contains 18 atomic/composite candidates: gripper gain/bias recipes, arm gain/bias, hidden-layer gain, and group-patch families for heavy/compliant/slip groups. Up to two search rounds are run; non-improving edits are rejected and the best verified policy is restored.

### 4.5 LLM Agent Orchestration

A DeepSeek tool-calling Agent manages the full workflow: selecting probes, compiling patches, inspecting rendered images, maintaining a patch library, deciding whether to reuse or recalibrate, running verify-before-accept, and stopping when a plateau or budget limit is reached. The tool set contains 35 atomic/composite tools (observation calibration, space/group probes, patch compilation, edit proposals, batch verification, policy restoration, mount adaptation, and library operations). Composite tools reduced tool calls by roughly 50% in reported runs; two-stage search/confirm commits reduced selection overfitting.

### 4.6 Cross-Engine Genesis Port

We ported each robot task MJCF to Genesis Physics 1.6.0 CPU backend. Key engineering choices:
- Reconstruct MuJoCo affine position-actuator torques for both joint and fixed-tendon transmissions.
- Use `sim_dt=0.002` (10 substeps/control tick) by default. An earlier `sim_dt=0.005` run produced numerical instability for high-stiffness servos and was archived.
- Use a uniform fine `probe_sim_dt=0.001` for active space probes so high-gain joints do not saturate or drift during identification.
- Flatten MJCFs to per-process standalone XML paths to avoid concurrent-write races; for cylinder/sphere objects, emit a static box tabletop (top at $z=0$) because the Genesis plane geom did not give reliable curved-primitive contact. Reset observation parity against MuJoCo is $\sim 1.3\times 10^{-6}$ and post-contact trajectories agree within a few millimetres in diagnostics.
- Support `--force-robot` with per-profile base-policy mapping for cross-robot matrices.

### 4.7 Contact-Aware Closed-Loop Controller

Static output-layer edits were insufficient for contact-limited scenes, so we added an optional stateful action-layer controller. It uses only deployable observation fields (box–gripper vector $o[46:49]$, box–target vector $o[49:52]$, box height $o[11]$):
- **Holding-phase arm scaling:** once a close command has been seen and the box is within grasp radius while the target is far, arm actions are scaled by `hold_arm_scale` (e.g., 0.5 or 0.7).
- **Slip detection and pause/reclose:** if box–gripper distance increases or box height drops while holding away from target, arm actions are paused and gripper closure is reinforced for a fixed number of steps.
- **Release gate:** suppress opening commands while holding an object far from the target.
- Candidate configurations are selected by the same search → strict confirmation protocol.

---

## 5. Experimental Setup

### 5.1 Suites and metrics

- **Main MuJoCo suite (11 scenarios, seed 0)**: isolated space, delay, group, observation, and library-reuse shifts.
- **Combo suite (6 scenarios, seeds 0/1/2)**: combined actuator gain, zero offset, object group, camera bias/noise.
- **Objects suite (7 scenarios, seeds 0/1/2)**: box/cylinder/sphere geometry, size, mass, friction variation.
- **Robot mounts (4 scenarios, seeds 0/1/2)**: horizontal, tilted 45°, vertical +90°, vertical −90°.
- **Robot assets (6 scenarios, seeds 0/1/2)**: xArm7, Kinova Gen3, KUKA iiwa14, Flexiv Rizon4, Franka FR3, Unitree G1 (plus Panda nominal), with per-robot base policies trained under a shared task interface and a common actuator/zero-offset/camera shift.
- **Cross-engine Genesis**: nominal transfer, shifted robot assets, full combo/objects 13 scenarios, and a 4×4 cross-robot × group/object matrix (xArm7, KUKA iiwa14, Kinova Gen3, Unitree G1 × combo_01, combo_03, obj_02, obj_06).
- **Statistical protocol**: canonical 60 episodes/scenario (seeds 0–2 × 20) plus an independent 60-episode extra split (seeds 3–5 × 20) for 120-episode paired evaluations and 95% paired bootstrap confidence intervals (5,000 resamples).

### 5.2 Baselines

- **RL base**: frozen PickCube MLP policy trained with PPO in MuJoCo Playground.
- **RL + DeepSeek Agent**: PatchBridge adaptation.
- **Agent-only CaP (no RL)**: DeepSeek-generated code-as-policies controller using calibrated servo/tactile primitives.
- **Robo-Harness K1**: frozen-VLM perception-as-tools harness with a single unified camera/prompt config, 600-step horizon, 7200-token output budget, `max_calls=90`, 3 seeds.

---

## 6. Results

### 6.1 MuJoCo sim2sim

| Suite | Scenarios | RL Base | DeepSeek Agent |
|---|---:|---:|---:|
| Main | 11 | 0.414 | **0.541** |
| Combo | 6 | 0.014 | **0.478 ± 0.016** |
| Objects | 7 | 0.469 ± 0.013 | **0.502 ± 0.068** |
| Robot mounts | 4 | 0.250 ± 0.010 | **0.692 ± 0.036** |
| Robot assets | 6 | 0.047 | **0.942** |

Per-robot asset agent success: xArm7 1.000, Kinova Gen3 1.000, KUKA iiwa14 1.000, Flexiv Rizon4 0.767, Franka FR3 0.900, Unitree G1 0.983. Composite tools reduced tool calls from 361 to 150 on main and from 230 to ~115 on combo with zero safety denials in final runs. On mounts, the agent uses mount-adapted policy loading; a direct adapted-policy sweep reaches 0.717 ± 0.021.

### 6.2 Cross-engine MuJoCo → Genesis

Nominal zero-shot base transfer achieves 0.971 mean success across seven robot profiles (Panda 0.900, xArm7 0.983, Kinova 1.000, KUKA 0.950, Rizon4 0.983, FR3 1.000, G1 0.983). Under shifted conditions, 120-episode matched results are:

| Setting | Base | MuJoCo-transferred Agent | Genesis online |
|---|---:|---:|---:|
| Combo + Objects (13 scenarios) | 0.267 | 0.510 | **0.517** |
| Robot assets (6 robots) | 0.117 | 0.915 | **0.950** |
| Cross-robot × group/object matrix (16 cells) | 0.602 | — | **0.935** |

Paired bootstrap results:
- **Combo+Objects:** online − transfer $= +0.7$ pp, 95% CI $[-1.0, +2.4]$ (not significant); online − base $= +25.1$ pp, CI $[+22.6, +27.4]$ (significant). Per-scenario online-over-transfer gains significant on combo_01 (+9.2 pp), obj_02 (+16.7 pp), and obj_05 (+7.5 pp); obj_03 regresses (−7.5 pp).
- **Robot assets:** online − transfer $= +3.5$ pp, CI $[+1.3, +5.7]$ (significant; driven by KUKA +35.0 pp), online − base $= +83.3$ pp, CI $[+80.6, +86.0]$; significant regressions relative to transfer on Rizon4 (−8.3 pp) and G1 (−5.0 pp).
- **Matrix:** online − base $= +33.3$ pp, CI $[+31.1, +35.6]$; all 16 cells are non-decreasing under strict fallback.

### 6.3 Component ablation

| Suite | Base | Observation bias only | theta_space only | Analytic combined | Final online |
|---|---:|---:|---:|---:|---:|
| Robot assets | 0.106 | 0.608 | 0.167 | **0.953** | 0.950 |
| Combo + Objects | 0.262 | 0.286 | 0.264 | 0.456 | **0.517** |

Observation and dynamics/encoder errors exhibit strong interaction: neither factor alone approaches the combined analytic patch on robot assets. MuJoCo-adapted policies already encode shared compensation for common shifts, which explains the modest online-over-transfer margin. Candidate search adds task-specific gains primarily in group/object scenes.

### 6.4 Contact-aware closed-loop controller

The controller was evaluated on canonical online policies with search → strict confirmation → 60 official episodes:

| Cell / Suite | Canonical online | + controller | 120-episode follow-up |
|---|---:|---:|---:|
| Combo + Objects (13) | 0.5167 | **0.5269** | — |
| combo_03 heavy rough | 0.0167 | **0.200** | 0.025 → **0.158** (+13.3 pp; `hold_arm_scale=0.5`) |
| obj_03 small blue slippery | 0.733 | **0.767** | 0.750 → **0.817** (+6.7 pp; `hold_arm_scale=0.7`) |
| KUKA iiwa14 combo_01 (matrix) | 0.667 | **0.683** | 0.692 → **0.750** (+5.8 pp; `hold_arm_scale=0.5`) |
| Robot assets / matrix overall | 0.950 / 0.9271 | 0.950 / **0.9281** | no degradation |

Extra-seed strict confirmation accepted the combo_03 (net +5 wins), obj_03 (net +6), and KUKA combo_01 (net +6) configurations. Selected configurations on combo_02 (`slip_pause_5`) and obj_06 (`gate_d08_scale0.6`) were neutral at 120 episodes (0.058 vs 0.058; 0.833 vs 0.833).

### 6.5 No-RL and external baselines

- **Agent-only CaP (no RL)** multi-seed mean: main 0.303 ± 0.124, combo 0.142 ± 0.045, objects 0.324 ± 0.142, mounts 0.275 ± 0.118, robot assets 0.569 ± 0.027; five-suite mean **0.323**.
- **Robo-Harness K1** multi-seed: overall **14/21 = 0.667**, robot-assets **11/18 = 0.611** (Panda/Kinova 3/3, KUKA/Rizon4/FR3 2/3, xArm7/G1 1/3). Failure taxonomy: success 14, horizon 4, call budget 2, model-ended 1. K1 remains below RL + DeepSeek Agent (0.942) on robot assets and lacks policy-adaptation tools.

### 6.6 Negative results, boundary analysis, and diagnostics

- **Active group probing:** Genesis group probes estimate mass within ~5% (nominal 0.0977 kg, light 0.048 kg, compliant 0.194 kg, heavy 0.477 kg) and separate compliant stiffness (~81 N/m) from nominal (~8 kN/m). However, the fixed group-patch heuristic yields 0.509 vs 0.517 online on the 13-scenario 60-episode benchmark; adaptive `theta_group`-conditioned candidates yield 0.514 vs 0.517, with no adaptive candidate accepted. Group calibration remains opt-in.
- **Holdout validation:** A 30-episode independent holdout false-rejected obj_06 (0.817 → 0.717); a 60-episode recheck confirmed old final 0.733 vs base 0.683. Holdout validation was expanded to 60 episodes and kept opt-in after a 60-episode run rejected a marginal obj_05 gain (0.733 → 0.717 fallback).
- **Pure action-layer heuristics:** 12 release-gate/squeeze/close-hold/EMA candidates gave 0.517 success unchanged on the 13 scenarios (mean error 0.2186 → 0.2125 m) before adding slip-aware arm scaling.
- **Scripted oracle diagnostics** (30 episodes/scenario, native MuJoCo): nominal cube success 0.40; `obj_04_flat_orange_box` 0.00 with mean max lift 4 mm (geometric/gripper reachability boundary); `obj_07_yellow_sphere` 0.23 with max lift 0.165 m but final lift 0.098 m (liftable but slips); compliant/heavy combos liftable (0.11–0.15 m) but contact-limited for learned policies.

---

## 7. Discussion and Limitations

PatchBridge demonstrates that an LLM Agent can orchestrate physically grounded calibration and verification to adapt a frozen policy across substantial shifts and across a physics-engine boundary, with large and statistically significant gains over unadapted base policies. The cross-engine results also motivate a clear distinction between:

1. **Adaptation relative to base:** $+25.1$ pp on combo/objects, $+83.3$ pp on robot assets, $+33.3$ pp on the cross-robot matrix—all statistically significant at 120 episodes.
2. **Adaptation relative to a MuJoCo-transferred Agent:** small and uncertain on combo/objects ($+0.7$ pp, CI crossing zero), moderate on robot assets ($+3.5$ pp, driven by KUKA, with regressions on Rizon4/G1).

This pattern suggests that MuJoCo-adapted policies already encode many of the same compensations as analytic space/observation patches. Genesis-side adaptation is most valuable when a robot demands an engine-specific control correction (e.g., KUKA) or when no adapted policy is available.

Limitations:
- The study uses a single PickCube task and state-based MLP policy; generalization to contact-rich multi-object manipulation, VLA policies, and real hardware is untested.
- Static output-row gain/bias edits and simple action heuristics cannot solve compliant/heavy contact or round-object slip in all cases; the holding-speed controller is a partial remedy.
- The matrix does not yet include a MuJoCo-transferred Agent column for every robot × scenario combination, and cross-engine result videos have not been rendered (MuJoCo videos are provided).
- The negative results for active group patches and small holdout validation are preserved as opt-in modes; future work should learn engine-calibrated group-to-edit mappings or controller-level contact/impedance adaptation.

---

## 8. Conclusion

PatchBridge provides an end-to-end, zero-retraining test-time adaptation pipeline combining active system identification, calibration-to-weight patch compilation, strict verification, LLM-agent orchestration, cross-engine simulation, and a contact-aware controller. It achieves significant and reproducible gains over unadapted policies on MuJoCo, Genesis, and a cross-robot matrix, while honestly characterizing where static weight patches reach their limit. We release the code, algorithms, selected summaries, policies, and result videos to support reproducible research on test-time policy adaptation.

---

## Appendix A. Artifact and Reproducibility

- Core code: `src/` (probes, estimators, patch compiler, agent, Genesis port, action controller).
- Tests: `tests/` (`20 passed, 1 warning`).
- Summaries: `logs/cross_engine_group_shift_summary.json`, `logs/cross_engine_matrix_summary.json`, `logs/cross_engine_ablation_summary.json`, `logs/cross_engine_action_ctrl_summary.json`, `logs/cross_engine_stats_120.json`, `logs/robo_harness_multiseed_summary.json`, `logs/agent_only/multiseed_summary.json`.
- Videos: `logs/videos/sim2sim/` (34 side-by-side MP4s plus GIF previews in `logs/videos/sim2sim/gifs/`).
- Environment: native MuJoCo/Playground stack and a separate Genesis Physics 1.6.0 virtual environment; no API keys are included in the repository; LLM experiments use environment-provided credentials.

## References

[1] E. Todorov, T. Erez, and Y. Tassa. MuJoCo: A physics engine for model-based control. *IROS*, 2012.

[2] Google DeepMind. MuJoCo Playground. RSS 2025. <https://github.com/google-deepmind/mujoco_playground>

[3] Google DeepMind. MuJoCo Menagerie. <https://github.com/google-deepmind/mujoco_menagerie>

[4] Genesis Team. Genesis: A Universal and Generative Physics Engine for Robotics, Embodied AI, and Beyond. 2024. <https://github.com/Genesis-Embodied-AI/Genesis>

[5] ManiSkill3 / SAPIEN. <https://github.com/haosulab/ManiSkill>

[6] panda-gym (PyBullet). <https://github.com/qgallouedec/panda-gym>

[7] robosuite and LIBERO. <https://github.com/ARISE-Initiative/robosuite>, <https://github.com/Lifelong-Robot-Learning/LIBERO>

[8] Isaac Lab. <https://github.com/isaac-sim/IsaacLab>

[9] RLinf / RPent (Lento). <https://github.com/RLinf/RPent>

[10] J. Tobin et al. Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. *IROS*, 2017. arXiv:1703.06907.

[11] X. B. Peng, M. Andrychowicz, W. Zaremba, and P. Abbeel. Sim-to-Real Transfer of Robotic Control with Dynamics Randomization. *ICRA*, 2018. arXiv:1710.06537.

[12] Reference Franka sim2sim deployment: `cagataydev/strands-isaaclab-reach-franka-policy`. <https://huggingface.co/cagataydev/strands-isaaclab-reach-franka-policy>

[13] J. Liang, W. Huang, F. Xia, P. Xu, K. Hausman, B. Ichter, P. Florence, and A. Zeng. Code as Policies: Language Model Programs for Embodied Control. *ICRA*, 2023. arXiv:2209.07753.

[14] W. Huang, C. Wang, R. Zhang, Y. Li, J. Wu, and L. Fei-Fei. VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models. *CoRL*, 2023. arXiv:2307.05973.

[15] W. Huang et al. ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation. *CoRL*, 2024. arXiv:2409.01652.

[16] Robo-Harness K1. <https://github.com/Robo-Harness/k1>

[17] OmniManip. <https://github.com/pmj110119/OmniManip>

[18] Unitree RobotSkills. <https://github.com/unitreerobotics/unitree_robotskills>

[19] OpenSauce. <https://arxiv.org/abs/2612.17072>

[20] SEAM, ReSemAct, and ManiAgent (surveyed LLM-driven manipulation/code-agent lines).

[21] WSP sim2real. <https://arxiv.org/abs/2612.17806>

[22] ALTER (WSP for VLA). <https://arxiv.org/abs/2612.16706>

[23] JEPA-WSP (surveyed weight-space variant).

[24] WSP Toolkit. <https://github.com/encore488/weight-space-manipulator>

[25] MatinKhajavi Weight-Space-Programming. <https://github.com/MatinKhajavi/Weight-Space-Programming>

[26] sim2real WSP logs. <https://github.com/MinahilRaza/sim2realwsp_logs>

[27] SRSA. *ICLR*, 2025 Spotlight. arXiv:2503.04538. <https://github.com/NVlabs/SRSA>

[28] APPL. arXiv:2609.35690. <https://github.com/Agentics-robotics/Agent-Priors-guided-Policy-Learning>

[29] MERL recovery library. arXiv:2606.09630.

[30] AP-SysID / VIP-Bench. arXiv:2612.07122. <https://github.com/hcplab-sysu/AP-SysID>

[31] ForceHarness. arXiv:2611.21099. <https://github.com/showlab/ForceHarness>

[32] Phys2Real. arXiv:2510.11689.

[33] Real2Worlds2Real. arXiv:2611.31098. <https://github.com/real2worlds2real/real2worlds2real>

[34] D&A. arXiv:2611.03622.

[35] WBC-AGILE / AGILE. arXiv:2603.20147. <https://github.com/nvidia-isaac/WBC-AGILE>

[36] Unitree G1 development stack: `unitree_sdk2_python`, `unitree_ros2`, `unitree_mujoco`, `unitree_rl_gym`, `unitree_rl_lab`, `unitree_lerobot`, `xr_teleoperate`. <https://github.com/unitreerobotics>
