# Research Summary — Zero-Retraining Test-Time Adaptation and Cross-Engine Sim2Sim

Updated 2026-12-20.

## 1. Goal and method

Zero-retraining test-time adaptation of a 66-d observation / 8-d action MLP PickCube policy
via unified active calibration, calibration-to-weight patch compilation, strict verify-before-
reuse, and a DeepSeek tool-calling Agent. No per-robot fine-tuning; all comparisons use
DeepSeek (rule-based agents excluded from reported comparisons).

Pipeline:
1. Active space system-ID probe (joint steps + chirp) -> torque regression -> kp/kv scales,
   encoder zero offset, action delay; analytic output-row kp patch + encoder correction.
2. Canonical-station observation-bias calibration -> observation patch.
3. Optional active group probe (Genesis grasp-lift / press / push) -> theta_group estimates.
4. Independent search/confirm splits with strict pooled confirmation (3 seeds x 20 = 60
   episodes; >=5% success gain with >=3 net wins and <=1 cm mean-error regression, or
   >=2 cm error improvement without success loss).
5. Unified 18-candidate edit pool (arm/grip gain+bias, hidden-layer gain, group-patch
   families), optional theta_group-conditioned adaptive candidates, multi-round search,
   verify-before-accept/fallback.

## 2. MuJoCo sim2sim: base vs DeepSeek Agent

| Suite | Scenarios | Base | DeepSeek Agent |
|---|---:|---:|---:|
| Main (single shifts) | 11 | 0.414 | **0.541** |
| Combo (combined shifts) | 6 | 0.014 | **0.478 ± 0.016** |
| Objects (variation) | 7 | 0.469 ± 0.013 | **0.502 ± 0.068** |
| Robot mounts | 4 | 0.250 ± 0.010 | **0.692 ± 0.036** (with mount-adapted policy tool) |
| Robot assets (6 robots) | 6 | 0.047 | **0.942** |

Per-robot assets: xArm7 1.000, Kinova Gen3 1.000, KUKA iiwa14 1.000, Flexiv Rizon4 0.767,
Franka FR3 0.900, Unitree G1 0.983. Composite tools cut tool calls ~50% (main 361->150,
combo 230->~115) with 0 safety denials in reported runs.

## 3. Cross-engine MuJoCo -> Genesis (canonical, group/holdout off)

- Nominal zero-shot base, 7-profile mean **0.971** (Panda 0.900, xArm7 0.983, Kinova 1.000,
  KUKA 0.950, Rizon4 0.983, FR3 1.000, G1 0.983).
- Shifted robot assets (60 eps): base 0.106 -> MuJoCo-transferred Agent 0.925 ->
  Genesis online **0.950** (KUKA 0.617 -> 0.933; xArm7 0.983/0.967; Kinova 1.0/1.0;
  Rizon4 0.967/0.867; FR3 0.983/0.983; G1 1.0/0.950).
- Combo+Objects 13 scenarios (60 eps matched): base 0.262 -> transfer 0.506 -> online
  **0.517** (+1.0 pp vs transfer); combo 0.014/0.453/0.453; objects 0.474/0.552/0.571.
- 4x4 cross-robot x group/object matrix: base 0.592 -> online **0.927** (+33.5 pp);
  no cell below base.
- Component ablation (success): robot assets base 0.106 / obs-only 0.608 / space-only 0.167 /
  analytic combined 0.953 / final 0.950; combo+objects base 0.262 / obs 0.286 / space 0.264 /
  analytic 0.456 / final 0.517. Observation + dynamics errors interact strongly; combined
  analytic patch accounts for most recoverable gain. MuJoCo transfer already encodes shared
  compensations, explaining modest online-over-transfer advantage.

### Cross-engine statistical uncertainty (paired bootstrap, 2026-12-20)

- Combo+Objects online vs MuJoCo transfer: +1.0 pp, 95% CI [-1.5, +3.5] pp
  (not significant);
- Robot assets online vs transfer: +2.5 pp, 95% CI [-0.6, +5.6] pp (not significant);
- Cross-robot matrix online vs base: +33.5 pp, 95% CI [+30.4, +36.5] pp (significant).
Source: `logs/cross_engine_stats.json`.

120-episode follow-up (seeds 3/4/5 added; `logs/cross_engine_stats_120.json`):
- Combo+Objects base 0.267 / transfer 0.510 / online 0.517; online-transfer
  +0.7 pp CI [-1.0, +2.4] (not significant), online-base +25.1 pp
  CI [22.6, 27.4]. Significant per-scenario online-transfer gains: combo_01
  +9.2 pp, obj_02 +16.7 pp, obj_05 +7.5 pp; significant loss: obj_03 -7.5 pp.
- Robot assets base 0.117 / transfer 0.915 / online 0.950; online-transfer
  +3.5 pp CI [+1.3, +5.7] (significant; KUKA +35.0 pp), online-base +83.3 pp
  CI [80.6, 86.0]; significant losses Rizon4 -8.3 pp, G1 -5.0 pp.
- Matrix base 0.602 / online 0.935; online-base +33.3 pp CI [31.1, 35.6].

## 4. Negative/opt-in experiments (important findings)

- **Group calibration (2026-12-20)**: Genesis group probe estimates mass within ~5%
  (nominal 0.098 kg, light 0.048, compliant 0.194, heavy 0.477), slip and compliant stiffness
  (81 N/m vs nominal ~8 kN/m) reliably. However fixed compile_group_patch heuristic full
  pipeline: 13-scenario online 0.509 vs canonical 0.517; matrix 0.928 vs 0.927; compliant
  heuristic hurt; opt-in `--group-calibration`, default off.
- **Theta_group-conditioned adaptive candidates**: up to 8 continuous group-edit candidates
  from probe estimates added to search; 13-scenario adaptive online 0.514 vs canonical 0.517;
  matrix 0.927 same; no adapt_* candidate accepted; opt-in, default off.
- **Holdout validation**: 30-ep holdout False-negative on obj_06 (60-ep recheck confirmed
  old final 0.733 vs base 0.683, mean err 0.092 vs 0.109); upgraded default to 60 episodes
  and opt-in `--holdout-validation`, default off. 60-episode adaptive run still rejected
  obj_05 marginal analytic gain (0.733 -> 0.717 fallback).
- **Action-layer / contact-schedule adaptation**: 12 unified ActionLayer candidates
  (release gating, squeeze, close-hold, EMA smoothing) evaluated on canonical 13
  policies via search -> strict confirm -> 60 official episodes: success 0.517 -> 0.517
  (mean error 0.2186 -> 0.2125 m); only combo_05 ema_grip and obj_07 ema_arm selected,
  no hard-case success gain. Static and simple temporal action heuristics are insufficient
  for compliant/heavy/sphere contact-limited tasks.
- **Closed-loop slip-aware action controller (positive, 2026-12-20)**: extended
  ActionLayer with slip/drop detection, pause-arm/force-close and hold-phase
  arm-speed scaling. Validated on extra seeds 3/4/5 (120-episode combined):
  combo_03 heavy_rough `hold_scale_0.5` 0.200 vs 0.017 official60 (+13.3 pp over
  120); obj_03 small_blue `hold_scale_0.7` +6.7 pp over 120; KUKA matrix combo_01
  `hold_scale_0.5` +5.8 pp over 120. Final validated controller: combo/objects
  60-ep 0.5167 -> 0.5333, 120-ep 0.5173 -> 0.5327; matrix 120-ep 0.9354 ->
  0.9391; robot assets unchanged 0.950. combo_02/obj_06 selections rejected by
  holdout (`logs/cross_engine_action_ctrl_final_summary.json`).
- **Hard-scenario feasibility** (scripted oracle, 30 eps/scenario): obj_04 flat orange box
  0% success, max lift 4 mm -> geometric/grasp reachability boundary; obj_07 sphere 23%
  success, max lift 0.165 m -> liftable but slips/unstable; compliant/heavy combos liftable
  (0.11-0.15 m) -> contact-limited, not impossible.

### Contact-aware closed-loop controller (positive hard-case result, 2026-12-20)

ActionLayer extended with slip/drop detection, pause-reclose, and holding-phase
arm speed scaling (`hold_arm_scale`). 60-episode canonical evaluation:
Combo+Objects 0.5167 -> 0.5269 (+1.0 pp), robot assets 0.950 unchanged, matrix
0.9271 -> 0.9281. 120-episode follow-up:
- combo_03 heavy: `hold_arm_scale=0.5`, 0.025 -> **0.158** (+13.3 pp), extra-seed
  confirm accepted;
- obj_03 small blue slippery: `hold_arm_scale=0.7`, 0.750 -> **0.817** (+6.7 pp);
- KUKA combo_01 (matrix): `hold_arm_scale=0.5`, 0.692 -> **0.750** (+5.8 pp);
- combo_02 / obj_06 selected transforms neutral at 120 episodes.
Summary: `logs/cross_engine_action_ctrl_summary.json` and extra validation files
`logs/cross_engine_action_ctrl_extra_*.json`.

## 5. No-RL and external baselines

- Agent-only CaP (no RL), 3-seed multi-seed mean: main 0.303±0.124, combo 0.142±0.045,
  objects 0.324±0.142, mounts 0.275±0.118, robot assets 0.569±0.027; five-suite mean
  **0.323** (vs RL+DeepSeek seed0 0.632).
- Robo-Harness K1 unified frozen-VLM workflow, 3 seeds: overall **14/21 = 0.667**;
  robot-assets **11/18 = 0.611** (Panda/Kinova 3/3, xArm7/G1 1/3, KUKA/Rizon4/FR3 2/3);
  failure taxonomy: horizon 4, call budget 2, model-ended 1. K1 remains below RL+DeepSeek
  Agent (0.942) and provides a no-RL, no-policy-adaptation external baseline.

## 6. Engineering and artifacts

- Regression tests: **20 passed, 1 warning**.
- Summaries: `logs/cross_engine_group_shift_summary.json`,
  `logs/cross_engine_ablation_summary.json`, `logs/cross_engine_matrix_summary.json`,
  `logs/cross_engine_adaptive_summary.json`, `logs/robo_harness_summary.json`,
  `logs/robo_harness_multiseed_summary.json`, `logs/agent_only/multiseed_summary.json`,
  `logs/hard_scenario_feasibility.json`.
- 36 canonical adapted policies under `logs/cross_engine_online_policies/`, reconstructable
  from JSON logs with max weight diff <1e-6 (`src/reconstruct_cross_engine_policies.py`).
  Opt-in experiment archives: `logs/cross_engine_group_calib_backup_20261220/`,
  `logs/cross_engine_online_holdout_backup_20261220/`.
- MuJoCo side-by-side sim2sim videos: 34 scenarios under `logs/videos/sim2sim/`.

## 7. Limitations and next steps

1. Static output-row gain/bias edits are insufficient for compliant/heavy contact-limited
   Genesis tasks even with accurate theta_group; next: action-level/contact-schedule or
   impedance-style unified adaptation, or engine-calibrated continuous parameter policies.
2. Independent holdout needs >=60 episodes (or stratified/paired testing) to avoid false
   rejections; current canonical 60-episode confirmation is default.
3. Cross-robot matrix lacks a MuJoCo-transferred-Agent column for those new robot x scenario
   combinations; cross-engine replay videos not yet generated (MuJoCo videos exist).
4. Flat orange box appears geometrically infeasible for the current gripper; sphere needs
   contact-stability/grasp-schedule compensation.
