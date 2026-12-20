# PatchBridge

**Zero-retraining robot policy adaptation across embodiments and physics engines via active calibration-to-weight patch compilation.**

[English](#english) | [中文](#中文) | [📄 Technical Report / 技术报告](TECHNICAL_REPORT.md) | [📄 Citation / 引用](#-citation--引用) | [🎬 Videos / 视频](#-demo-videos--实验视频)

---

## 🎬 Demo Videos / 实验视频

<p align="center">
  <a href="logs/videos/sim2sim/robot_assets/robot_asset_01_xarm7.mp4"><img src="logs/videos/sim2sim/gifs/robot_asset_01_xarm7.gif" width="46%" alt="xArm7 base vs Agent"></a>
  <a href="logs/videos/sim2sim/robot_assets/robot_asset_03_kuka_iiwa_14.mp4"><img src="logs/videos/sim2sim/gifs/robot_asset_03_kuka_iiwa_14.gif" width="46%" alt="KUKA iiwa14 base vs Agent"></a>
</p>
<p align="center"><sub>xArm7 and KUKA iiwa14: left = base policy, right = DeepSeek Agent (click to open MP4). / 左：base；右：DeepSeek Agent（点击打开 MP4）。</sub></p>
<p align="center">
  <a href="logs/videos/sim2sim/combo/combo_01_light_slippery_kp_zero_camera.mp4"><img src="logs/videos/sim2sim/gifs/combo_01_light_slippery.gif" width="46%" alt="combo_01 light slippery base vs Agent"></a>
  <a href="logs/videos/sim2sim/objects/obj_02_large_green_cube.mp4"><img src="logs/videos/sim2sim/gifs/obj_02_large_green_cube.gif" width="46%" alt="obj_02 large green cube base vs Agent"></a>
</p>
<p align="center"><sub>combo_01 (light/slippery + kp/zero/camera shifts) and obj_02 (large green cube). / combo_01 组合扰动与 obj_02 大物体变化。</sub></p>

Side-by-side replays (left: base policy; right: DeepSeek Agent / adapted policy; same initial episode). Full index and descriptions: [`logs/videos/sim2sim/README.md`](logs/videos/sim2sim/README.md).

**Robot assets / 不同机器人:** [▶ xArm7](logs/videos/sim2sim/robot_assets/robot_asset_01_xarm7.mp4) · [▶ Kinova Gen3](logs/videos/sim2sim/robot_assets/robot_asset_02_kinova_gen3.mp4) · [▶ KUKA iiwa14](logs/videos/sim2sim/robot_assets/robot_asset_03_kuka_iiwa_14.mp4) · [▶ Flexiv Rizon4](logs/videos/sim2sim/robot_assets/robot_asset_04_flexiv_rizon4.mp4) · [▶ Franka FR3](logs/videos/sim2sim/robot_assets/robot_asset_05_franka_fr3.mp4) · [▶ Unitree G1](logs/videos/sim2sim/robot_assets/robot_asset_06_unitree_g1.mp4)

**Combined shifts / 组合扰动:** [▶ combo_01 light/slippery](logs/videos/sim2sim/combo/combo_01_light_slippery_kp_zero_camera.mp4) · [▶ combo_03 heavy/rough](logs/videos/sim2sim/combo/combo_03_heavy_rough_zero_camera.mp4) · [▶ combo_04 nominal object](logs/videos/sim2sim/combo/combo_04_nominal_object_kp_zero_camera.mp4) · [▶ combo_05 light/goal](logs/videos/sim2sim/combo/combo_05_light_goal_kp_camera.mp4)

**Object variation / 物体变化:** [▶ large green cube](logs/videos/sim2sim/objects/obj_02_large_green_cube.mp4) · [▶ green cylinder](logs/videos/sim2sim/objects/obj_05_green_cylinder.mp4) · [▶ heavy red cube](logs/videos/sim2sim/objects/obj_06_heavy_red_cube.mp4) · [▶ flat orange box](logs/videos/sim2sim/objects/obj_04_flat_orange_box.mp4)

**Robot mounts / 安装姿态:** [▶ horizontal](logs/videos/sim2sim/robots/robot_01_horizontal_table.mp4) · [▶ tilted 45°](logs/videos/sim2sim/robots/robot_02_tilted_x45.mp4) · [▶ vertical +90°](logs/videos/sim2sim/robots/robot_03_vertical_x90.mp4) · [▶ vertical −90°](logs/videos/sim2sim/robots/robot_04_vertical_x-90.mp4)

**Main suite / 主套件:** [▶ space & nominal object](logs/videos/sim2sim/main/01_space_and_nominal_object.mp4) · [▶ observation calibration](logs/videos/sim2sim/main/09_observation_calibration_realistic.mp4) · [all 34 videos / 全部视频](logs/videos/sim2sim/README.md)

---

# English

## 1. Motivation

Learned visuomotor robot policies are typically trained for one nominal robot, object set, physics engine, and perturbation distribution. Once the actuator gains, joint encoder zeros, camera/object observations, object mechanics, robot embodiment, or simulator engine change, the policy can fail catastrophically — while retraining or fine-tuning per robot is expensive and does not generalize.

PatchBridge investigates **zero-retraining test-time adaptation** of an existing 66-dimensional observation / 8-dimensional action MLP PickCube policy. Instead of retraining weights, it performs active probing and compiles the estimated calibration parameters into **small, auditable weight patches** with strict verification before reuse. An LLM Agent (DeepSeek tool calling) orchestrates probing, patch compilation, candidate search, verification, and fallback; no per-robot prompt tuning or fine-tuning is required.

The repository contains the full pipeline, a multi-robot / object-variation / mount-variation sim2sim suite, a cross-engine **MuJoCo → Genesis** port, online adaptation experiments, component ablations, negative results, statistical analysis, and side-by-side result videos.

## 2. Method

1. **Space / embodiment calibration (`theta_space`)** — active joint step + chirp probe, torque regression (against nominal MJCF actuator parameters) for actuator kp/kv scales, encoder zero offset, and action delay; compiled into output-row gain compensation plus observation-side encoder correction.
2. **Observation calibration** — rendered RGB image + pixel localisation + tactile probes + realistic observation layer estimate and correct object/camera pose bias.
3. **Group calibration (`theta_group`)** — optional active grasp-lift / press / push probes estimate object mass, friction, contact stiffness, and slip; compiled with unified group-patch heuristics or `theta_group`-conditioned adaptive candidates (reported as a negative/neutral result, opt-in).
4. **Calibration-to-weight patch compiler & verification** — patch edits (`output_row_gain`, `output_bias_shift`, `hidden_layer_gain`, `obs_bias_correction`, group patches) are evaluated on independent search/confirm splits. Strict pooled confirmation uses 60 episodes (3 seeds × 20) and accepts only a ≥5% success gain with ≥3 net winning episodes and no >1 cm mean-error regression, or ≥2 cm error reduction without success loss.
5. **LLM Agent & composite tools** — DeepSeek tool calling with atomic/composite tools, patch library reuse/verify, budgets, safety limits, multi-round self-judged convergence; 35-tool composite workflow approximately halves tool calls.
6. **Cross-engine port** — MuJoCo-trained policies run unchanged in Genesis Physics 1.6.0 CPU backend with reconstructed servo/tendon torques, 66-d/8-d interface, `sim_dt=0.002` for stable stiff-servo integration, and uniform fine `probe_sim_dt=0.001` for system identification.
7. **Contact-aware closed-loop controller (optional layer)** — slip/drop detection plus holding-phase arm speed scaling (`hold_arm_scale`) and pause/reclose transforms; selected by the same search/confirm protocol.

## 3. Repository layout

```text
src/                         Core code: probes, estimators, patch compiler, agent, Genesis port
tests/                       Regression tests (20 passed, 1 warning)
scripts/                     Build/run/smoke-test scripts
docker/                      Container image and requirements
third_party/                 Vendored MuJoCo Playground, MuJoCo Menagerie, Robo-Harness K1
logs/                        Selected result JSONs, summaries, policies, and videos
  videos/sim2sim/            Side-by-side MuJoCo result videos (base vs Agent)
  exported_policy/           Base policy checkpoints
  cross_engine_online_policies/  Canonical Genesis adapted policies
logs/*summary*.json          Machine-readable result summaries
RESEARCH_SUMMARY.md          Concise research report
TECHNICAL_REPORT.md          Full English technical report (academic format)
```

## 4. Experimental results

### 4.1 MuJoCo sim2sim — Base vs DeepSeek Agent

| Suite | Scenarios | Base | DeepSeek Agent |
|---|---:|---:|---:|
| Main (single shifts) | 11 | 0.414 | **0.541** |
| Combo (combined shifts) | 6 | 0.014 | **0.478 ± 0.016** |
| Objects (variation) | 7 | 0.469 ± 0.013 | **0.502 ± 0.068** |
| Robot mounts | 4 | 0.250 ± 0.010 | **0.692 ± 0.036** (with mount-adapted policy tool) |
| Robot assets (6 robots) | 6 | 0.047 | **0.942** |

Robot-asset details: xArm7 1.000, Kinova Gen3 1.000, KUKA iiwa14 1.000, Flexiv Rizon4 0.767, Franka FR3 0.900, Unitree G1 0.983. Composite tools cut tool calls roughly 50% (main 361→150, combo 230→~115) with zero safety denials in reported runs.

### 4.2 Cross-engine MuJoCo → Genesis (120-episode paired statistics)

Official evaluation uses 120 episodes per scenario (seeds 0–5 × 20) for the 120-episode results below; paired bootstrap 95% CIs are computed over matched episodes.

| Setting | Base | MuJoCo transfer | Genesis online |
|---|---:|---:|---:|
| Combo + Objects (13 scenarios) | 0.267 | 0.510 | **0.517** |
| Robot assets (6 robots) | 0.117 | 0.915 | **0.950** |
| Cross-robot × group/object matrix (16 cells) | 0.602 | — | **0.935** |

- Combo+Objects: online − transfer **+0.7 pp**, 95% CI **[-1.0, +2.4] pp** (not significant); online − base **+25.1 pp**, CI **[+22.6, +27.4] pp** (significant). Significant per-scenario online-over-transfer gains: combo_01 +9.2 pp, obj_02 +16.7 pp, obj_05 +7.5 pp; loss: obj_03 −7.5 pp.
- Robot assets: online − transfer **+3.5 pp**, CI **[+1.3, +5.7] pp** (significant; mainly KUKA +35.0 pp); online − base **+83.3 pp**, CI **[+80.6, +86.0] pp**. Losses vs transfer: Rizon4 −8.3 pp, G1 −5.0 pp.
- Matrix: online − base **+33.3 pp**, CI **[+31.1, +35.6] pp** (significant). All 16 cells are ≥ base under strict fallback.

### 4.3 Component ablation and mechanism

| Suite | Base | obs bias only | theta_space only | analytic combined | final online |
|---|---:|---:|---:|---:|---:|
| Robot assets | 0.106 | 0.608 | 0.167 | **0.953** | 0.950 |
| Combo + Objects | 0.262 | 0.286 | 0.264 | 0.456 | **0.517** |

Observation and dynamics/encoder errors interact strongly: neither factor alone recovers performance, while the combined analytic patch recovers almost the whole transfer gap on robot assets. MuJoCo-adapted policies already encode shared compensations, explaining the modest online-over-transfer advantage; candidate search adds task-specific gains mainly in group/object scenarios.

### 4.4 Contact-aware closed-loop controller (hard-case result)

Extending the action layer with slip detection and holding-phase arm speed scaling (`hold_arm_scale`) gives the first positive hard-case result:

| Cell / Suite | Canonical online | + controller | 120-episode validation |
|---|---:|---:|---:|
| Combo + Objects (13) | 0.5167 | **0.5269** | — |
| combo_03 heavy rough | 0.0167 | **0.200** | 0.025 → **0.158** (+13.3 pp, hold_arm_scale=0.5) |
| obj_03 small blue slippery | 0.733 | **0.767** | 0.750 → **0.817** (+6.7 pp, hold_arm_scale=0.7) |
| KUKA iiwa14 combo_01 (matrix) | 0.667 | **0.683** | 0.692 → **0.750** (+5.8 pp, hold_arm_scale=0.5) |
| Robot assets (6) / matrix (16) | 0.950 / 0.9271 | 0.950 / **0.9281** | no degradation |

### 4.5 Hard-scenario boundaries and negative results

- **obj_04 flat orange box**: scripted oracle reaches 0% success, mean max lift 4 mm → geometric/gripper-reachability boundary.
- **obj_07 yellow sphere**: oracle can lift (max 0.165 m) but slips; learned/adapted policies remain at 0% success → contact-stability challenge.
- **compliant/heavy combos** (combo_02/06/03): liftable in diagnostics but near-zero for policies; static weight patches and simple action heuristics are insufficient, except the arm-speed controller gain on heavy rough.
- **Group calibration / adaptive group candidates / 30–60-episode holdout / pure action-layer heuristics**: parameter estimation is accurate (mass within ~5%, compliant vs stiff separated), but full-pipeline gains are neutral or negative; archived as opt-in modes (`--group-calibration`, `--holdout-validation`).

### 4.6 No-RL and external baselines

- **Agent-only (CaP, no RL)** multi-seed mean: main 0.303, combo 0.142, objects 0.324, mounts 0.275, robot assets 0.569; five-suite mean **0.323**.
- **Robo-Harness K1** (frozen VLM, no RL, no policy-adaptation tools), unified workflow, 3 seeds: overall **14/21 = 0.667**; robot-assets **11/18 = 0.611**; failure taxonomy: horizon 4, call budget 2, model-ended 1. It remains below RL + DeepSeek Agent (0.942) on robot assets.

## 5. Reproducibility

```bash
# Native MuJoCo / agent tests
python -m pytest tests/test_agent_harness.py tests/test_cross_engine_ports.py \
  tests/test_cross_engine_online.py tests/test_action_adaptation.py -q   # 20 passed

# Example: cross-engine Genesis evaluation (requires genesis-world 1.6.0 in a separate venv)
/data1/ly/venv_genesis/bin/python src/cross_engine_genesis.py \
  --robot xarm7 --episodes 20 --seeds 0,1,2 \
  --out logs/cross_engine_genesis_xarm7.json

# Example: Genesis online adaptation with strict confirmation
/data1/ly/venv_genesis/bin/python src/cross_engine_genesis_online.py \
  --suite robot_assets --robot xarm7 --episodes 20 --seeds 0,1,2 \
  --out logs/cross_engine_genesis_online_robot_assets_xarm7.json

# Optional experiments
# --group-calibration       active theta_group probes + adaptive group candidates
# --holdout-validation      independent holdout with fallback
```

- No API keys are included. For LLM runs set `OPENAI_API_KEY` / `ANTHROPIC_AUTH_TOKEN` in the environment and use the OpenAI-compatible DeepSeek endpoint.
- Vendored `third_party/` preserves upstream licenses and versions; generated `_flattened/` XMLs are excluded and recreated at runtime.
- Summaries: `logs/cross_engine_group_shift_summary.json`, `logs/cross_engine_matrix_summary.json`, `logs/cross_engine_ablation_summary.json`, `logs/cross_engine_action_ctrl_summary.json`, `logs/cross_engine_stats_120.json`, `logs/robo_harness_multiseed_summary.json`, `logs/agent_only/multiseed_summary.json`.

## 6. Limitations

- Static weight patches and simple action-layer heuristics do not solve contact-limited compliant/heavy tasks or round objects; the closed-loop arm-speed controller is a promising partial remedy.
- Online-over-transfer advantage is small and statistically inconclusive on combo/objects at 120 episodes; the large significant gain is over unadapted base policies and in the cross-robot matrix.
- Cross-robot matrix lacks a MuJoCo-transferred-Agent column for every new robot × scenario combination; cross-engine replay videos are not yet rendered (MuJoCo videos are included).
- No real-hardware validation has been performed yet.

---

# 中文

## 1. 研究动机

学习型机器人视觉/状态策略通常绑定于单一标称机器人、物体集合、物理引擎和扰动分布。一旦执行器增益、关节编码器零偏、相机/物体观测、物体力学属性、机器人本体或仿真引擎发生变化，策略成功率可能急剧下降；而针对每个机器人重新训练或微调成本高，也难以泛化。

PatchBridge 研究**无需重新训练（zero-retraining）的测试时适应**：给定已有的 66 维观测 / 8 维动作 PickCube MLP 策略，不更新/不重训原策略权重，而是通过主动探测（active probing）估计校准参数，将参数编译为**小型、可审计的权重补丁（calibration-to-weight patch）**，并在复用前执行严格验证。LLM Agent（DeepSeek tool calling）负责调度探测、补丁编译、候选搜索、验证与回退；整个过程采用统一工作流，不需要针对单个机器人调 prompt 或做微调。

仓库包含完整方法链路、多机器人/物体/安装姿态 sim2sim 套件、**MuJoCo → Genesis 跨引擎**移植、在线适应实验、组件消融、负结果、统计置信区间以及并排对比实验视频。

## 2. 方法概述

1. **空间/本体校准 `theta_space`**：主动关节 step + chirp probe，利用标称 MJCF 执行器参数做转矩回归，估计 kp/kv 比例、编码器零偏和动作延迟；编译为输出层 gain 补偿 + 观测端 encoder 修正。
2. **观测校准**：真实渲染图像 + 像素定位 + 触觉 probe + realistic observation 层估计并补偿物体/相机姿态偏差。
3. **物体组校准 `theta_group`（可选）**：grasp-lift / press / push 主动 probe 估计质量、摩擦、接触刚度、滑移；通过统一 group 编译或自适应 group 候选（作为负/中性结果记录，默认 opt-in）。
4. **校准到权重补丁与验证**：补丁编辑包括 `output_row_gain`、`output_bias_shift`、`hidden_layer_gain`、`obs_bias_correction`、group 补丁；在独立 search/confirm 划分上验证。严格 confirmation 使用 60 episodes（3 seeds × 20），要求成功率提升 ≥5% 且净胜 ≥3 episodes、平均误差不恶化超过 1 cm；或成功率不降且平均误差改善 ≥2 cm。
5. **LLM Agent 与组合工具**：DeepSeek tool calling 负责探测、编译、patch library 复用/验证、预算与安全约束、多轮自判断收敛；35 工具组合工作流将工具调用量约减半。
6. **跨引擎移植**：同一 MuJoCo 训练策略在 Genesis Physics 1.6.0 CPU 后端运行，重建伺服/肌腱力矩、66-d/8-d 接口；默认 `sim_dt=0.002` 保证高刚度伺服稳定，space probe 使用统一细步长 `probe_sim_dt=0.001`。
7. **接触感知闭环控制器（可选层）**：滑移/坠落检测、夹持运输阶段手臂降速 `hold_arm_scale`、暂停重新闭爪等变换，同样经 search/confirm 选择。

## 3. 仓库结构

```text
src/                         核心代码：probes、estimators、patch compiler、agent、Genesis port
tests/                       回归测试（20 passed, 1 warning）
scripts/                     构建/运行/冒烟测试脚本
docker/                      容器配置与依赖
third_party/                 vendored MuJoCo Playground、MuJoCo Menagerie、Robo-Harness K1
logs/                        精选结果 JSON、summary、策略与视频
  videos/sim2sim/            MuJoCo 并排对比实验视频（base vs Agent）
  exported_policy/           基座策略 checkpoint
  cross_engine_online_policies/   canonical Genesis adapted policies
logs/*summary*.json          机器可读结果汇总
RESEARCH_SUMMARY.md          简明研究总结
TECHNICAL_REPORT.md          英文技术报告（学术格式）
```

## 4. 实验结果

### 4.1 MuJoCo sim2sim：Base vs DeepSeek Agent

| 套件 | 场景数 | Base | DeepSeek Agent |
|---|---:|---:|---:|
| Main（单场景扰动） | 11 | 0.414 | **0.541** |
| Combo（组合扰动） | 6 | 0.014 | **0.478 ± 0.016** |
| Objects（物体变化） | 7 | 0.469 ± 0.013 | **0.502 ± 0.068** |
| Robot mounts（安装姿态） | 4 | 0.250 ± 0.010 | **0.692 ± 0.036**（含 mount-adapted policy 工具） |
| Robot assets（6 种机器人） | 6 | 0.047 | **0.942** |

Robot assets 明细：xArm7 1.000、Kinova Gen3 1.000、KUKA iiwa14 1.000、Flexiv Rizon4 0.767、Franka FR3 0.900、Unitree G1 0.983。组合工具使 main 工具调用 361→150、combo 230→约 115；结果运行中 0 safety denials。

### 4.2 跨引擎 MuJoCo → Genesis（120-episode 配对统计）

正式评测使用 120 episodes/场景（seeds 0–5 × 20），并基于配对 episode 计算 bootstrap 95% 置信区间：

| 设置 | Base | MuJoCo 迁移 Agent | Genesis 在线适应 |
|---|---:|---:|---:|
| Combo + Objects（13 场景） | 0.267 | 0.510 | **0.517** |
| Robot assets（6 机器人） | 0.117 | 0.915 | **0.950** |
| 跨机器人 × group/object 矩阵（16 格） | 0.602 | — | **0.935** |

- Combo+Objects：在线相对迁移 **+0.7 pp**，95% CI **[-1.0, +2.4] pp**（不显著）；在线相对 base **+25.1 pp**，CI **[+22.6, +27.4] pp**（显著）。逐场景显著提升：combo_01 +9.2 pp、obj_02 +16.7 pp、obj_05 +7.5 pp；显著回落：obj_03 −7.5 pp。
- Robot assets：在线相对迁移 **+3.5 pp**，CI **[+1.3, +5.7] pp**（显著，主要来自 KUKA +35.0 pp）；在线相对 base **+83.3 pp**，CI **[+80.6, +86.0] pp**。相对迁移的回落：Rizon4 −8.3 pp、G1 −5.0 pp。
- 跨机器人矩阵：在线相对 base **+33.3 pp**，CI **[+31.1, +35.6] pp**（显著）；严格回退下所有 16 格均不低于 base。

### 4.3 组件消融与机制

| 套件 | Base | 仅 obs bias | 仅 theta_space | Analytic 合并 | 最终 online |
|---|---:|---:|---:|---:|---:|
| Robot assets | 0.106 | 0.608 | 0.167 | **0.953** | 0.950 |
| Combo + Objects | 0.262 | 0.286 | 0.264 | 0.456 | **0.517** |

观测误差与动力学/编码器误差存在强交互：单独校准任一因素收益有限，合并 analytic 补丁几乎恢复全部 robot-assets transfer 差距。MuJoCo 迁移策略已隐含共享补偿，因此在线相对迁移优势较小；候选搜索主要在 group/object 场景提供额外收益。

### 4.4 接触感知闭环控制器（hard-case 正向结果）

在动作层加入滑移检测与夹持运输阶段手臂降速 `hold_arm_scale` 后，获得首个 hard-case 正向结果：

| 场景 / 套件 | Canonical online | + 控制器 | 120-episode 复核 |
|---|---:|---:|---:|
| Combo + Objects（13） | 0.5167 | **0.5269** | — |
| combo_03 heavy rough | 0.0167 | **0.200** | 0.025 → **0.158**（+13.3 pp，hold_arm_scale=0.5） |
| obj_03 small blue slippery | 0.733 | **0.767** | 0.750 → **0.817**（+6.7 pp，hold_arm_scale=0.7） |
| KUKA iiwa14 combo_01（矩阵） | 0.667 | **0.683** | 0.692 → **0.750**（+5.8 pp，hold_arm_scale=0.5） |
| Robot assets（6）/ 矩阵（16） | 0.950 / 0.9271 | 0.950 / **0.9281** | 无退化 |

### 4.5 困难场景边界与负结果

- **obj_04 flat orange box**：脚本化 oracle 0% 成功，平均最大抬升 4 mm → 低扁物体与夹爪的几何可达性边界。
- **obj_07 yellow sphere**：oracle 可抬升（最大 0.165 m）但滑落；学习/适应策略成功率仍 0% → 接触稳定性挑战。
- **compliant/heavy 组合**（combo_02/06/03）：诊断中可被抬起但策略成功率极低；静态权重补丁与简单动作启发式不足，仅 heavy rough 受益于手臂降速控制器。
- **Group 校准 / 自适应 group 候选 / 30–60-episode holdout / 纯动作层启发式**：参数估计准确（质量误差约 5% 内，可区分 compliant/stiff），但全流程增益中性或偏负；作为 opt-in 模式保留（`--group-calibration`、`--holdout-validation`）。

### 4.6 无 RL 与外部基线

- **Agent-only（CaP，无 RL）** 多 seed 均值：main 0.303、combo 0.142、objects 0.324、mounts 0.275、robot assets 0.569；五套件均值 **0.323**。
- **Robo-Harness K1**（冻结 VLM、无 RL、无策略适配工具）统一工作流 3 seeds：总体 **14/21 = 0.667**；robot-assets **11/18 = 0.611**；失败类型：horizon 4、call budget 2、model-ended 1；仍明显低于 RL + DeepSeek Agent 的 0.942。

## 5. 复现方式

```bash
# 原生 MuJoCo / Agent 测试
python -m pytest tests/test_agent_harness.py tests/test_cross_engine_ports.py \
  tests/test_cross_engine_online.py tests/test_action_adaptation.py -q   # 20 passed

# 跨引擎 Genesis 评测示例（需在独立 venv 安装 genesis-world 1.6.0）
/data1/ly/venv_genesis/bin/python src/cross_engine_genesis.py \
  --robot xarm7 --episodes 20 --seeds 0,1,2 \
  --out logs/cross_engine_genesis_xarm7.json

# Genesis 在线适应示例（严格 confirmation）
/data1/ly/venv_genesis/bin/python src/cross_engine_genesis_online.py \
  --suite robot_assets --robot xarm7 --episodes 20 --seeds 0,1,2 \
  --out logs/cross_engine_genesis_online_robot_assets_xarm7.json

# 可选实验
# --group-calibration       主动 theta_group probe + 自适应 group 候选
# --holdout-validation      独立 holdout + 回退
```

- 仓库不包含 API key；LLM 实验请通过环境变量设置 `OPENAI_API_KEY` / `ANTHROPIC_AUTH_TOKEN` 并使用 OpenAI-compatible DeepSeek endpoint。
- `third_party/` 保留上游许可证与版本信息；运行时生成的 `_flattened/` XML 未纳入版本库，会在运行时自动重建。
- 主要汇总文件：`logs/cross_engine_group_shift_summary.json`、`logs/cross_engine_matrix_summary.json`、`logs/cross_engine_ablation_summary.json`、`logs/cross_engine_action_ctrl_summary.json`、`logs/cross_engine_stats_120.json`、`logs/robo_harness_multiseed_summary.json`、`logs/agent_only/multiseed_summary.json`。

## 6. 局限性

- 静态权重补丁和简单动作层启发式无法解决接触受限的 compliant/heavy 任务及圆物体；手臂降速闭环控制器提供了初步改进。
- 在 120 episodes 统计下，combo/objects 的 online-over-transfer 优势仍不显著；显著的大幅收益来自相对未适应 base 策略以及跨机器人矩阵。
- 跨机器人矩阵尚未补齐所有新 robot × scenario 组合的 MuJoCo-transferred Agent 对照；跨引擎回放视频尚未渲染（已提供 MuJoCo 实验视频）。
- 尚未进行真实硬件实验。

---

## 📄 Citation / 引用

If you use PatchBridge or find this repository useful, please cite / link back to this repository:

- **Project link:** https://github.com/liaoyang235/PatchBridge

```bibtex
@misc{patchbridge2026,
  title        = {PatchBridge: Zero-Retraining Robot Policy Adaptation via Active Calibration-to-Weight Patch Compilation},
  author       = {liaoyang235},
  year         = {2026},
  howpublished = {\url{https://github.com/liaoyang235/PatchBridge}}
}
```

---

# References & Surveyed Literature / 参考文献与调研文献

## A. Physics engines, simulators and robot assets

1. E. Todorov, T. Erez, Y. Tassa. **MuJoCo: A physics engine for model-based control.** IROS 2012.
2. Google DeepMind. **MuJoCo Playground.** RSS 2025. https://github.com/google-deepmind/mujoco_playground
3. Google DeepMind. **MuJoCo Menagerie.** https://github.com/google-deepmind/mujoco_menagerie
4. Genesis Team. **Genesis: A Universal and Generative Physics Engine for Robotics, Embodied AI, and Beyond.** 2024. https://github.com/Genesis-Embodied-AI/Genesis
5. **ManiSkill3 (SAPIEN).** https://github.com/haosulab/ManiSkill
6. **panda-gym (PyBullet).** https://github.com/qgallouedec/panda-gym
7. **robosuite / LIBERO.** https://github.com/ARISE-Initiative/robosuite · https://github.com/Lifelong-Robot-Learning/LIBERO
8. **Isaac Lab.** https://github.com/isaac-sim/IsaacLab
9. **RLinf / RPent (Lento).** https://github.com/RLinf/RPent

## B. Sim2sim / sim2real and domain randomization

10. J. Tobin et al. **Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World.** IROS 2017. arXiv:1703.06907.
11. X. B. Peng, M. Andrychowicz, W. Zaremba, P. Abbeel. **Sim-to-Real Transfer of Robotic Control with Dynamics Randomization.** ICRA 2018. arXiv:1710.06537.
12. **Reference Franka sim2sim deployment:** `cagataydev/strands-isaaclab-reach-franka-policy` (Isaac Lab → MuJoCo Menagerie, 32-D observation adapter). https://huggingface.co/cagataydev/strands-isaaclab-reach-franka-policy

## C. LLM agents, code-as-policies and embodied manipulation

13. J. Liang, W. Huang, F. Xia, P. Xu, K. Hausman, B. Ichter, P. Florence, A. Zeng. **Code as Policies: Language Model Programs for Embodied Control.** ICRA 2023. arXiv:2209.07753.
14. W. Huang, C. Wang, R. Zhang, Y. Li, J. Wu, L. Fei-Fei. **VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models.** CoRL 2023. arXiv:2307.05973.
15. W. Huang et al. **ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation.** CoRL 2024. arXiv:2409.01652.
16. **Robo-Harness K1.** https://github.com/Robo-Harness/k1
17. **OmniManip.** https://github.com/pmj110119/OmniManip
18. **Unitree RobotSkills.** https://github.com/unitreerobotics/unitree_robotskills
19. **OpenSauce.** https://arxiv.org/abs/2612.17072
20. Related agent / planning lines surveyed in our design notes: **SEAM**, **ReSemAct**, **ManiAgent** (LLM-driven manipulation / code-agent baselines).

## D. Weight-space programming, policy libraries and adaptation

21. **WSP sim2real.** https://arxiv.org/abs/2612.17806
22. **ALTER (WSP for VLA).** https://arxiv.org/abs/2612.16706
23. **JEPA-WSP** (survey note).
24. **WSP Toolkit.** https://github.com/encore488/weight-space-manipulator
25. **MatinKhajavi Weight-Space-Programming.** https://github.com/MatinKhajavi/Weight-Space-Programming
26. **sim2real WSP logs.** https://github.com/MinahilRaza/sim2realwsp_logs
27. **SRSA.** ICLR 2025 Spotlight. https://arxiv.org/abs/2503.04538 · https://github.com/NVlabs/SRSA
28. **APPL.** https://arxiv.org/abs/2609.35690 · https://github.com/Agentics-robotics/Agent-Priors-guided-Policy-Learning
29. **MERL recovery library.** https://arxiv.org/abs/2606.09630

## E. Active calibration, system identification and physical estimation

30. **AP-SysID / VIP-Bench.** https://arxiv.org/2612.07122 · https://github.com/hcplab-sysu/AP-SysID
31. **ForceHarness.** https://arxiv.org/abs/2611.21099 · https://github.com/showlab/ForceHarness
32. **Phys2Real.** https://arxiv.org/abs/2510.11689
33. **Real2Worlds2Real.** https://arxiv.org/abs/2611.31098 · https://github.com/real2worlds2real/real2worlds2real
34. **D&A.** https://arxiv.org/abs/2611.03622
35. **WBC-AGILE / AGILE.** https://arxiv.org/abs/2603.20147 · https://github.com/nvidia-isaac/WBC-AGILE
36. **Unitree G1 stack surveyed:** `unitree_sdk2_python`, `unitree_ros2`, `unitree_mujoco`, `unitree_rl_gym`, `unitree_rl_lab`, `unitree_lerobot`, `xr_teleoperate` — https://github.com/unitreerobotics

