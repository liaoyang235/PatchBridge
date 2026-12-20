#!/usr/bin/env python
"""Replay saved DeepSeek agent runs and record side-by-side sim2sim videos.

For each scenario in the main / combo / objects / robots(mount) / robot_assets
suites, the agent's final policy is reconstructed deterministically by replaying
its saved tool receipts in a fresh AgentWorkspace, then base and agent policies
are rolled out on the same episode and rendered side-by-side to MP4.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from agent.observation import EncoderFK, evaluate_scenario_realistic, realistic_obs
from agent.scenarios import (
    build_combo_suite,
    build_delay_scenario,
    build_main_suite,
    build_object_suite,
    build_robot_assets_suite,
    build_robot_suite,
)
from agent.tools.toolkit import build_registry
from agent.workspace import AgentWorkspace
from agent.execution.executor import SerialExecutor
from native_env import EPISODE_LENGTH, SUCCESS_THRESHOLD
from patch_library import PatchLibrary
from perturb import GroupShift, ObjectSpec, RobotMountSpec, ShiftedEnv, SpaceShift
from policy_model import load_policy, save_policy
from robot_envs.profiles import get_profile, sample_episode_for_profile
from shift_baseline import sample_episodes

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PANDA_POLICY = "logs/exported_policy/base_20m/policy.pt"
FONT_REG = "/opt/py312/lib/python3.12/site-packages/mujoco/studio/assets/AtkinsonHyperlegibleMono-Regular.ttf"
FONT_BOLD = "/opt/conda/envs/robocasa/lib/python3.10/site-packages/cv2/qt/fonts/DejaVuSans-Bold.ttf"


def suite_defs():
    """Return list of run-file definitions for the latest representative runs."""
    return [
        dict(
            suite="main",
            json_paths=["logs/agent_eval_llm_deepseek_main_composed.json"],
            scenario_suite="main",
            default_policy=DEFAULT_PANDA_POLICY,
        ),
        dict(
            suite="combo",
            json_paths=["logs/agent_eval_llm_deepseek_combo_composed_v33.json"],
            scenario_suite="combo",
            default_policy=DEFAULT_PANDA_POLICY,
        ),
        dict(
            suite="objects",
            json_paths=["logs/agent_eval_llm_deepseek_objects_multi_seed0.json"],
            scenario_suite="objects",
            default_policy=DEFAULT_PANDA_POLICY,
        ),
        dict(
            suite="robots",
            json_paths=["logs/agent_eval_llm_deepseek_robots_mount_adapted.json"],
            scenario_suite="robots",
            default_policy=DEFAULT_PANDA_POLICY,
        ),
        dict(
            suite="robot_assets",
            json_paths=["logs/agent_eval_llm_deepseek_robot_assets_4bots_seed0.json",
                        "logs/agent_eval_llm_deepseek_robot_assets_kuka_g1_seed0.json"],
            scenario_suite="robot_assets",
            default_policy=DEFAULT_PANDA_POLICY,
        ),
    ]


def build_scenario_map(suite_key: str) -> Dict[str, Any]:
    if suite_key == "main":
        scens = build_main_suite() + [build_delay_scenario()]
    elif suite_key == "combo":
        scens = build_combo_suite()
    elif suite_key == "objects":
        scens = build_object_suite()
    elif suite_key == "robots":
        scens = build_robot_suite()
    elif suite_key == "robot_assets":
        scens = build_robot_assets_suite()
    else:
        raise KeyError(suite_key)
    return {s.name: s for s in scens}


def episodes_for_scenario(scenario, profile, n: int, seed: int):
    if profile is not None and getattr(profile, "name", "panda") != "panda":
        env = ShiftedEnv(robot_profile=profile)
    else:
        env = ShiftedEnv()
    return sample_episodes(env, n, seed)


def eval_policy_episodes(policy, scenario, episodes, profile, seed,
                         encoder_correction=None, mount_adaptation=None):
    if getattr(scenario, "realistic_obs", False):
        return evaluate_scenario_realistic(
            policy, episodes, scenario.space_shift, scenario.group_shift,
            obs_bias=getattr(scenario, "obs_bias", (0.0, 0.0, 0.0)),
            obs_noise_std=getattr(scenario, "obs_noise_std", 0.0),
            seed=seed,
            encoder_offset_correction=encoder_correction,
            object_spec=getattr(scenario, "object_spec", None),
            robot_mount=getattr(scenario, "robot_mount", None),
            mount_adaptation=mount_adaptation,
            robot_profile=profile,
        )
    else:
        from shift_baseline import evaluate_scenario
        return evaluate_scenario(
            policy, episodes, scenario.space_shift, scenario.group_shift,
            object_spec=getattr(scenario, "object_spec", None),
            robot_mount=getattr(scenario, "robot_mount", None),
            mount_adaptation=mount_adaptation,
            robot_profile=profile,
        )


def replay_scenario(scenario, run_root: Path, shared_space: dict, library: PatchLibrary,
                    default_policy: str, seed: int, episodes_n: int,
                    profile, verify_n: int = 10, confirm_n: int = 20):
    run_dir = run_root / "runs" / scenario.name
    receipts_path = run_dir / "receipts.json"
    if not receipts_path.exists():
        return None, {"error": f"missing receipts {receipts_path}"}
    receipts = json.loads(receipts_path.read_text())
    scen_policy_path = getattr(scenario, "policy_path", None) or default_policy
    tmp = Path(tempfile.mkdtemp(prefix="replay_ws_"))
    try:
        ws = AgentWorkspace(
            scenario=scenario, library=library, base_policy_path=scen_policy_path,
            run_dir=tmp / "run", shared_space=shared_space,
            eval_seed=seed, verify_seed=seed + 1000,
            verify_episode_count=verify_n, confirm_episode_count=confirm_n,
            plateau_rounds=3,
            budget_limits={
                "max_tool_calls": 1000, "max_probe_calls": 1000,
                "max_verify_episodes": 5000, "max_fallback_rounds": 50,
                "max_llm_calls": 1000, "max_tokens": 10_000_000,
            },
        )
        reg = build_registry()
        ex = SerialExecutor(
            safety=ws.safety, budget=ws.budget, artifacts=ws.artifacts,
            log_path=tmp / "traj.jsonl", workspace=ws,
        )
        n_missing = 0
        n_exec_err = 0
        for r in receipts:
            tool = reg.get(r["tool"])
            if tool is None:
                n_missing += 1
                continue
            res = ex.execute(tool, r.get("args", {}) or {}, call_id=r.get("call_id", ""))
            if res.code not in ("OK",):
                # Errors may have happened in the original run too; continue replaying.
                if res.code == "EXEC_ERROR":
                    n_exec_err += 1
        policy = ws.active_policy
        eps = episodes_for_scenario(scenario, profile, episodes_n, seed)
        summ, res_list = eval_policy_episodes(
            policy, scenario, eps, profile, seed,
            encoder_correction=ws.encoder_offset_correction,
            mount_adaptation=ws.mount_adaptation,
        )
        meta = {
            "suite_scenario": scenario.name,
            "policy_source": ws.active_policy_source,
            "encoder_offset_correction": np.asarray(ws.encoder_offset_correction).tolist(),
            "mount_adaptation": dict(ws.mount_adaptation),
            "verified_success": float(summ["success_final_0.05"]),
            "verified_mean_final_pos_err": float(summ["mean_final_pos_err"]),
            "per_episode": res_list,
            "n_receipts": len(receipts),
            "n_missing_tools": n_missing,
            "n_exec_errors": n_exec_err,
            "finished": bool(ws.finished),
        }
        return policy, meta
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_replay(out_dir: Path, suites: Optional[List[str]] = None, seed: int = 0,
               episodes_n: int = 20):
    reg_dir = out_dir / "policies"
    reg_dir.mkdir(parents=True, exist_ok=True)
    report = []
    all_meta: Dict[str, Any] = {}
    for sdef in suite_defs():
        suite = sdef["suite"]
        if suites and suite not in suites:
            continue
        scen_map = build_scenario_map(sdef["scenario_suite"])
        for jp in sdef["json_paths"]:
            data = json.loads(Path(jp).read_text())
            run_root = Path(data["run_root"])
            results = data["results"]
            used_seed = int(data.get("seed", seed))
            used_episodes = int(data.get("episodes", episodes_n))
            # main delay is standalone with a fresh library/shared space
            shared_space: Dict[str, Any] = {}
            lib_dir = Path(tempfile.mkdtemp(prefix=f"replay_lib_{suite}_"))
            library = PatchLibrary(lib_dir)
            # replay non-delay in result order; delay separately
            ordered = [r for r in results if r["scenario"] != "delay_2_steps_limited"]
            ordered += [r for r in results if r["scenario"] == "delay_2_steps_limited"]
            for r in ordered:
                name = r["scenario"]
                if name not in scen_map:
                    print(f"[replay] unknown scenario {name} in {jp}")
                    continue
                sc = scen_map[name]
                profile = get_profile(getattr(sc, "robot_id", "panda") or "panda")
                if name == "delay_2_steps_limited":
                    shared_space = {}
                    library = PatchLibrary(Path(tempfile.mkdtemp(prefix="replay_lib_delay_")))
                try:
                    policy, meta = replay_scenario(
                        sc, run_root, shared_space, library,
                        sdef["default_policy"], used_seed, used_episodes, profile,
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"[replay] ERROR {suite}/{name}: {type(e).__name__}: {e}")
                    policy, meta = None, {"error": f"{type(e).__name__}: {e}"}
                if policy is not None:
                    pdir = reg_dir / suite
                    pdir.mkdir(parents=True, exist_ok=True)
                    save_policy(policy, pdir / f"{name}.pt",
                                extra={"suite": suite, "scenario": name, "seed": used_seed})
                    meta_path = pdir / f"{name}.json"
                    meta_path.write_text(json.dumps(meta, indent=2, default=str))
                    all_meta[f"{suite}/{name}"] = meta
                    logged = float(r.get("agent_success_0.05", -1))
                    print(f"[replay] {suite}/{name}: verified={meta['verified_success']:.2f} "
                          f"logged={logged:.2f} src={meta['policy_source']} "
                          f"missing={meta['n_missing_tools']} execerr={meta['n_exec_errors']}")
                else:
                    print(f"[replay] FAILED {suite}/{name}: {meta.get('error')}")
                report.append({
                    "suite": suite,
                    "scenario": name,
                    "seed": used_seed,
                    "episodes": used_episodes,
                    "logged_agent_success": r.get("agent_success_0.05"),
                    "logged_base_success": r.get("base_success_0.05"),
                    "replay_meta": meta,
                })
    (out_dir / "replay_report.json").write_text(json.dumps(report, indent=2, default=str))
    return all_meta


# ---------------------------------------------------------------------------
# Video rendering
# ---------------------------------------------------------------------------

def _camera_for(profile_name: str, scenario) -> Tuple[np.ndarray, float]:
    mount_name = getattr(getattr(scenario, "robot_mount", None), "name", "horizontal_table")
    if profile_name == "unitree_g1":
        return np.array([0.30, 0.0, 0.14]), 1.05
    if profile_name != "panda":
        return np.array([0.42, 0.0, 0.17]), 1.35
    if mount_name != "horizontal_table":
        return np.array([0.30, 0.0, 0.25]), 1.65
    return np.array([0.42, 0.0, 0.17]), 1.35


def _font(size: int, bold: bool = False):
    path = FONT_BOLD if bold else FONT_REG
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _overlay_frame(img_b, img_a, header, base_text, agent_text, time_text_b, time_text_a,
                   W, H, panel_w, panel_h, banner_h, label_h):
    canvas = Image.new("RGB", (W, banner_h + label_h + panel_h), (232, 236, 240))
    draw = ImageDraw.Draw(canvas)
    f_banner = _font(18, bold=True)
    f_label = _font(17, bold=True)
    f_small = _font(15)
    draw.rectangle([0, 0, W, banner_h], fill=(28, 37, 48))
    draw.text((12, 8), header, fill=(245, 248, 250), font=f_banner)
    y_label = banner_h
    draw.rectangle([0, y_label, panel_w, y_label + label_h], fill=(44, 70, 94))
    draw.rectangle([panel_w, y_label, W, y_label + label_h], fill=(104, 55, 34))
    draw.text((12, y_label + 5), base_text, fill=(255, 255, 255), font=f_label)
    draw.text((panel_w + 12, y_label + 5), agent_text, fill=(255, 255, 255), font=f_label)
    canvas.paste(Image.fromarray(img_b), (0, y_label + label_h))
    canvas.paste(Image.fromarray(img_a), (panel_w, y_label + label_h))
    # dynamic small text at bottom-left of each panel
    y_panel = y_label + label_h
    for xoff, txt in ((0, time_text_b), (panel_w, time_text_a)):
        draw.rectangle([xoff + 6, y_panel + panel_h - 28, xoff + 220, y_panel + panel_h - 6],
                       fill=(20, 24, 30))
        draw.text((xoff + 12, y_panel + panel_h - 25), txt, fill=(255, 255, 255), font=f_small)
    return np.asarray(canvas)


def record_video_for_scenario(scenario, suite: str, profile, base_policy, agent_policy,
                              base_meta, agent_meta, episodes, ep_idx, out_path: Path,
                              seed: int = 0, fps: int = 25, max_steps: int = 150,
                              panel_w: int = 640, panel_h: int = 480):
    W = panel_w * 2
    banner_h = 42
    label_h = 30
    H = banner_h + label_h + panel_h
    font_small = _font(16)
    # base/agent envs
    kwargs = dict(
        space=scenario.space_shift,
        group=scenario.group_shift,
        object_spec=getattr(scenario, "object_spec", None),
        robot_mount=getattr(scenario, "robot_mount", None),
        robot_profile=profile,
    )
    env_b = ShiftedEnv(mount_adaptation=None, **kwargs)
    env_a = ShiftedEnv(mount_adaptation=agent_meta.get("mount_adaptation") or None, **kwargs)
    box_pos, target_pos = episodes[ep_idx]
    # observation builders
    def make_obs_fn(env, encoder_corr, mount_adapt):
        fk = EncoderFK(env.base.model, env.robot_profile)
        bias = np.asarray(getattr(scenario, "obs_bias", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        noise = float(getattr(scenario, "obs_noise_std", 0.0))
        target_bias = getattr(scenario.space_shift, "target_obs_offset", None)
        base_frame_pose = None
        if bool((mount_adapt or {}).get("base_frame_obs", False)):
            from native_env import quat_to_mat
            mount = scenario.robot_mount if getattr(scenario, "robot_mount", None) is not None else env.robot_mount
            base_frame_pose = (np.asarray(mount.pos, dtype=np.float64),
                               quat_to_mat(np.asarray(mount.quat_wxyz, dtype=np.float64)))
        rng = np.random.default_rng(seed * 100000 + ep_idx + 12345)
        def first(obs_true):
            return realistic_obs(env, obs_true, bias, noise, rng, fk,
                                  target_obs_offset=target_bias,
                                  encoder_offset_correction=encoder_corr,
                                  base_frame_pose=base_frame_pose)
        def next_obs(obs_true):
            return realistic_obs(env, obs_true, bias, noise, rng, fk,
                                  target_obs_offset=target_bias,
                                  encoder_offset_correction=encoder_corr)
        return first, next_obs
    first_b, next_b = make_obs_fn(env_b, None, None)
    first_a, next_a = make_obs_fn(env_a, np.asarray(agent_meta.get("encoder_offset_correction", np.zeros(7))), agent_meta.get("mount_adaptation"))
    obs_true_b = env_b.reset(box_pos=box_pos, target_pos=target_pos)
    obs_true_a = env_a.reset(box_pos=box_pos, target_pos=target_pos)
    obs_b = first_b(obs_true_b) if getattr(scenario, "realistic_obs", False) else obs_true_b
    obs_a = first_a(obs_true_a) if getattr(scenario, "realistic_obs", False) else obs_true_a
    # renderers
    ren_b = mujoco.Renderer(env_b.base.model, height=panel_h, width=panel_w)
    ren_a = mujoco.Renderer(env_a.base.model, height=panel_h, width=panel_w)
    lookat, dist = _camera_for(getattr(profile, "name", "panda"), scenario)
    cam_b = mujoco.MjvCamera(); cam_b.lookat[:] = lookat; cam_b.distance = dist; cam_b.azimuth = 135; cam_b.elevation = -25
    cam_a = mujoco.MjvCamera(); cam_a.lookat[:] = lookat; cam_a.distance = dist; cam_a.azimuth = 135; cam_a.elevation = -25
    def render_pair():
        ren_b.update_scene(env_b.base.data, camera=cam_b)
        fb = ren_b.render().copy()
        ren_a.update_scene(env_a.base.data, camera=cam_a)
        fa = ren_a.render().copy()
        return fb, fa
    def pos_err(env):
        return float(np.linalg.norm(env.base.data.xpos[env.base.obj_body] - env.base.target_pos))
    def box_ok(env):
        return pos_err(env) < SUCCESS_THRESHOLD
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "mpeg4", "-q:v", "3",
        "-pix_fmt", "yuv420p", str(tmp_out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    header = f"{suite.upper()} | {scenario.name} | seed {seed} | ep {ep_idx}"
    base_succ = base_meta.get("logged_base_success", 0.0)
    agent_succ = agent_meta.get("logged_agent_success", 0.0)
    base_label = f"BASE  (success {base_meta.get('verified_base_success', base_succ):.2f})"
    agent_label = f"DEEPSEEK AGENT  (success {agent_meta.get('verified_agent_success', agent_succ):.2f})"
    done_b = done_a = False
    steps = 0
    for t in range(max_steps + 1):
        fb, fa = render_pair()
        tb = f"t={t*0.02:4.2f}s  err={pos_err(env_b):.3f}m" + ("  [done]" if done_b else "")
        ta = f"t={t*0.02:4.2f}s  err={pos_err(env_a):.3f}m" + ("  [done]" if done_a else "")
        frame = _overlay_frame(fb, fa, header, base_label, agent_label, tb, ta,
                               W, H, panel_w, panel_h, banner_h, label_h)
        proc.stdin.write(frame.tobytes())
        steps = t + 1
        if t == max_steps:
            break
        if not done_b:
            with torch.no_grad():
                a_b = base_policy(torch.from_numpy(obs_b).unsqueeze(0)).squeeze(0).numpy()
            res_b = env_b.step(a_b)
            if getattr(scenario, "realistic_obs", False):
                if res_b.done:
                    done_b = True
                else:
                    obs_b = next_b(res_b.obs)
            else:
                obs_b = res_b.obs
                done_b = bool(res_b.done)
        if not done_a:
            with torch.no_grad():
                a_a = agent_policy(torch.from_numpy(obs_a).unsqueeze(0)).squeeze(0).numpy()
            res_a = env_a.step(a_a)
            if getattr(scenario, "realistic_obs", False):
                if res_a.done:
                    done_a = True
                else:
                    obs_a = next_a(res_a.obs)
            else:
                obs_a = res_a.obs
                done_a = bool(res_a.done)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc} for {out_path}")
    tmp_out.replace(out_path)
    return {
        "video": str(out_path),
        "steps": steps,
        "final_box_err_base": pos_err(env_b),
        "final_box_err_agent": pos_err(env_a),
        "success_base_video": bool(pos_err(env_b) < SUCCESS_THRESHOLD),
        "success_agent_video": bool(pos_err(env_a) < SUCCESS_THRESHOLD),
    }


def choose_episode(base_res_list, agent_res_list):
    agent_succ = [i for i, r in enumerate(agent_res_list) if r.get("success_final_0.05")]
    if agent_succ:
        contrast = [i for i in agent_succ if not base_res_list[i].get("success_final_0.05")]
        return (contrast or agent_succ)[0]
    return int(min(range(len(agent_res_list)), key=lambda i: agent_res_list[i].get("final_pos_err", 1e9)))


def run_record(out_dir: Path, suites: Optional[List[str]] = None, seed: int = 0,
               episodes_n: int = 20):
    reg_dir = out_dir / "policies"
    index = []
    for sdef in suite_defs():
        suite = sdef["suite"]
        if suites and suite not in suites:
            continue
        scen_map = build_scenario_map(sdef["scenario_suite"])
        # determine scenario order and metadata from replay report / json definitions
        entries = []
        for jp in sdef["json_paths"]:
            data = json.loads(Path(jp).read_text())
            for r in data["results"]:
                entries.append((r["scenario"], r, int(data.get("seed", seed)),
                                int(data.get("episodes", episodes_n))))
        # preserve suite order (for robot_assets combine sorted by suite definition order)
        order = list(scen_map.keys())
        entries.sort(key=lambda e: order.index(e[0]) if e[0] in order else 999)
        for name, logged, used_seed, used_eps in entries:
            sc = scen_map[name]
            profile = get_profile(getattr(sc, "robot_id", "panda") or "panda")
            pdir = reg_dir / suite
            agent_pol_path = pdir / f"{name}.pt"
            meta_path = pdir / f"{name}.json"
            if agent_pol_path.exists() and meta_path.exists():
                agent_policy = load_policy(agent_pol_path)
                agent_replay_meta = json.loads(meta_path.read_text())
            else:
                print(f"[record] missing replayed agent policy for {suite}/{name}; using base")
                agent_policy = None
                agent_replay_meta = {}
            base_policy_path = getattr(sc, "policy_path", None) or sdef["default_policy"]
            base_policy = load_policy(base_policy_path)
            if agent_policy is None:
                agent_policy = base_policy
            episodes = episodes_for_scenario(sc, profile, used_eps, used_seed)
            base_summ, base_res_list = eval_policy_episodes(
                base_policy, sc, episodes, profile, used_seed,
            )
            agent_summ, agent_res_list = eval_policy_episodes(
                agent_policy, sc, episodes, profile, used_seed,
                encoder_correction=np.asarray(agent_replay_meta.get("encoder_offset_correction", np.zeros(7))),
                mount_adaptation=agent_replay_meta.get("mount_adaptation") or None,
            )
            ep_idx = choose_episode(base_res_list, agent_res_list)
            base_meta = {
                "logged_base_success": float(logged.get("base_success_0.05", base_summ["success_final_0.05"])),
                "verified_base_success": float(base_summ["success_final_0.05"]),
            }
            agent_meta = {
                "logged_agent_success": float(logged.get("agent_success_0.05", agent_summ["success_final_0.05"])),
                "verified_agent_success": float(agent_summ["success_final_0.05"]),
                "encoder_offset_correction": agent_replay_meta.get("encoder_offset_correction", [0.0] * 7),
                "mount_adaptation": agent_replay_meta.get("mount_adaptation", {}),
                "policy_source": agent_replay_meta.get("policy_source", "base_fallback"),
            }
            out_path = out_dir / suite / f"{name}.mp4"
            t0 = time.time()
            try:
                info = record_video_for_scenario(
                    sc, suite, profile, base_policy, agent_policy,
                    base_meta, agent_meta, episodes, ep_idx,
                    out_path, seed=used_seed,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[record] ERROR {suite}/{name}: {type(e).__name__}: {e}")
                continue
            info.update({
                "suite": suite,
                "scenario": name,
                "seed": used_seed,
                "episode_index": ep_idx,
                "base_success": base_meta["logged_base_success"],
                "agent_success": agent_meta["logged_agent_success"],
                "base_verified_success": base_meta["verified_base_success"],
                "agent_verified_success": agent_meta["verified_agent_success"],
                "agent_policy_source": agent_meta["policy_source"],
                "notes": getattr(sc, "notes", ""),
                "render_sec": round(time.time() - t0, 2),
            })
            index.append(info)
            print(f"[record] {suite}/{name}: ep={ep_idx} -> {out_path} "
                  f"base={info['success_base_video']} agent={info['success_agent_video']} "
                  f"({info['render_sec']}s)")
    # merge with existing index entries from other suites
    index_path = out_dir / "index.json"
    merged = {}
    if index_path.exists():
        try:
            for it in json.loads(index_path.read_text()):
                merged[(it["suite"], it["scenario"])] = it
        except Exception:
            pass
    for it in index:
        merged[(it["suite"], it["scenario"])] = it
    suite_order = [s["suite"] for s in suite_defs()]
    index = sorted(merged.values(), key=lambda it: (
        suite_order.index(it["suite"]) if it["suite"] in suite_order else 99,
        it["scenario"],
    ))
    index_path.write_text(json.dumps(index, indent=2, default=str))
    # markdown index
    lines = ["# Sim2Sim experiment videos", "",
             "Side-by-side rollouts: left = base policy, right = DeepSeek agent final policy.",
             "Each video uses one representative evaluation episode per scenario; banner success",
             "rates are the replay-verified success on the 20-episode evaluation split (logged JSON",
             "rates are kept in the table below).", "",
             "| Suite | Scenario | Ep | Base logged | Base replay | Agent logged | Agent replay | Agent policy source | Video |",
             "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for it in index:
        rel = Path(it["video"]).relative_to(out_dir)
        lines.append(
            f"| {it['suite']} | `{it['scenario']}` | {it['episode_index']} | "
            f"{it['base_success']:.2f} | {it['base_verified_success']:.2f} | "
            f"{it['agent_success']:.2f} | {it['agent_verified_success']:.2f} | "
            f"{it.get('agent_policy_source', '')} | [{rel}]({rel}) |"
        )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n")
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="logs/videos/sim2sim")
    ap.add_argument("--stage", default="all", choices=["replay", "record", "all"])
    ap.add_argument("--suite", default="", help="optional comma-separated suite filter")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()
    suites = [s.strip() for s in args.suite.split(",") if s.strip()] or None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.stage in ("replay", "all"):
        print("=== replaying agent tool receipts ===")
        run_replay(out_dir, suites=suites, seed=args.seed, episodes_n=args.episodes)
        print(f"replay done in {time.time()-t0:.1f}s")
    if args.stage in ("record", "all"):
        print("=== recording videos ===")
        run_record(out_dir, suites=suites, seed=args.seed, episodes_n=args.episodes)
        print(f"record done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
