#!/usr/bin/env python
"""Behavior-cloning fallback trainer for robots whose PPO policy gets stuck.

Uses a smooth scripted Cartesian/IK pick-and-place expert to generate successful
66-d->8-d trajectories, filters to successful episodes, then supervises the
standard PolicyMLP architecture (same 66->32x4->16 tanh policy format).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from perturb import ObjectSpec, ShiftedEnv
from probes import PandaIK
from policy_model import PolicyMLP, save_policy
from robot_envs.profiles import get_profile, sample_episode_for_profile


def smooth_traj(env, prof, q_target, g_target, steps, gain=1.0):
    base = env.base
    q0 = base.ctrl_cmd[:7].copy()
    gscale = float(prof.gripper_action_scale)
    for i in range(1, steps + 1):
        s = 0.5 * (1.0 - np.cos(np.pi * i / steps))
        qd = q0 + (q_target - q0) * s
        cur = base.ctrl_cmd
        a = np.r_[
            np.clip((qd - cur[:7]) / 0.04, -1.0, 1.0) * gain,
            np.clip((g_target - cur[7]) / gscale, -1.0, 1.0) * 0.8,
        ]
        env.step(a)


def run_expert_episode(prof, bp, tp, obj, dz=0.020, transport_steps=52,
                       close_steps=14, approach_scale=1.0):
    env = ShiftedEnv(robot_profile=prof)
    base = env.base
    ik = PandaIK(base.model, prof)
    gopen = float(prof.gripper_open_ctrl)
    gclosed = float(prof.gripper_closed_ctrl)
    gscale = float(prof.gripper_action_scale)
    obs = env.reset(box_pos=bp, target_pos=tp)
    obs_list = []
    act_list = []
    steps = 0
    qhome = base.ctrl_cmd[:7].copy()
    q_above = ik.solve(
        np.array([bp[0], bp[1], max(bp[2] + 0.18, 0.24)]),
        ik.down_rot, q_init=qhome,
    )
    q_hover = ik.solve(
        np.array([bp[0], bp[1], bp[2] + 0.09]), ik.down_rot, q_init=q_above
    )
    q_grasp = ik.solve(
        np.array([bp[0], bp[1], bp[2] + dz]), ik.down_rot, q_init=q_hover
    )
    q_tgt = ik.solve(
        np.array([tp[0], tp[1], tp[2] + dz]), ik.down_rot, q_init=q_grasp
    )

    phases = [(q_above, gopen, 18), (q_hover, gopen, 10),
              (q_grasp, gopen, 12)]
    for qt, gt, n in phases:
        n = max(3, int(round(n * approach_scale)))
        for i in range(1, n + 1):
            s = 0.5 * (1.0 - np.cos(np.pi * i / n))
            q0 = base.ctrl_cmd[:7].copy()
            # q0 must be start of this phase: compute from fixed phase start below
            break
        # phase interpolation from current ctrl to target (same as smooth_traj)
        q_start = base.ctrl_cmd[:7].copy()
        for i in range(1, n + 1):
            s = 0.5 * (1.0 - np.cos(np.pi * i / n))
            qd = q_start + (qt - q_start) * s
            cur = base.ctrl_cmd
            a = np.r_[
                np.clip((qd - cur[:7]) / 0.04, -1.0, 1.0),
                np.clip((gt - cur[7]) / gscale, -1.0, 1.0) * 0.8,
            ]
            obs_list.append(obs.copy())
            act_list.append(a.astype(np.float32))
            res = env.step(a)
            obs = res.obs
            steps += 1
    # close around the box while holding the grasp arm target
    for _ in range(close_steps):
        cur = base.ctrl_cmd
        a = np.r_[
            np.clip((q_grasp - cur[:7]) / 0.04, -1.0, 1.0) * 0.8,
            np.clip((gclosed - cur[7]) / gscale, -1.0, 1.0) * 0.8,
        ]
        obs_list.append(obs.copy())
        act_list.append(a.astype(np.float32))
        res = env.step(a)
        obs = res.obs
        steps += 1
    # smooth transfer to target, gripper closed
    ntrans = max(8, min(transport_steps, 150 - steps))
    q_start = base.ctrl_cmd[:7].copy()
    for i in range(1, ntrans + 1):
        s = 0.5 * (1.0 - np.cos(np.pi * i / ntrans))
        qd = q_start + (q_tgt - q_start) * s
        cur = base.ctrl_cmd
        a = np.r_[
            np.clip((qd - cur[:7]) / 0.04, -1.0, 1.0),
            np.clip((gclosed - cur[7]) / gscale, -1.0, 1.0) * 0.8,
        ]
        obs_list.append(obs.copy())
        act_list.append(a.astype(np.float32))
        res = env.step(a)
        obs = res.obs
        steps += 1
    while steps < 150:
        a = np.zeros(8, dtype=np.float32)
        obs_list.append(obs.copy())
        act_list.append(a)
        res = env.step(a)
        obs = res.obs
        steps += 1
    b = base.data.xpos[base.obj_body]
    err = float(np.linalg.norm(b - tp))
    lift = float(b[2] - bp[2])
    ok = err < 0.05 and lift > 0.04
    return np.asarray(obs_list, np.float32), np.asarray(act_list, np.float32), ok, err, lift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--target_success", type=int, default=300)
    ap.add_argument("--max_episodes", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_eps", type=int, default=20)
    args = ap.parse_args()
    prof = get_profile(args.robot)
    obj = ObjectSpec()
    rng = np.random.default_rng(args.seed)
    base_env = prof.make_env()
    obs_list = []
    act_list = []
    n_ok = 0
    t0 = time.time()
    for ep in range(args.max_episodes):
        bp, tp = sample_episode_for_profile(rng, base_env.init_obj_pos, prof)
        dz = float(rng.uniform(0.016, 0.024))
        ntr = int(rng.integers(46, 58))
        obs, acts, ok, err, lift = run_expert_episode(prof, bp, tp, obj, dz=dz,
                                                      transport_steps=ntr)
        if ok:
            obs_list.append(obs)
            act_list.append(acts)
            n_ok += 1
        if (ep + 1) % 100 == 0:
            print(f"[collect] ep={ep+1} ok={n_ok} rate={n_ok/(ep+1):.2f} "
                  f"elapsed={time.time()-t0:.1f}s")
        if n_ok >= args.target_success:
            break
    print(f"[collect] done episodes={ep+1} ok={n_ok} rate={n_ok/(ep+1):.2f}")
    if n_ok == 0:
        raise SystemExit("no successful expert episodes")
    X = np.concatenate(obs_list, axis=0)
    Y = np.concatenate(act_list, axis=0)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-3, 1.0, std)
    print("dataset", X.shape, "obs range", X.min(), X.max())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PolicyMLP(obs_mean=mean, obs_std=std).to(device)
    # split
    perm = rng.permutation(len(X))
    n_val = max(1, int(0.1 * len(X)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    Xt = torch.from_numpy(X[tr_idx]).to(device)
    Yt = torch.from_numpy(Y[tr_idx]).to(device)
    Xv = torch.from_numpy(X[val_idx]).to(device)
    Yv = torch.from_numpy(Y[val_idx]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bs = 2048
    best_val = 1e9
    best_state = None
    for ep in range(args.epochs):
        model.train()
        idx = torch.randperm(len(Xt), device=device)
        tot = 0.0
        nb = 0
        for i in range(0, len(Xt), bs):
            j = idx[i:i + bs]
            pred = model(Xt[j])
            loss = nn.functional.mse_loss(pred, Yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.item()); nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = float(nn.functional.mse_loss(model(Xv), Yv).item())
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"[bc] epoch={ep+1} train_loss={tot/max(1,nb):.5f} val_loss={vloss:.5f}")
    model.load_state_dict(best_state)
    model.eval()
    out = Path(args.out or f"logs/exported_policy/{args.robot}_base/policy.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_policy(model.cpu(), out, extra={"method": "behavior_cloning_scripted_expert",
                                          "robot": args.robot, "val_mse": best_val})
    print("saved", out, "val_mse", best_val)

    # quick closed-loop native eval
    succ = []
    errs = []
    env_eval = ShiftedEnv(robot_profile=prof)
    for i in range(args.eval_eps):
        bp, tp = sample_episode_for_profile(rng, env_eval.base.init_obj_pos, prof)
        obs = env_eval.reset(box_pos=bp, target_pos=tp)
        for t in range(150):
            with torch.no_grad():
                a = model(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
            res = env_eval.step(a)
            obs = res.obs
        e = float(np.linalg.norm(env_eval.base.data.xpos[env_eval.base.obj_body] - tp))
        succ.append(e < 0.05); errs.append(e)
    print(f"[eval] {args.robot} success={np.mean(succ):.3f} mean_err={np.mean(errs):.3f} errs={[round(float(e),3) for e in errs]}")


if __name__ == "__main__":
    main()
