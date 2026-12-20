#!/usr/bin/env python
"""DAgger behavior cloning with a reactive state-feedback scripted expert.

Used for robot arms where from-scratch PPO plateaus in a local optimum
(drag-only or premature gripper closure).  The expert is a resolved-rate
Cartesian controller with a 3-phase state machine (approach -> close -> carry)
and produces closed-loop corrective labels on states visited by the student.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation

from perturb import ObjectSpec, ShiftedEnv
from probes import PandaIK
from policy_model import PolicyMLP, load_policy, save_policy
from robot_envs.profiles import get_profile, sample_episode_for_profile

EXPERT_PARAMS = {
    "kuka_iiwa_14": dict(dz=0.022, mja=0.04, mjc=0.008, gclose=200.0, kp=0.9),
    "unitree_g1": dict(dz=0.022, mja=0.04, mjc=0.015, gclose=200.0, kp=0.9),
}


class ReactiveExpert:
    def __init__(self, env, prof, bp, tp, dz=0.022, mja=0.04, mjc=0.008,
                 gclose=200.0, kp=0.9):
        self.env = env
        self.base = env.base
        self.ik = PandaIK(self.base.model, prof)
        self.bp = np.asarray(bp, dtype=np.float64)
        self.tp = np.asarray(tp, dtype=np.float64)
        self.dz = float(dz)
        self.mja = float(mja)
        self.mjc = float(mjc)
        self.gclose = float(gclose)
        self.kp = float(kp)
        self.gopen = float(prof.gripper_open_ctrl)
        self.gscale = float(prof.gripper_action_scale)
        self.state = 0
        self.cs = 0

    def action(self):
        base = self.base
        d = base.data
        m = base.model
        site = base.gripper_site
        sp = d.site_xpos[site].copy()
        sr = d.site_xmat[site].reshape(3, 3)
        tgt = (self.tp if self.state == 2 else self.bp) + np.array([0.0, 0.0, self.dz])
        ep = tgt - sp
        er = Rotation.from_matrix(self.ik.down_rot @ sr.T).as_rotvec()
        if self.state == 0 and np.linalg.norm(ep) < 0.012 and np.linalg.norm(er) < 0.08:
            self.state = 1
            self.cs = 0
        jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jacp, jacr, site)
        Jp, Jr = jacp[:, :7], jacr[:, :7]
        qv = d.qvel[:7]
        vd = self.kp * ep - 0.1 * (Jp @ qv)
        wd = 0.9 * er - 0.08 * (Jr @ qv)
        J = np.vstack([Jp, 0.4 * Jr])
        tw = np.concatenate([vd, 0.4 * wd])
        dq = J.T @ np.linalg.solve(J @ J.T + 0.05**2 * np.eye(6), tw)
        mx = np.max(np.abs(dq))
        mj = self.mja if self.state == 0 else self.mjc
        if mx > mj:
            dq *= mj / mx
        a_arm = np.clip(dq / 0.04, -1.0, 1.0)
        gt = self.gopen if self.state == 0 else self.gclose
        ag = float(np.clip((gt - base.ctrl_cmd[7]) / self.gscale, -1.0, 1.0)) * 0.8
        if self.state == 1:
            if d.qpos[base.drv_qposadr[0]] > 0.4:
                self.cs += 1
            if self.cs >= 6:
                self.state = 2
        return np.r_[a_arm, ag].astype(np.float32)


def collect_expert_episode(prof, bp, tp, params, rng):
    env = ShiftedEnv(robot_profile=prof)
    obs = env.reset(box_pos=bp, target_pos=tp)
    ex = ReactiveExpert(env, prof, bp, tp, **params)
    obs_l, act_l = [], []
    for t in range(150):
        a = ex.action()
        obs_l.append(obs.copy()); act_l.append(a)
        res = env.step(a); obs = res.obs
    b = env.base.data.xpos[env.base.obj_body]
    err = float(np.linalg.norm(b - tp))
    return np.asarray(obs_l, np.float32), np.asarray(act_l, np.float32), err < 0.05, err


def collect_dagger_episode(prof, policy, bp, tp, params):
    env = ShiftedEnv(robot_profile=prof)
    obs = env.reset(box_pos=bp, target_pos=tp)
    ex = ReactiveExpert(env, prof, bp, tp, **params)
    obs_l, act_l = [], []
    for t in range(150):
        a_student = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).detach().numpy()
        a_expert = ex.action()
        obs_l.append(obs.copy()); act_l.append(a_expert)
        res = env.step(a_student); obs = res.obs
    return np.asarray(obs_l, np.float32), np.asarray(act_l, np.float32)


def eval_policy(policy, prof, eps_list):
    env = ShiftedEnv(robot_profile=prof)
    succ, errs = [], []
    for bp, tp in eps_list:
        obs = env.reset(box_pos=bp, target_pos=tp)
        for t in range(150):
            with torch.no_grad():
                a = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
            res = env.step(a); obs = res.obs
        e = float(np.linalg.norm(env.base.data.xpos[env.base.obj_body] - tp))
        succ.append(e < 0.05); errs.append(e)
    return float(np.mean(succ)), float(np.mean(errs)), errs


def train_model(X, Y, val_frac, epochs, device, obs_mean=None, obs_std=None, seed=0):
    rng = np.random.default_rng(seed)
    if obs_mean is None:
        obs_mean = X.mean(axis=0).astype(np.float32)
        obs_std = X.std(axis=0).astype(np.float32)
        obs_std = np.where(obs_std < 1e-3, 1.0, obs_std).astype(np.float32)
    model = PolicyMLP(obs_mean=obs_mean, obs_std=obs_std).to(device)
    perm = rng.permutation(len(X))
    n_val = max(1, int(val_frac * len(X)))
    vi, ti = perm[:n_val], perm[n_val:]
    Xt = torch.from_numpy(X[ti]).to(device); Yt = torch.from_numpy(Y[ti]).to(device)
    Xv = torch.from_numpy(X[vi]).to(device); Yv = torch.from_numpy(Y[vi]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    bs = 2048
    best_val = 1e9; best_state = None
    for ep in range(epochs):
        model.train()
        idx = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), bs):
            j = idx[i:i + bs]
            loss = nn.functional.mse_loss(model(Xt[j]), Yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = float(nn.functional.mse_loss(model(Xv), Yv).item())
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, obs_mean, obs_std, best_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--target_success", type=int, default=300)
    ap.add_argument("--max_episodes", type=int, default=900)
    ap.add_argument("--dagger_iters", type=int, default=3)
    ap.add_argument("--dagger_episodes", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_eps", type=int, default=30)
    args = ap.parse_args()
    prof = get_profile(args.robot)
    params = EXPERT_PARAMS[args.robot]
    rng = np.random.default_rng(args.seed)
    base_env = prof.make_env()
    Xs, Ys = [], []
    n_ok = 0
    t0 = time.time()
    for ep in range(args.max_episodes):
        bp, tp = sample_episode_for_profile(rng, base_env.init_obj_pos, prof)
        X, Y, ok, err = collect_expert_episode(prof, bp, tp, params, rng)
        if ok:
            Xs.append(X); Ys.append(Y); n_ok += 1
        if (ep + 1) % 100 == 0:
            print(f"[expert] ep={ep+1} ok={n_ok} rate={n_ok/(ep+1):.2f} "
                  f"elapsed={time.time()-t0:.1f}s")
        if n_ok >= args.target_success:
            break
    print(f"[expert] episodes={ep+1} ok={n_ok}")
    X = np.concatenate(Xs, 0); Y = np.concatenate(Ys, 0)
    # held-out eval episodes
    eval_eps = [sample_episode_for_profile(rng, base_env.init_obj_pos, prof)
                for _ in range(args.eval_eps)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, "dataset", X.shape)
    model, mean, std, vloss = train_model(X, Y, 0.1, args.epochs, device, seed=args.seed)
    model_cpu = model.cpu()
    sr, me, errs = eval_policy(model_cpu, prof, eval_eps)
    print(f"[bc] val_mse={vloss:.5f} eval success={sr:.3f} mean_err={me:.3f}")
    best_sr, best_model, best_tag = sr, {k: v.clone() for k, v in model_cpu.state_dict().items()}, "bc"
    all_X, all_Y = [X], [Y]
    # DAgger iterations
    for it in range(1, args.dagger_iters + 1):
        student = PolicyMLP(obs_mean=mean, obs_std=std)
        student.load_state_dict(best_model); student.eval()
        Dx, Dy = [], []
        for k in range(args.dagger_episodes):
            bp, tp = sample_episode_for_profile(rng, base_env.init_obj_pos, prof)
            ox, ay = collect_dagger_episode(prof, student, bp, tp, params)
            Dx.append(ox); Dy.append(ay)
        Dx = np.concatenate(Dx, 0); Dy = np.concatenate(Dy, 0)
        all_X.append(Dx); all_Y.append(Dy)
        Xa = np.concatenate(all_X, 0); Ya = np.concatenate(all_Y, 0)
        model, mean, std, vloss = train_model(Xa, Ya, 0.1, max(20, args.epochs // 2),
                                              device, obs_mean=mean, obs_std=std, seed=args.seed + it)
        model_cpu = model.cpu()
        sr, me, errs = eval_policy(model_cpu, prof, eval_eps)
        print(f"[dagger {it}] n={len(Xa)} val_mse={vloss:.5f} eval success={sr:.3f} mean_err={me:.3f}")
        if sr > best_sr:
            best_sr, best_model, best_tag = sr, {k: v.clone() for k, v in model_cpu.state_dict().items()}, f"dagger{it}"
    final = PolicyMLP(obs_mean=mean, obs_std=std)
    final.load_state_dict(best_model); final.eval()
    out = Path(args.out or f"logs/exported_policy/{args.robot}_base/policy.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_policy(final, out, extra={"method": f"dagger_bc_scripted_expert:{best_tag}",
                                    "robot": args.robot, "eval_success": best_sr})
    print("saved", out, "best_tag", best_tag, "best_eval_success", best_sr)


if __name__ == "__main__":
    main()
