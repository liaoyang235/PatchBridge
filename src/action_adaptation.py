"""Unified action-layer adaptation transforms for contact-limited tasks."""
from __future__ import annotations

import numpy as np


class ActionLayer:
    """Phase-aware gripper / arm action transform (stateful per episode).

    Uses only deployable observation fields:
      obs[46:49] = box_pos - gripper_pos
      obs[49:52] = target_pos - box_pos
    Configuration keys (all default to no-op):
      ema_arm (float): EMA coefficient for arm actions (1.0 = off)
      ema_grip (float): EMA coefficient for gripper action (1.0 = off)
      arm_scale (float): scale arm actions
      release_gate (bool): suppress positive (opening) gripper actions while
        holding an object far from the target.
      release_dist (float): target-box distance below which opening is allowed.
      grasp_radius (float): box-gripper distance below which the object counts
        as held/near-hand.
      squeeze (float): extra negative gripper action while holding away from target.
      close_hold_steps (int): after a close command, enforce closure for this many
        steps while holding away from target.
      close_hold_action (float): forced gripper action during close hold.
    """

    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})
        self.reset()

    def reset(self):
        self.prev_arm = np.zeros(7, dtype=np.float64)
        self.prev_grip = 0.0
        self.closed_seen = False
        self.close_hold = 0
        self.prev_d_bg = None
        self.prev_box_z = None
        self.slip_pause = 0

    def __call__(self, action, obs, step: int = 0):
        cfg = self.config
        raw = np.asarray(action, dtype=np.float64).reshape(-1).copy()
        out = raw.copy()
        if not cfg:
            return out
        obs = np.asarray(obs, dtype=np.float64)
        box_grip = obs[46:49]
        target_box = obs[49:52]
        d_bg = float(np.linalg.norm(box_grip))
        d_tb = float(np.linalg.norm(target_box))
        release_dist = float(cfg.get("release_dist", 0.15))
        grasp_radius = float(cfg.get("grasp_radius", 0.15))

        if raw[7] < -0.15:
            self.closed_seen = True
        if self.closed_seen and d_tb < release_dist and d_bg < grasp_radius:
            # near target: allow normal release behavior
            self.closed_seen = False

        ema_arm = float(cfg.get("ema_arm", 1.0))
        if ema_arm < 1.0:
            out[:7] = ema_arm * raw[:7] + (1.0 - ema_arm) * self.prev_arm
        else:
            out[:7] = raw[:7]
        arm_scale = float(cfg.get("arm_scale", 1.0))
        if arm_scale != 1.0:
            out[:7] = np.clip(out[:7] * arm_scale, -1.0, 1.0)
        self.prev_arm = out[:7].copy()

        ema_grip = float(cfg.get("ema_grip", 1.0))
        g = ema_grip * raw[7] + (1.0 - ema_grip) * self.prev_grip if ema_grip < 1.0 else raw[7]

        if cfg.get("close_hold_steps", 0) > 0 and raw[7] < -0.1:
            self.close_hold = max(self.close_hold, int(cfg["close_hold_steps"]))
        holding_away = (self.closed_seen and d_bg < grasp_radius and d_tb > release_dist)
        box_z = float(obs[11])
        if holding_away and self.prev_d_bg is not None:
            slip_thr = float(cfg.get("slip_threshold", 0.002))
            slip_inc = d_bg - self.prev_d_bg
            dropping = self.prev_box_z is not None and box_z < self.prev_box_z - 0.001
            if slip_inc > slip_thr or dropping:
                if cfg.get("slip_pause_steps", 0) > 0:
                    self.slip_pause = max(self.slip_pause, int(cfg["slip_pause_steps"]))
        self.prev_d_bg = d_bg
        self.prev_box_z = box_z
        if self.slip_pause > 0 and holding_away:
            out[:7] = 0.0
            g = min(g, float(cfg.get("slip_pause_action", -0.4)))
            self.slip_pause -= 1
        elif holding_away:
            hold_scale = float(cfg.get("hold_arm_scale", 1.0))
            if hold_scale < 1.0:
                out[:7] = out[:7] * hold_scale
        if self.close_hold > 0 and holding_away:
            g = min(g, float(cfg.get("close_hold_action", -0.2)))
            self.close_hold -= 1
        elif self.close_hold > 0:
            self.close_hold = 0

        if holding_away:
            squeeze = float(cfg.get("squeeze", 0.0))
            if squeeze > 0:
                g -= squeeze
            if cfg.get("release_gate", False):
                g = min(g, float(cfg.get("max_open_action", 0.0)))

        out[7] = float(np.clip(g, -1.0, 1.0))
        self.prev_grip = out[7]
        return out


ACTION_CANDIDATES = [
    ("none", {}),
    ("release_gate_d08", {"release_gate": True, "release_dist": 0.08}),
    ("release_gate_d12", {"release_gate": True, "release_dist": 0.12}),
    ("release_gate_d18", {"release_gate": True, "release_dist": 0.18}),
    ("squeeze_0.10", {"squeeze": 0.10}),
    ("squeeze_0.20", {"squeeze": 0.20}),
    ("squeeze_0.10_gate_d12", {"squeeze": 0.10, "release_gate": True, "release_dist": 0.12}),
    ("close_hold_10", {"close_hold_steps": 10, "close_hold_action": -0.2, "release_dist": 0.12}),
    ("close_hold_20", {"close_hold_steps": 20, "close_hold_action": -0.2, "release_dist": 0.12}),
    ("ema_arm_0.6", {"ema_arm": 0.6}),
    ("ema_grip_0.6", {"ema_grip": 0.6}),
    ("ema_all_0.7", {"ema_arm": 0.7, "ema_grip": 0.7}),
    ("hold_scale_0.5", {"hold_arm_scale": 0.5, "release_dist": 0.12}),
    ("hold_scale_0.7", {"hold_arm_scale": 0.7, "release_dist": 0.12}),
    ("slip_pause_5", {"slip_pause_steps": 5, "slip_threshold": 0.002, "release_dist": 0.12}),
    ("slip_pause_10", {"slip_pause_steps": 10, "slip_threshold": 0.002, "release_dist": 0.12}),
    ("slip_pause_scale", {"slip_pause_steps": 8, "slip_threshold": 0.002,
                          "hold_arm_scale": 0.6, "release_dist": 0.12}),
    ("gate_d08_scale0.6", {"release_gate": True, "release_dist": 0.08,
                           "hold_arm_scale": 0.6}),
]
