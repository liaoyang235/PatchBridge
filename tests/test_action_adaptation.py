import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from action_adaptation import ActionLayer


def _obs(d_box_grip=0.05, d_target_box=0.30):
    obs = np.zeros(66, dtype=np.float64)
    obs[46:49] = [d_box_grip, 0.0, 0.0]
    obs[49:52] = [d_target_box, 0.0, 0.0]
    return obs


def test_release_gate_suppresses_opening_while_holding_far_from_target():
    layer = ActionLayer({"release_gate": True, "release_dist": 0.12, "grasp_radius": 0.15})
    close = np.zeros(8); close[7] = -0.5
    layer(close, _obs(), 0)
    open_cmd = np.zeros(8); open_cmd[7] = 0.8
    out = layer(open_cmd, _obs(d_target_box=0.30), 1)
    assert out[7] <= 0.0
    # near target opening is allowed
    out2 = layer(open_cmd, _obs(d_target_box=0.05), 2)
    assert out2[7] > 0.0


def test_slip_pause_and_hold_arm_scale():
    close = np.zeros(8); close[7] = -0.5; close[:7] = 0.8
    layer = ActionLayer({"hold_arm_scale": 0.5, "release_dist": 0.12})
    layer(close, _obs(d_box_grip=0.05, d_target_box=0.30), 0)
    out = layer(close, _obs(d_box_grip=0.05, d_target_box=0.30), 1)
    assert np.allclose(out[:7], 0.4)
    layer2 = ActionLayer({"slip_pause_steps": 5, "slip_threshold": 0.002, "release_dist": 0.12})
    layer2(close, _obs(d_box_grip=0.05, d_target_box=0.30), 0)
    out2 = layer2(close, _obs(d_box_grip=0.06, d_target_box=0.30), 1)
    assert np.allclose(out2[:7], 0.0)
    assert out2[7] <= -0.4


def test_squeeze_and_ema_and_reset():
    layer = ActionLayer({"squeeze": 0.2, "ema_arm": 0.5})
    close = np.zeros(8); close[7] = -0.3; close[:7] = 1.0
    out = layer(close, _obs(), 0)
    assert out[7] < -0.3
    assert np.allclose(out[:7], 0.5)
    layer.reset()
    out = layer(close, _obs(), 0)
    assert np.allclose(out[:7], 0.5)
