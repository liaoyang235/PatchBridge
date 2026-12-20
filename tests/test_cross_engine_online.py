import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cross_engine_genesis_online import (
    _accept_candidate,
    adaptive_group_candidates,
    apply_candidate_ops,
    robot_base_policy_paths,
    unified_candidates,
)
from policy_model import load_policy


def _res(n, wins, err):
    rows = [{"success": i < wins} for i in range(n)]
    return {"success_final_0.05": wins / n, "mean_final_err": err, "results": rows}


def test_strict_confirmation_acceptance_rule():
    # One extra success in 20 episodes must not be accepted.
    ok, detail = _accept_candidate(_res(20, 1, 0.30), _res(20, 0, 0.30))
    assert not ok and detail["reason"] == "insufficient_gain"
    # Two extra successes in 30 episodes meets >=5% and >=2 net wins.
    ok, _ = _accept_candidate(_res(30, 2, 0.30), _res(30, 0, 0.34))
    assert ok
    # Pooled 60-episode confirm: two wins (+3.3%) is below 5%, three wins accepted.
    assert not _accept_candidate(_res(60, 2, 0.20), _res(60, 0, 0.20))[0]
    assert _accept_candidate(_res(60, 3, 0.20), _res(60, 0, 0.20))[0]
    # Success gain with materially worse final error is rejected.
    assert not _accept_candidate(_res(60, 12, 0.45), _res(60, 0, 0.35))[0]
    # Equal/lower success but large error reduction (>=2 cm) is accepted.
    ok, detail = _accept_candidate(_res(60, 48, 0.08), _res(60, 48, 0.12))
    assert ok and detail["reason"] == "error_gain"
    # Marginal error-only improvement (<2 cm) is rejected.
    assert not _accept_candidate(_res(60, 48, 0.115), _res(60, 48, 0.12))[0]


def test_unified_candidates_apply_ops_without_mutating_base():
    cands = unified_candidates()
    names = [name for name, _ in cands]
    assert len(cands) == 18 and len(set(names)) == 18
    base = load_policy(Path(__file__).resolve().parents[1] / "logs/exported_policy/base_20m/policy.pt")
    before = base.hidden_4.bias.detach().cpu().clone()
    ops = dict(cands)["group_compliant_grip_0.78_bias_+0.12"]
    patched, edits = apply_candidate_ops(base, ops)
    assert len(edits) == len(ops)
    assert torch_equal(base.hidden_4.bias, before)
    assert not torch_equal(patched.hidden_4.bias, before)


def test_robot_base_policy_paths_cover_profiles():
    paths = robot_base_policy_paths()
    for robot in ("panda", "xarm7", "kinova_gen3", "kuka_iiwa_14",
                  "flexiv_rizon4", "franka_fr3", "unitree_g1"):
        assert robot in paths
        assert Path(paths[robot]).exists(), paths[robot]


def test_reconstructed_policy_matches_saved_artifact():
    from reconstruct_cross_engine_policies import reconstruct, state_diff
    root = Path(__file__).resolve().parents[1]
    d = json.loads((root / "logs/cross_engine_combo_online_combo_02.json").read_text())
    rebuilt, _ = reconstruct(d)
    saved = load_policy(root / "logs/cross_engine_online_policies/combo/combo_02_compliant_kp_zero_camera.pt")
    assert state_diff(rebuilt, saved) < 1e-6


def test_generalized_arm_model_supports_robot_profiles():
    from estimators import _ArmModel
    from robot_envs.profiles import get_profile
    for robot in ("panda", "xarm7"):
        prof = get_profile(robot)
        arm = _ArmModel(prof)
        q = arm.home_qpos[arm.arm_qadr]
        bias, jacp, jacr = arm.bias_and_jac(q, arm.home_qpos[arm.finger_qadr])
        assert bias.shape == (7,)
        assert jacp.shape == (3, 7) and jacr.shape == (3, 7)


def test_group_patch_compilation_heuristics():
    from cross_engine_genesis_online import GROUP_NOMINAL_FEATURES
    from patch_compiler import compile_group_patch
    base = load_policy(Path(__file__).resolve().parents[1] / "logs/exported_policy/base_20m/policy.pt")
    _, heavy_edits = compile_group_patch(
        base,
        {"mass_kg": 0.48, "friction_ratio": 1.2, "stiffness_N_per_m": 6800.0, "slip_ratio": 0.5},
        nominal=GROUP_NOMINAL_FEATURES,
    )
    hk = {e.kind for e in heavy_edits}
    assert "group_grip_squeeze" in hk and "group_grip_bias" in hk
    _, comp_edits = compile_group_patch(
        base,
        {"mass_kg": 0.19, "friction_ratio": 0.0, "stiffness_N_per_m": 80.0, "slip_ratio": 0.28},
        nominal=GROUP_NOMINAL_FEATURES,
    )
    assert any(e.kind == "group_grip_bias" for e in comp_edits)


def test_adaptive_group_candidates_conditioned_on_theta():
    heavy = adaptive_group_candidates({"mass_kg": 0.48, "friction_ratio": 1.2,
                                       "stiffness_N_per_m": 6800.0, "slip_ratio": 0.5})
    hnames = [n for n, _ in heavy]
    assert any(n.startswith("adapt_heavy") for n in hnames)
    comp = adaptive_group_candidates({"mass_kg": 0.19, "friction_ratio": 0.0,
                                      "stiffness_N_per_m": 80.0, "slip_ratio": 0.28})
    assert any(n.startswith("adapt_compliant") for n, _ in comp)
    nom = adaptive_group_candidates({"mass_kg": 0.097, "friction_ratio": 1.2,
                                     "stiffness_N_per_m": 8000.0, "slip_ratio": 0.05})
    assert nom == []


def torch_equal(a, b):
    return bool((a - b).abs().max().item() < 1e-12)
