import json
import os
import sys
import tempfile
import threading

import numpy as np
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent.contracts import Budget
from agent.providers.openai_compat import OpenAICompatProvider
from agent.runtime import AgentRuntime
from agent.safety import SafetyPolicy
from agent.scenarios import AgentScenario, _perception
from agent.tools.toolkit import build_registry
from agent.workspace import AgentWorkspace
from patch_library import PatchLibrary
from perturb import GroupShift, SpaceShift


def test_safety_policy_blocks_bad_edits_and_bounds():
    s = SafetyPolicy()
    b = Budget()
    assert not s.check("apply_edit_spec", {"edit_spec": {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 9}]}}, "compute", b).allowed
    assert not s.check("run_group_probe", {"box_pos": [5, 0, 0]}, "physical", b).allowed
    assert not s.check("short_verify", {"episodes": 999}, "physical", b).allowed
    assert s.check("apply_edit_spec", {"edit_spec": {"ops": [{"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.1}]}}, "compute", b).allowed
    assert s.check("apply_edit_spec", {"edit_spec": {"ops": [{"op": "hidden_layer_gain", "layer_index": 3, "gain": 1.05}]}}, "compute", b).allowed
    assert not s.check("apply_edit_spec", {"edit_spec": {"ops": [{"op": "hidden_layer_gain", "layer_index": 3, "gain": 2.5}]}}, "compute", b).allowed


def test_registry_schemas_and_profiles():
    reg = build_registry()
    assert len(reg.names("full")) == 35
    assert "rollout_diagnostics" not in reg.names("calibrate")
    schema = reg.get("run_group_probe").args_schema
    assert schema["properties"]["box_pos"]["type"] == "array"


def test_openai_tool_calling_protocol_with_mock_server():
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n))
            seen.append(body)
            if len(seen) == 1:
                msg = {"role": "assistant", "content": "start", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_state", "arguments": "{}"}}]}
            elif len(seen) == 2:
                assert any(m.get("role") == "tool" for m in body["messages"])
                msg = {"role": "assistant", "content": "done", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"status": "success", "summary": "mock"})}}]}
            else:
                msg = {"role": "assistant", "content": "done"}
            data = json.dumps({"choices": [{"message": msg}], "usage": {"total_tokens": 10}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    tmp = tempfile.mkdtemp()
    lib = PatchLibrary(os.path.join(tmp, "lib"))
    sc = AgentScenario(name="mock", instruction="test", space_shift=SpaceShift(),
                       group_shift=GroupShift(), perception=_perception("box", "sig", []))
    ws = AgentWorkspace(sc, lib, "logs/exported_policy/base_20m/policy.pt", os.path.join(tmp, "run"))
    prov = OpenAICompatProvider(model="mock", api_key="x", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1")
    rt = AgentRuntime(build_registry(), prov, ws, os.path.join(tmp, "run"), profile="full", max_steps=5)
    summary = rt.run("test")
    srv.shutdown()
    assert summary["finished"] and summary["finish_payload"]["status"] == "success"
    assert len(seen) == 2 and len(seen[0]["tools"]) == 35


def test_rule_agent_self_judged_stop_criteria():
    from agent.providers.rule_agent import RuleAgentProvider
    p = RuleAgentProvider()
    state = lambda remaining=10, best=0.2: {
        "budget": {"max_fallback_rounds": {"remaining": remaining}},
        "best_verify_rate": best,
    }
    p.mem = {"opt_attempts": 0, "no_improve_rounds": 0}
    assert not p._optimization_done(state())
    # plateau: 3 consecutive rounds without improvement
    p.mem["no_improve_rounds"] = 3
    assert p._optimization_done(state()) and p._stop_reason(state()) == "plateau_3_rounds_no_improvement"
    # target reached
    p.mem = {"opt_attempts": 1, "no_improve_rounds": 0}
    assert p._optimization_done(state(best=0.95)) and p._stop_reason(state(best=0.95)) == "target_0.95_reached"
    # hard cap: 10 rounds even if still improving
    p.mem = {"opt_attempts": 10, "no_improve_rounds": 0}
    assert p._optimization_done(state(best=0.5)) and p._stop_reason(state(best=0.5)) == "max_10_rounds"
    # small fallback budget exhausted
    p.mem = {"opt_attempts": 2, "no_improve_rounds": 0}
    assert p._optimization_done(state(remaining=3, best=0.5)) == False
    assert p._optimization_done(state(remaining=0, best=0.5)) == True


def test_composite_tools_workflow_end_to_end():
    from agent.execution.executor import SerialExecutor
    reg = build_registry()
    tmp = tempfile.mkdtemp()
    lib = PatchLibrary(os.path.join(tmp, "lib"))
    sc = AgentScenario(
        name="composite_mock", instruction="test composite tools",
        space_shift=SpaceShift(), group_shift=GroupShift(),
        perception=_perception("green box", "green cube", [{"group_id": "mock", "confidence": 0.9}]),
        realistic_obs=True, obs_bias=(0.03, -0.02, 0.012), obs_noise_std=0.0,
        space_id="composite_space",
    )
    ws = AgentWorkspace(
        sc, lib, "logs/exported_policy/base_20m/policy.pt", os.path.join(tmp, "run"),
        verify_episode_count=1,
        budget_limits={"max_tool_calls": 80, "max_probe_calls": 20,
                       "max_verify_episodes": 80, "max_fallback_rounds": 10,
                       "max_llm_calls": 40, "max_tokens": 300000},
    )
    ex = SerialExecutor(ws.safety, ws.budget, ws.artifacts, os.path.join(tmp, "traj.jsonl"), ws)
    def call(name, args=None):
        return ex.execute(reg.get(name), args or {}, call_id=name)
    # decision hints
    st = call("get_state")
    assert st.ok and "phase" in st.data and "recommended_next" in st.data
    assert "patch_feasibility" in st.data and "stop_hint" in st.data
    # composite space preparation
    r = call("prepare_space_patch", {})
    assert r.ok and r.data["space_policy_ready"] and r.data["probes_run"] == 1
    # image -> one-call observation calibration
    r = call("perceive_scene", {})
    assert r.ok and r.images
    r = call("calibrate_observation", {"u": 301.0, "v": 271.0, "n_probes": 2})
    assert r.ok and r.data["observation_calibrated"]
    assert np.linalg.norm(ws.obs_bias_total) > 0.01
    # probe bundle + estimate
    r = call("run_group_probe_bundle", {"kinds": ["grasp_lift"], "auto_estimate": True})
    assert r.ok and r.data["theta_group_estimate_available"]
    # try_edit_and_verify: one edit, duplicate rejection without extra budget
    spec = {"ops": [{"op": "output_row_gain", "action_index": 7, "gain": 1.05}]}
    r1 = call("try_edit_and_verify", {"edit_spec": spec, "episodes": 1})
    assert r1.ok and not r1.data["duplicate"]
    used_fb = ws.budget.used.get("max_fallback_rounds", 0)
    assert used_fb == 1
    r2 = call("try_edit_and_verify", {"edit_spec": spec, "episodes": 1})
    assert r2.ok and r2.data["duplicate"]
    assert ws.budget.used.get("max_fallback_rounds", 0) == used_fb
    # obs_bias_correction via edit spec must be rejected with clear BAD_ARGS
    bad = call("apply_edit_spec", {"edit_spec": {"ops": [
        {"op": "obs_bias_correction", "delta_raw": [0.0] * 66}
    ]}})
    assert not bad.ok and bad.code == "BAD_ARGS" and "calibrate_observation" in bad.summary
    # mount adaptation toggle
    am = call("set_mount_adaptation", {"mode": "full", "gravity_gain": 0.5})
    assert am.ok and am.data["config"].get("base_frame_obs") and am.data["config"].get("action_jacobian")
    assert ws.mount_adaptation.get("gravity_gain") == 0.5
    am2 = call("set_mount_adaptation", {"mode": "none"})
    assert am2.ok and ws.mount_adaptation == {}
    lbl = call("load_mount_adapted_policy", {})
    assert (not lbl.ok) and lbl.code == "NOT_FOUND"  # no horizontal_table adapted policy file
    # candidate proposal returns canonical ops
    rp = call("propose_edit_candidates", {"num_candidates": 2})
    assert rp.ok and len(rp.data["candidates"]) >= 1
    assert all("ops" in c and "hypothesis" in c for c in rp.data["candidates"])
    # batch candidates on paired episodes
    cands = [
        {"ops": [{"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.02}]},
        {"ops": [{"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.02}]},
    ]
    rb = call("verify_candidates_batch", {"candidates": cands, "episodes": 1, "commit_best": False})
    assert rb.ok and len(rb.data["candidates"]) == 2 and "best_index" in rb.data
    assert rb.data["confirm_status"] == "not_requested"
    # legacy compiler edits format and skill alias tolerance
    legacy = {"candidates": [{"edits": [{"kind": "group_grip_bias",
                                        "params": {"action_index": 7, "bias_delta": -0.05}}],
                              "hypothesis": "legacy format"}],
              "episodes": 1, "commit_best": False}
    rl = call("verify_candidates_batch", legacy)
    assert rl.ok and rl.data["candidates"][0]["ok"]
    mixed = {"candidates": [{"ops": [{"kind": "group_grip_squeeze",
                                      "params": {"action_index": 7, "gain": 1.2}}],
                              "hypothesis": "compiler records inside ops"}],
             "episodes": 1, "commit_best": False}
    rm = call("verify_candidates_batch", mixed)
    assert rm.ok and rm.data["candidates"][0]["ok"]
    alias = call("read_skill", {"name": "space_calibration_skill"})
    assert alias.ok and alias.data["name"] == "calibrate_skill"
    # idempotent finalize
    rf1 = call("finalize_policy", {"status": "success", "summary": "composite test",
                                   "group_id": "mock", "add_to_library": True})
    assert rf1.ok and rf1.data["entry_id"] and ws.finished
    entries_after_first = len(lib.index["entries"])
    rf2 = call("finalize_policy", {"status": "success", "summary": "again",
                                   "group_id": "mock", "add_to_library": True})
    assert rf2.ok and rf2.data["idempotent_replay"]
    assert rf2.data["entry_id"] == rf1.data["entry_id"]
    assert len(lib.index["entries"]) == entries_after_first == 1
    # composite reuse: lookup -> verify -> load -> short_verify -> record
    rr = call("reuse_or_calibrate_group", {"group_id": "mock", "episodes": 1, "threshold": 1.2})
    assert rr.ok and rr.data["reused"]
    assert rr.data["entry_id"] == rf1.data["entry_id"]
    assert "verify_rate" in rr.data and "accepted" in rr.data


def test_object_sim2sim_specs_and_env_reset():
    from agent.scenarios import build_object_suite
    from perturb import ShiftedEnv
    suite = build_object_suite()
    assert len(suite) == 7
    shapes = {sc.object_spec.shape for sc in suite}
    assert {"box", "cylinder", "sphere"}.issubset(shapes)
    sc = [s for s in suite if s.object_spec.shape == "cylinder"][0]
    env = ShiftedEnv(space=sc.space_shift, group=sc.group_shift, object_spec=sc.object_spec)
    obs = env.reset(box_pos=np.array([0.55, 0.0, 0.03]), target_pos=np.array([0.6, 0.1, 0.25]))
    assert obs.shape == (66,)
    assert abs(env.base.data.xpos[env.base.obj_body][2] - sc.object_spec.half_height) < 1e-4
    assert abs(sc.object_spec.mass - 0.0912) < 0.002


def test_robot_mount_suite_and_env_reset():
    from agent.scenarios import build_robot_suite
    from perturb import ShiftedEnv, ROBOT_MOUNTS
    suite = build_robot_suite()
    assert len(suite) == 4
    assert len({s.robot_mount.name for s in suite}) == 4
    env_h = ShiftedEnv(robot_mount=ROBOT_MOUNTS["horizontal_table"])
    env_t = ShiftedEnv(robot_mount=ROBOT_MOUNTS["tilted_x45"])
    import mujoco
    def home_gripper(env):
        d = mujoco.MjData(env.model)
        d.qpos[:] = env.model.keyframe("home").qpos
        mujoco.mj_kinematics(env.model, d)
        return d.site_xpos[env.model.site("gripper").id].copy()
    ph, pt = home_gripper(env_h), home_gripper(env_t)
    assert np.linalg.norm(ph - pt) > 0.1
    obs = env_t.reset(box_pos=np.array([0.55, 0, 0.03]), target_pos=np.array([0.6, 0.1, 0.25]))
    assert obs.shape == (66,)
    # mount-adapted policy loading for tilted mount (if trained artifact exists)
    from agent.workspace import AgentWorkspace
    from patch_library import PatchLibrary
    import tempfile, os
    sc_t = [s for s in suite if s.robot_mount.name == "tilted_x45"][0]
    ws = AgentWorkspace(sc_t, PatchLibrary(os.path.join(tempfile.mkdtemp(), "lib")),
                        "logs/exported_policy/base_20m/policy.pt",
                        tempfile.mkdtemp(), verify_episode_count=1)
    data = ws.op_load_mount_adapted_policy()
    assert data["mount"] == "tilted_x45"
    assert ws.active_policy_source == "mount_adapted:tilted_x45"


def test_robot_profiles_and_asset_suite_smoke():
    from robot_envs.profiles import get_profile
    from agent.scenarios import build_robot_assets_suite
    from perturb import ShiftedEnv, ObjectSpec
    suite = build_robot_assets_suite()
    assert len(suite) == 6
    assert "xarm7" in {s.robot_id for s in suite}
    prof = get_profile("xarm7")
    env = ShiftedEnv(robot_profile=prof)
    assert type(env.base).__name__ == "NativeXArmPickCube"
    obs = env.reset(box_pos=np.array([0.5, 0.0, 0.03]), target_pos=np.array([0.52, 0.08, 0.25]))
    assert obs.shape == (66,)
    res = env.step(np.zeros(8))
    assert res.obs.shape == (66,)
    # G1 fixed-base right-arm profile compiles and steps too
    g1 = get_profile("unitree_g1")
    env_g1 = ShiftedEnv(robot_profile=g1)
    obs_g1 = env_g1.reset(box_pos=np.array([0.35, 0.0, 0.03]),
                          target_pos=np.array([0.37, 0.06, 0.18]))
    assert obs_g1.shape == (66,)
    assert env_g1.step(np.zeros(8)).obs.shape == (66,)
