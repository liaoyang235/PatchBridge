"""Tool handlers wrapping the sim calibration services."""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from ..contracts import ToolResult, result_err, result_ok

SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"


def _skills_index() -> Dict[str, Dict[str, Any]]:
    out = {}
    if not SKILLS_DIR.exists():
        return out
    for p in sorted(SKILLS_DIR.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        meta = {}
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) >= 3:
                try:
                    meta = yaml.safe_load(parts[1]) or {}
                except Exception:
                    meta = {}
                text = parts[2].lstrip("\n")
        name = meta.get("name") or p.stem
        out[name] = {
            "name": name,
            "description": meta.get("description", ""),
            "allowed-tools": meta.get("allowed-tools", ""),
            "content": text,
            "path": str(p),
        }
    return out


# --------------------------------------------------------------------- args
@dataclass
class GetStateArgs:
    pass


@dataclass
class ListSkillsArgs:
    pass


@dataclass
class ReadSkillArgs:
    name: str


@dataclass
class PerceiveSceneArgs:
    pass


@dataclass
class ProbeObjectPoseArgs:
    pass


@dataclass
class LocalizeObjectFromPixelArgs:
    u: float
    v: float


@dataclass
class UpdateObservationModelArgs:
    measured_box_pos: List[float]


@dataclass
class RunSpaceProbeArgs:
    sensor_noise: float = 0.0
    seed: int = 0
    idempotency_key: Optional[str] = None


@dataclass
class EstimateSpaceArgs:
    pass


@dataclass
class RunGroupProbeArgs:
    kind: str = "grasp_lift"
    sensor_noise: float = 0.0
    seed: int = 0
    box_pos: Optional[List[float]] = None
    idempotency_key: Optional[str] = None


@dataclass
class EstimateGroupArgs:
    use_press: bool = True
    use_push: bool = True


@dataclass
class CompilePatchArgs:
    kind: str = "group"
    method: str = "analytic"


@dataclass
class LibraryLookupArgs:
    group_id: Optional[str] = None
    patch_kind: str = "group"
    threshold: float = 1.2
    use_features: bool = True


@dataclass
class LibraryVerifyArgs:
    entry_id: str
    threshold: float = 1.2


@dataclass
class LibraryLoadArgs:
    entry_id: str


@dataclass
class LibraryAddArgs:
    group_id: str
    patch_kind: str = "group"
    trials: int = 0
    successes: int = 0
    notes: str = ""


@dataclass
class LibraryRecordResultArgs:
    entry_id: str
    trials: int
    successes: int


@dataclass
class LibraryInvalidateSpaceArgs:
    reason: str = "manual"


@dataclass
class ShortVerifyArgs:
    episodes: int = 5


@dataclass
class ExecuteEpisodeArgs:
    episodes: int = 10


@dataclass
class RolloutDiagnosticsArgs:
    pass


@dataclass
class ApplyEditSpecArgs:
    edit_spec: Dict[str, Any]
    hypothesis: str = ""


@dataclass
class RollbackArgs:
    pass


@dataclass
class RestoreBestPolicyArgs:
    pass


@dataclass
class FinishArgs:
    status: str = "done"
    summary: str = ""


@dataclass
class CalibrateObservationArgs:
    u: float
    v: float
    n_probes: int = 2


@dataclass
class PrepareSpacePatchArgs:
    sensor_noise: float = 0.0
    seed: int = 0
    invalidate_if_stale: bool = True


@dataclass
class RunGroupProbeBundleArgs:
    kinds: Optional[List[str]] = None
    repeats: int = 1
    sensor_noise: float = 0.0
    seed: int = 0
    auto_estimate: bool = True


@dataclass
class ReuseOrCalibrateGroupArgs:
    group_id: Optional[str] = None
    patch_kind: str = "group"
    threshold: float = 1.2
    episodes: int = 5


@dataclass
class ProposeEditCandidatesArgs:
    num_candidates: int = 3
    failure_phase: Optional[str] = None


@dataclass
class TryEditAndVerifyArgs:
    edit_spec: Dict[str, Any]
    hypothesis: str = ""
    episodes: int = 5


@dataclass
class VerifyCandidatesBatchArgs:
    candidates: List[Dict[str, Any]]
    episodes: int = 5
    commit_best: bool = False


@dataclass
class SetMountAdaptationArgs:
    mode: str = "none"
    gravity_gain: float = 1.0
    base_frame_obs: Optional[bool] = None
    action_jacobian: Optional[bool] = None


@dataclass
class LoadMountAdaptedPolicyArgs:
    mount_name: Optional[str] = None
    policy_path: Optional[str] = None


@dataclass
class FinalizePolicyArgs:
    status: str = "success"
    summary: str = ""
    group_id: Optional[str] = None
    patch_kind: str = "group"
    trials: int = 0
    successes: int = 0
    notes: str = ""
    add_to_library: bool = True


# ------------------------------------------------------------------ helpers
def _episode_count(ws, requested) -> int:
    n = int(requested)
    return max(n, int(getattr(ws, "_verify_n", n)))


def _group_summary(theta: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("mass_kg", "mass_confidence", "friction_ratio", "stiffness_N_per_m",
            "slip_ratio", "grip_force_N", "box_dz", "site_dz", "lifted",
            "push_box_disp")
    out = {}
    for k in keys:
        if k in theta:
            v = theta[k]
            if isinstance(v, float):
                v = round(v, 4)
            out[k] = v
    return out


# ------------------------------------------------------------------ handlers
def get_state(ctx, args):
    return result_ok("current agent/workspace state", ctx.workspace.describe_state())


def list_skills(ctx, args):
    idx = _skills_index()
    items = [{"name": v["name"], "description": v["description"],
              "allowed_tools": v.get("allowed-tools", "")} for v in idx.values()]
    return result_ok(f"{len(items)} skills available", {"skills": items})


SKILL_ALIASES = {
    "space_calibration_skill": "calibrate_skill",
    "calibration_skill": "calibrate_skill",
    "repair_skill": "patch_repair_skill",
    "reuse_skill": "reuse_verify_skill",
    "observation_skill": "observation_calibration_skill",
    "composite_tools_skill": "composed_workflows_skill",
    "composed_tool_skill": "composed_workflows_skill",
}


def read_skill(ctx, args):
    idx = _skills_index()
    raw_name = args["name"]
    name = raw_name if raw_name in idx else SKILL_ALIASES.get(raw_name)
    if name is None or name not in idx:
        return result_err(
            "NOT_FOUND",
            f"skill '{raw_name}' not found; available: {sorted(idx)} (aliases: {sorted(SKILL_ALIASES)})",
        )
    return result_ok(f"skill '{name}' content", {"name": name, "content": idx[name]["content"],
                                                  "requested_name": raw_name})


def perceive_scene(ctx, args):
    ws = ctx.workspace
    perc = ws.op_perceive_scene()
    images = []
    msg = "scene observed"
    if getattr(ws, "realistic_obs", False) and ws.last_image_path:
        images = [ws.last_image_path]
        msg = "scene observed; camera image attached (localize the green box pixel and call localize_object_from_pixel)"
    return result_ok(msg, perc, images=images)


def localize_object_from_pixel(ctx, args):
    try:
        data = ctx.workspace.op_localize_object_from_pixel(float(args["u"]), float(args["v"]))
    except (KeyError, ValueError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    return result_ok(
        f"object localized from image pixel: box_pos={data['box_pos']}",
        data,
    )


def probe_object_pose(ctx, args):
    if not ctx.budget.check("max_probe_calls", 1):
        return result_err("BUDGET_EXCEEDED", "max_probe_calls exhausted")
    ctx.budget.consume("max_probe_calls", 1)
    data = ctx.workspace.op_probe_object_pose()
    return result_ok(
        f"object localized by tactile probe: residual_norm={data.get('residual_norm', 0.0):.4f} m",
        data,
    )


def update_observation_model(ctx, args):
    try:
        data = ctx.workspace.op_update_observation_model(args["measured_box_pos"])
    except (ValueError, KeyError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    return result_ok(
        f"observation model corrected (delta_norm={data['delta_norm']:.4f} m); policy obs-bias edit applied",
        data,
        artifacts=[data["artifact"]],
    )


def run_space_probe(ctx, args):
    if not ctx.budget.check("max_probe_calls", 1):
        return result_err("BUDGET_EXCEEDED", "max_probe_calls exhausted")
    ctx.budget.consume("max_probe_calls", 1)
    data = ctx.workspace.op_run_space_probe(sensor_noise=args.get("sensor_noise", 0.0),
                                            seed=args.get("seed", 0))
    return result_ok("space probe completed", data,
                     artifacts=[data["artifact"]],
                     state_delta={"space_probe_run": True})


def estimate_space(ctx, args):
    try:
        est = ctx.workspace.op_estimate_space()
    except KeyError as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    return result_ok("theta_space estimated", est)


def run_group_probe(ctx, args):
    if not ctx.budget.check("max_probe_calls", 1):
        return result_err("BUDGET_EXCEEDED", "max_probe_calls exhausted")
    ctx.budget.consume("max_probe_calls", 1)
    try:
        data = ctx.workspace.op_run_group_probe(
            kind=args.get("kind", "grasp_lift"),
            sensor_noise=args.get("sensor_noise", 0.0),
            seed=args.get("seed", 0),
            box_pos=args.get("box_pos"),
        )
    except ValueError as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    return result_ok(f"{data['kind']} probe completed", data,
                     artifacts=[data["artifact"]],
                     state_delta={"group_probe_kind": data["kind"]})


def estimate_group(ctx, args):
    try:
        est = ctx.workspace.op_estimate_group(
            use_press=args.get("use_press", True), use_push=args.get("use_push", True)
        )
    except KeyError as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    return result_ok("theta_group estimated", est)


def compile_patch(ctx, args):
    try:
        data = ctx.workspace.op_compile_patch(kind=args.get("kind", "group"),
                                              method=args.get("method", "analytic"))
    except (KeyError, PermissionError) as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    return result_ok(f"{data['kind']} patch compiled ({data['num_edits']} edits)", data,
                     artifacts=[data["artifact"]],
                     state_delta={"patch_compiled": data["kind"]})


def library_lookup(ctx, args):
    data = ctx.workspace.op_library_lookup(
        group_id=args.get("group_id"), patch_kind=args.get("patch_kind", "group"),
        threshold=args.get("threshold", 1.2), use_features=args.get("use_features", True)
    )
    n = len(data["candidates"])
    return result_ok(f"{n} library candidate(s)", data)


def library_verify(ctx, args):
    try:
        data = ctx.workspace.op_library_verify(entry_id=args["entry_id"],
                                               threshold=args.get("threshold", 1.2))
    except (KeyError, PermissionError) as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    data = {k: (round(float(v), 4) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
            for k, v in data.items()}
    msg = "verify passed" if data.get("ok") else "verify rejected (feature distance too far)"
    return result_ok(msg, data)


def library_load(ctx, args):
    try:
        data = ctx.workspace.op_library_load(args["entry_id"])
    except (KeyError, PermissionError) as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    return result_ok(f"loaded library patch {data['entry_id']} ({data['group_id']})", data,
                     state_delta={"active_entry_id": data["entry_id"]})


def library_add(ctx, args):
    try:
        data = ctx.workspace.op_library_add(
            group_id=args["group_id"], patch_kind=args.get("patch_kind", "group"),
            trials=args.get("trials", 0), successes=args.get("successes", 0),
            notes=args.get("notes", ""),
        )
    except ValueError as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    return result_ok(f"added library entry {data['entry_id']} for {args['group_id']}", data,
                     state_delta={"library_added": data["entry_id"]})


def library_record_result(ctx, args):
    try:
        data = ctx.workspace.op_library_record_result(
            args["entry_id"], args["trials"], args["successes"]
        )
    except KeyError as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    return result_ok(f"recorded result for {args['entry_id']}", data)


def library_invalidate_space(ctx, args):
    data = ctx.workspace.op_library_invalidate_space(args.get("reason", "manual"))
    return result_ok(
        f"invalidated {data['invalidated_entries']} entries for space {data['space_id']}",
        data,
    )


def short_verify(ctx, args):
    n = int(args.get("episodes", 5))
    # Match workspace: verification never uses fewer than the configured verify count.
    n = max(n, int(getattr(ctx.workspace, "_verify_n", n)))
    if not ctx.budget.check("max_verify_episodes", n):
        return result_err("BUDGET_EXCEEDED", "max_verify_episodes exhausted")
    ctx.budget.consume("max_verify_episodes", n)
    data = ctx.workspace.op_short_verify(episodes=n, label="short_verify")
    s = data["summary"]
    return result_ok(
        f"verify success@0.05={s['success_final_0.05']:.2f} reward={s['mean_reward']:.1f} over {data.get('episodes', n)} episodes",
        data, artifacts=[data["artifact"]],
    )


def execute_episode(ctx, args):
    n = int(args.get("episodes", 10))
    if not ctx.budget.check("max_verify_episodes", n):
        return result_err("BUDGET_EXCEEDED", "max_verify_episodes exhausted")
    ctx.budget.consume("max_verify_episodes", n)
    data = ctx.workspace.op_execute_episode(episodes=n)
    s = data["summary"]
    return result_ok(
        f"execution success@0.05={s['success_final_0.05']:.2f} reward={s['mean_reward']:.1f} over {n} episodes",
        data, artifacts=[data["artifact"]],
    )


def rollout_diagnostics(ctx, args):
    data = ctx.workspace.op_rollout_diagnostics()
    return result_ok(
        f"failure_phase={data['failure_phase']} final_pos_err={data['final_pos_err']:.3f}",
        data, artifacts=[data["artifact"]],
    )


def apply_edit_spec(ctx, args):
    if not ctx.budget.check("max_fallback_rounds", 1):
        return result_err("BUDGET_EXCEEDED", "max_fallback_rounds exhausted")
    import json as _json
    spec = args.get("edit_spec") or {}
    if isinstance(spec, str):
        for _ in range(2):
            if not isinstance(spec, str):
                break
            try:
                spec = _json.loads(spec)
            except Exception:
                break
    if isinstance(spec, dict) and isinstance(spec.get("ops"), str):
        try:
            spec["ops"] = _json.loads(spec["ops"])
        except Exception:
            pass
    if not isinstance(spec, dict):
        return result_err("BAD_ARGS", f"edit_spec must decode to an object, got {type(spec).__name__}", retryable=True)
    if args.get("hypothesis"):
        spec = {**spec, "hypothesis": args["hypothesis"]}
    ctx.budget.consume("max_fallback_rounds", 1)
    try:
        data = ctx.workspace.op_apply_edit_spec(spec)
    except (ValueError, KeyError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    return result_ok(f"applied {data['applied_ops']} fallback edit op(s)", data,
                     artifacts=[data["artifact"]])


def rollback(ctx, args):
    try:
        data = ctx.workspace.op_rollback()
    except RuntimeError as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    return result_ok("rolled back previous policy", data)


def restore_best_policy(ctx, args):
    try:
        data = ctx.workspace.op_restore_best_policy()
    except RuntimeError as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    return result_ok(f"restored best verified policy (rate={data['best_verify_rate']:.2f})", data)


def finish(ctx, args):
    data = ctx.workspace.op_finish(status=args.get("status", "done"),
                                   summary=args.get("summary", ""))
    return result_ok("finish acknowledged", data, artifacts=[data["artifact"]])


def calibrate_observation(ctx, args):
    """Composite: localize pixel -> tactile probes -> average -> update observation model."""
    ws = ctx.workspace
    n = int(args.get("n_probes", 2))
    if n < 1 or n > 5:
        return result_err("BAD_ARGS", "n_probes must be in [1, 5]", retryable=True)
    try:
        loc = ws.op_localize_object_from_pixel(float(args["u"]), float(args["v"]))
    except (KeyError, ValueError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    if not ctx.budget.check("max_probe_calls", n):
        return result_err("BUDGET_EXCEEDED", "max_probe_calls exhausted")
    ctx.budget.consume("max_probe_calls", n)
    measured = []
    try:
        for _ in range(n):
            measured.append(ws.op_probe_object_pose()["measured_box_pos"])
        mean_measured = np.mean(np.asarray(measured, dtype=np.float64), axis=0)
        upd = ws.op_update_observation_model([float(x) for x in mean_measured])
    except (ValueError, KeyError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    residual_before = float(np.linalg.norm(
        np.asarray(loc["box_pos"], dtype=np.float64) - mean_measured
    ))
    data = {
        "pixel_uv": [float(args["u"]), float(args["v"])],
        "n_probes": n,
        "localized_box_pos": loc["box_pos"],
        "measured_box_pos": [round(float(x), 5) for x in mean_measured],
        "probe_measurements": measured,
        "residual_norm_before": round(residual_before, 5),
        "observation_calibrated": bool(ws.observation_calibrated),
        "belief_box_pos": [round(float(x), 5) for x in ws.belief_box_pos] if ws.belief_box_pos is not None else None,
        **upd,
    }
    return result_ok(
        f"observation calibrated in one call (residual_before={residual_before:.4f} m, "
        f"delta_norm={upd['delta_norm']:.4f} m, probes={n})",
        data, artifacts=[upd["artifact"]],
    )


def prepare_space_patch(ctx, args):
    """Composite: invalidate stale space if needed -> space probe -> estimate -> compile patch."""
    ws = ctx.workspace
    artifacts: List[str] = []
    invalidated = 0
    reprobe = False
    try:
        if args.get("invalidate_if_stale", True) and ws.space_stale:
            inv = ws.op_library_invalidate_space("prepare_space_patch")
            invalidated = int(inv["invalidated_entries"])
            reprobe = True
        need_probe = reprobe or ("space" not in ws.traces)
        probes_run = 0
        if need_probe:
            if not ctx.budget.check("max_probe_calls", 1):
                return result_err("BUDGET_EXCEEDED", "max_probe_calls exhausted")
            ctx.budget.consume("max_probe_calls", 1)
            sp = ws.op_run_space_probe(sensor_noise=args.get("sensor_noise", 0.0),
                                       seed=args.get("seed", 0))
            probes_run = 1
            if sp.get("artifact"):
                artifacts.append(sp["artifact"])
        if ws.theta_space_est is None or need_probe:
            est = ws.op_estimate_space()
        else:
            est = ws.theta_space_est
        compiled = False
        if ws.active_policy_source != "space_patch":
            cp = ws.op_compile_patch(kind="space", method="analytic")
            compiled = True
            if cp.get("artifact"):
                artifacts.append(cp["artifact"])
    except (ValueError, KeyError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    delay = int((ws.theta_space_est or {}).get("action_delay_steps", 0))
    needs_obs = bool(ws.realistic_obs and not ws.observation_calibrated)
    if needs_obs:
        recommended = ["perceive_scene", "calibrate_observation"]
    elif not ws.space_calibrated:
        recommended = ["short_verify"]
    else:
        recommended = ["run_group_probe_bundle"]
    data = {
        "invalidated_entries": invalidated,
        "probes_run": probes_run,
        "compiled_space_patch": compiled,
        "action_delay_steps": delay,
        "theta_space_estimate": est if isinstance(est, dict) else None,
        "space_policy_ready": bool(ws.theta_space_est is not None),
        "space_calibrated": bool(ws.space_calibrated),
        "needs_observation_calibration": needs_obs,
        "recommended_next": recommended,
        "delay_limitation": delay > 0,
        "artifacts": artifacts,
    }
    msg = ("space patch prepared"
           + ("; action delay detected (uncompensatable by static edits)" if delay > 0 else "")
           + ("; calibrate observation next" if needs_obs else ""))
    return result_ok(msg, data, artifacts=artifacts)


def run_group_probe_bundle(ctx, args):
    """Composite: run group probes (and optionally estimate theta_group) in one call."""
    ws = ctx.workspace
    kinds = args.get("kinds")
    if kinds is None:
        kinds = ["grasp_lift", "press", "push"]
    if isinstance(kinds, str):
        kinds = [kinds]
    if not isinstance(kinds, list) or not kinds:
        return result_err("BAD_ARGS", "kinds must be a non-empty list", retryable=True)
    allowed = {"grasp_lift", "press", "push"}
    if any(k not in allowed for k in kinds):
        return result_err("BAD_ARGS", f"probe kinds must be subset of {sorted(allowed)}", retryable=True)
    # preserve unique order
    seen = set()
    kinds = [k for k in kinds if not (k in seen or seen.add(k))]
    repeats = int(args.get("repeats", 1))
    if repeats < 1 or repeats > 3:
        return result_err("BAD_ARGS", "repeats must be in [1, 3]", retryable=True)
    total = len(kinds) * repeats
    if not ctx.budget.check("max_probe_calls", total):
        return result_err("BUDGET_EXCEEDED", f"max_probe_calls exhausted (need {total})")
    ctx.budget.consume("max_probe_calls", total)
    auto_estimate = bool(args.get("auto_estimate", True))
    probe_results = []
    artifacts = []
    estimates = []
    try:
        for rep in range(repeats):
            for kind in kinds:
                d = ws.op_run_group_probe(
                    kind=kind, sensor_noise=args.get("sensor_noise", 0.0),
                    seed=int(args.get("seed", 0)) + rep,
                )
                probe_results.append({
                    "kind": kind, "repeat": rep, "frames": d["frames"],
                    "artifact": d["artifact"],
                })
                artifacts.append(d["artifact"])
            if auto_estimate and "grasp_lift" in kinds:
                ws.op_estimate_group(
                    use_press=("press" in kinds or "press" in ws.traces),
                    use_push=("push" in kinds or "push" in ws.traces),
                )
                estimates.append(copy.deepcopy(ws.theta_group_est))
    except (ValueError, KeyError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    if auto_estimate and estimates:
        if len(estimates) > 1:
            avg = copy.deepcopy(estimates[0])
            numeric_keys = [k for k, v in estimates[0].items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)]
            for k in numeric_keys:
                vals = [float(e[k]) for e in estimates if k in e]
                if vals:
                    avg[k] = float(np.mean(vals))
            ws.theta_group_est = avg
        est_summary = _group_summary(ws.theta_group_est)
    else:
        est_summary = None
    data = {
        "kinds": kinds,
        "repeats": repeats,
        "probes": probe_results,
        "trace_kinds_available": sorted(ws.traces.keys()),
        "theta_group_estimate": est_summary,
        "theta_group_estimate_available": ws.theta_group_est is not None,
        "artifacts": artifacts,
    }
    msg = f"group probe bundle complete ({len(kinds)} kinds x {repeats} repeats)"
    if est_summary:
        msg += "; theta_group estimated"
    return result_ok(msg, data, artifacts=artifacts[:5])


def reuse_or_calibrate_group(ctx, args):
    """Composite: library lookup -> verify-before-reuse -> load -> verify -> record."""
    ws = ctx.workspace
    threshold = float(args.get("threshold", 1.2))
    try:
        lookup = ws.op_library_lookup(
            group_id=args.get("group_id"), patch_kind=args.get("patch_kind", "group"),
            threshold=threshold, use_features=True,
        )
    except Exception as e:  # noqa: BLE001
        return result_err("EXEC_ERROR", f"library lookup failed: {e}", retryable=True)
    cands = lookup.get("candidates", [])
    if not cands:
        return result_ok("no library candidates; fresh calibration required", {
            "reused": False, "reason": "no_candidates", "candidates": [],
            "needs_fresh_calibration": True,
        })
    entry_id = cands[0]["entry_id"]
    try:
        verify = ws.op_library_verify(entry_id=entry_id, threshold=threshold)
    except (KeyError, PermissionError) as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    if not verify.get("ok"):
        return result_ok("library candidate rejected by feature-distance verify", {
            "reused": False, "reason": "verify_rejected", "candidates": cands,
            "verify": verify, "needs_fresh_calibration": True,
        })
    n = _episode_count(ws, args.get("episodes", ws._verify_n))
    if not ctx.budget.check("max_verify_episodes", n):
        return result_err("BUDGET_EXCEEDED", "max_verify_episodes exhausted")
    ctx.budget.consume("max_verify_episodes", n)
    try:
        load = ws.op_library_load(entry_id)
        verify_data = ws.op_short_verify(episodes=n, label="reuse_verify")
        s = verify_data["summary"]
        rate = float(s.get("success_final_0.05", 0.0))
        successes = int(round(rate * n))
        record = ws.op_library_record_result(entry_id, n, successes)
    except (KeyError, PermissionError, ValueError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    accepted = rate >= 0.5
    data = {
        "reused": True,
        "entry_id": entry_id,
        "group_id": load.get("group_id"),
        "candidates": cands,
        "verify": verify,
        "verify_rate": round(rate, 4),
        "episodes": n,
        "successes": successes,
        "accepted": accepted,
        "needs_fresh_calibration": not accepted,
        "recorded_success_stats": record.get("success_stats"),
        "verify_summary": s,
    }
    msg = (f"reused library patch {entry_id} and verified success@0.05={rate:.2f} "
           f"over {n} episodes ({'accepted' if accepted else 'not accepted'})")
    return result_ok(msg, data, artifacts=[verify_data["artifact"]])


def propose_edit_candidates(ctx, args):
    """Suggest legal, deduplicated edit candidates for the current failure mode."""
    try:
        data = ctx.workspace.op_propose_edit_candidates(
            num_candidates=args.get("num_candidates", 3),
            failure_phase=args.get("failure_phase"),
        )
    except ValueError as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    return result_ok(
        f"proposed {len(data['candidates'])} candidate(s) for phase={data['failure_phase']} "
        f"feasibility={data['patch_feasibility']}",
        data,
    )


def try_edit_and_verify(ctx, args):
    """Composite transaction: apply edit -> short_verify -> keep if improved else restore."""
    ws = ctx.workspace
    spec = args.get("edit_spec") or {}
    try:
        spec = ws._decode_edit_spec(spec)
        if args.get("hypothesis"):
            spec = {**spec, "hypothesis": args["hypothesis"]}
        sig = ws.edit_signature(spec)
    except (ValueError, KeyError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    dup = ws.find_duplicate_trial(sig)
    if dup is not None:
        data = ws.op_try_edit_and_verify(spec, hypothesis=args.get("hypothesis", ""),
                                         episodes=args.get("episodes", ws._verify_n))
        return result_ok(
            f"duplicate edit already tried (previous verify={dup.get('verify_rate')}); no policy change or budget spent",
            data,
        )
    n = _episode_count(ws, args.get("episodes", ws._verify_n))
    if not ctx.budget.check("max_fallback_rounds", 1):
        return result_err("BUDGET_EXCEEDED", "max_fallback_rounds exhausted")
    if not ctx.budget.check("max_verify_episodes", n):
        return result_err("BUDGET_EXCEEDED", "max_verify_episodes exhausted")
    ctx.budget.consume("max_fallback_rounds", 1)
    ctx.budget.consume("max_verify_episodes", n)
    try:
        data = ws.op_try_edit_and_verify(spec, hypothesis=args.get("hypothesis", ""), episodes=n)
    except (ValueError, KeyError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    action = "KEPT (confirmed improvement)" if data.get("kept") else "RESTORED best (not confirmed/improved)"
    msg = (f"trial {data.get('trial_id')} {action}: search={data.get('verify_rate')} "
           f"confirm={data.get('confirm_rate')} ({data.get('confirm_status')}) "
           f"best={data.get('best_verify_rate')}")
    if data.get("stop_recommended"):
        msg += f"; STOP recommended: {data.get('stop_reason')}"
    return result_ok(msg, data, artifacts=[data["artifact"]] if data.get("artifact") else [])


def verify_candidates_batch(ctx, args):
    """Composite: evaluate multiple edit candidates on paired verify episodes."""
    ws = ctx.workspace
    candidates = args.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return result_err("BAD_ARGS", "candidates must be a non-empty list", retryable=True)
    if len(candidates) > 8:
        return result_err("BAD_ARGS", "batch supports at most 8 candidates", retryable=True)
    # validate candidate edit specs before spending budget
    valid_count = 0
    for cand in candidates:
        try:
            if not isinstance(cand, dict):
                continue
            spec = cand.get("edit_spec", cand)
            ws.edit_signature(spec)
            valid_count += 1
        except Exception:
            continue
    if valid_count == 0:
        return result_err("BAD_ARGS", "no valid edit candidates in batch", retryable=True)
    n = _episode_count(ws, args.get("episodes", ws._verify_n))
    need = n * len(candidates)
    if not ctx.budget.check("max_verify_episodes", need):
        return result_err("BUDGET_EXCEEDED", f"max_verify_episodes exhausted (need {need})")
    commit = bool(args.get("commit_best", False))
    if commit and not ctx.budget.check("max_fallback_rounds", 1):
        return result_err("BUDGET_EXCEEDED", "max_fallback_rounds exhausted for commit_best")
    ctx.budget.consume("max_verify_episodes", need)
    try:
        data = ws.op_verify_candidates_batch(candidates, episodes=n, commit_best=commit)
    except (ValueError, KeyError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    if data.get("committed"):
        ctx.budget.consume("max_fallback_rounds", 1)
    msg = (f"batch verified {data.get('num_candidates')} candidates; best idx={data.get('best_index')} "
           f"search={data.get('best_verify_rate')} confirm={data.get('confirm_rate')} "
           f"({data.get('confirm_status')})")
    if data.get("committed"):
        msg += " (confirmed best committed)"
    if data.get("stop_recommended"):
        msg += f"; STOP recommended: {data.get('stop_reason')}"
    return result_ok(msg, data, artifacts=[data["artifact"]] if data.get("artifact") else [])


def load_mount_adapted_policy(ctx, args):
    """Load a policy fine-tuned for the current robot mounting pose."""
    try:
        data = ctx.workspace.op_load_mount_adapted_policy(
            mount_name=args.get("mount_name"),
            policy_path=args.get("policy_path"),
        )
    except (KeyError, FileNotFoundError, PermissionError) as e:
        return result_err("NOT_FOUND", str(e), retryable=True)
    return result_ok(
        f"loaded mount-adapted policy for {data['mount']} ({data['path']}); verify next",
        data,
    )


def set_mount_adaptation(ctx, args):
    """Enable/disable deployment-time mounting compensation (obs frame/gravity/action)."""
    g = float(args.get("gravity_gain", 1.0))
    if abs(g) > 2.0:
        return result_err("BAD_ARGS", "gravity_gain must be within [-2, 2]", retryable=True)
    try:
        data = ctx.workspace.op_set_mount_adaptation(
            mode=args.get("mode", "none"), gravity_gain=g,
            base_frame_obs=args.get("base_frame_obs"),
            action_jacobian=args.get("action_jacobian"),
        )
    except ValueError as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    mode = data["mode"]
    if not data["config"]:
        msg = f"mount adaptation disabled (robot mount={data['robot_mount']})"
    else:
        msg = f"mount adaptation mode={mode} config={data['config']} (robot mount={data['robot_mount']}); verify next"
    return result_ok(msg, data)


def finalize_policy(ctx, args):
    """Composite finalization: restore best -> idempotent library_add -> finish."""
    ws = ctx.workspace
    try:
        data = ws.op_finalize_policy(
            status=args.get("status", "success"),
            summary=args.get("summary", ""),
            group_id=args.get("group_id"),
            patch_kind=args.get("patch_kind", "group"),
            trials=args.get("trials", 0),
            successes=args.get("successes", 0),
            notes=args.get("notes", ""),
            add_to_library=args.get("add_to_library", True),
        )
    except (ValueError, KeyError) as e:
        return result_err("BAD_ARGS", str(e), retryable=True)
    msg = f"finalized status={data['status']}"
    if data.get("restored_best"):
        msg += f", restored best verify={data['best_verify_rate']}"
    if data.get("entry_id"):
        msg += f", library entry={data['entry_id']}"
    if data.get("idempotent_replay"):
        msg += " (idempotent replay)"
    if data.get("below_0.5_warning"):
        msg += f"; WARNING {data['below_0.5_warning']}"
    artifacts = [data["artifact"]] if data.get("artifact") else []
    return result_ok(msg, data, artifacts=artifacts)
