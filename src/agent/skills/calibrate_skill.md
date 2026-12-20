---
name: calibrate_skill
description: Full two-level calibration procedure for a new workspace or unknown object group. Use when space calibration is stale/missing or no matching patch-library entry exists.
allowed-tools: get_state, prepare_space_patch, perceive_scene, calibrate_observation, run_space_probe, estimate_space, compile_patch, run_group_probe_bundle, estimate_group, reuse_or_calibrate_group, library_lookup, library_verify, library_load, finalize_policy, short_verify, execute_episode
---

# Calibration procedure

1. Call `get_state` first. If `space_stale` is true, call `library_invalidate_space`, then
   recalibrate the space before touching object groups.
2. Space calibration (only when `space_calibrated` is false):
   - Prefer one call: `prepare_space_patch()` (invalidates stale space, runs space probe,
     estimates, compiles space patch). Atomic fallback: `run_space_probe` -> `estimate_space`
     -> `compile_patch(kind="space")`.
   - If `action_delay_steps > 0`, static weight edits cannot compensate delay; report it.
   - If `realistic_obs=true`: after compiling the space patch, run
     `perceive_scene` -> `calibrate_observation(u,v,n_probes=2)` until
     `observation_calibrated=true`; then `short_verify`.
   - If verify success@0.05 >= 0.5, mark space calibrated and reuse it for all object groups.
3. Realistic observation (if `get_state` shows `realistic_obs=true` and
   `observation_calibrated=false`):
   - read `observation_calibration_skill` and run the observe -> probe_object_pose ->
     update_observation_model loop until the object-pose observation is calibrated.
   - Do not run group probes or verification while the observation bias is uncorrected.
4. Object group:
   - `perceive_scene` to get object and candidate group ids.
   - For a new object group call
     `run_group_probe_bundle(kinds=["grasp_lift","press","push"], auto_estimate=True)`
     (use repeats=2 under high probe noise) to get mass/friction/stiffness/slip in one call.
   - For known features use `reuse_or_calibrate_group(...)` to lookup/verify/load/verify/record
     before falling back to fresh `compile_patch(kind="group")`.
   - `compile_patch(kind="group")` (analytic mapping), then `short_verify`.
   - If verification fails and repair rounds remain, switch to `patch_repair_skill`.
   - On success: call `finalize_policy(status="success", summary=..., group_id=<candidate group id or new name>)`, which restores best, idempotently adds the library entry, and finishes.
4. Never trust a library entry without `library_verify` when a new object instance is involved;
   if feature distance exceeds the threshold, do a fresh calibration instead of reusing.
5. Budget: keep probe calls and verification episodes small; stop when success is verified.
