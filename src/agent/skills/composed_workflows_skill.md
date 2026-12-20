---
name: composed_workflows_skill
description: Preferred composite tool chains for calibration, observation, reuse, optimization, and finalization. Use these first to reduce tool calls and avoid ordering/budget mistakes.
allowed-tools: get_state, prepare_space_patch, perceive_scene, calibrate_observation, run_group_probe_bundle, reuse_or_calibrate_group, try_edit_and_verify, verify_candidates_batch, finalize_policy, short_verify, rollout_diagnostics
---

# Composite tool workflows (preferred)

Use composite tools whenever the narrow deterministic sequence applies; fall back to
atomic tools only when a composite returns an error or you need to inspect a sub-step.

## 1. Workspace + space + observation (in this order)

1. `get_state` — read `phase`, `recommended_next`, `blocked`, `stop_hint`,
   `patch_feasibility`, `best_verify_rate`, budgets.
2. `prepare_space_patch()` — invalidates stale space if needed, runs space probe,
   estimates theta_space, compiles the space patch. Check `delay_limitation`; if
   `action_delay_steps > 0`, static weight edits cannot fix delay — report honestly.
3. If `realistic_obs=true` and `needs_observation_calibration=true`:
   - `perceive_scene()` -> inspect the returned RGB image -> find green box pixel `(u,v)`.
   - `calibrate_observation(u, v, n_probes=2)` — one call performs
     localize -> tactile probe x2 -> average -> update_observation_model.
   - If `get_state.observation_calibrated` is still false or residual is large, repeat.
4. `short_verify(episodes=verify_episodes)` to verify the space patch.

Never call `apply_edit_spec` with `obs_bias_correction`; observation bias must go through
`calibrate_observation` / `update_observation_model`.

## 2. Object group

- New group / unknown features: `run_group_probe_bundle(kinds=["grasp_lift","press","push"],
  repeats=1, auto_estimate=True)` — returns theta_group in one call. Use `repeats=2` when
  probe noise is high (e.g. noisy contact sensors).
- Reuse: `reuse_or_calibrate_group(group_id=..., threshold=1.2, episodes=verify_episodes)`
  performs lookup -> verify-before-reuse -> load -> short_verify -> record. If
  `accepted=false` or `needs_fresh_calibration=true`, compile a fresh analytic group patch
  and verify.

## 3. Optimization (multi-round, max 10 fallback rounds)

- Diagnose first: `rollout_diagnostics`.
- To avoid formatting errors, call `propose_edit_candidates(num_candidates=3)` to get
  canonical, deduplicated `ops` candidates for the failure phase/feasibility; pass them
  directly as `candidates` to `verify_candidates_batch` (or one at a time to
  `try_edit_and_verify`).
- Prefer `try_edit_and_verify(edit_spec={"ops":[...],"hypothesis":"..."},
  hypothesis=..., episodes=verify_episodes)`: evaluates the edit on the search verify
  episodes; if it improves over `best_verify_rate`, it must also improve on an
  independent confirmation split before being committed. Otherwise the best snapshot
  is restored automatically. It rejects duplicate edits without spending budget and
  returns `search_rate/confirm_rate/confirm_status/kept/restored/stop_recommended`.
- For multiple hypotheses, use `verify_candidates_batch(candidates=[{"ops":[...],
  "hypothesis":"..."}, ...], episodes=verify_episodes, commit_best=True)`: candidates
  are compared on the same paired search episodes; the best is confirmed on the
  independent split before commit. Legacy compiler-style
  `{"edits":[{"kind":...,"params":...}]}` is converted automatically when possible.
- Stop when `stop_recommended=true` (`plateau_rounds` consecutive non-improving trials,
  best >= 0.95, fallback budget exhausted) or no distinct hypothesis remains. The hard cap
  is `budget.max_fallback_rounds.limit` from get_state (default 20; can be configured to
  10/20/30). Composite commits require a strict confirmation success-rate increase.
- If `patch_feasibility="contact_limited"` (very heavy/soft/high-slip object), respect
  `contact_limited_batch_limit` from get_state (2 batches at 10-round budget, up to 4 at
  extended budgets), then finalize honestly as limited if none confirmed.
- Candidate ops include `output_row_gain`, `output_bias_shift`, and `hidden_layer_gain`
  (internal layer index 1..3, gain [0.6,1.6]); `propose_edit_candidates` now proposes
  joint-profile, gripper recipe, internal-layer, and mount-mismatch families.

## 4. Non-horizontal robot mounting adaptation

If get_state.robot_mount != "horizontal_table" (tilted/vertical mount), after space and
observation calibration you may test the deployment mount compensation layer:
- `set_mount_adaptation(mode="base_frame")`: express world poses/velocities in robot base frame;
- `set_mount_adaptation(mode="gravity", gravity_gain=1.0)`: gravity torque feedforward vs nominal;
- `set_mount_adaptation(mode="jacobian_action")`: map policy joint deltas to mounted world twist;
- `set_mount_adaptation(mode="full", gravity_gain=1.0)`: combine all.
If get_state.mount_adapted_policy_available is true, test `load_mount_adapted_policy()`
FIRST (loads the policy fine-tuned for this mount), then
`short_verify(episodes=verify_episodes)`. If it verifies >= 0.5 (or beats current best),
keep it and finalize immediately; skip controller-mode sweeps and fallback edits to avoid
verify-set overfitting. Only when no adapted policy exists or verify < 0.5, test
`set_mount_adaptation` modes and limited edits.
After ANY mode/policy change call `short_verify(episodes=verify_episodes)`; keep the mode
and policy with best verified success (restore_best_policy restores the best policy AND
its adaptation config). If all modes remain below threshold and diagnostics show unreachable/structural
geometry (e.g., large gripper distance), finalize honestly as limited.

## 5. Finalize

Call `finalize_policy(status=..., summary=..., group_id=..., notes=...)` once. It restores
the best verified policy, adds the library entry idempotently (if `group_id` given), and
calls `finish`. Do not separately repeat restore/library_add/finish unless diagnosing a
failure.
