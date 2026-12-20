---
name: patch_repair_skill
description: Multi-round test-and-optimize loop for a calibrated policy patch (max 10 fallback rounds). Form one hypothesis/edit per round, verify, keep improvements, roll back worse trials, and stop yourself when optimization plateaus.
allowed-tools: get_state, rollout_diagnostics, try_edit_and_verify, verify_candidates_batch, apply_edit_spec, rollback, restore_best_policy, short_verify, compile_patch, finalize_policy
---

# Multi-round optimization (up to budget.max_fallback_rounds, default 20)

Start after the analytic patch is verified (or failed verification). You may run up to
`budget.max_fallback_rounds.limit` optimization rounds from get_state (default 20;
configurable 10/20/30). You are expected to **judge convergence yourself** using
`plateau_rounds` and stop hints instead of blindly spending all rounds.

## Per-round procedure

1. Call `get_state` to read `best_verify_rate`, `verify_history`, `verify_episodes` and
   remaining `budget.max_fallback_rounds.remaining`.
2. `rollout_diagnostics` to identify the current failure phase/error magnitudes.
   `propose_edit_candidates(num_candidates=3)` returns legal deduplicated candidates for
   that phase/feasibility (preferred over hand-formatting edit specs).
3. Form ONE new hypothesis (or use proposed candidates), e.g.:
   - gripper loses/weak on object -> `{"op":"output_row_gain","action_index":7,"gain":1.25}`
   - gripper closes too late/early -> `{"op":"output_bias_shift","action_index":7,"bias_delta":-0.15}`
   - opposite closing bias -> `bias_delta=+0.15`
   - arm under/over-compensated -> scale arm rows 0..6 modestly (use an `ops` list).
   Allowed ranges: gain in [0.5, 3.0], |bias_delta| <= 0.5, ops: `output_row_gain`,
   `output_bias_shift`, `obs_bias_correction`. Do NOT repeat the same edit that already
   gave no improvement.
4. `apply_edit_spec(edit_spec={"ops":[...],"hypothesis":"..."}, hypothesis="...")`.
5. `short_verify` with the same episode count as baseline (`episodes=verify_episodes` from get_state, default 10; do not shrink to 5) and compare with `best_verify_rate`:
   - **Improved** (new rate > best): keep active policy, update your tracking of best.
   - **Not improved** (new rate <= best): call `restore_best_policy` immediately so a worse
     trial is never left active. Never stack speculative edits on a worse trial.

## Self-judged stopping criteria (stop as soon as ANY holds)

- **Plateau**: `best_verify_rate` has not improved for `plateau_rounds` consecutive optimization rounds (get_state.plateau_rounds, default 3) — count them explicitly and stop immediately after reaching the limit.
- **Target reached**: `best_verify_rate >= 0.95` (further optimization is unnecessary).
- **No new hypothesis**: diagnostics no longer distinguish a fixable failure mode or
  remaining edits would be pure noise.
- **Budget**: `budget.max_fallback_rounds.remaining == 0` or `best` cannot improve with
  available ops (hard cap = configured max_fallback_rounds).

## Ending

Before storing/finishing call `finalize_policy(status=..., summary=..., group_id=...)`:
it restores the best verified snapshot, adds the library entry idempotently (if a group id
is supplied), and calls finish. Use status="success" only if best verify >= 0.5 (or clearly
improves over baseline), otherwise status="failed"/"limited" with honest evidence (best
rate, rounds used, stop reason). Never claim success without verification.
