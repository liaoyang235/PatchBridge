---
name: reuse_verify_skill
description: Reuse procedure for objects that may belong to an existing calibrated group. Use when perception or the library suggests one or more candidate groups.
allowed-tools: get_state, perceive_scene, run_group_probe, estimate_group, library_lookup, library_verify, library_load, library_record_result, short_verify, execute_episode, finish
---

# Verify-before-reuse procedure

1. `perceive_scene` for candidate group ids and visual confidence.
2. `library_lookup(group_id=<candidate>)` to check whether a valid entry exists for this space.
   Multiple candidates are possible (visually similar objects with different physics).
3. Run the short group probes and `estimate_group` to obtain this instance's mechanical features.
   - Always probe instead of trusting appearance: same look can hide different mass/friction/stiffness.
4. `library_verify(entry_id, threshold=1.2)`:
   - passed -> `library_load(entry_id)`, then `execute_episode` / `short_verify`; record the
     outcome with `library_record_result(entry_id, trials, successes)`.
   - rejected -> do NOT load the patch (negative-transfer risk). Fall back to calibrate_skill.
5. Finish with a summary containing which entry was reused, feature distance, and trial results.
