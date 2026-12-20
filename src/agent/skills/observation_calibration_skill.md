---
name: observation_calibration_skill
description: Close the deployment observation loop when policy inputs come from a camera image estimate instead of privileged simulator state. Use whenever get_state shows realistic_obs=true and observation_calibrated=false.
allowed-tools: get_state, perceive_scene, calibrate_observation, localize_object_from_pixel, probe_object_pose, update_observation_model, short_verify, finalize_policy
---

# Image-based observation calibration loop (observe image -> probe -> correct)

In real deployment the policy input does NOT contain the true object pose relative to the
gripper. `perceive_scene` renders a real camera image of the probing station and returns
the image to you (multimodal attachment) together with camera intrinsics/extrinsics.

Loop until `get_state` shows `observation_calibrated=true`:

1. `perceive_scene` — look at the returned RGB image. Identify the center pixel `(u, v)`
   of the green box in the image (image is typically 640x480; use pixel coordinates).
2. Preferred one-call composite: `calibrate_observation(u, v, n_probes=2)` — performs
   `localize_object_from_pixel` -> `probe_object_pose` x2 -> average ->
   `update_observation_model` -> residual, and returns the corrected belief.
   Atomic fallback: call those steps separately if the composite errors.
3. The update applies an exact first-layer observation-bias edit (delta = belief -
   tactile measurement) and records the cumulative observation-bias estimate.
4. If `get_state` still reports observation_calibrated=false or residual > 5 mm, repeat
   perceive/calibrate_observation. Do not run group probes or verification while the
   object-pose observation is known to be biased.
5. After calibration, `short_verify` checks the corrected policy; only then continue with
   object-group calibration or patch reuse.

The image is the primary perception input; do not expect metadata shortcuts for the object
pose, and never trust raw object-relative coordinates without this calibration loop.
