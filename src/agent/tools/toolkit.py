"""Assemble the tool registry for profiles: full / calibrate / repair / clean."""

from __future__ import annotations

from . import impl
from .registry import Tool, ToolRegistry, dataclass_to_schema


def build_registry() -> ToolRegistry:
    reg = ToolRegistry()

    def add(name, desc, args_cls, handler, side_effect="read", resource=None,
            profiles=("full",), cost=None):
        reg.register(Tool(
            name=name,
            description=desc,
            args_schema=dataclass_to_schema(args_cls),
            handler=handler,
            side_effect=side_effect,
            resource=resource,
            profiles=tuple(profiles),
            cost=cost or {},
        ))

    add("get_state", "Return current space/group calibration state, library entries, and budget.",
        impl.GetStateArgs, impl.get_state, "read", None, ("full", "calibrate", "repair", "clean"))
    add("list_skills", "List available calibration/repair skill documents.",
        impl.ListSkillsArgs, impl.list_skills, "read", None, ("full", "calibrate", "repair"))
    add("read_skill", "Read one skill document (progressive disclosure).",
        impl.ReadSkillArgs, impl.read_skill, "read", None, ("full", "calibrate", "repair", "clean"))
    add("perceive_scene", "Observe the scene: object list, visual signature, candidate object groups, and (in realistic mode) a rendered camera image plus camera intrinsics/extrinsics. Inspect the image to find the object center pixel.",
        impl.PerceiveSceneArgs, impl.perceive_scene, "read", None, ("full", "calibrate", "clean"))
    add("localize_object_from_pixel", "Backproject a pixel (u,v) from the last scene image to the table plane; returns image-derived object pose estimate (camera calibration bias may remain).",
        impl.LocalizeObjectFromPixelArgs, impl.localize_object_from_pixel, "compute", None, ("full", "calibrate", "clean"))
    add("probe_object_pose", "Tactile/contact object localization probe (bias-free measured box position, residual vs current perception belief).",
        impl.ProbeObjectPoseArgs, impl.probe_object_pose, "physical", "robot", ("full", "calibrate"))
    add("update_observation_model", "Correct object-pose observation bias using a tactile measurement: updates belief and edits policy first-layer obs bias.",
        impl.UpdateObservationModelArgs, impl.update_observation_model, "compute", None, ("full", "calibrate"))
    add("run_space_probe", "Run low-amplitude joint step/chirp/gripper space probe on the robot.",
        impl.RunSpaceProbeArgs, impl.run_space_probe, "physical", "robot", ("full", "calibrate"))
    add("estimate_space", "Estimate theta_space (delay, kp scale, zero offset) from the last space probe.",
        impl.EstimateSpaceArgs, impl.estimate_space, "compute", None, ("full", "calibrate"))
    add("run_group_probe", "Run a physical probe on the object: kind=grasp_lift|press|push.",
        impl.RunGroupProbeArgs, impl.run_group_probe, "physical", "robot", ("full", "calibrate", "clean"))
    add("estimate_group", "Estimate theta_group features (mass/friction/stiffness/slip) from group probes.",
        impl.EstimateGroupArgs, impl.estimate_group, "compute", None, ("full", "calibrate", "clean"))
    add("compile_patch", "Compile theta into MLP weight patch (kind=space|group, method=analytic).",
        impl.CompilePatchArgs, impl.compile_patch, "compute", None, ("full", "calibrate", "clean"))
    add("library_lookup", "Find patch-library candidates by group_id and/or current theta_group features.",
        impl.LibraryLookupArgs, impl.library_lookup, "read", None, ("full", "calibrate", "clean"))
    add("library_verify", "Verify before reuse: compare current theta_group features to a library entry.",
        impl.LibraryVerifyArgs, impl.library_verify, "read", None, ("full", "calibrate", "clean"))
    add("library_load", "Load a verified library patch as the active policy.",
        impl.LibraryLoadArgs, impl.library_load, "compute", None, ("full", "calibrate", "clean"))
    add("library_add", "Store the active policy as a new patch-library entry.",
        impl.LibraryAddArgs, impl.library_add, "write", "library", ("full", "calibrate", "clean"))
    add("library_record_result", "Record execution trials/successes for a library entry.",
        impl.LibraryRecordResultArgs, impl.library_record_result, "write", "library", ("full", "calibrate", "clean"))
    add("library_invalidate_space", "Invalidate all library entries for the current space.",
        impl.LibraryInvalidateSpaceArgs, impl.library_invalidate_space, "write", "library", ("full", "calibrate", "clean"))
    add("short_verify", "Run a short digital-twin verification of the active policy.",
        impl.ShortVerifyArgs, impl.short_verify, "physical", "robot", ("full", "calibrate", "clean"))
    add("execute_episode", "Execute task episodes with the active policy.",
        impl.ExecuteEpisodeArgs, impl.execute_episode, "physical", "robot", ("full", "calibrate", "clean"))
    add("rollout_diagnostics", "Diagnose the active policy rollout: failure phase and error metrics.",
        impl.RolloutDiagnosticsArgs, impl.rollout_diagnostics, "physical", "robot", ("full", "repair"))
    add("apply_edit_spec", "Apply a bounded structured weight-edit spec (fallback repair) to the active policy.",
        impl.ApplyEditSpecArgs, impl.apply_edit_spec, "compute", None, ("full", "repair"))
    add("rollback", "Roll back to the policy before the last fallback edit.",
        impl.RollbackArgs, impl.rollback, "compute", None, ("full", "repair"))
    add("restore_best_policy", "Restore the policy snapshot with the highest short_verify success rate observed so far.",
        impl.RestoreBestPolicyArgs, impl.restore_best_policy, "compute", None, ("full", "calibrate", "repair"))
    add("finish", "Submit task completion (official outcome is evaluated externally).",
        impl.FinishArgs, impl.finish, "read", None, ("full", "calibrate", "repair", "clean"))
    # ---- composite workflow tools (preferred composition surface) ----
    add("calibrate_observation", "Composite observation calibration: backproject pixel (u,v) -> n tactile probes -> average -> update_observation_model -> residual. Preferred over 4 separate calls after perceive_scene.",
        impl.CalibrateObservationArgs, impl.calibrate_observation, "physical", "robot", ("full", "calibrate", "clean"))
    add("prepare_space_patch", "Composite space setup: invalidate stale space -> space probe (if needed) -> estimate_space -> compile_patch(space); reports delay limitation and next step.",
        impl.PrepareSpacePatchArgs, impl.prepare_space_patch, "physical", "robot", ("full", "calibrate"))
    add("run_group_probe_bundle", "Composite group calibration: run grasp_lift/press/push probes (with repeats) and optionally estimate theta_group in one call.",
        impl.RunGroupProbeBundleArgs, impl.run_group_probe_bundle, "physical", "robot", ("full", "calibrate", "clean"))
    add("reuse_or_calibrate_group", "Composite reuse: library_lookup -> verify-before-reuse -> load -> short_verify -> record_result. Reports accepted/needs_fresh_calibration.",
        impl.ReuseOrCalibrateGroupArgs, impl.reuse_or_calibrate_group, "physical", "robot", ("full", "calibrate", "clean"))
    add("propose_edit_candidates", "Generate up to 6 legal, deduplicated edit_spec candidates (ops+hypothesis) targeted by the current failure_phase and patch_feasibility; feed them into verify_candidates_batch or try_edit_and_verify.",
        impl.ProposeEditCandidatesArgs, impl.propose_edit_candidates, "compute", None, ("full", "repair"))
    add("try_edit_and_verify", "Composite optimization round: evaluate one edit_spec on search verify episodes; if improved, confirm on an independent confirmation split; commit only if confirmed else restore best. Includes ledger, duplicate rejection, stop hint.",
        impl.TryEditAndVerifyArgs, impl.try_edit_and_verify, "physical", "robot", ("full", "repair"))
    add("verify_candidates_batch", "Composite candidate search: evaluate 1-8 edit_specs (each an object with ops and hypothesis) on paired search episodes, rank them, and if commit_best confirm the winner on an independent split before committing (uses one fallback round).",
        impl.VerifyCandidatesBatchArgs, impl.verify_candidates_batch, "physical", "robot", ("full", "repair"))
    add("load_mount_adapted_policy", "Load the policy fine-tuned for the current robot mounting pose (if available under logs/exported_policy/mount_<mount>/policy.pt) as active policy; verify with short_verify and restore_best_policy if worse.",
        impl.LoadMountAdaptedPolicyArgs, impl.load_mount_adapted_policy, "compute", None, ("full", "calibrate"))
    add("set_mount_adaptation", "Configure deployment-time robot mounting compensation/adaptation: mode=none|base_frame|gravity|base_frame_gravity|jacobian_action|full|custom (base-frame obs normalization, gravity feedforward gain, Jacobian action remap). Call short_verify after changing mode; restore_best_policy restores best adaptation config.",
        impl.SetMountAdaptationArgs, impl.set_mount_adaptation, "compute", None, ("full", "calibrate"))
    add("finalize_policy", "Composite finalization: restore best verified policy -> idempotent library_add -> finish. Preferred over separate restore/library_add/finish calls.",
        impl.FinalizePolicyArgs, impl.finalize_policy, "write", "library", ("full", "calibrate", "repair", "clean"))
    return reg
