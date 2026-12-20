import numpy as np


def solve(api):
    def vec(p):
        if p is None:
            return None
        try:
            a = np.asarray(p, dtype=float).reshape(-1)
        except Exception:
            return None
        if a.size < 3 or not np.all(np.isfinite(a[:3])):
            return None
        return a[:3].copy()

    def remaining():
        try:
            return int(api.steps_remaining())
        except Exception:
            return 0

    def move_to_xyz(target, gripper, max_steps, pos_tol=0.015):
        r = remaining()
        if r <= 5:
            return
        steps = int(min(int(max_steps), r - 5))
        if steps < 1:
            return
        try:
            api.move_to(
                [float(target[0]), float(target[1]), float(target[2])],
                gripper=gripper,
                max_steps=steps,
                pos_tol=float(pos_tol),
                max_joint_step=0.020,
                kp_pos=1.2,
                kd_pos=0.10,
                kp_rot=0.9,
                kd_rot=0.08,
            )
        except Exception:
            pass

    # Open gripper first.
    r = remaining()
    if r > 0:
        try:
            api.open_gripper(steps=int(min(8, max(1, r - 5))))
        except Exception:
            pass

    # Prefer bias-free tactile localization, fall back to camera only if needed.
    obj = None
    try:
        obj = vec(api.probe_box())
    except Exception:
        obj = None
    if obj is None:
        try:
            obj = vec(api.locate_box())
        except Exception:
            obj = None
    if obj is None:
        return

    tgt = None
    try:
        tgt = vec(api.get_target_pos())
    except Exception:
        tgt = None
    if tgt is None:
        tgt = obj.copy()

    # Approach from above, then descend to grasp with tool center ~0.02 m above object center.
    above_obj = obj + np.array([0.0, 0.0, 0.13])
    grasp_pose = obj + np.array([0.0, 0.0, 0.02])

    move_to_xyz(above_obj, "open", 30, pos_tol=0.018)
    move_to_xyz(grasp_pose, "open", 22, pos_tol=0.010)

    # Close and keep closed throughout carrying and placing.
    r = remaining()
    if r > 0:
        try:
            api.close_gripper(steps=int(min(12, max(1, r - 5))))
        except Exception:
            pass

    # Lift object clear of the table.
    lift_pose = obj + np.array([0.0, 0.0, 0.13])
    move_to_xyz(lift_pose, "closed", 15, pos_tol=0.020)

    # Transfer to a point above the target center.
    transfer_z = float(max(obj[2], tgt[2]) + 0.13)
    above_target = np.array([tgt[0], tgt[1], transfer_z], dtype=float)
    move_to_xyz(above_target, "closed", 35, pos_tol=0.020)

    # Lower so the held object's center is placed at the target center.
    place_pose = tgt + np.array([0.0, 0.0, 0.02])
    move_to_xyz(place_pose, "closed", 18, pos_tol=0.012)

    # Final small correction if needed, while preserving enough ticks for final hold.
    try:
        cur = vec(api.get_ee_pos())
        r = remaining()
        if cur is not None and r > 8 and np.linalg.norm(cur - place_pose) > 0.020:
            steps = int(min(10, r - 5))
            if steps > 0:
                api.move_to(
                    [float(place_pose[0]), float(place_pose[1]), float(place_pose[2])],
                    gripper="closed",
                    max_steps=steps,
                    pos_tol=0.010,
                    max_joint_step=0.020,
                    kp_pos=1.2,
                    kd_pos=0.10,
                    kp_rot=0.9,
                    kd_rot=0.08,
                )
    except Exception:
        pass

    # Hold the object at the target with the gripper closed until the episode ends.
    r = remaining()
    if r > 0:
        try:
            api.hold(steps=int(r))
        except Exception:
            pass
