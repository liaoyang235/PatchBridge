import math


def solve(api):
    def _finite_xyz(v):
        try:
            if v is None or len(v) < 3:
                return None
            x, y, z = float(v[0]), float(v[1]), float(v[2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                return None
            return [x, y, z]
        except Exception:
            return None

    def _remaining():
        try:
            return max(0, int(api.steps_remaining()))
        except Exception:
            return 0

    final_reserve = 8

    def _bounded_steps(requested):
        avail = _remaining() - final_reserve
        if avail <= 0:
            return 0
        return max(0, min(int(requested), avail))

    def _move(dest, gripper, max_steps, pos_tol, max_joint_step):
        steps = _bounded_steps(max_steps)
        if steps <= 0:
            return False
        try:
            api.move_to(
                dest,
                gripper=gripper,
                max_steps=steps,
                pos_tol=pos_tol,
                max_joint_step=max_joint_step,
                kp_pos=1.2,
                kd_pos=0.10,
                kp_rot=0.9,
                kd_rot=0.08,
            )
            return True
        except Exception:
            return False

    # Prefer bias-free tactile localization; fall back to camera estimate.
    obj = None
    try:
        obj = _finite_xyz(api.probe_box())
    except Exception:
        obj = None
    if obj is None:
        try:
            obj = _finite_xyz(api.locate_box())
        except Exception:
            obj = None

    target = None
    try:
        target = _finite_xyz(api.get_target_pos())
    except Exception:
        target = None

    if obj is None or target is None:
        return

    # Open fully; bounded so episode budget is always preserved.
    open_steps = _bounded_steps(8)
    if open_steps > 0:
        api.open_gripper(steps=open_steps)

    grasp_z = obj[2] + 0.02
    clearance = 0.13

    above_obj = [obj[0], obj[1], grasp_z + clearance]
    grasp_pose = [obj[0], obj[1], grasp_z]

    # Free-space approach above object.
    _move(
        above_obj,
        gripper="open",
        max_steps=24,
        pos_tol=0.012,
        max_joint_step=0.030,
    )

    # Descend to grasp height.
    _move(
        grasp_pose,
        gripper="open",
        max_steps=14,
        pos_tol=0.006,
        max_joint_step=0.022,
    )

    # Close gripper firmly.
    close_steps = _bounded_steps(12)
    if close_steps > 0:
        api.close_gripper(steps=close_steps)

    # Lift while keeping gripper closed.
    _move(
        above_obj,
        gripper="closed",
        max_steps=12,
        pos_tol=0.012,
        max_joint_step=0.015,
    )

    # Place pose: TCP is 0.02 m above the object center.
    place_pose = [target[0], target[1], target[2] + 0.02]
    above_target = [target[0], target[1], place_pose[2] + clearance]

    # Transfer while carrying; adapt slightly if the target is far away.
    horiz_dist = math.hypot(target[0] - obj[0], target[1] - obj[1])
    transfer_step = max(0.015, min(0.022, horiz_dist / 38.0))

    _move(
        above_target,
        gripper="closed",
        max_steps=40,
        pos_tol=0.012,
        max_joint_step=transfer_step,
    )

    # Lower object to target.
    _move(
        place_pose,
        gripper="closed",
        max_steps=12,
        pos_tol=0.006,
        max_joint_step=0.015,
    )

    # Hold closed at the target until the episode ends.
    rem = _remaining()
    if rem > 0:
        api.hold(steps=rem)
