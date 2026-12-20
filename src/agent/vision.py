"""MuJoCo scene camera rendering + pixel backprojection for image-based perception."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mujoco
import numpy as np

from native_env import quat_to_mat
from perturb import ObjectSpec, RobotMountSpec, apply_object_to_model, apply_robot_mount_to_model
from robot_envs.profiles import get_profile


class SceneRenderer:
    """Render the probing station (green box + target) from a fixed scene camera."""

    WIDTH = 640
    HEIGHT = 480
    FOVY = 50.0

    def __init__(self, object_spec: Optional[ObjectSpec] = None,
                 robot_mount: Optional[RobotMountSpec] = None,
                 robot_profile=None):
        self.object_spec = object_spec if object_spec is not None else ObjectSpec()
        self.robot_mount = robot_mount if robot_mount is not None else None
        self.profile = robot_profile or get_profile("panda")

        pos = np.array([1.15, -0.25, 0.55], dtype=np.float64)
        look = np.array([0.62, 0.0, 0.13], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        forward = (look - pos) / np.linalg.norm(look - pos)
        x_axis = np.cross(forward, up)
        x_axis /= np.linalg.norm(x_axis)
        z_axis = -forward
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)
        xyaxes = " ".join(f"{v:.5f}" for v in list(x_axis) + list(y_axis))
        cam_xml = (
            f'<camera name="scene_cam" fovy="{self.FOVY}" '
            f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" xyaxes="{xyaxes}"/>'
        )
        if self.profile.name == "panda":
            from mujoco_playground._src.manipulation.franka_emika_panda import panda
            import mujoco_playground

            root = Path(mujoco_playground.__file__).resolve().parent
            xml_path = root / "_src" / "manipulation" / "franka_emika_panda" / "xmls" / "mjx_single_cube.xml"
            assets = panda.get_assets()
            scene = assets["mjx_scene.xml"].decode()
            assets["mjx_scene.xml"] = scene.replace("</worldbody>", cam_xml + "\n</worldbody>").encode()
            self.model = mujoco.MjModel.from_xml_string(xml_path.read_text(), assets=assets)
        else:
            import tempfile, os
            xml_path = Path(self.profile.xml_path)
            xml_text = xml_path.read_text()
            if "</worldbody>" not in xml_text:
                raise ValueError(f"{xml_path} has no worldbody for scene camera")
            xml_text = xml_text.replace("</worldbody>", cam_xml + "\n</worldbody>", 1)
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".xml", dir=str(xml_path.parent), delete=False)
            tmp.write(xml_text); tmp.close()
            try:
                self.model = mujoco.MjModel.from_xml_path(tmp.name)
            finally:
                os.unlink(tmp.name)
        apply_object_to_model(self.model, self.object_spec)
        if self.robot_mount is not None and self.profile.supports_mount_adaptation:
            apply_robot_mount_to_model(self.model, self.robot_mount,
                                       body_name=self.profile.base_body)
        self.data = mujoco.MjData(self.model)
        self.cam_id = self.model.camera("scene_cam").id
        self.obj_body = self.model.body("box").id
        self.obj_qposadr = int(self.model.jnt_qposadr[self.model.body("box").jntadr[0]])
        self.mocap_id = int(np.asarray(self.model.body("mocap_target").mocapid).ravel()[0])
        self.home_qpos = np.array(self.model.keyframe("home").qpos, dtype=np.float64)
        self.renderer = mujoco.Renderer(self.model, height=self.HEIGHT, width=self.WIDTH)
        self.last_info: Optional[Dict[str, Any]] = None

    def render(
        self,
        box_pos: Optional[np.ndarray] = None,
        target_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        d = self.data
        d.qpos[:] = self.home_qpos
        if box_pos is None:
            box_pos = np.array([float(self.profile.canonical_box_x), 0.0, self.object_spec.half_height])
        d.qpos[self.obj_qposadr : self.obj_qposadr + 3] = np.asarray(box_pos, dtype=np.float64)
        d.qpos[self.obj_qposadr + 3 : self.obj_qposadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        d.qvel[:] = 0.0
        if target_pos is None:
            target_pos = np.asarray(self.profile.canonical_target, dtype=np.float64)
        d.mocap_pos[self.mocap_id] = np.asarray(target_pos, dtype=np.float64)
        d.mocap_quat[self.mocap_id] = np.array([1.0, 0.0, 0.0, 0.0])
        mujoco.mj_forward(self.model, d)

        self.renderer.update_scene(d, camera=self.cam_id)
        img = self.renderer.render().copy()
        cam_pos = d.cam_xpos[self.cam_id].copy()
        cam_mat = d.cam_xmat[self.cam_id].reshape(3, 3).copy()
        f = 0.5 * self.HEIGHT / np.tan(np.deg2rad(self.FOVY) / 2.0)
        info = {
            "width": self.WIDTH,
            "height": self.HEIGHT,
            "fovy_deg": self.FOVY,
            "cam_pos": [float(x) for x in cam_pos],
            "cam_xmat_rowmajor": [float(x) for x in cam_mat.reshape(-1)],
            "intrinsics": {
                "fx": float(f), "fy": float(f),
                "cx": self.WIDTH / 2.0, "cy": self.HEIGHT / 2.0,
            },
            "table_plane_z": float(self.object_spec.half_height),
            "object_shape": self.object_spec.shape,
            "object_size": [float(x) for x in self.object_spec.size],
            "frame": "robot_base",
        }
        self.last_info = info
        return img, info

    def pixel_to_world(self, u: float, v: float, plane_z: Optional[float] = None) -> np.ndarray:
        """Backproject a pixel ray onto the known table/object-centre plane z=plane_z."""
        if self.last_info is None:
            raise RuntimeError("render() must be called before pixel_to_world()")
        info = self.last_info
        if plane_z is None:
            plane_z = float(info.get("table_plane_z", self.object_spec.half_height))
        fx = info["intrinsics"]["fx"]
        fy = info["intrinsics"]["fy"]
        cx = info["intrinsics"]["cx"]
        cy = info["intrinsics"]["cy"]
        cam_pos = np.asarray(info["cam_pos"], dtype=np.float64)
        cam_mat = np.asarray(info["cam_xmat_rowmajor"], dtype=np.float64).reshape(3, 3)
        ray_cam = np.array([(float(u) - cx) / fx, -(float(v) - cy) / fy, -1.0], dtype=np.float64)
        ray_world = cam_mat @ ray_cam
        denom = ray_world[2]
        if abs(denom) < 1e-8:
            raise ValueError("pixel ray parallel to plane")
        t = (plane_z - cam_pos[2]) / denom
        if t <= 0:
            raise ValueError("pixel ray does not hit plane in front of camera")
        return cam_pos + t * ray_world
