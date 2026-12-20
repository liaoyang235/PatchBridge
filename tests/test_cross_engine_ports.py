import os
import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cross_engine_genesis import GenesisPickCubeEnv
from cross_engine_genesis_agent import resolve_scenario
from perturb import GroupShift, ObjectSpec, apply_group_to_model, apply_object_to_model


def test_resolve_combo_and_object_scenarios():
    sc = resolve_scenario("combo", "panda", "combo_01_light_slippery_kp_zero_camera")
    assert sc.name == "combo_01_light_slippery_kp_zero_camera"
    assert sc.group_shift.name == "c1_light_slippery"
    obj = resolve_scenario("objects", "panda", "obj_05_green_cylinder")
    assert obj.object_spec.shape == "cylinder"
    # group-only scenario without a named scenario should fail clearly
    try:
        resolve_scenario("combo", "panda", None)
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for unnamed combo scenario")


def test_standalone_xml_patches_group_object_and_curved_floor():
    from native_env import load_mj_model
    model = load_mj_model()
    apply_object_to_model(model, ObjectSpec(name="cyl", shape="cylinder", size=(0.022, 0.03, 0.0), density=1000.0))
    apply_group_to_model(model, GroupShift(name="g", mass_scale=2.0, friction_scale=0.8))
    xml_path = GenesisPickCubeEnv._standalone_xml(
        str(Path(__file__).resolve().parents[1] / "third_party/mujoco_playground/rss2025/mujoco_playground/_src/manipulation/franka_emika_panda/xmls/mjx_single_cube.xml"),
        model, force_save=True, object_shape="cylinder",
    )
    try:
        text = Path(xml_path).read_text()
        assert 'name="box"' in text and 'type="cylinder"' in text
        floor_line = [ln for ln in text.splitlines() if 'name="floor"' in ln][0]
        assert 'type="box"' in floor_line and 'pos="0 0 -0.05"' in floor_line
        # Saved XML must be valid MuJoCo XML (with Playground assets)
        from mujoco_playground._src.manipulation.franka_emika_panda import panda
        m2 = mujoco.MjModel.from_xml_string(text, assets=panda.get_assets())
        assert int(m2.geom("box").type[0]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    finally:
        try:
            os.remove(xml_path)
        except OSError:
            pass
