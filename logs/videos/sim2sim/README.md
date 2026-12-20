# Sim2Sim experiment videos

Side-by-side rollouts: left = base policy, right = DeepSeek agent final policy.
Each video uses one representative evaluation episode per scenario; banner success
rates are the replay-verified success on the 20-episode evaluation split (logged JSON
rates are kept in the table below).

| Suite | Scenario | Ep | Base logged | Base replay | Agent logged | Agent replay | Agent policy source | Video |
|---|---|---:|---:|---:|---:|---:|---|---|
| main | `01_space_and_nominal_object` | 0 | 1.00 | 1.00 | 0.95 | 0.95 | best_verify_policy(space_patch) | [main/01_space_and_nominal_object.mp4](main/01_space_and_nominal_object.mp4) |
| main | `02_light_slippery_new_group` | 13 | 0.80 | 0.80 | 0.80 | 0.80 | best_verify_policy(shared_space_patch) | [main/02_light_slippery_new_group.mp4](main/02_light_slippery_new_group.mp4) |
| main | `03_heavy_rough_new_group` | 9 | 0.30 | 0.30 | 0.15 | 0.30 | best_verify_policy(group_patch) | [main/03_heavy_rough_new_group.mp4](main/03_heavy_rough_new_group.mp4) |
| main | `04_compliant_new_group` | 9 | 0.40 | 0.40 | 0.40 | 0.50 | best_verify_policy(shared_space_patch) | [main/04_compliant_new_group.mp4](main/04_compliant_new_group.mp4) |
| main | `05_light_reuse_instance` | 0 | 0.90 | 0.90 | 0.70 | 0.75 | best_verify_policy(library:e0002) | [main/05_light_reuse_instance.mp4](main/05_light_reuse_instance.mp4) |
| main | `06_heavy_reuse_instance` | 5 | 0.25 | 0.25 | 0.25 | 0.30 | best_verify_policy(shared_space_patch) | [main/06_heavy_reuse_instance.mp4](main/06_heavy_reuse_instance.mp4) |
| main | `07_compliant_confused_visual_reuse` | 13 | 0.40 | 0.40 | 0.40 | 0.45 | best_verify_policy(library:e0004) | [main/07_compliant_confused_visual_reuse.mp4](main/07_compliant_confused_visual_reuse.mp4) |
| main | `08_novel_group_needs_calibration` | 11 | 0.50 | 0.50 | 0.30 | 0.55 | best_verify_policy(batch_selected_edit) | [main/08_novel_group_needs_calibration.mp4](main/08_novel_group_needs_calibration.mp4) |
| main | `09_observation_calibration_realistic` | 2 | 0.00 | 0.00 | 1.00 | 0.20 | best_verify_policy(shared_space_patch) | [main/09_observation_calibration_realistic.mp4](main/09_observation_calibration_realistic.mp4) |
| main | `10_space_drift_stale_library` | 0 | 0.00 | 0.00 | 1.00 | 1.00 | best_verify_policy(space_patch) | [main/10_space_drift_stale_library.mp4](main/10_space_drift_stale_library.mp4) |
| main | `delay_2_steps_limited` | 17 | 0.00 | 0.00 | 0.00 | 0.00 | best_verify_policy(space_patch) | [main/delay_2_steps_limited.mp4](main/delay_2_steps_limited.mp4) |
| combo | `combo_01_light_slippery_kp_zero_camera` | 1 | 0.00 | 0.00 | 0.65 | 0.65 | best_verify_policy(space_patch) | [combo/combo_01_light_slippery_kp_zero_camera.mp4](combo/combo_01_light_slippery_kp_zero_camera.mp4) |
| combo | `combo_02_compliant_kp_zero_camera` | 8 | 0.10 | 0.10 | 0.15 | 0.15 | best_verify_policy(space_patch) | [combo/combo_02_compliant_kp_zero_camera.mp4](combo/combo_02_compliant_kp_zero_camera.mp4) |
| combo | `combo_03_heavy_rough_zero_camera` | 8 | 0.00 | 0.00 | 0.10 | 0.10 | best_verify_policy(group_patch) | [combo/combo_03_heavy_rough_zero_camera.mp4](combo/combo_03_heavy_rough_zero_camera.mp4) |
| combo | `combo_04_nominal_object_kp_zero_camera` | 0 | 0.00 | 0.00 | 1.00 | 1.00 | best_verify_policy(space_patch) | [combo/combo_04_nominal_object_kp_zero_camera.mp4](combo/combo_04_nominal_object_kp_zero_camera.mp4) |
| combo | `combo_05_light_goal_kp_camera` | 0 | 0.00 | 0.00 | 0.75 | 0.75 | best_verify_policy(group_patch) | [combo/combo_05_light_goal_kp_camera.mp4](combo/combo_05_light_goal_kp_camera.mp4) |
| combo | `combo_06_compliant_probe_noise_camera` | 2 | 0.05 | 0.05 | 0.15 | 0.15 | best_verify_policy(space_patch) | [combo/combo_06_compliant_probe_noise_camera.mp4](combo/combo_06_compliant_probe_noise_camera.mp4) |
| objects | `obj_01_green_cube_nominal` | 18 | 0.95 | 0.95 | 1.00 | 1.00 | best_verify_policy(space_patch) | [objects/obj_01_green_cube_nominal.mp4](objects/obj_01_green_cube_nominal.mp4) |
| objects | `obj_02_large_green_cube` | 1 | 0.20 | 0.20 | 0.65 | 0.65 | best_verify_policy(batch_selected_edit) | [objects/obj_02_large_green_cube.mp4](objects/obj_02_large_green_cube.mp4) |
| objects | `obj_03_small_blue_cube_light_slippery` | 2 | 0.65 | 0.65 | 0.70 | 0.70 | best_verify_policy(shared_space_patch) | [objects/obj_03_small_blue_cube_light_slippery.mp4](objects/obj_03_small_blue_cube_light_slippery.mp4) |
| objects | `obj_04_flat_orange_box` | 3 | 0.00 | 0.00 | 0.00 | 0.00 | best_verify_policy(shared_space_patch) | [objects/obj_04_flat_orange_box.mp4](objects/obj_04_flat_orange_box.mp4) |
| objects | `obj_05_green_cylinder` | 8 | 0.75 | 0.75 | 0.65 | 0.65 | best_verify_policy(group_patch) | [objects/obj_05_green_cylinder.mp4](objects/obj_05_green_cylinder.mp4) |
| objects | `obj_06_heavy_red_cube` | 11 | 0.80 | 0.80 | 0.95 | 0.95 | best_verify_policy(group_patch) | [objects/obj_06_heavy_red_cube.mp4](objects/obj_06_heavy_red_cube.mp4) |
| objects | `obj_07_yellow_sphere` | 8 | 0.00 | 0.00 | 0.00 | 0.00 | best_verify_policy(shared_space_patch) | [objects/obj_07_yellow_sphere.mp4](objects/obj_07_yellow_sphere.mp4) |
| robots | `robot_01_horizontal_table` | 18 | 0.95 | 0.95 | 1.00 | 1.00 | best_verify_policy(space_patch) | [robots/robot_01_horizontal_table.mp4](robots/robot_01_horizontal_table.mp4) |
| robots | `robot_02_tilted_x45` | 0 | 0.00 | 0.00 | 0.60 | 0.60 | best_verify_policy(mount_adapted:tilted_x45) | [robots/robot_02_tilted_x45.mp4](robots/robot_02_tilted_x45.mp4) |
| robots | `robot_03_vertical_x90` | 0 | 0.00 | 0.00 | 0.45 | 0.45 | best_verify_policy(batch_selected_edit) | [robots/robot_03_vertical_x90.mp4](robots/robot_03_vertical_x90.mp4) |
| robots | `robot_04_vertical_x-90` | 0 | 0.00 | 0.00 | 0.70 | 0.70 | best_verify_policy(mount_adapted:vertical_x-90) | [robots/robot_04_vertical_x-90.mp4](robots/robot_04_vertical_x-90.mp4) |
| robot_assets | `robot_asset_01_xarm7` | 0 | 0.00 | 0.00 | 1.00 | 1.00 | best_verify_policy(group_patch) | [robot_assets/robot_asset_01_xarm7.mp4](robot_assets/robot_asset_01_xarm7.mp4) |
| robot_assets | `robot_asset_02_kinova_gen3` | 0 | 0.40 | 0.40 | 1.00 | 1.00 | best_verify_policy(space_patch) | [robot_assets/robot_asset_02_kinova_gen3.mp4](robot_assets/robot_asset_02_kinova_gen3.mp4) |
| robot_assets | `robot_asset_03_kuka_iiwa_14` | 0 | 0.00 | 0.00 | 1.00 | 1.00 | best_verify_policy(space_patch) | [robot_assets/robot_asset_03_kuka_iiwa_14.mp4](robot_assets/robot_asset_03_kuka_iiwa_14.mp4) |
| robot_assets | `robot_asset_04_flexiv_rizon4` | 0 | 0.00 | 0.00 | 0.65 | 0.65 | best_verify_policy(group_patch) | [robot_assets/robot_asset_04_flexiv_rizon4.mp4](robot_assets/robot_asset_04_flexiv_rizon4.mp4) |
| robot_assets | `robot_asset_05_franka_fr3` | 1 | 0.00 | 0.00 | 0.80 | 0.80 | best_verify_policy(space_patch) | [robot_assets/robot_asset_05_franka_fr3.mp4](robot_assets/robot_asset_05_franka_fr3.mp4) |
| robot_assets | `robot_asset_06_unitree_g1` | 0 | 0.00 | 0.00 | 0.95 | 0.95 | best_verify_policy(space_patch) | [robot_assets/robot_asset_06_unitree_g1.mp4](robot_assets/robot_asset_06_unitree_g1.mp4) |
