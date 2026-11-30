"""CPU-only contracts for the V5 granular multi-cycle task."""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK_ROOT = PROJECT_ROOT / "isaaclab" / "wheel_loader_task"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def class_literal_assignments(source: str, class_name: str) -> dict[str, object]:
    """Return literal class attributes without importing Isaac Lab."""

    tree = ast.parse(source)
    class_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    assignments: dict[str, object] = {}
    for statement in class_node.body:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            try:
                assignments[statement.targets[0].id] = ast.literal_eval(
                    statement.value
                )
            except (ValueError, TypeError):
                continue
    return assignments


layout = load_module(
    "granular_multicycle_layout_offline",
    TASK_ROOT / "granular_multicycle_layout.py",
)
asset_paths = load_module(
    "granular_asset_paths_offline",
    TASK_ROOT / "granular_asset_paths.py",
)
progress_analysis = load_module(
    "granular_multicycle_progress_analysis_offline",
    PROJECT_ROOT
    / "isaaclab"
    / "scripts"
    / "analyze_granular_multicycle_progress.py",
)


class GranularInventoryTest(unittest.TestCase):
    def test_160_particles_preserve_v4_mass_and_volume(self) -> None:
        layout.validate_granular_multicycle_layout()
        self.assertEqual(layout.PARTICLE_COUNT, 160)
        self.assertEqual(len(layout.GRANULAR_PARTICLE_POSITIONS), 160)
        self.assertEqual(len(layout.GRANULAR_PARTICLE_LEVELS), 160)
        self.assertEqual(layout.PARTICLE_LAYERS, 5)
        self.assertEqual(layout.PARTICLE_ROWS_X, 4)
        self.assertEqual(layout.PARTICLE_COLUMNS_Y, 8)
        self.assertEqual(layout.PICKUP_BANK_LAYERS, 3)
        self.assertEqual(layout.FEEDER_RESERVE_LAYERS, 2)
        for level in range(layout.PARTICLE_LAYERS):
            self.assertEqual(layout.GRANULAR_PARTICLE_LEVELS.count(level), 32)
        self.assertAlmostEqual(layout.PARTICLE_SIDE_M, 0.25)
        self.assertAlmostEqual(layout.PARTICLE_MASS_KG, 3.5)
        self.assertTrue(
            math.isclose(
                layout.PARTICLE_TOTAL_VOLUME_M3,
                layout.REFERENCE_TOTAL_VOLUME_M3,
            )
        )
        self.assertTrue(
            math.isclose(
                layout.PARTICLE_TOTAL_MASS_KG,
                layout.REFERENCE_TOTAL_MASS_KG,
            )
        )
        self.assertGreaterEqual(math.degrees(layout.FEED_RAMP_PITCH_RAD), 18.0)
        self.assertGreaterEqual(math.degrees(layout.PICKUP_APRON_PITCH_RAD), 8.0)
        apron_front = layout.PICKUP_APRON_CENTER[0] - 0.5 * layout.PICKUP_APRON_SIZE[0]
        apron_rear = layout.PICKUP_APRON_CENTER[0] + 0.5 * layout.PICKUP_APRON_SIZE[0]
        self.assertGreater(
            layout.pickup_apron_top_z(apron_rear),
            layout.pickup_apron_top_z(apron_front) + 0.16,
        )
        recovery_front = (
            layout.PICKUP_RECOVERY_FLOOR_CENTER[0]
            - 0.5 * layout.PICKUP_RECOVERY_FLOOR_SIZE[0]
        )
        recovery_rear = (
            layout.PICKUP_RECOVERY_FLOOR_CENTER[0]
            + 0.5 * layout.PICKUP_RECOVERY_FLOOR_SIZE[0]
        )
        lip_rear = (
            layout.PICKUP_APRON_FRONT_LIP_CENTER[0]
            + 0.5 * layout.PICKUP_APRON_FRONT_LIP_SIZE[0]
        )
        recovery_top = (
            layout.PICKUP_RECOVERY_FLOOR_CENTER[2]
            + 0.5 * layout.PICKUP_RECOVERY_FLOOR_SIZE[2]
        )
        lip_top = (
            layout.PICKUP_APRON_FRONT_LIP_CENTER[2]
            + 0.5 * layout.PICKUP_APRON_FRONT_LIP_SIZE[2]
        )
        self.assertAlmostEqual(recovery_rear, apron_front, delta=0.03)
        self.assertAlmostEqual(recovery_front, lip_rear, delta=0.03)
        self.assertAlmostEqual(lip_top, recovery_top, delta=0.01)

    def test_gravity_fed_spawn_is_bounded_and_unique(self) -> None:
        positions = layout.GRANULAR_PARTICLE_POSITIONS
        self.assertEqual(len(set(positions)), len(positions))
        bank_count = (
            layout.PICKUP_BANK_LAYERS
            * layout.PARTICLE_ROWS_X
            * layout.PARTICLE_COLUMNS_Y
        )
        self.assertTrue(
            all(
                layout.PICKUP_PILE_X_RANGE[0]
                <= x
                <= layout.PICKUP_PILE_X_RANGE[1]
                and abs(y) <= layout.CHANNEL_ABS_Y_MAX
                and z > 0.0
                for x, y, z in positions[:bank_count]
            )
        )
        self.assertTrue(
            all(
                layout.FEEDER_SPAWN_X_RANGE[0]
                <= x
                <= layout.FEEDER_SPAWN_X_RANGE[1]
                and abs(y) <= layout.CHANNEL_ABS_Y_MAX
                and z > layout.ramp_top_z(x)
                for x, y, z in positions[bank_count:]
            )
        )


class CompactReceiverTest(unittest.TestCase):
    def test_receiver_shortens_transfer_without_touching_feeder(self) -> None:
        self.assertLess(
            layout.SOURCE_TO_COMPACT_HOPPER_M,
            0.65 * layout.SOURCE_TO_V4_HOPPER_M,
        )
        self.assertLess(layout.COMPACT_HOPPER_OUTER_Y_RANGE[1], -5.0)
        contract = layout.compact_hopper_layout()
        self.assertEqual(layout.COMPACT_HOPPER_WALL_HEIGHT, 0.75)
        self.assertEqual(layout.COMPACT_HOPPER_OUTER_X_RANGE, (5.50, 10.10))
        self.assertEqual(layout.COMPACT_HOPPER_OUTER_Y_RANGE, (-8.70, -5.70))
        self.assertEqual(contract["center_xy"], layout.COMPACT_HOPPER_CENTER_XY)
        self.assertEqual(
            contract["interior_x_range"], layout.COMPACT_HOPPER_INTERIOR_X_RANGE
        )

    def test_bucket_and_source_hardware_clear_tire_envelope(self) -> None:
        self.assertGreaterEqual(
            layout.BUCKET_TIRE_OVERHANG_M,
            0.5 * layout.PARTICLE_SIDE_M,
        )
        curb_inner_edge = (
            layout.PICKUP_RECOVERY_CURB_CENTER_ABS_Y
            - 0.5 * layout.PICKUP_RECOVERY_CURB_SIZE[1]
        )
        self.assertGreaterEqual(
            curb_inner_edge - layout.RESEARCH_BUCKET_HALF_WIDTH_M,
            layout.SOURCE_HARDWARE_CLEARANCE_M,
        )
        particle_outer_y = max(
            abs(position[1]) + 0.5 * layout.PARTICLE_SIDE_M
            for position in layout.GRANULAR_PARTICLE_POSITIONS
        )
        self.assertLessEqual(
            particle_outer_y,
            layout.RESEARCH_BUCKET_HALF_WIDTH_M - 0.10,
        )


class GranularAssetTest(unittest.TestCase):
    def test_urdf_matches_inventory_mass_and_size(self) -> None:
        root = ET.parse(asset_paths.GRANULE_URDF).getroot()
        mass = float(root.find("./link/inertial/mass").attrib["value"])
        size = tuple(
            float(value)
            for value in root.find("./link/visual/geometry/box").attrib["size"].split()
        )
        collisions = root.findall("./link/collision")
        self.assertAlmostEqual(mass, layout.PARTICLE_MASS_KG)
        self.assertEqual(size, (layout.PARTICLE_SIDE_M,) * 3)
        self.assertEqual(len(collisions), 1)
        collision_box = collisions[0].find("./geometry/box")
        self.assertIsNotNone(collision_box)
        collision_size = tuple(
            float(value) for value in collision_box.attrib["size"].split()
        )
        self.assertEqual(collision_size, (0.23, 0.23, 0.23))

    def test_asset_path_is_content_addressed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            loader = root / "wheel_loader_granular.urdf"
            granule = root / "payload_granule.urdf"
            generated = root / "generated"
            loader.write_text("<robot name='granular-loader'/>", encoding="utf-8")
            granule.write_text("<robot name='granule'/>", encoding="utf-8")
            with (
                patch.object(asset_paths, "GRANULAR_LOADER_URDF", loader),
                patch.object(asset_paths, "GRANULE_URDF", granule),
                patch.object(asset_paths, "GENERATED_ROOT", generated),
            ):
                digest = asset_paths.asset_digest()
                self.assertEqual(len(digest), 16)
                self.assertIn(digest, str(asset_paths.granule_usd_path()))
                self.assertIn(digest, str(asset_paths.loader_usd_path()))

    def test_research_bucket_clears_the_tire_envelope(self) -> None:
        root = ET.parse(asset_paths.GRANULAR_LOADER_URDF).getroot()
        bucket = root.find("./link[@name='bucket_link']")
        self.assertIsNotNone(bucket)
        widths = [
            float(box.attrib["size"].split()[1])
            for box in bucket.findall("./collision/geometry/box")
        ]
        self.assertIn(layout.RESEARCH_BUCKET_WIDTH_M, widths)
        left_wheel = root.find("./joint[@name='front_left_wheel_joint']/origin")
        right_wheel = root.find("./joint[@name='front_right_wheel_joint']/origin")
        self.assertIsNotNone(left_wheel)
        self.assertIsNotNone(right_wheel)
        wheel_centers = (
            abs(float(left_wheel.attrib["xyz"].split()[1])),
            abs(float(right_wheel.attrib["xyz"].split()[1])),
        )
        self.assertEqual(wheel_centers, (1.1, 1.1))
        self.assertGreater(
            0.5 * layout.RESEARCH_BUCKET_WIDTH_M,
            max(wheel_centers) + 0.5 * layout.WHEEL_WIDTH_M,
        )

    def test_v5_loader_is_isolated_from_the_v4_mobile_asset(self) -> None:
        self.assertNotEqual(
            asset_paths.GRANULAR_LOADER_URDF.name, "wheel_loader_mobile.urdf"
        )
        build_source = (
            PROJECT_ROOT / "isaaclab" / "scripts" / "build_granular_assets.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("wheel_loader_granular.urdf", build_source)
        self.assertIn("bucket_lip_height:=0.06", build_source)
        self.assertIn("bucket_toe_lip_height:=0.06", build_source)
        self.assertIn("bucket_lip_collision_height:=0.06", build_source)
        self.assertIn("bucket_toe_lip_collision_height:=0.06", build_source)
        self.assertIn("bucket_width:=2.80", build_source)
        boom_source = (
            PROJECT_ROOT / "src" / "wheel_loader_description" / "urdf" / "boom.xacro"
        ).read_text(encoding="utf-8")
        self.assertIn('rpy="0 ${bucket_cutting_edge_pitch} 0"', boom_source)
        self.assertIn('<box size="0.04 ${bucket_width - 0.10}', boom_source)


class MultiCycleSourceContractTest(unittest.TestCase):
    def test_formal_and_feasibility_profiles_are_isolated(self) -> None:
        cfg_source = (
            TASK_ROOT / "wheel_loader_granular_multicycle_env_cfg.py"
        ).read_text(encoding="utf-8")
        formal = class_literal_assignments(
            cfg_source, "WheelLoaderGranularMultiCycleEnvCfg"
        )
        feasibility = class_literal_assignments(
            cfg_source, "WheelLoaderGranularFeasibility160EnvCfg"
        )

        self.assertEqual(formal["target_cycles"], 3)
        self.assertEqual(formal["episode_length_s"], 480.0)
        self.assertEqual(formal["cycle_minimum_success_cubes"], (8, 4, 4))
        self.assertEqual(formal["cycle_minimum_delivered_cubes"], (5, 2, 2))
        self.assertEqual(formal["cycle_maximum_residual_particles"], (4, 2, 2))
        self.assertEqual(formal["expert_retry_limit"], 3)
        self.assertFalse(formal["expert_second_one_pass_enabled"])

        self.assertEqual(feasibility["target_cycles"], 2)
        self.assertEqual(feasibility["expert_cycle_reset_s"], 40.0)
        self.assertEqual(feasibility["cycle_minimum_success_cubes"], (6, 4))
        self.assertEqual(feasibility["cycle_minimum_delivered_cubes"], (5, 2))
        self.assertEqual(feasibility["cycle_maximum_residual_particles"], (4, 2))
        self.assertTrue(feasibility["expert_second_one_pass_enabled"])
        self.assertEqual(feasibility["expert_depleted_approach_timeout_s"], 11.0)
        self.assertEqual(feasibility["expert_second_max_relocalizations"], 1)

    def test_task_is_three_cycle_adaptive_and_resource_bounded(self) -> None:
        cfg_source = (TASK_ROOT / "wheel_loader_granular_multicycle_env_cfg.py").read_text(
            encoding="utf-8"
        )
        env_source = (TASK_ROOT / "wheel_loader_granular_multicycle_env.py").read_text(
            encoding="utf-8"
        )
        launcher_source = (
            PROJECT_ROOT / "isaaclab" / "run_granular_multicycle_canary.sh"
        ).read_text(encoding="utf-8")
        runner_source = (
            PROJECT_ROOT / "isaaclab" / "scripts" / "run_granular_multicycle_task.py"
        ).read_text(encoding="utf-8")
        build_source = (
            PROJECT_ROOT / "isaaclab" / "scripts" / "build_mobile_urdf.sh"
        ).read_text(encoding="utf-8")
        granular_build_source = (
            PROJECT_ROOT / "isaaclab" / "scripts" / "build_granular_assets.sh"
        ).read_text(encoding="utf-8")
        granular_scene_source = (
            TASK_ROOT / "wheel_loader_granular_multicycle_scene_cfg.py"
        ).read_text(encoding="utf-8")
        self.assertIn("target_cycles = 3", cfg_source)
        self.assertIn("maximum_residual_particles = 4", cfg_source)
        self.assertIn("cycle_minimum_success_cubes = (8, 4, 4)", cfg_source)
        self.assertIn("cycle_minimum_delivered_cubes = (5, 2, 2)", cfg_source)
        self.assertIn("expert_dump_timeout_s = 4.0", cfg_source)
        self.assertIn("expert_depleted_preload_boom_rad = -0.05", cfg_source)
        self.assertIn("cycle_maximum_residual_particles = (4, 2, 2)", cfg_source)
        self.assertIn("def _adaptive_profile", env_source)
        self.assertIn("cycle_expert_approach_x", env_source)
        self.assertIn("cycle_expert_penetration_x", env_source)
        self.assertIn("depleted_penetrated", env_source)
        self.assertIn("depleted_penetration", env_source)
        self.assertIn("depleted_preload", env_source)
        self.assertIn("expert_depleted_penetration_m = 0.55", cfg_source)
        self.assertIn("expert_third_penetration_m = 0.65", cfg_source)
        self.assertIn("depleted_penetration_m = torch.where(", env_source)
        self.assertIn("depleted_approach_x", env_source)
        self.assertIn("expert_depleted_preload_boom_rad", env_source)
        self.assertIn("source_pose_ready", env_source)
        self.assertIn("expert_source_open_bucket_rad", env_source)
        self.assertIn("expert_source_travel_bucket_rad", env_source)
        self.assertIn("expert_source_travel_bucket_rad = 0.58", cfg_source)
        self.assertIn("expert_first_open_bucket_rad = 0.72", cfg_source)
        self.assertIn("expert_source_open_boom_rad = 0.18", cfg_source)
        self.assertIn("expert_source_crossing_boom_rad = 0.10", cfg_source)
        self.assertIn("expert_source_lowered_boom_rad = -0.08", cfg_source)
        self.assertIn("expert_first_penetration_m = 0.55", cfg_source)
        self.assertIn("expert_first_penetration_speed = 0.82", cfg_source)
        self.assertIn("expert_capture_confirm_s = 0.40", cfg_source)
        self.assertIn("expert_load_check_s = 0.30", cfg_source)
        self.assertIn("expert_approach_timeout_s = 18.00", cfg_source)
        self.assertIn("expert_first_capture_bucket_rad = 0.35", cfg_source)
        self.assertIn("expert_first_capture_bucket_target_rad = 0.30", cfg_source)
        self.assertIn(
            "expert_first_capture_bucket_velocity_limit_rad_s = 0.16",
            cfg_source,
        )
        self.assertIn("expert_first_secure_load_s = 0.80", cfg_source)
        self.assertIn("expert_first_capture_lift_command = 0.08", cfg_source)
        self.assertIn("expert_first_capture_crowd_speed = 0.22", cfg_source)
        self.assertIn("expert_first_capture_crowd_boom_rad = -0.08", cfg_source)
        self.assertIn("expert_first_secure_boom_command = 0.45", cfg_source)
        self.assertIn("expert_first_breakout_retreat_speed = -0.12", cfg_source)
        self.assertIn("expert_reverse_clear_y = -1.20", cfg_source)
        self.assertIn("expert_receiver_dump_alignment_rad = 0.50", cfg_source)
        self.assertIn("first_source_positioned", env_source)
        self.assertIn("first_source_crossing", env_source)
        self.assertIn("first_open_insert", env_source)
        self.assertIn("first_at_depth", env_source)
        self.assertIn("first_bucket_sealed", env_source)
        self.assertIn("first_capture_crowd", env_source)
        self.assertIn("first_contact_candidate", env_source)
        self.assertIn("first_contact_event", env_source)
        self.assertIn("first_capture_candidate", env_source)
        self.assertIn("phase3_candidate", env_source)
        self.assertIn("phase3_confirmed", env_source)
        self.assertIn("phase3_failed", env_source)
        self.assertIn("lift_confirmed", env_source)
        self.assertIn("_capture_stable_count", env_source)
        self.assertIn("_lift_stable_count", env_source)
        self.assertIn("first_secure_load", env_source)
        self.assertIn("_first_breakout_latched", env_source)
        self.assertIn("self._first_breakout_latched |= first_contact_event", env_source)
        self.assertIn("def _capture_core_mask", env_source)
        self.assertIn("capture_core_ready", env_source)
        self.assertIn("phase3_load_valid", env_source)
        self.assertIn("capture_core_local_z_range = (-0.30, 0.62)", cfg_source)
        self.assertIn("capture_core_abs_y_max = 1.25", cfg_source)
        self.assertIn("retry_open_ready", env_source)
        self.assertIn("retry_opening", env_source)
        self.assertIn("retry_approach_ready", env_source)
        self.assertIn("retry_approach_failed", env_source)
        self.assertIn("retry_retreat_failed", env_source)
        self.assertNotIn("depleted_retry & (~retry_open_ready)", env_source)
        self.assertIn("depleted_open_insert", env_source)
        self.assertIn("expert_depleted_open_insert_speed = 0.65", cfg_source)
        self.assertIn(
            "depleted_open_insert,\n"
            "            torch.full_like(\n"
            "                wheel, self.cfg.expert_depleted_open_insert_speed",
            env_source,
        )
        self.assertIn("depleted_at_depth", env_source)
        self.assertIn("expert_depleted_curl_min_s", env_source)
        self.assertIn("self._expert_retry_count < retry_limit", env_source)
        self.assertIn("expert_depleted_retry_retreat_m = 0.50", cfg_source)
        self.assertIn(
            "approach_x - self.cfg.expert_depleted_retry_retreat_m",
            env_source,
        )
        self.assertIn("expert_depleted_preload_speed = 0.28", cfg_source)
        self.assertIn("depleted_drive_and_curl =", env_source)
        self.assertIn("expert_depleted_capture_confirm_s = 1.20", cfg_source)
        self.assertIn("expert_depleted_closed_bucket_rad = -0.45", cfg_source)
        self.assertIn("expert_depleted_lift_bucket_rad = -0.45", cfg_source)
        self.assertIn("expert_secure_load_s = 1.00", cfg_source)
        self.assertIn("expert_secure_boom_range = (-0.10, -0.10)", cfg_source)
        self.assertIn("expert_retry_curl_timeout_s = 5.50", cfg_source)
        self.assertIn("expert_third_open_bucket_rad = 0.85", cfg_source)
        self.assertIn("expert_third_toe_insert_s = 1.50", cfg_source)
        self.assertIn("expert_third_toe_insert_speed = 0.20", cfg_source)
        self.assertIn("expert_third_toe_insert_boom_rad = 0.10", cfg_source)
        self.assertIn("expert_third_capture_drive_speed = 0.65", cfg_source)
        self.assertIn("expert_third_breakout_capture_s = 1.50", cfg_source)
        self.assertIn("expert_third_breakout_fallback_s = 4.00", cfg_source)
        self.assertIn("expert_third_capture_settle_s = 2.75", cfg_source)
        self.assertIn("expert_third_capture_bucket_rad = 0.25", cfg_source)
        self.assertIn("expert_third_capture_boom_rad = 0.08", cfg_source)
        self.assertIn(
            "expert_third_capture_bucket_velocity_limit_rad_s = 0.16",
            cfg_source,
        )
        self.assertIn("expert_third_secure_load_s = 5.50", cfg_source)
        self.assertIn("third_capture_settle", env_source)
        self.assertIn("third_bucket_secured", env_source)
        self.assertIn("Close slowly around the measured", env_source)
        self.assertIn("third_capture_drive", env_source)
        self.assertIn("capture_core_ready", env_source)
        self.assertIn("expert_third_breakout_boom_rad = 0.42", cfg_source)
        self.assertIn(
            "expert_third_bucket_velocity_limit_rad_s = 0.30", cfg_source
        )
        self.assertIn(
            "expert_third_breakout_boom_action_delta_limit = 1.00",
            cfg_source,
        )
        self.assertIn(
            "expert_third_breakout_bucket_action_delta_limit = 1.00",
            cfg_source,
        )
        self.assertIn("retry_candidate", env_source)
        self.assertIn("retry_failed", env_source)
        self.assertIn("third_breakout_phase", env_source)
        self.assertIn("third_toe_insert", env_source)
        self.assertIn("bucket_scoop_effort_limit_nm = 40000.0", cfg_source)
        self.assertIn(
            "expert_third_bucket_effort_limit_nm = 80000.0", cfg_source
        )
        self.assertIn("write_joint_effort_limit_to_sim_index", env_source)
        self.assertIn(
            "expert_source_alignment_waypoint_xy = (0.20, 0.00)", cfg_source
        )
        self.assertIn("expert_source_lane_max_abs_y = 0.35", cfg_source)
        self.assertIn("expert_source_alignment_lateral_m = 0.35", cfg_source)
        self.assertIn("expert_source_alignment_gate_x = -0.75", cfg_source)
        self.assertIn("expert_source_alignment_rad = 0.20", cfg_source)
        self.assertIn("expert_source_lane_steering_enabled = False", cfg_source)
        self.assertIn("expert_source_lane_lookahead_m = 5.00", cfg_source)
        self.assertIn("expert_source_lane_steering_gain = 1.20", cfg_source)
        self.assertIn("expert_hold_captured_preload = False", cfg_source)
        self.assertIn("expert_second_capture_staged = False", cfg_source)
        self.assertIn("expert_second_capture_boom_rad = 0.20", cfg_source)
        self.assertIn("expert_second_capture_bucket_rad = 0.35", cfg_source)
        self.assertIn("source_lane_heading_error", env_source)
        self.assertIn("source_lane_control", env_source)
        self.assertIn("depleted_preload & captured", env_source)
        self.assertIn("staged_second_load_valid", env_source)
        self.assertIn("staged_second_capture", env_source)
        self.assertIn("staged_second_lift", env_source)
        self.assertIn("second_one_pass_profile = (", env_source)
        self.assertIn("second_capture_event", env_source)
        self.assertIn("self._second_capture_latched", env_source)
        self.assertIn("self._second_one_pass_failed", env_source)
        self.assertIn("expert_second_one_pass_enabled = False", cfg_source)
        self.assertIn("expert_second_one_pass_enabled = True", cfg_source)
        self.assertIn("expert_second_max_relocalizations = 1", cfg_source)
        self.assertIn("expert_second_straighten_speed = -0.35", cfg_source)
        self.assertIn(
            "expert_second_entry_straighten_speed = -0.35", cfg_source
        )
        self.assertIn("expert_second_root_lane_offset_y = 0.00", cfg_source)
        self.assertIn("expert_second_lateral_alignment_m = 0.20", cfg_source)
        self.assertIn("expert_second_heading_alignment_rad = 0.10", cfg_source)
        self.assertIn("expert_second_rear_alignment_rad = 0.15", cfg_source)
        self.assertIn(
            "expert_second_rear_alignment_hysteresis_rad = 0.05", cfg_source
        )
        self.assertIn("expert_source_alignment_lateral_m = 0.30", cfg_source)
        self.assertIn(
            "expert_second_source_align_steering_gain = 2.40", cfg_source
        )
        self.assertIn(
            "expert_second_source_align_steering_limit_rad = 0.45", cfg_source
        )
        self.assertIn("expert_source_alignment_gate_x = -1.50", cfg_source)
        self.assertIn("expert_second_preload_boom_rad = -0.05", cfg_source)
        self.assertIn("expert_second_secure_load_s = 1.50", cfg_source)
        self.assertIn("expert_second_secure_bucket_rad = 0.20", cfg_source)
        self.assertIn(
            "bucket_pos - self._second_capture_bucket_target", env_source
        )
        self.assertIn(
            "steps(self.cfg.expert_second_secure_load_s)", env_source
        )
        self.assertIn("source_control_lane_y", env_source)
        self.assertIn("bucket_center_local", env_source)
        self.assertIn("bucket_lane_heading_target", env_source)
        self.assertIn(
            "bucket_center_local[:, 1] - source_control_lane_y", env_source
        )
        self.assertIn("second_source_aligned", env_source)
        self.assertIn("second_source_approach_steering", env_source)
        self.assertIn("depleted_clearance_ready,", env_source)
        self.assertIn("second_source_entry_pose", env_source)
        self.assertIn("second_pre_entry_align", env_source)
        self.assertIn("_second_entry_straightening", env_source)
        self.assertIn("_second_entry_rear_aligned", env_source)
        self.assertIn("second_entry_rear_alignment_lost", env_source)
        self.assertIn("expert_second_entry_forward_speed = 0.35", cfg_source)
        self.assertIn("expert_second_approach_x = -0.50", cfg_source)
        self.assertIn("expert_second_penetration_m = 0.90", cfg_source)
        self.assertIn("expert_second_curl_drive_speed = 0.0", cfg_source)
        self.assertIn(
            "torch.full_like(approach_x, self.cfg.expert_second_approach_x)",
            env_source,
        )
        self.assertIn("second_pre_entry_reverse", env_source)
        self.assertIn("active_source_forward_align_steering", env_source)
        self.assertIn(
            "second_pre_entry_reverse,\n"
            "                source_reverse_align_steering,\n"
            "                active_source_forward_align_steering",
            env_source,
        )
        self.assertIn("_second_source_straightened", env_source)
        self.assertIn("expert_source_alignment_lateral_m", env_source)
        self.assertIn("def _pickup_lane_target_y", env_source)
        self.assertIn("self._cycle_source_lane_y", env_source)
        self.assertIn("cycle_expert_source_lane_y", env_source)
        self.assertIn("source_reverse_align_steering = torch.clamp(", env_source)
        self.assertIn("source_forward_align_steering = torch.clamp(", env_source)
        self.assertIn(
            "second_source_forward_align_steering = torch.clamp(", env_source
        )
        self.assertIn("source_waypoint_heading_error", env_source)
        self.assertIn("expert_source_align_reverse_speed = -0.55", cfg_source)
        self.assertIn("expert_source_rear_alignment_rad = 0.08", cfg_source)
        self.assertIn("expert_source_reverse_align_min_s = 1.50", cfg_source)
        self.assertIn("expert_source_reverse_align_gate_x = -4.50", cfg_source)
        self.assertIn(
            "* source_waypoint_heading_error",
            env_source,
        )
        self.assertIn("source_reverse_steering_ready = current_steering <= 0.02", env_source)
        self.assertIn(
            "<= self.cfg.expert_source_rear_alignment_rad", env_source
        )
        self.assertIn(
            "root_x <= self.cfg.expert_source_reverse_align_gate_x", env_source
        )
        self.assertIn("expert_cycle_reset_s = 15.0", cfg_source)
        self.assertIn("expert_third_cycle_reset_s = 30.0", cfg_source)
        self.assertIn("forward_alignment_heading_error", env_source)
        self.assertIn(
            "forward_alignment_heading_error = source_waypoint_heading_error",
            env_source,
        )
        self.assertIn("source_waypoint_heading_error", env_source)
        self.assertIn("expert_receiver_entry_switch_y = -1.00", cfg_source)
        self.assertIn("expert_receiver_first_entry_switch_y = -1.60", cfg_source)
        self.assertIn("expert_receiver_dump_alignment_rad = 0.50", cfg_source)
        self.assertIn("receiver_entry_switch_y = torch.where(", env_source)
        self.assertIn(
            "expert_source_return_target_xy = (-3.00, 0.00)", cfg_source
        )
        self.assertIn("expert_source_return_tolerance_m = 0.55", cfg_source)
        self.assertIn("episode_length_s = 480.0", cfg_source)
        self.assertIn("expert_return_timeout_s = 30.0", cfg_source)
        self.assertIn("expert_source_return_gate_x = -2.45", cfg_source)
        self.assertIn("source_return_gate_reached = (", env_source)
        self.assertIn(
            "expert_receiver_later_clearance_dump_m = 0.45", cfg_source
        )
        self.assertIn("receiver_clearance_dump_m = torch.where(", env_source)
        self.assertIn("later_cycle_dump_ready = (", env_source)
        self.assertIn("expert_later_dump_boom_rad = 0.30", cfg_source)
        self.assertIn("dump_boom_target = torch.where(", env_source)
        self.assertIn("expert_later_separation_bucket_rad = 1.28", cfg_source)
        self.assertIn("separation_bucket_target = torch.where(", env_source)
        self.assertIn("receiver_dump_aligned = (", env_source)
        self.assertIn("expert_depleted_lift_bucket_rad = -0.45", cfg_source)
        self.assertIn("expert_depleted_preload_tolerance_rad = 0.08", cfg_source)
        self.assertIn("expert_secure_retreat_speed = 0.0", cfg_source)
        self.assertIn("expert_depleted_lift_retreat_speed = 0.0", cfg_source)
        self.assertIn("restart_scoop", env_source)
        self.assertIn("lift_restart", env_source)
        self.assertIn("lift_recheck_timeout", env_source)
        self.assertIn("& lifted", env_source)
        self.assertIn(
            'actuators["wheel_drive"].joint_effort_limit = 40000.0',
            granular_scene_source,
        )
        self.assertIn(
            'actuators["wheel_drive"].damping = 16000.0',
            granular_scene_source,
        )
        self.assertIn("static_friction=0.72", granular_scene_source)
        self.assertIn("dynamic_friction=0.55", granular_scene_source)
        self.assertIn("static_friction=0.40", granular_scene_source)
        self.assertIn("dynamic_friction=0.30", granular_scene_source)
        self.assertIn(
            'actuators["bucket"].joint_velocity_limit = 0.40',
            granular_scene_source,
        )
        self.assertIn("cycle_energy_j", env_source)
        self.assertIn("cycle_delivery_hold_steps", env_source)
        self.assertIn("completion_diagnostics", runner_source)
        self.assertIn("completed_cycles", env_source)
        self.assertIn("lost_load_during_lift", env_source)
        self.assertIn("realign_receiver", env_source)
        self.assertIn("return_straightening", env_source)
        self.assertIn("expert_return_straighten_s = 1.50", cfg_source)
        self.assertIn("expert_return_steering_limit_rad = 0.28", cfg_source)
        self.assertIn("receiver_unstick_start_step", env_source)
        self.assertIn("unstick_reverse", env_source)
        self.assertIn("three-point turn", env_source)
        self.assertIn("-receiver_steering", env_source)
        self.assertIn("expert_receiver_unstick_reverse_s = 1.60", cfg_source)
        self.assertIn("expert_receiver_unstick_total_s = 4.00", cfg_source)
        self.assertIn(
            "expert_action_delta_limits = (0.16, 0.060, 0.024, 0.024)",
            cfg_source,
        )
        self.assertIn("wheel_differential_gain = 0.35", cfg_source)
        self.assertIn("def _pre_physics_step", env_source)
        self.assertIn("_left_wheel_columns", env_source)
        self.assertIn("_right_wheel_columns", env_source)
        self.assertIn("expert_receiver_entry_waypoint_xy = (5.50, -3.40)", cfg_source)
        self.assertIn("expert_receiver_steering_limit_rad = 0.48", cfg_source)
        self.assertIn("use_receiver_entry", env_source)
        self.assertIn("cycle_dump_retries", env_source)
        self.assertIn("cycle_carried_in_particles", env_source)
        self.assertIn("def _compute_wheel_material_state", env_source)
        self.assertIn("wheel_material_contact_violation", env_source)
        self.assertIn("terminate_on_wheel_material_contact = True", cfg_source)
        self.assertIn(
            "self._credited_delivery[env_id] |= self._in_hopper[env_id]",
            env_source,
        )
        self.assertIn("redump", env_source)
        self.assertIn("expert_dump_retry_limit = 2", cfg_source)
        self.assertIn("expert_dump_shake_s = 4.0", cfg_source)
        self.assertIn("expert_dump_shake_bucket_rad = 0.35", cfg_source)
        self.assertIn("expert_dump_action_delta_limit = 0.050", cfg_source)
        self.assertIn("bucket_scoop_velocity_limit_rad_s = 0.40", cfg_source)
        self.assertIn("bucket_dump_velocity_limit_rad_s = 1.20", cfg_source)
        self.assertIn("delivery_shortfall", env_source)
        self.assertIn("active_residual_count > 0", env_source)
        self.assertIn("minimum_dump_executed", env_source)
        self.assertIn("shaking_payload = dump_or_settle", env_source)
        self.assertIn("delta_limits[:, 3]", env_source)
        self.assertIn("bucket_target_range = (-1.04, 1.30)", cfg_source)
        self.assertIn("bucket_extension_start_rad = 0.70", cfg_source)
        self.assertIn("bucket_extended_upper_rad = 1.30", cfg_source)
        self.assertIn("expert_dump_bucket_rad = 1.28", cfg_source)
        self.assertIn("minimum_success_cubes = 3", cfg_source)
        self.assertIn("expert_capture_trigger_cubes = 8", cfg_source)
        self.assertIn(
            "expert_capture_trigger_local_x_range = (0.35, 1.55)", cfg_source
        )
        self.assertIn("bucket_local_x_range = (0.20, 2.15)", cfg_source)
        self.assertIn("bucket_local_abs_y_max = 1.25", cfg_source)
        self.assertIn("bucket_local_z_range = (-0.30, 0.62)", cfg_source)
        self.assertIn("expert_capture_trigger_cubes = 4", cfg_source)
        self.assertIn("capture_trigger_ready", env_source)
        self.assertIn("def _capture_trigger_mask", env_source)
        self.assertIn("capture_trigger_count", env_source)
        self.assertIn("_cycle_contract_value", env_source)
        self.assertIn("later_cycle_pose_timeout", env_source)
        self.assertIn("extension_start_action", env_source)
        self.assertIn("extended_target", env_source)
        self.assertIn("bucket_tilt_upper:=1.30", granular_build_source)
        self.assertIn("expert_receiver_release_clearance_m", env_source)
        self.assertIn("expert_receiver_separation_speed = -0.65", cfg_source)
        self.assertIn("expert_receiver_separation_boom_rad = 0.42", cfg_source)
        self.assertIn("expert_receiver_separation_bucket_rad = 0.35", cfg_source)
        self.assertIn("expert_receiver_separation_speed", env_source)
        self.assertIn("expert_receiver_completion_clearance_m", env_source)
        self.assertIn("expert_receiver_completion_clearance_m = 2.45", cfg_source)
        self.assertIn("& (~self._contained)", env_source)
        self.assertIn("& (~self._delivered)", env_source)
        self.assertIn("root_x >= self.cfg.expert_source_alignment_gate_x", env_source)
        self.assertIn("gpu_used_mib > 18000", launcher_source)
        self.assertIn(
            'PINNED_GRANULAR_ASSET_DIGEST="70b8127a81525f74"',
            launcher_source,
        )
        self.assertIn("mem_available_kib < 8388608", launcher_source)
        self.assertIn("max_steps=3600", launcher_source)
        self.assertIn('[[ "$PROFILE" == "160" ]] && max_steps=14400', launcher_source)
        self.assertIn("--particle-count", launcher_source)
        self.assertIn("contained_bucket_local_bounds", runner_source)
        self.assertIn("capture_trigger_particles", runner_source)
        self.assertIn("near_bucket_local_bounds", runner_source)
        self.assertIn("bucket_lip_height:=0.02", build_source)
        self.assertNotIn("bucket_toe_lip_height", build_source)
        self.assertIn("bucket_toe_lip_height:=0.06", granular_build_source)


class BucketRetentionCanaryContractTest(unittest.TestCase):
    def test_canary_is_fixed_headless_and_checks_the_full_curl(self) -> None:
        scene_source = (
            TASK_ROOT / "wheel_loader_granular_multicycle_scene_cfg.py"
        ).read_text(encoding="utf-8")
        runner_source = (
            PROJECT_ROOT / "isaaclab" / "scripts" / "run_bucket_retention_canary.py"
        ).read_text(encoding="utf-8")
        launcher_source = (
            PROJECT_ROOT / "isaaclab" / "run_bucket_retention_canary.sh"
        ).read_text(encoding="utf-8")

        self.assertIn("GranularBucketRetentionSceneCfg", scene_source)
        self.assertIn(
            "BUCKET_RETENTION_LOADER_CFG.spawn.articulation_props.fix_root_link = True",
            scene_source,
        )
        self.assertIn("GRANULAR_PARTICLE_POSITIONS[:12]", scene_source)
        self.assertIn("PARTICLE_COUNT = 12", runner_source)
        self.assertIn("END_BUCKET_RAD = -0.82", runner_source)
        self.assertIn('default=840', runner_source)
        self.assertIn("minimum_supported >= args.minimum_retained", runner_source)
        self.assertIn("always_supported_count >= args.minimum_retained", runner_source)
        self.assertIn("abs(measured_bucket - END_BUCKET_RAD) <= 0.03", runner_source)
        self.assertIn('parser.set_defaults(headless=True', runner_source)
        self.assertIn('enable_cameras=False', runner_source)
        step_source = runner_source.split("    def step(", 1)[1].split(
            "    # Let the commanded articulation settle", 1
        )[0]
        self.assertNotIn("write_root_pose_to_sim_index", step_source)
        self.assertIn("gpu_free_mib < 14000", launcher_source)
        self.assertIn("gpu_used_mib > 18000", launcher_source)
        self.assertIn("mem_available_kib < 8388608", launcher_source)


class GranularStabilityBatchContractTest(unittest.TestCase):
    def test_batch_runs_guarded_single_cycle_episodes_serially(self) -> None:
        source = (
            PROJECT_ROOT / "isaaclab" / "run_granular_stability_batch.sh"
        ).read_text(encoding="utf-8")

        self.assertIn("GRANULAR_STABILITY_SEEDS:-42 43 44", source)
        self.assertIn('for seed in "${SEEDS[@]}"', source)
        self.assertIn("GRANULAR_CANARY_PROFILE=80", source)
        self.assertIn("run_granular_multicycle_canary.sh", source)
        self.assertIn("--target-cycles 1", source)
        self.assertIn("launch_status == 86", source)
        self.assertIn("serial_isolated_processes", source)
        self.assertIn("wheel_loader_granular_stability_batch_v1", source)
        self.assertIn("success_rate", source)
        self.assertIn("maximum_peak_total_gpu_mib", source)
        self.assertIn("wheel_material_contact_violation", source)


class GranularProgressAnalysisTest(unittest.TestCase):
    @staticmethod
    def _sample_report() -> dict:
        phase_names = {
            1: "approach_source",
            2: "penetrate_and_curl",
            3: "seal_and_capture_check",
            4: "reverse_retry",
            5: "retry_approach",
            6: "retry_curl",
            7: "lift_and_load_recheck",
            8: "reverse_clear",
        }
        cycle_phases = (
            ((0.0, 1), (2.0, 2), (3.0, 3), (4.0, 7), (5.0, 8)),
            (
                (6.0, 1),
                (7.0, 2),
                (8.0, 3),
                (9.0, 4),
                (10.0, 5),
                (11.0, 6),
                (12.0, 7),
                (14.0, 8),
            ),
        )
        trace = []
        for cycle, phases in enumerate(cycle_phases):
            for index, (time_s, phase) in enumerate(phases):
                trace.append(
                    {
                        "step": int(time_s * 30) + 1,
                        "time_s": time_s,
                        "cycle": cycle,
                        "phase": phase,
                        "phase_name": phase_names[phase],
                        "command_action": [
                            0.1 * (index + 1),
                            -0.05 * cycle,
                            0.2,
                            -0.3,
                        ],
                        "contained_particles": index,
                        "capture_core_particles": max(0, index - 1),
                    }
                )
        return {
            "status": "passed",
            "success": True,
            "completed_cycles": 2,
            "action_dim": 4,
            "phase_trace": trace,
            "task_id": "test-task",
            "profile": "test-profile",
            "seed": 42,
            "granular_asset_digest": "test-digest",
            "headless": True,
            "cameras_enabled": False,
            "training_started": False,
            "cycles": {
                "cycle_loaded_particles": [6, 4],
                "cycle_delivered_particles": [6, 4],
                "cycle_spilled_particles": [0, 1],
                "cycle_duration_s": [5.0, 9.0],
                "cycle_pile_height_start_m": [1.10, 0.80],
                "cycle_pile_height_end_m": [0.80, 0.70],
                "cycle_source_particles_start": [160, 145],
                "cycle_source_particles_end": [145, 130],
                "cycle_action_abs_integral": [
                    [1.0, 2.0, 3.0, 4.0],
                    [2.0, 3.0, 4.0, 5.0],
                ],
                "cycle_action_variation": [
                    [0.1, 0.2, 0.3, 0.4],
                    [0.2, 0.3, 0.4, 0.5],
                ],
            },
        }

    def test_extracts_progress_conditioned_scoop_windows(self) -> None:
        analysis = progress_analysis.analyze_report(
            self._sample_report(),
            source_report="synthetic.json",
            source_sha256="a" * 64,
        )
        self.assertEqual(analysis["status"], "passed")
        self.assertEqual(
            [cycle["capture_attempts"] for cycle in analysis["cycles"]],
            [1, 2],
        )
        self.assertEqual(
            [cycle["reverse_retry_entries"] for cycle in analysis["cycles"]],
            [0, 1],
        )
        self.assertAlmostEqual(
            analysis["cycles"][1]["coarse_phase_durations_s"]["Retry"],
            2.0,
        )
        self.assertAlmostEqual(
            analysis["comparison"][
                "source_interaction_duration_ratio_cycle2_over_cycle1"
            ],
            1.6,
        )

    def test_renders_nonempty_action_and_summary_figures(self) -> None:
        report = self._sample_report()
        analysis = progress_analysis.analyze_report(
            report,
            source_report="synthetic.json",
            source_sha256="b" * 64,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            action_path = Path(temp_dir) / "action.png"
            summary_path = Path(temp_dir) / "summary.png"
            progress_analysis.render_action_trace(report, analysis, action_path)
            progress_analysis.render_progress_summary(analysis, summary_path)
            self.assertGreater(action_path.stat().st_size, 10_000)
            self.assertGreater(summary_path.stat().st_size, 10_000)


class GranularTwoCycleFeasibilityContractTest(unittest.TestCase):
    def test_profile_is_single_seed_ready_without_weakening_formal_contract(self) -> None:
        cfg_source = (
            TASK_ROOT / "wheel_loader_granular_multicycle_env_cfg.py"
        ).read_text(encoding="utf-8")
        env_source = (
            TASK_ROOT / "wheel_loader_granular_multicycle_env.py"
        ).read_text(encoding="utf-8")
        runner_source = (
            PROJECT_ROOT / "isaaclab" / "scripts" / "run_granular_multicycle_task.py"
        ).read_text(encoding="utf-8")

        asset_source = (TASK_ROOT / "granular_asset_paths.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("WheelLoaderGranularFeasibility160EnvCfg", cfg_source)
        self.assertIn("episode_length_s = 390.0", cfg_source)
        self.assertIn("target_cycles = 2", cfg_source)
        self.assertIn("expert_cycle_reset_s = 40.0", cfg_source)
        self.assertIn("expert_source_alignment_gate_x = -1.50", cfg_source)
        self.assertIn("expert_source_lane_steering_enabled = True", cfg_source)
        self.assertIn("expert_hold_captured_preload = True", cfg_source)
        self.assertIn("expert_second_capture_staged = True", cfg_source)
        generic_preload_command = env_source.index(
            "boom = torch.where(\n            depleted_preload"
        )
        staged_capture_command = env_source.index(
            "staged_second_capture = ("
        )
        self.assertLess(generic_preload_command, staged_capture_command)
        self.assertIn("cycle_minimum_success_cubes = (6, 4)", cfg_source)
        self.assertIn("cycle_minimum_delivered_cubes = (5, 2)", cfg_source)
        self.assertIn("cycle_maximum_residual_particles = (4, 2)", cfg_source)
        self.assertIn("cycle_minimum_success_cubes = (8, 4, 4)", cfg_source)
        self.assertIn("supported_cycle_slots = (1, 2, 3)", env_source)
        self.assertIn("not in self.supported_cycle_slots", env_source)
        self.assertIn("choices=(1, 2, 3)", runner_source)
        self.assertIn("feasibility160_two_cycle", runner_source)
        self.assertIn("The 80-particle profile supports one canary cycle", runner_source)
        self.assertIn("GRANULAR_ASSET_DIGEST_OVERRIDE", asset_source)
        self.assertIn('"granular_asset_digest": asset_root().name', runner_source)


if __name__ == "__main__":
    unittest.main()
