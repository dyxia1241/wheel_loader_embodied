"""CPU-only tests for mobile asset identity and evaluation aggregation."""

from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab" / "scripts"))

from summarize_mobile_scoop_task import summarize_reports  # noqa: E402

asset_paths_spec = importlib.util.spec_from_file_location(
    "mobile_asset_paths",
    PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "mobile_asset_paths.py",
)
assert asset_paths_spec is not None and asset_paths_spec.loader is not None
mobile_asset_paths = importlib.util.module_from_spec(asset_paths_spec)
asset_paths_spec.loader.exec_module(mobile_asset_paths)

vision_contract_spec = importlib.util.spec_from_file_location(
    "vision_contract",
    PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "vision_contract.py",
)
assert vision_contract_spec is not None and vision_contract_spec.loader is not None
vision_contract = importlib.util.module_from_spec(vision_contract_spec)
vision_contract_spec.loader.exec_module(vision_contract)

gravity_layout_spec = importlib.util.spec_from_file_location(
    "gravity_feed_layout",
    PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "gravity_feed_layout.py",
)
assert gravity_layout_spec is not None and gravity_layout_spec.loader is not None
gravity_feed_layout = importlib.util.module_from_spec(gravity_layout_spec)
gravity_layout_spec.loader.exec_module(gravity_feed_layout)

dump_layout_spec = importlib.util.spec_from_file_location(
    "dump_zone_layout",
    PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "dump_zone_layout.py",
)
assert dump_layout_spec is not None and dump_layout_spec.loader is not None
dump_zone_layout = importlib.util.module_from_spec(dump_layout_spec)
dump_layout_spec.loader.exec_module(dump_zone_layout)

hopper_layout_spec = importlib.util.spec_from_file_location(
    "hopper_layout",
    PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "hopper_layout.py",
)
assert hopper_layout_spec is not None and hopper_layout_spec.loader is not None
hopper_layout = importlib.util.module_from_spec(hopper_layout_spec)
hopper_layout_spec.loader.exec_module(hopper_layout)

gravity_camera_spec = importlib.util.spec_from_file_location(
    "gravity_feed_vision_contract",
    PROJECT_ROOT
    / "isaaclab"
    / "wheel_loader_task"
    / "gravity_feed_vision_contract.py",
)
assert gravity_camera_spec is not None and gravity_camera_spec.loader is not None
gravity_feed_vision_contract = importlib.util.module_from_spec(gravity_camera_spec)
gravity_camera_spec.loader.exec_module(gravity_feed_vision_contract)


class MobileAssetPathsTest(unittest.TestCase):
    def test_v4_mobile_bucket_keeps_validated_lip_geometry(self) -> None:
        build_script = (
            PROJECT_ROOT / "isaaclab" / "scripts" / "build_mobile_urdf.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("bucket_lip_height:=0.02", build_script)
        self.assertNotIn("bucket_toe_lip_height", build_script)

    def test_content_hash_changes_with_source_and_paths_are_canonical(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            robot = root / "wheel_loader_mobile.urdf"
            payload = root / "payload_cube_rounded_collision.urdf"
            generated = root / "generated"
            robot.write_text("<robot name='loader'/>", encoding="utf-8")
            payload.write_text("<robot name='payload'/>", encoding="utf-8")
            with (
                patch.object(mobile_asset_paths, "ROBOT_URDF", robot),
                patch.object(mobile_asset_paths, "PAYLOAD_URDF", payload),
                patch.object(mobile_asset_paths, "GENERATED_ROOT", generated),
            ):
                first_digest = mobile_asset_paths.asset_digest()
                self.assertEqual(len(first_digest), 16)
                self.assertIn(first_digest, str(mobile_asset_paths.loader_usd_path()))
                self.assertIn(first_digest, str(mobile_asset_paths.payload_usd_path()))
                with self.assertRaises(FileNotFoundError):
                    mobile_asset_paths.require_preconverted_assets()

                loader_usd = mobile_asset_paths.loader_usd_path()
                payload_usd = mobile_asset_paths.payload_usd_path()
                loader_usd.parent.mkdir(parents=True)
                payload_usd.parent.mkdir(parents=True)
                loader_usd.write_text("#usda", encoding="utf-8")
                payload_usd.write_text("#usda", encoding="utf-8")
                self.assertEqual(
                    mobile_asset_paths.require_preconverted_assets(),
                    (loader_usd, payload_usd),
                )

                payload.write_text("<robot name='payload-v2'/>", encoding="utf-8")
                self.assertNotEqual(first_digest, mobile_asset_paths.asset_digest())


class MobileVisionContractTest(unittest.TestCase):
    def test_policy_camera_contract_is_bounded_and_hashed(self) -> None:
        contract = vision_contract.build_policy_camera_contract(control_hz=30.0)
        digest = vision_contract.validate_policy_camera_contract(contract)
        self.assertEqual(digest, contract["sha256"])
        self.assertEqual(contract["observation"]["rgb_shape_nhwc"], [240, 320, 3])
        self.assertEqual(contract["timing"]["camera_hz"], 15.0)
        self.assertEqual(
            contract["resource_profile"],
            {
                "headless_default": True,
                "num_envs": 1,
                "camera_count": 1,
                "depth_enabled": False,
                "segmentation_enabled": False,
            },
        )

    def test_policy_camera_contract_rejects_mutation(self) -> None:
        contract = vision_contract.build_policy_camera_contract(control_hz=30.0)
        contract["timing"]["camera_hz"] = 30.0
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            vision_contract.validate_policy_camera_contract(contract)


class GravityFeedLayoutTest(unittest.TestCase):
    def test_ramp_descends_into_contiguous_pickup_pocket(self) -> None:
        gravity_feed_layout.validate_layout()
        ramp_front_x = (
            gravity_feed_layout.FEED_RAMP_CENTER[0]
            - 0.5 * gravity_feed_layout.FEED_RAMP_SIZE[0]
        )
        ramp_rear_x = (
            gravity_feed_layout.FEED_RAMP_CENTER[0]
            + 0.5 * gravity_feed_layout.FEED_RAMP_SIZE[0]
        )
        floor_rear_x = (
            gravity_feed_layout.PICKUP_FLOOR_CENTER[0]
            + 0.5 * gravity_feed_layout.PICKUP_FLOOR_SIZE[0]
        )
        self.assertAlmostEqual(ramp_front_x, floor_rear_x, places=2)
        self.assertGreater(
            gravity_feed_layout.ramp_top_z(ramp_rear_x)
            - gravity_feed_layout.ramp_top_z(ramp_front_x),
            0.50,
        )

    def test_payload_grid_is_bounded_and_versioned(self) -> None:
        positions = gravity_feed_layout.GRAVITY_FEED_CUBE_POSITIONS
        self.assertEqual(len(positions), gravity_feed_layout.CUBE_COUNT)
        self.assertEqual(len(set(positions)), len(positions))
        self.assertTrue(
            all(
                gravity_feed_layout.FEED_ZONE_X_RANGE[0]
                <= position[0]
                <= gravity_feed_layout.FEED_ZONE_X_RANGE[1]
                and abs(position[1]) <= gravity_feed_layout.CHANNEL_ABS_Y_MAX
                for position in positions
            )
        )


class DumpZoneLayoutTest(unittest.TestCase):
    def test_destination_is_visible_bounded_and_separate_from_source(self) -> None:
        dump_zone_layout.validate_dump_zone()
        pad_min_x = (
            dump_zone_layout.DUMP_PAD_CENTER[0]
            - 0.5 * dump_zone_layout.DUMP_PAD_SIZE[0]
        )
        pad_max_x = (
            dump_zone_layout.DUMP_PAD_CENTER[0]
            + 0.5 * dump_zone_layout.DUMP_PAD_SIZE[0]
        )
        self.assertAlmostEqual(pad_min_x, dump_zone_layout.DUMP_ZONE_X_RANGE[0])
        self.assertAlmostEqual(pad_max_x, dump_zone_layout.DUMP_ZONE_X_RANGE[1])
        self.assertLess(
            dump_zone_layout.DUMP_ZONE_X_RANGE[1],
            gravity_feed_layout.PICKUP_ZONE_X_RANGE[0],
        )


class HopperLayoutTest(unittest.TestCase):
    def test_hopper_is_collocated_with_its_interior_and_separated_from_feeder(self) -> None:
        hopper_layout.validate_hopper_layout()
        self.assertLess(
            hopper_layout.HOPPER_OUTER_Y_RANGE[1],
            -gravity_feed_layout.CHANNEL_ABS_Y_MAX - 5.0,
        )
        self.assertLess(
            hopper_layout.HOPPER_OUTER_X_RANGE[0],
            hopper_layout.HOPPER_CENTER_XY[0],
        )
        self.assertGreater(
            hopper_layout.HOPPER_OUTER_X_RANGE[1],
            hopper_layout.HOPPER_CENTER_XY[0],
        )
        self.assertAlmostEqual(
            hopper_layout.HOPPER_STOP_LINE_Y
            - hopper_layout.HOPPER_OUTER_Y_RANGE[1],
            hopper_layout.HOPPER_MARKER_LENGTH_Y,
        )

    def test_geometry_canary_translation_preserves_relative_geometry(self) -> None:
        shifted = hopper_layout.hopper_layout_with_offset((0.30, -0.25))
        self.assertEqual(shifted["center_xy"], (8.10, -12.25))
        self.assertAlmostEqual(
            shifted["outer_x_range"][1] - shifted["outer_x_range"][0],
            hopper_layout.HOPPER_OUTER_X_RANGE[1]
            - hopper_layout.HOPPER_OUTER_X_RANGE[0],
        )
        self.assertAlmostEqual(
            shifted["interior_y_range"][0],
            hopper_layout.HOPPER_INTERIOR_Y_RANGE[0] - 0.25,
        )
        with self.assertRaisesRegex(ValueError, "outside"):
            hopper_layout.hopper_layout_with_offset((0.31, 0.0))


class GravityFeedVisionContractTest(unittest.TestCase):
    def test_v2_camera_is_single_rgb_stream_and_hashed(self) -> None:
        contract = gravity_feed_vision_contract.build_gravity_feed_camera_contract(
            control_hz=30.0
        )
        digest = gravity_feed_vision_contract.validate_gravity_feed_camera_contract(
            contract
        )
        self.assertEqual(digest, contract["sha256"])
        self.assertEqual(contract["observation"]["rgb_shape_nhwc"], [240, 320, 3])
        self.assertEqual(contract["observation"]["state_shape"], [19])
        self.assertEqual(
            contract["observation"]["state_semantics"],
            "proprioception_without_previous_action",
        )
        self.assertEqual(
            contract["resource_profile"],
            {
                "headless_default": True,
                "num_envs": 1,
                "camera_count": 1,
                "depth_enabled": False,
                "segmentation_enabled": False,
            },
        )


def seed_report(seed: int, success: bool = True) -> dict:
    return {
        "schema": "wheel_loader_mobile_scoop_task_eval_v1",
        "status": "passed" if success else "failed",
        "task_id": "Isaac-WheelLoader-Mobile-Scoop-Direct-v0",
        "policy": "state_feedback_expert_v1",
        "headless": True,
        "cameras_enabled": False,
        "device": "cuda:0",
        "num_envs": 1,
        "seeds": [seed],
        "reset_seed_method": "python_numpy_torch_before_reset",
        "episodes": 1,
        "successes": int(success),
        "success_rate": float(success),
        "observation_dim": 155,
        "action_dim": 3,
        "control_dt": 1.0 / 30.0,
        "asset_digest": "a" * 16,
        "loader_usd": "/generated/loader.usda",
        "payload_usd": "/generated/payload.usda",
        "wall_seconds": 1.0,
        "peak_process_rss_gib": 2.0,
        "episode_results": [{"seed": seed, "success": success}],
    }


class MobileSummaryTest(unittest.TestCase):
    def test_passed_reports_are_aggregated_in_order(self) -> None:
        reports = [seed_report(42), seed_report(43), seed_report(44)]
        paths = [Path(f"seed_{seed}.json") for seed in (42, 43, 44)]
        result = summarize_reports(reports, paths)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["seeds"], [42, 43, 44])
        self.assertEqual(result["successes"], 3)
        self.assertEqual(result["wall_seconds"], 3.0)

    def test_mismatch_and_duplicate_seed_are_rejected(self) -> None:
        mismatch = seed_report(43)
        mismatch["action_dim"] = 4
        with self.assertRaisesRegex(ValueError, "action_dim"):
            summarize_reports(
                [seed_report(42), mismatch],
                [Path("seed_42.json"), Path("seed_43.json")],
            )

        duplicate = copy.deepcopy(seed_report(42))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_reports(
                [seed_report(42), duplicate],
                [Path("first.json"), Path("second.json")],
            )


if __name__ == "__main__":
    unittest.main()
