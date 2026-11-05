"""CPU-only tests for the V4.1 hopper LeRobot contract and staging gate."""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_ACTION_NAMES,
    HOPPER_CANARY_EPISODES,
    HOPPER_CANARY_PLAN_SCHEMA,
    HOPPER_CANARY_V1_RANGES,
    HOPPER_DEPLOYABLE_STATE_NAMES,
    HOPPER_FORMAL_EPISODES,
    HOPPER_FORMAL_PLAN_SCHEMA,
    HOPPER_FORMAL_SPLIT_COUNTS,
    HOPPER_FORMAL_V3_RANGES,
    HOPPER_GEOMETRY_CANARY_EPISODES,
    HOPPER_GEOMETRY_CANARY_PLAN_SCHEMA,
    HOPPER_GEOMETRY_CANARY_V1_RANGES,
    HOPPER_GEOMETRY_COLLECTION_V1_RANGES,
    HOPPER_GEOMETRY_FORMAL_PLAN_SCHEMA,
    HOPPER_GEOMETRY_VISUAL_EPISODES,
    HOPPER_GEOMETRY_VISUAL_PLAN_SCHEMA,
    HOPPER_STAGING_SCHEMA,
    HOPPER_RECOVERY_STAGING_SCHEMA,
    HopperSafetyShieldConfig,
    apply_hopper_safety_shield,
    apply_hopper_episode_randomization,
    build_hopper_episode_randomization,
    build_hopper_dataset_contract,
    build_hopper_recovery_dataset_contract,
    extract_hopper_deployable_state,
    feature_statistics,
    hopper_canary_profile_contract,
    hopper_formal_profile_contract,
    hopper_geometry_canary_profile_contract,
    hopper_geometry_collection_profile_contract,
    hopper_geometry_formal_profile_contract,
    is_hopper_formal_plan,
    hopper_plan_staging_dirname,
    hopper_profile_contract,
    load_hopper_collection_plan,
    load_hopper_canary_plan,
    load_hopper_formal_plan,
    load_hopper_geometry_canary_plan,
    load_hopper_geometry_visual_plan,
    load_hopper_geometry_formal_plan,
    load_hopper_staged_episode,
    split_episode_indices,
    sha256_file,
    sha256_tree,
    validate_hopper_dataset_contract,
    validate_hopper_episode_randomization,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402
from lerobot_bridge.act_ipc import receive_message, send_message  # noqa: E402
from lerobot_bridge.hopper_staging import (  # noqa: E402
    HOPPER_ARRAY_SPECS,
    HOPPER_RECOVERY_ARRAY_SPECS,
)
from act_pilot import validate_act_pilot_config  # noqa: E402
from act_formal_pilot import (  # noqa: E402
    train_only_stats,
    validate_config as validate_formal_act_config,
)


def camera_contract() -> dict:
    value = {
        "schema": "wheel_loader_hopper_policy_camera_v4_1",
        "observation": {
            "state_shape": [23],
            "rgb_shape_nhwc": [240, 320, 3],
        },
    }
    value["sha256"] = canonical_json_sha256(value)
    return value


def dataset_contract(task_contract_sha256: str = "b" * 64) -> dict:
    return build_hopper_dataset_contract(
        task_id="test-hopper-task",
        task_contract_sha256=task_contract_sha256,
        camera_contract=camera_contract(),
        robot_usd_sha256="c" * 64,
        payload_usd_sha256="d" * 64,
    )


def create_staging(
    root: Path,
    episode_spec: dict | None = None,
    *,
    recovery: bool = False,
) -> None:
    samples = 3
    frames = root / "frames"
    frames.mkdir(parents=True)
    for index in range(samples):
        image = np.full((240, 320, 3), 70 + index, dtype=np.uint8)
        Image.fromarray(image, mode="RGB").save(frames / f"frame_{index:06d}.png")

    array_specs = HOPPER_RECOVERY_ARRAY_SPECS if recovery else HOPPER_ARRAY_SPECS
    arrays = {
        key: np.zeros((samples, *trailing_shape), dtype=dtype)
        for key, (dtype, trailing_shape) in array_specs.items()
    }
    arrays["sim_timestamp_s"] = np.arange(samples, dtype=np.float32) / 15.0
    arrays["camera_frame"] = np.arange(10, 10 + samples, dtype=np.int64)
    arrays["action_repeat"] = np.asarray((2, 2, 1), dtype=np.int64)
    arrays["hopper_clearance"][:] = np.float32(0.75)
    arrays["delivered_count"][-1] = 2
    arrays["done"][-1] = True
    arrays["success"][-1] = True
    if recovery:
        arrays["control_source"][:] = np.asarray((1, 3, 3), dtype=np.int64)
        arrays["teacher_intervention"][:] = np.asarray(
            (False, True, True), dtype=np.bool_
        )
        arrays["shield_wheel_scale"][:] = np.float32(1.0)
    arrays_path = root / "episode.npz"
    np.savez_compressed(arrays_path, **arrays)

    task_contract = {"schema": "test_hopper_task"}
    if episode_spec is not None:
        task_contract["randomization_profile"] = hopper_profile_contract(
            episode_spec["profile"]
        )
    task_contract["sha256"] = canonical_json_sha256(task_contract)
    contract = (
        build_hopper_recovery_dataset_contract(
            task_id="test-hopper-task",
            task_contract_sha256=task_contract["sha256"],
            camera_contract=camera_contract(),
            robot_usd_sha256="c" * 64,
            payload_usd_sha256="d" * 64,
        )
        if recovery
        else dataset_contract(task_contract["sha256"])
    )
    tree_digest, count, size = sha256_tree(frames)
    manifest = {
        "schema": HOPPER_RECOVERY_STAGING_SCHEMA if recovery else HOPPER_STAGING_SCHEMA,
        "status": "complete",
        "samples": samples,
        "control_steps": 5,
        "dataset_contract": contract,
        "dataset_contract_sha256": contract["sha256"],
        "task_contract": task_contract,
        "task_contract_sha256": task_contract["sha256"],
        "artifacts": {
            "episode_npz": {"sha256": sha256_file(arrays_path)},
            "frames": {"sha256": tree_digest, "count": count, "bytes": size},
        },
    }
    if recovery:
        manifest["takeover_sample"] = 1
    if episode_spec is not None:
        manifest["seed"] = episode_spec["seed"]
        manifest["episode_randomization"] = episode_spec
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class HopperLeRobotContractTest(unittest.TestCase):
    def test_act_ipc_round_trip(self) -> None:
        sender, receiver = socket.socketpair()
        try:
            payload = {
                "command": "act",
                "state": np.arange(23, dtype=np.float32),
                "rgb": np.zeros((4, 4, 3), dtype=np.uint8),
            }
            send_message(sender, payload)
            observed = receive_message(receiver)
            self.assertEqual(observed["command"], "act")
            np.testing.assert_array_equal(observed["state"], payload["state"])
            np.testing.assert_array_equal(observed["rgb"], payload["rgb"])
        finally:
            sender.close()
            receiver.close()

    def test_actor_projection_and_model_inputs(self) -> None:
        state = np.arange(156, dtype=np.float32)
        projected = extract_hopper_deployable_state(state)
        np.testing.assert_array_equal(projected, np.arange(3, 26, dtype=np.float32))

        contract = dataset_contract()
        validate_hopper_dataset_contract(contract)
        self.assertEqual(len(HOPPER_DEPLOYABLE_STATE_NAMES), 23)
        self.assertEqual(len(HOPPER_ACTION_NAMES), 4)
        self.assertEqual(contract["features"]["observation.state"]["shape"], [23])
        self.assertEqual(contract["features"]["action"]["shape"], [4])
        self.assertNotIn("sim.privileged_state", contract["training_inputs"])

    def test_act_pilot_config_is_bounded_and_zero_training(self) -> None:
        path = PROJECT_ROOT / "isaaclab/configs/act/hopper_act_pilot_v1.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        validate_act_pilot_config(config)
        self.assertEqual(config["dataset"]["train_episodes"], [0, 2])
        self.assertEqual(config["dataset"]["holdout_episodes"], [1, 3, 4])
        self.assertEqual(config["execution"]["optimizer_steps"], 0)

        unsafe = json.loads(json.dumps(config))
        unsafe["resources"]["isaac_concurrency_allowed"] = True
        with self.assertRaisesRegex(ValueError, "resource"):
            validate_act_pilot_config(unsafe)

    def test_act_runner_is_disabled_without_execute(self) -> None:
        source = (
            PROJECT_ROOT / "isaaclab/scripts/lerobot/run_hopper_act_pilot.py"
        ).read_text(encoding="utf-8")
        self.assertIn("if not args.execute:", source)
        self.assertIn('"ACT_PILOT_TRAINING_DISABLED "', source)
        self.assertIn("torch.cuda.set_per_process_memory_fraction(0.65, 0)", source)

    def test_formal_act_config_is_split_and_resource_bounded(self) -> None:
        path = PROJECT_ROOT / "isaaclab/configs/act/hopper_act_geometry_formal_v1.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        validate_formal_act_config(config)
        self.assertEqual(len(config["dataset"]["train_episodes"]), 24)
        self.assertEqual(len(config["dataset"]["validation_episodes"]), 3)
        self.assertEqual(len(config["dataset"]["test_episodes"]), 3)
        self.assertLessEqual(config["resources"]["maximum_total_gpu_mib"], 18432)
        unsafe = json.loads(json.dumps(config))
        unsafe["dataset"]["train_episodes"].append(8)
        with self.assertRaises(ValueError):
            validate_formal_act_config(unsafe)

    def test_formal_act_v2_binds_settle_crop_to_deployment_warmup(self) -> None:
        path = PROJECT_ROOT / "isaaclab/configs/act/hopper_act_geometry_formal_v2.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        validate_formal_act_config(config)
        self.assertEqual(config["dataset"]["policy_start_frame"], 48)
        self.assertEqual(config["deployment"]["warmup_control_steps"], 96)
        unsafe = json.loads(json.dumps(config))
        unsafe["deployment"]["warmup_control_steps"] = 95
        with self.assertRaisesRegex(ValueError, "warm-up"):
            validate_formal_act_config(unsafe)

    def test_formal_act_stats_exclude_full_dataset_metadata(self) -> None:
        normalization = {
            "status": "passed",
            "split": {"train_frames": 7},
            "normalization": {
                "observation.images.policy_camera": {
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                },
                "observation.state": {
                    "shape": [23],
                    "count": 7,
                    "mean": [0.0] * 23,
                    "std": [1.0] * 23,
                    "min": [-1.0] * 23,
                    "max": [1.0] * 23,
                },
                "action": {
                    "shape": [4],
                    "count": 7,
                    "mean": [0.0] * 4,
                    "std": [1.0] * 4,
                    "min": [-1.0] * 4,
                    "max": [1.0] * 4,
                },
            },
            "leakage_audit": {
                "full_dataset_meta_stats_ignored": True,
                "validation_frames_used": 0,
                "test_frames_used": 0,
                "passed": True,
            },
            "training_started": False,
        }
        stats = train_only_stats(normalization)
        self.assertEqual(
            set(stats),
            {"observation.images.policy_camera", "observation.state", "action"},
        )
        self.assertEqual(stats["observation.state"]["count"], [7])
        self.assertEqual(
            stats["observation.images.policy_camera"]["mean"],
            [[[0.485]], [[0.456]], [[0.406]]],
        )

    def test_hopper_safety_shield_soft_brakes_only_approaching_motion(self) -> None:
        config = HopperSafetyShieldConfig()
        common = {
            "root_xy": np.asarray([0.0, 0.0], dtype=np.float32),
            "forward_xy": np.asarray([1.0, 0.0], dtype=np.float32),
            "linear_velocity_xy": np.asarray([0.2, 0.0], dtype=np.float32),
            "hopper_center_xy": np.asarray([10.0, 0.0], dtype=np.float32),
            "config": config,
        }
        action = np.asarray([0.8, 0.2, -0.4, 0.6], dtype=np.float32)
        far = apply_hopper_safety_shield(action, clearance_m=2.0, **common)
        self.assertFalse(far.active)
        np.testing.assert_array_equal(far.action, action)

        middle = apply_hopper_safety_shield(action, clearance_m=1.125, **common)
        self.assertTrue(middle.modified)
        self.assertAlmostEqual(middle.wheel_scale, 0.5)
        self.assertAlmostEqual(float(middle.action[0]), 0.4)
        np.testing.assert_array_equal(middle.action[1:], action[1:])

        stopped = apply_hopper_safety_shield(action, clearance_m=0.70, **common)
        self.assertEqual(stopped.reason, "stop")
        self.assertEqual(float(stopped.action[0]), 0.0)

        retreat_action = action.copy()
        retreat_action[0] = -0.8
        retreat = apply_hopper_safety_shield(
            retreat_action, clearance_m=0.70, **common
        )
        self.assertEqual(retreat.reason, "retreat")
        np.testing.assert_array_equal(retreat.action, retreat_action)

    def test_hopper_safety_shield_rejects_unsafe_clearance_order(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            HopperSafetyShieldConfig(
                soft_clearance_m=0.70,
                stop_clearance_m=0.30,
                physical_clearance_m=0.30,
            ).validate()

    def test_train_only_normalization_helpers(self) -> None:
        specs = [
            {"episode_index": 0, "split": "train"},
            {"episode_index": 1, "split": "validation"},
            {"episode_index": 2, "split": "test"},
        ]
        self.assertEqual(
            split_episode_indices(specs),
            {"train": [0], "validation": [1], "test": [2]},
        )
        statistics = feature_statistics(
            np.asarray([[1.0, 2.0], [3.0, 2.0]], dtype=np.float32),
            ["moving", "constant"],
        )
        self.assertEqual(statistics["count"], 2)
        self.assertEqual(statistics["mean"], [2.0, 2.0])
        self.assertEqual(statistics["zero_std_indices"], [1])

    def test_contract_hash_rejects_semantic_mutation(self) -> None:
        contract = dataset_contract()
        contract["fps"] = 30
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate_hopper_dataset_contract(contract)
        contract["sha256"] = canonical_json_sha256(
            {key: value for key, value in contract.items() if key != "sha256"}
        )
        with self.assertRaisesRegex(ValueError, "timing contract"):
            validate_hopper_dataset_contract(contract)


class HopperStagingValidationTest(unittest.TestCase):
    def test_complete_staging_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            create_staging(root)
            manifest, arrays = load_hopper_staged_episode(root)
            self.assertEqual(manifest["samples"], 3)
            self.assertEqual(arrays["observation_state"].shape, (3, 23))
            self.assertEqual(arrays["action"].shape, (3, 4))

    def test_recovery_staging_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            create_staging(root, recovery=True)
            manifest, arrays = load_hopper_staged_episode(root)
            self.assertEqual(manifest["takeover_sample"], 1)
            np.testing.assert_array_equal(
                arrays["teacher_intervention"], (False, True, True)
            )
            self.assertEqual(
                manifest["dataset_contract"]["training_sample_filter"]["feature"],
                "sim.teacher_intervention",
            )

    def test_recovery_takeover_reversal_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            create_staging(root, recovery=True)
            arrays_path = root / "episode.npz"
            with np.load(arrays_path, allow_pickle=False) as archive:
                arrays = {key: np.asarray(archive[key]) for key in archive.files}
            arrays["teacher_intervention"][:] = (False, True, False)
            arrays["control_source"][:] = (1, 3, 1)
            np.savez_compressed(arrays_path, **arrays)
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            manifest["artifacts"]["episode_npz"]["sha256"] = sha256_file(
                arrays_path
            )
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "irreversible"):
                load_hopper_staged_episode(root)

    def test_formal_randomization_staging_round_trip(self) -> None:
        parameters = {
            name: 0.5 * (minimum + maximum)
            for name, (minimum, maximum) in HOPPER_FORMAL_V3_RANGES.items()
        }
        spec = build_hopper_episode_randomization(
            episode_index=0,
            seed=4200,
            parameters=parameters,
            profile="hopper_formal_v3",
            split="train",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            create_staging(root, spec)
            manifest, _ = load_hopper_staged_episode(root)
            self.assertEqual(manifest["episode_randomization"], spec)

    def test_duplicate_camera_frame_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            create_staging(root)
            arrays_path = root / "episode.npz"
            with np.load(arrays_path, allow_pickle=False) as archive:
                arrays = {key: np.asarray(archive[key]) for key in archive.files}
            arrays["camera_frame"][1] = arrays["camera_frame"][0]
            np.savez_compressed(arrays_path, **arrays)
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            manifest["artifacts"]["episode_npz"]["sha256"] = sha256_file(
                arrays_path
            )
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                load_hopper_staged_episode(root)


def midpoint_parameters() -> dict[str, float]:
    return {
        name: 0.5 * (minimum + maximum)
        for name, (minimum, maximum) in HOPPER_CANARY_V1_RANGES.items()
    }


class HopperRandomizationTest(unittest.TestCase):
    def test_spec_is_reproducible_and_applies_to_cfg(self) -> None:
        parameters = midpoint_parameters()
        spec = build_hopper_episode_randomization(
            episode_index=1,
            seed=143,
            parameters=parameters,
        )
        duplicate = build_hopper_episode_randomization(
            episode_index=1,
            seed=143,
            parameters=parameters,
        )
        self.assertEqual(spec, duplicate)
        self.assertEqual(validate_hopper_episode_randomization(spec), spec["sha256"])

        cfg = SimpleNamespace(
            pile_xy_jitter=(1.0, 1.0),
            scene=SimpleNamespace(
                dome_light=SimpleNamespace(spawn=SimpleNamespace(intensity=100.0)),
                key_light=SimpleNamespace(spawn=SimpleNamespace(intensity=200.0)),
            ),
        )
        apply_hopper_episode_randomization(cfg, spec)
        self.assertEqual(cfg.pile_xy_jitter, (0.0, 0.0))
        self.assertEqual(cfg.pile_xy_offset, (-0.02, 0.0))
        self.assertEqual(cfg.initial_boom_offset_rad, 0.0)
        self.assertEqual(cfg.initial_bucket_offset_rad, 0.0)
        self.assertEqual(cfg.scene.dome_light.spawn.intensity, 100.0)
        self.assertEqual(cfg.scene.key_light.spawn.intensity, 200.0)

    def test_out_of_range_parameter_is_rejected(self) -> None:
        parameters = midpoint_parameters()
        parameters["pile_offset_y_m"] = 0.026
        with self.assertRaisesRegex(ValueError, "outside"):
            build_hopper_episode_randomization(
                episode_index=0,
                seed=142,
                parameters=parameters,
            )

    def test_formal_profile_uses_visual_only_envelope(self) -> None:
        parameters = {
            name: 0.5 * (minimum + maximum)
            for name, (minimum, maximum) in HOPPER_FORMAL_V3_RANGES.items()
        }
        spec = build_hopper_episode_randomization(
            episode_index=0,
            seed=4200,
            parameters=parameters,
            profile="hopper_formal_v3",
            split="train",
        )
        self.assertEqual(validate_hopper_episode_randomization(spec), spec["sha256"])
        self.assertEqual(spec["profile"], "hopper_formal_v3")
        self.assertEqual(spec["split"], "train")
        self.assertEqual(parameters["pile_offset_x_m"], 0.0)
        with self.assertRaisesRegex(ValueError, "invalid for profile"):
            build_hopper_episode_randomization(
                episode_index=0,
                seed=4200,
                parameters=parameters,
                profile="hopper_formal_v3",
                split="canary",
            )

    def test_geometry_profile_translates_all_target_assets(self) -> None:
        def asset(x: float, y: float, z: float) -> SimpleNamespace:
            return SimpleNamespace(
                init_state=SimpleNamespace(pos=(x, y, z))
            )

        scene = SimpleNamespace(
            **{
                name: asset(float(index), -float(index), 0.1)
                for index, name in enumerate(
                    (
                        "hopper_floor",
                        "hopper_left_wall",
                        "hopper_right_wall",
                        "hopper_near_wall",
                        "hopper_far_wall",
                        "hopper_stop_line",
                        "hopper_left_marker",
                        "hopper_right_marker",
                    )
                )
            }
        )
        cfg = SimpleNamespace(
            pile_xy_jitter=(1.0, 1.0),
            hopper_center_xy=(7.8, -12.0),
            scene=scene,
        )
        spec = build_hopper_episode_randomization(
            episode_index=0,
            seed=242,
            parameters={"hopper_offset_x_m": 0.30, "hopper_offset_y_m": -0.25},
            profile="hopper_geometry_canary_v1",
            split="canary",
        )
        original_positions = {
            name: getattr(scene, name).init_state.pos for name in vars(scene)
        }
        apply_hopper_episode_randomization(cfg, spec)
        self.assertEqual(cfg.hopper_center_xy, (8.1, -12.25))
        self.assertEqual(cfg.pile_xy_jitter, (0.0, 0.0))
        for name, original in original_positions.items():
            shifted = getattr(scene, name).init_state.pos
            self.assertEqual(
                shifted,
                (original[0] + 0.30, original[1] - 0.25, original[2]),
            )

        invalid = dict(spec["parameters"])
        invalid["hopper_offset_x_m"] = 0.31
        with self.assertRaisesRegex(ValueError, "outside"):
            build_hopper_episode_randomization(
                episode_index=0,
                seed=242,
                parameters=invalid,
                profile="hopper_geometry_canary_v1",
                split="canary",
            )

    def test_three_episode_plan_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            episodes = []
            for index in range(HOPPER_CANARY_EPISODES):
                spec = build_hopper_episode_randomization(
                    episode_index=index,
                    seed=142 + index,
                    parameters=midpoint_parameters(),
                )
                filename = f"episode_{index:03d}.json"
                (root / filename).write_text(json.dumps(spec), encoding="utf-8")
                episodes.append(
                    {
                        "episode_index": index,
                        "seed": spec["seed"],
                        "split": "canary",
                        "probe": f"probe_{index}",
                        "spec_file": filename,
                        "sha256": spec["sha256"],
                    }
                )
            plan = {
                "schema": HOPPER_CANARY_PLAN_SCHEMA,
                "profile": hopper_canary_profile_contract(),
                "count": HOPPER_CANARY_EPISODES,
                "seed_start": 142,
                "split_counts": {"canary": HOPPER_CANARY_EPISODES},
                "episodes": episodes,
            }
            plan["sha256"] = canonical_json_sha256(plan)
            path = root / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            loaded, specs = load_hopper_canary_plan(path)
            self.assertEqual(loaded, plan)
            self.assertEqual([spec["seed"] for spec in specs], [142, 143, 144])

    def test_thirty_episode_formal_plan_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            episodes = []
            for index in range(HOPPER_FORMAL_EPISODES):
                if index in {8, 18, 28}:
                    split = "validation"
                elif index in {9, 19, 29}:
                    split = "test"
                else:
                    split = "train"
                parameters = {
                    name: minimum
                    + ((index + 0.5) / HOPPER_FORMAL_EPISODES)
                    * (maximum - minimum)
                    for name, (minimum, maximum) in HOPPER_FORMAL_V3_RANGES.items()
                }
                spec = build_hopper_episode_randomization(
                    episode_index=index,
                    seed=4200 + index,
                    parameters=parameters,
                    profile="hopper_formal_v3",
                    split=split,
                )
                filename = f"episode_{index:03d}.json"
                (root / filename).write_text(json.dumps(spec), encoding="utf-8")
                episodes.append(
                    {
                        "episode_index": index,
                        "seed": spec["seed"],
                        "split": split,
                        "stratum": "test",
                        "spec_file": filename,
                        "sha256": spec["sha256"],
                    }
                )
            plan = {
                "schema": HOPPER_FORMAL_PLAN_SCHEMA,
                "profile": hopper_formal_profile_contract(),
                "count": HOPPER_FORMAL_EPISODES,
                "seed_start": 4200,
                "split_counts": HOPPER_FORMAL_SPLIT_COUNTS,
                "episodes": episodes,
            }
            plan["sha256"] = canonical_json_sha256(plan)
            path = root / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            loaded, specs = load_hopper_formal_plan(path)
            generic, generic_specs = load_hopper_collection_plan(path)
            self.assertEqual(loaded, plan)
            self.assertEqual(generic, plan)
            self.assertEqual(specs, generic_specs)
            self.assertEqual(len(specs), HOPPER_FORMAL_EPISODES)

    def test_fifteen_episode_geometry_plan_round_trip(self) -> None:
        positions = (
            ("nominal", 0.0, 0.0),
            ("x_minus", -0.30, 0.0),
            ("x_plus", 0.30, 0.0),
            ("y_near", 0.0, 0.25),
            ("y_far", 0.0, -0.25),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            episodes = []
            index = 0
            for condition, offset_x, offset_y in positions:
                for replicate in range(3):
                    spec = build_hopper_episode_randomization(
                        episode_index=index,
                        seed=242 + index,
                        parameters={
                            "hopper_offset_x_m": offset_x,
                            "hopper_offset_y_m": offset_y,
                        },
                        profile="hopper_geometry_canary_v1",
                        split="canary",
                    )
                    filename = f"episode_{index:03d}.json"
                    (root / filename).write_text(json.dumps(spec), encoding="utf-8")
                    episodes.append(
                        {
                            "episode_index": index,
                            "seed": spec["seed"],
                            "split": "canary",
                            "condition": condition,
                            "replicate": replicate,
                            "spec_file": filename,
                            "sha256": spec["sha256"],
                        }
                    )
                    index += 1
            plan = {
                "schema": HOPPER_GEOMETRY_CANARY_PLAN_SCHEMA,
                "profile": hopper_geometry_canary_profile_contract(),
                "count": HOPPER_GEOMETRY_CANARY_EPISODES,
                "seed_start": 242,
                "split_counts": {"canary": HOPPER_GEOMETRY_CANARY_EPISODES},
                "episodes": episodes,
            }
            plan["sha256"] = canonical_json_sha256(plan)
            path = root / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            loaded, specs = load_hopper_geometry_canary_plan(path)
            generic, generic_specs = load_hopper_collection_plan(path)
            self.assertEqual(loaded, plan)
            self.assertEqual(generic, plan)
            self.assertEqual(specs, generic_specs)
            self.assertEqual(len(specs), HOPPER_GEOMETRY_CANARY_EPISODES)
            self.assertEqual(
                set(HOPPER_GEOMETRY_CANARY_V1_RANGES),
                {"hopper_offset_x_m", "hopper_offset_y_m"},
            )

    def test_five_episode_geometry_visual_plan_round_trip(self) -> None:
        positions = (
            ("nominal", 0.0, 0.0),
            ("x_minus", -0.30, 0.0),
            ("x_plus", 0.15, 0.0),
            ("y_near", 0.0, 0.25),
            ("y_far", 0.0, -0.25),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            episodes = []
            for index, (condition, offset_x, offset_y) in enumerate(positions):
                spec = build_hopper_episode_randomization(
                    episode_index=index,
                    seed=342 + index,
                    parameters={
                        "hopper_offset_x_m": offset_x,
                        "hopper_offset_y_m": offset_y,
                    },
                    profile="hopper_geometry_collection_v1",
                    split="canary",
                )
                filename = f"episode_{index:03d}.json"
                (root / filename).write_text(json.dumps(spec), encoding="utf-8")
                episodes.append(
                    {
                        "episode_index": index,
                        "seed": spec["seed"],
                        "split": "canary",
                        "condition": condition,
                        "spec_file": filename,
                        "sha256": spec["sha256"],
                    }
                )
            plan = {
                "schema": HOPPER_GEOMETRY_VISUAL_PLAN_SCHEMA,
                "profile": hopper_geometry_collection_profile_contract(),
                "count": HOPPER_GEOMETRY_VISUAL_EPISODES,
                "seed_start": 342,
                "split_counts": {"canary": HOPPER_GEOMETRY_VISUAL_EPISODES},
                "episodes": episodes,
            }
            plan["sha256"] = canonical_json_sha256(plan)
            path = root / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            loaded, specs = load_hopper_geometry_visual_plan(path)
            generic, generic_specs = load_hopper_collection_plan(path)
            self.assertEqual(loaded, plan)
            self.assertEqual(generic, plan)
            self.assertEqual(specs, generic_specs)
            self.assertEqual(len(specs), HOPPER_GEOMETRY_VISUAL_EPISODES)
            self.assertEqual(hopper_plan_staging_dirname(plan, 0), "probe_000")
            with self.assertRaisesRegex(ValueError, "outside"):
                hopper_plan_staging_dirname(plan, HOPPER_GEOMETRY_VISUAL_EPISODES)
            self.assertEqual(
                HOPPER_GEOMETRY_COLLECTION_V1_RANGES["hopper_offset_x_m"],
                (-0.30, 0.15),
            )

    def test_thirty_episode_geometry_formal_plan_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            episodes = []
            for index in range(HOPPER_FORMAL_EPISODES):
                if index in {8, 18, 28}:
                    split = "validation"
                elif index in {9, 19, 29}:
                    split = "test"
                else:
                    split = "train"
                spec = build_hopper_episode_randomization(
                    episode_index=index,
                    seed=5200 + index,
                    parameters={
                        "hopper_offset_x_m": -0.29 + 0.014 * index,
                        "hopper_offset_y_m": -0.24 + 0.016 * index,
                    },
                    profile="hopper_geometry_formal_v1",
                    split=split,
                )
                filename = f"episode_{index:03d}.json"
                (root / filename).write_text(json.dumps(spec), encoding="utf-8")
                episodes.append(
                    {
                        "episode_index": index,
                        "seed": spec["seed"],
                        "split": split,
                        "condition": "test",
                        "spec_file": filename,
                        "sha256": spec["sha256"],
                    }
                )
            plan = {
                "schema": HOPPER_GEOMETRY_FORMAL_PLAN_SCHEMA,
                "profile": hopper_geometry_formal_profile_contract(),
                "count": HOPPER_FORMAL_EPISODES,
                "seed_start": 5200,
                "split_counts": HOPPER_FORMAL_SPLIT_COUNTS,
                "episodes": episodes,
            }
            plan["sha256"] = canonical_json_sha256(plan)
            path = root / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            loaded, specs = load_hopper_geometry_formal_plan(path)
            generic, generic_specs = load_hopper_collection_plan(path)
            self.assertEqual(loaded, plan)
            self.assertEqual(generic, plan)
            self.assertEqual(specs, generic_specs)
            self.assertTrue(is_hopper_formal_plan(plan))
            self.assertEqual(len(specs), HOPPER_FORMAL_EPISODES)


if __name__ == "__main__":
    unittest.main()
