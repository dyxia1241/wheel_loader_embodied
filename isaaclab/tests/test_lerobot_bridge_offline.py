"""CPU-only tests for the LeRobot contract and neutral staging gate."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    PILOT_V1_RANGES,
    STAGING_SCHEMA,
    build_episode_randomization,
    build_dataset_contract,
    extract_deployable_state,
    load_staged_episode,
    sha256_file,
    sha256_tree,
    validate_dataset_contract,
    validate_episode_randomization,
    validate_episode_video_index,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402
from lerobot_bridge.staging import ARRAY_SPECS  # noqa: E402


def camera_contract() -> dict:
    value = {"schema": "test_camera"}
    value["sha256"] = canonical_json_sha256(value)
    return value


def dataset_contract() -> dict:
    return build_dataset_contract(
        task_id="test-task",
        task_contract_sha256="b" * 64,
        camera_contract=camera_contract(),
        robot_usd_sha256="c" * 64,
        payload_usd_sha256="d" * 64,
    )


def create_staging(root: Path) -> None:
    samples = 3
    frames = root / "frames"
    frames.mkdir(parents=True)
    for index in range(samples):
        image = np.full((240, 320, 3), 40 + index, dtype=np.uint8)
        Image.fromarray(image, mode="RGB").save(frames / f"frame_{index:06d}.png")
    arrays = {}
    for key, (dtype, trailing) in ARRAY_SPECS.items():
        arrays[key] = np.zeros((samples, *trailing), dtype=dtype)
    arrays["sim_timestamp_s"] = np.arange(samples, dtype=np.float32) / 15.0
    arrays["camera_frame"] = np.arange(10, 10 + samples, dtype=np.int64)
    arrays["action_repeat"] = np.asarray((2, 2, 1), dtype=np.int64)
    arrays["done"][-1] = True
    arrays["success"][-1] = True
    arrays_path = root / "episode.npz"
    np.savez_compressed(arrays_path, **arrays)
    tree_digest, count, size = sha256_tree(frames)
    task_contract = {"schema": "test_task"}
    task_contract["sha256"] = canonical_json_sha256(task_contract)
    contract = build_dataset_contract(
        task_id="test-task",
        task_contract_sha256=task_contract["sha256"],
        camera_contract=camera_contract(),
        robot_usd_sha256="c" * 64,
        payload_usd_sha256="d" * 64,
    )
    manifest = {
        "schema": STAGING_SCHEMA,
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
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class LeRobotContractTest(unittest.TestCase):
    def test_actor_projection_excludes_privileged_truth(self) -> None:
        state = np.arange(155, dtype=np.float32)
        projected = extract_deployable_state(state)
        np.testing.assert_array_equal(projected, np.arange(3, 25, dtype=np.float32))
        contract = dataset_contract()
        validate_dataset_contract(contract)
        self.assertEqual(contract["features"]["observation.state"]["shape"], [22])
        self.assertEqual(contract["privileged_features"], ["sim.privileged_state"])
        self.assertNotIn("sim.privileged_state", contract["training_inputs"])

    def test_contract_hash_rejects_semantic_mutation(self) -> None:
        contract = dataset_contract()
        contract["fps"] = 30
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate_dataset_contract(contract)
        contract["sha256"] = canonical_json_sha256(
            {key: value for key, value in contract.items() if key != "sha256"}
        )
        with self.assertRaisesRegex(ValueError, "sampling rate"):
            validate_dataset_contract(contract)


class StagingValidationTest(unittest.TestCase):
    def test_complete_staging_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            create_staging(root)
            manifest, arrays = load_staged_episode(root)
            self.assertEqual(manifest["samples"], 3)
            self.assertEqual(arrays["observation_state"].shape, (3, 22))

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
            manifest["artifacts"]["episode_npz"]["sha256"] = sha256_file(arrays_path)
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                load_staged_episode(root)


class EpisodeRandomizationTest(unittest.TestCase):
    def test_round_trip_and_reproducible_digest(self) -> None:
        parameters = {
            name: 0.5 * (minimum + maximum)
            for name, (minimum, maximum) in PILOT_V1_RANGES.items()
        }
        first = build_episode_randomization(
            episode_index=2,
            seed=1002,
            split="train",
            parameters=parameters,
        )
        second = build_episode_randomization(
            episode_index=2,
            seed=1002,
            split="train",
            parameters=parameters,
        )
        self.assertEqual(validate_episode_randomization(first), first["sha256"])
        self.assertEqual(first, second)

    def test_out_of_range_parameter_is_rejected(self) -> None:
        parameters = {
            name: 0.5 * (minimum + maximum)
            for name, (minimum, maximum) in PILOT_V1_RANGES.items()
        }
        parameters["pile_offset_x_m"] = 0.1001
        with self.assertRaisesRegex(ValueError, "outside"):
            build_episode_randomization(
                episode_index=0,
                seed=1000,
                split="train",
                parameters=parameters,
            )


class LeRobotVideoIndexTest(unittest.TestCase):
    def test_multiple_episodes_can_share_one_video_shard(self) -> None:
        counts = [124, 123, 120]
        records = []
        offset = 0
        for episode_index, count in enumerate(counts):
            records.append(
                {
                    "episode_index": episode_index,
                    "length": count,
                    "dataset_from_index": offset,
                    "dataset_to_index": offset + count,
                    "videos/camera/chunk_index": 0,
                    "videos/camera/file_index": 0,
                    "videos/camera/from_timestamp": offset / 15,
                    "videos/camera/to_timestamp": (offset + count) / 15,
                }
            )
            offset += count
        self.assertEqual(
            validate_episode_video_index(
                records, counts, fps=15, video_key="camera"
            ),
            {(0, 0): sum(counts)},
        )

    def test_video_segment_gap_is_rejected(self) -> None:
        records = [
            {
                "episode_index": 0,
                "length": 2,
                "dataset_from_index": 0,
                "dataset_to_index": 2,
                "videos/camera/chunk_index": 0,
                "videos/camera/file_index": 0,
                "videos/camera/from_timestamp": 0.1,
                "videos/camera/to_timestamp": 2 / 15,
            }
        ]
        with self.assertRaisesRegex(ValueError, "start timestamp"):
            validate_episode_video_index(records, [2], fps=15, video_key="camera")


if __name__ == "__main__":
    unittest.main()
