"""CPU-only tests for the golden trajectory contract."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from closed_loop import (  # noqa: E402
    GOLDEN_DATASET_SCHEMA,
    RbfBcPolicy,
    canonical_json_sha256,
    sha256_file,
    validate_golden_dataset,
    validate_policy_artifacts,
)


TASK_ID = "Isaac-WheelLoader-Fixed-Scoop-Direct-v0"


def create_dataset(path: Path) -> None:
    contract = {"schema": "wheel_loader_task_contract_v1", "task_id": TASK_ID}
    contract["sha256"] = canonical_json_sha256(contract)
    length = 3
    observations = np.arange(length * 28, dtype=np.float32).reshape(length, 28) / 100.0
    next_observations = np.concatenate(
        (observations[1:], observations[-1:, :] + 0.01), axis=0
    )
    with h5py.File(path, "w") as dataset:
        dataset.attrs["format_version"] = 1
        data = dataset.create_group("data")
        data.attrs["total"] = length
        data.attrs["env_args"] = json.dumps(
            {
                "schema": GOLDEN_DATASET_SCHEMA,
                "env_name": TASK_ID,
                "observation_dim": 28,
                "action_dim": 2,
                "control_dt": 1.0 / 30.0,
                "cameras_enabled": False,
                "quaternion_convention": "wxyz",
                "task_contract": contract,
                "task_contract_sha256": contract["sha256"],
            }
        )
        episode = data.create_group("demo_0")
        episode.attrs["seed"] = 42
        episode.attrs["num_samples"] = length
        episode.attrs["success"] = True
        episode.attrs["termination_reason"] = "success"

        def add(name: str, value: np.ndarray) -> None:
            parent = episode
            parts = name.split("/")
            for part in parts[:-1]:
                parent = parent.require_group(part)
            parent.create_dataset(parts[-1], data=value)

        add("obs/policy", observations)
        add("next_obs/policy", next_observations)
        add("actions", np.zeros((length, 2), dtype=np.float32))
        add("rewards", np.zeros(length, dtype=np.float32))
        add("terminated", np.asarray((0, 0, 1), dtype=np.float32))
        add("truncated", np.zeros(length, dtype=np.float32))
        add("time", np.arange(length, dtype=np.float32) / 30.0)
        add("states/joint_pos", np.zeros((length, 7), dtype=np.float32))
        add("states/joint_vel", np.zeros((length, 7), dtype=np.float32))
        add("states/bucket_pos", np.zeros((length, 3), dtype=np.float32))
        quaternions = np.zeros((length, 4), dtype=np.float32)
        quaternions[:, 0] = 1.0
        add("states/bucket_quat_wxyz", quaternions)
        add("states/object_pos", np.zeros((length, 2, 3), dtype=np.float32))
        add("states/object_vel", np.zeros((length, 2, 3), dtype=np.float32))
        add("task/success", np.asarray((0, 0, 1), dtype=np.float32))
        add("task/state_valid", np.ones(length, dtype=np.float32))
        add("task/out_of_bounds", np.zeros(length, dtype=np.float32))
        add("task/contained_fraction", np.asarray((0.0, 0.5, 1.0), dtype=np.float32))
        add("task/mean_object_height", np.asarray((0.7, 0.8, 1.0), dtype=np.float32))
        add("task/peak_mean_object_height", np.asarray((0.7, 0.8, 1.0), dtype=np.float32))


class GoldenDatasetValidationTest(unittest.TestCase):
    def test_valid_dataset_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "golden.hdf5"
            create_dataset(path)
            report = validate_golden_dataset(
                path, expected_task_id=TASK_ID, expected_seeds=[42]
            )
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["episodes"], 1)
            self.assertEqual(report["total_steps"], 3)

    def test_time_alignment_corruption_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "golden.hdf5"
            create_dataset(path)
            with h5py.File(path, "r+") as dataset:
                dataset["data/demo_0/next_obs/policy"][0, 0] += 1.0
            with self.assertRaisesRegex(ValueError, "not time-aligned"):
                validate_golden_dataset(path, expected_task_id=TASK_ID)

    def test_task_contract_corruption_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "golden.hdf5"
            create_dataset(path)
            with h5py.File(path, "r+") as dataset:
                env_args = json.loads(dataset["data"].attrs["env_args"])
                env_args["task_contract"]["task_id"] = "tampered"
                dataset["data"].attrs["env_args"] = json.dumps(env_args)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_golden_dataset(path, expected_task_id=TASK_ID)

    def test_policy_is_bound_to_golden_task_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset_path = root / "golden.hdf5"
            model_path = root / "policy.npz"
            create_dataset(dataset_path)
            RbfBcPolicy(
                weights=np.zeros((4, 2), dtype=np.float32),
                observation_mean=np.zeros(1, dtype=np.float32),
                observation_std=np.ones(1, dtype=np.float32),
                rbf_centers=np.asarray((0.0, 1.0), dtype=np.float32),
                rbf_sigma=0.1,
            ).save(model_path)
            with h5py.File(dataset_path, "r") as dataset:
                env_args = json.loads(dataset["data"].attrs["env_args"])
            manifest = {
                "schema": "wheel_loader_policy_manifest_v2",
                "model_type": "test",
                "task_id": TASK_ID,
                "observation_dim": 1,
                "action_dim": 2,
                "control_dt": 0.1,
                "dataset_sha256": sha256_file(dataset_path),
                "model_sha256": sha256_file(model_path),
                "task_contract_sha256": env_args["task_contract_sha256"],
                "safe_action": [0.0, 0.0],
                "max_action_delta": 0.1,
                "inference_timeout_ms": 10.0,
            }
            result = validate_policy_artifacts(
                manifest, model_path, dataset_path=dataset_path
            )
            self.assertTrue(result["task_contract_verified"])
            manifest["task_contract_sha256"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "task contract SHA-256"):
                validate_policy_artifacts(manifest, model_path, dataset_path=dataset_path)


if __name__ == "__main__":
    unittest.main()
