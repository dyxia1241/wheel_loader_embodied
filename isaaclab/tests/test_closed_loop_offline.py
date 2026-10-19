"""CPU-only tests for closed-loop artifact and policy safety contracts."""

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
    RbfBcPolicy,
    SafePolicyAdapter,
    build_deployment_preflight,
    build_release_candidate,
    build_training_plan,
    evaluate_deployment_report,
    sha256_file,
    validate_policy_artifacts,
)


class ConstantPolicy:
    action_dim = 2

    def __init__(self, action: tuple[float, float], fail: bool = False) -> None:
        self.action = np.asarray(action, dtype=np.float32)
        self.fail = fail

    def act(self, observations: np.ndarray) -> np.ndarray:
        if self.fail:
            raise RuntimeError("synthetic inference failure")
        return np.repeat(self.action[None, :], len(observations), axis=0)


class WrongShapePolicy:
    action_dim = 2

    def act(self, observations: np.ndarray) -> np.ndarray:
        return np.zeros((len(observations), 3), dtype=np.float32)


class SafePolicyAdapterTest(unittest.TestCase):
    def test_rate_limit_and_fallback(self) -> None:
        policy = ConstantPolicy((1.0, -1.0))
        runtime = SafePolicyAdapter(
            policy=policy,
            safe_action=np.zeros(2, dtype=np.float32),
            max_action_delta=0.1,
            inference_timeout_ms=100.0,
        )
        runtime.reset()
        action = runtime.act(np.zeros((1, 28), dtype=np.float32))
        np.testing.assert_allclose(action, [[0.1, -0.1]], atol=1.0e-7)
        self.assertEqual(runtime.diagnostics()["rate_limited_values"], 2)

        policy.fail = True
        fallback = runtime.act(np.zeros((1, 28), dtype=np.float32))
        np.testing.assert_allclose(fallback, action, atol=1.0e-7)
        self.assertEqual(runtime.diagnostics()["fallback_count"], 1)

    def test_invalid_inputs_and_outputs_are_classified(self) -> None:
        runtime = SafePolicyAdapter(
            policy=WrongShapePolicy(),
            safe_action=np.zeros(2, dtype=np.float32),
            max_action_delta=0.1,
            inference_timeout_ms=100.0,
        )
        output = runtime.act(np.zeros((2, 28), dtype=np.float32))
        np.testing.assert_allclose(output, np.zeros((2, 2), dtype=np.float32))
        self.assertEqual(runtime.diagnostics()["invalid_shape_count"], 2)

        output = runtime.act(np.full((2, 28), np.nan, dtype=np.float32))
        np.testing.assert_allclose(output, np.zeros((2, 2), dtype=np.float32))
        diagnostics = runtime.diagnostics()
        self.assertEqual(diagnostics["nonfinite_observation_count"], 2)
        self.assertEqual(diagnostics["fallback_count"], 4)
        self.assertEqual(diagnostics["samples"], 4)

    def test_manifest_safe_action_fallback(self) -> None:
        policy = ConstantPolicy((1.0, -1.0))
        runtime = SafePolicyAdapter(
            policy=policy,
            safe_action=np.zeros(2, dtype=np.float32),
            max_action_delta=0.5,
            inference_timeout_ms=100.0,
            failure_action="manifest_safe_action",
        )
        first = runtime.act(np.zeros((1, 28), dtype=np.float32))
        np.testing.assert_allclose(first, [[0.5, -0.5]], atol=1.0e-7)
        policy.fail = True
        fallback = runtime.act(np.zeros((1, 28), dtype=np.float32))
        np.testing.assert_allclose(fallback, [[0.0, 0.0]], atol=1.0e-7)


class ArtifactIntegrityTest(unittest.TestCase):
    def test_hash_binding_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "policy.npz"
            dataset_path = root / "dataset.hdf5"
            dataset_path.write_bytes(b"small-test-dataset")
            policy = RbfBcPolicy(
                weights=np.zeros((4, 2), dtype=np.float32),
                observation_mean=np.zeros(1, dtype=np.float32),
                observation_std=np.ones(1, dtype=np.float32),
                rbf_centers=np.asarray((0.0, 1.0), dtype=np.float32),
                rbf_sigma=0.1,
            )
            policy.save(model_path)
            manifest = {
                "schema": "wheel_loader_policy_manifest_v2",
                "model_type": "test",
                "task_id": "test-task",
                "observation_dim": 1,
                "action_dim": 2,
                "control_dt": 0.1,
                "dataset_sha256": sha256_file(dataset_path),
                "model_sha256": sha256_file(model_path),
                "safe_action": [0.0, 0.0],
                "max_action_delta": 0.1,
                "inference_timeout_ms": 10.0,
            }
            result = validate_policy_artifacts(
                manifest,
                model_path,
                dataset_path=dataset_path,
                expected_task_id="test-task",
                expected_observation_dim=1,
                expected_action_dim=2,
                expected_control_dt=0.1,
            )
            self.assertTrue(result["model_verified"])
            self.assertTrue(result["dataset_verified"])

            model_path.write_bytes(model_path.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "Model SHA-256"):
                validate_policy_artifacts(manifest, model_path, dataset_path=dataset_path)


def training_config() -> dict:
    return {
        "schema": "wheel_loader_training_config_v1",
        "run_name": "test",
        "task_id": "test-task",
        "dataset_schema": "wheel_loader_dataset_v1",
        "model": {
            "family": "rbf_ridge_bc_smoke",
            "observation_keys": ["obs/policy"],
            "action_key": "actions",
            "parameters": {"ridge": 0.0001, "rbf_centers": 8},
        },
        "split": {"seed": 7, "validation_fraction": 0.34, "test_fraction": 0.0},
        "limits": {
            "max_episodes": 10,
            "max_samples": 1000,
            "max_dataset_bytes": 1000000,
            "max_epochs": 10,
        },
        "runtime": {
            "device": "cpu",
            "precision": "float32",
            "num_workers": 1,
            "max_gpu_memory_mib": 1024,
            "min_free_memory_gib": 1,
        },
        "execution": {"require_explicit_execute": True},
    }


def deployment_config() -> dict:
    return {
        "schema": "wheel_loader_deployment_config_v1",
        "task_id": "test-task",
        "observation_dim": 1,
        "action_dim": 2,
        "control_dt": 0.1,
        "runtime": {
            "device": "cpu",
            "headless": True,
            "cameras_enabled": False,
            "num_envs": 1,
        },
        "safety": {
            "max_action_delta": 0.1,
            "inference_timeout_ms": 10.0,
            "max_fallback_rate": 0.0,
            "failure_action": "hold_last",
        },
        "resources": {
            "minimum_free_gpu_mib": 1,
            "maximum_total_gpu_mib": 1024,
            "minimum_free_system_memory_gib": 1,
        },
    }


def evaluation_config() -> dict:
    return {
        "schema": "wheel_loader_evaluation_config_v1",
        "task_id": "test-task",
        "locked_seeds": [11, 12, 13],
        "require_exact_seed_set": True,
        "gates": {
            "min_episodes": 3,
            "min_success_rate": 1.0,
            "max_fallback_rate": 0.0,
            "max_latency_p95_ms": 10.0,
            "max_action_delta_l2": 0.2,
            "min_mean_contained_fraction": 0.9,
            "min_mean_peak_object_height": 0.9,
            "max_invalid_state_terminations": 0,
            "max_out_of_bounds_terminations": 0,
            "max_timeout_terminations": 0,
        },
    }


def deployment_report() -> dict:
    return {
        "task_id": "test-task",
        "policy_type": "test",
        "integrity": {
            "model_verified": True,
            "dataset_verified": True,
            "model_sha256": "a" * 64,
            "dataset_sha256": "b" * 64,
        },
        "runtime": {"calls": 3, "samples": 3, "fallback_count": 0, "latency_p95_ms": 1.0},
        "episode_results": [
            {
                "seed": seed,
                "success": True,
                "steps": 10,
                "termination_reason": "success",
                "return": 1.0,
                "peak_mean_object_height": 1.0,
                "contained_fraction": 1.0,
                "max_action_delta_l2": 0.1,
            }
            for seed in (11, 12, 13)
        ],
    }


class TrainingPlanTest(unittest.TestCase):
    def test_plan_is_deterministic_and_never_trains(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "dataset.hdf5"
            with h5py.File(dataset_path, "w") as dataset:
                dataset.attrs["format_version"] = 1
                data = dataset.create_group("data")
                data.attrs["env_args"] = json.dumps(
                    {
                        "schema": "wheel_loader_dataset_v1",
                        "env_name": "test-task",
                        "observation_dim": 1,
                        "action_dim": 2,
                    }
                )
                for index in range(3):
                    episode = data.create_group(f"demo_{index}")
                    episode.attrs["seed"] = 100 + index
                    episode.attrs["num_samples"] = 10 + index
                    episode.attrs["success"] = True

            first = build_training_plan(training_config(), dataset_path)
            second = build_training_plan(training_config(), dataset_path)
            self.assertEqual(first, second)
            self.assertFalse(first["execution_enabled"])
            self.assertEqual(first["optimizer_steps_executed"], 0)
            train = set(first["splits"]["train"]["episodes"])
            validation = set(first["splits"]["validation"]["episodes"])
            self.assertTrue(train)
            self.assertTrue(validation)
            self.assertFalse(train & validation)

            unsafe = training_config()
            unsafe["execution"]["require_explicit_execute"] = False
            with self.assertRaisesRegex(ValueError, "require_explicit_execute"):
                build_training_plan(unsafe, dataset_path)


class DeploymentAndEvaluationTest(unittest.TestCase):
    def test_preflight_evaluation_and_candidate_registration(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "policy.npz"
            dataset_path = root / "dataset.hdf5"
            dataset_path.write_bytes(b"dataset")
            RbfBcPolicy(
                weights=np.zeros((4, 2), dtype=np.float32),
                observation_mean=np.zeros(1, dtype=np.float32),
                observation_std=np.ones(1, dtype=np.float32),
                rbf_centers=np.asarray((0.0, 1.0), dtype=np.float32),
                rbf_sigma=0.1,
            ).save(model_path)
            manifest = {
                "schema": "wheel_loader_policy_manifest_v2",
                "model_type": "test",
                "task_id": "test-task",
                "observation_dim": 1,
                "action_dim": 2,
                "control_dt": 0.1,
                "dataset_sha256": sha256_file(dataset_path),
                "model_sha256": sha256_file(model_path),
                "safe_action": [0.0, 0.0],
                "max_action_delta": 0.1,
                "inference_timeout_ms": 10.0,
            }
            preflight = build_deployment_preflight(
                deployment_config(), manifest, model_path, dataset_path
            )
            self.assertEqual(preflight["status"], "ready")
            self.assertFalse(preflight["simulator_started"])

            evaluation = evaluate_deployment_report(evaluation_config(), deployment_report())
            evaluation["policy"]["model_sha256"] = manifest["model_sha256"]
            evaluation["policy"]["dataset_sha256"] = manifest["dataset_sha256"]
            self.assertEqual(evaluation["status"], "passed")
            self.assertEqual(evaluation["failed_gates"], [])
            candidate = build_release_candidate(manifest, preflight, evaluation)
            self.assertEqual(candidate["status"], "candidate")
            self.assertFalse(candidate["deployed"])

    def test_failed_metrics_do_not_pass_or_register(self) -> None:
        report = deployment_report()
        report["episode_results"][0]["success"] = False
        report["episode_results"][0]["termination_reason"] = "timeout"
        evaluation = evaluate_deployment_report(evaluation_config(), report)
        self.assertEqual(evaluation["status"], "failed")
        self.assertIn("minimum_success_rate", evaluation["failed_gates"])

        with self.assertRaisesRegex(ValueError, "did not pass"):
            build_release_candidate(
                {"task_id": "test-task"},
                {"status": "ready", "task_id": "test-task"},
                evaluation,
            )

    def test_locked_seed_mismatch_is_rejected(self) -> None:
        report = deployment_report()
        report["episode_results"][0]["seed"] = 99
        with self.assertRaisesRegex(ValueError, "locked seed"):
            evaluate_deployment_report(evaluation_config(), report)


if __name__ == "__main__":
    unittest.main()
