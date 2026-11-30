"""CPU gates for granular actor inputs, actuator ranges and recording semantics."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.granular_contract import (LOCAL_DATASET_SCHEMA, LOCAL_RECORDING_SCOPE,
    build_dataset_contract, validate_dataset_contract)


def resign(value):
    value.pop("sha256", None)
    value["sha256"] = canonical_json_sha256(value)


class GranularDataContractTest(unittest.TestCase):
    def setUp(self):
        observation = {
            "actor_state_dim": 23, "privileged_qa_dim": 996,
            "physical_action_ranges": [[-1.05, 1.05], [-0.48, 0.48], [-0.17, 0.45], [-1.04, 1.30]],
        }
        resign(observation)
        self.contract = build_dataset_contract("test_granular_rgb", observation, "a" * 64, "b" * 64)

    def test_valid_contract(self):
        self.assertEqual(validate_dataset_contract(self.contract), self.contract["sha256"])

    def test_checkpoint_recording_has_its_own_explicit_scope(self):
        local = build_dataset_contract("local_skill_task", self.contract["observation_contract"],
                                        "a" * 64, "b" * 64, recording_scope=LOCAL_RECORDING_SCOPE)
        self.assertEqual(local["schema"], LOCAL_DATASET_SCHEMA)
        self.assertEqual(validate_dataset_contract(local), local["sha256"])
        local["recording_scope"] = "initial_reset_through_four_productive_trips"
        resign(local)
        with self.assertRaises(ValueError):
            validate_dataset_contract(local)

    def test_privileged_actor_input_is_rejected_even_with_valid_hash(self):
        self.contract["training_inputs"].append("sim.privileged_state")
        resign(self.contract)
        with self.assertRaises(ValueError):
            validate_dataset_contract(self.contract)

    def test_old_hopper_bucket_range_is_rejected(self):
        observation = self.contract["observation_contract"]
        observation["physical_action_ranges"][-1] = [-0.45, 0.75]
        resign(observation)
        self.contract["observation_contract_sha256"] = observation["sha256"]
        resign(self.contract)
        with self.assertRaises(ValueError):
            validate_dataset_contract(self.contract)

    def test_camera_rate_cannot_change_the_expert_control_clock(self):
        self.contract["control_steps_per_sample"] = 2
        resign(self.contract)
        with self.assertRaises(ValueError):
            validate_dataset_contract(self.contract)

    def test_four_trip_boundary_cannot_be_relabelled_as_full_inventory_success(self):
        self.contract["whole_pile_success_requires_stable_particles"] = 4
        resign(self.contract)
        with self.assertRaises(ValueError):
            validate_dataset_contract(self.contract)


if __name__ == "__main__":
    unittest.main()
