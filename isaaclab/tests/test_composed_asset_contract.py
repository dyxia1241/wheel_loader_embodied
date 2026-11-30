"""Different referenced colliders cannot share a dataset identity via one wrapper."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lerobot_bridge.asset_contract import build_asset_identity
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.granular_contract import build_dataset_contract, validate_dataset_contract


class ComposedAssetContractTest(unittest.TestCase):
    def identity(self, directory, base_digest):
        return build_asset_identity(Path(directory) / "robot.usda", {
            str(Path(directory) / "robot.usda"): "a" * 64,
            str(Path(directory) / "payloads/base.usda"): base_digest})

    def observation(self):
        value = {"actor_state_dim": 23, "privileged_qa_dim": 996,
            "physical_action_ranges": [[-1.05, 1.05], [-.48, .48], [-.17, .45], [-1.04, 1.30]]}
        value["sha256"] = canonical_json_sha256(value)
        return value

    def test_same_wrapper_different_collision_layers_change_the_dataset_contract(self):
        first = self.identity("/tmp/asset_old", "b" * 64)
        second = self.identity("/tmp/asset_new", "c" * 64)
        contracts = [build_dataset_contract("task", self.observation(), "a" * 64, "a" * 64,
            composed_assets={"robot": identity, "payload": first}) for identity in (first, second)]
        self.assertNotEqual(contracts[0]["sha256"], contracts[1]["sha256"])
        for contract in contracts:
            validate_dataset_contract(contract)

    def test_relocating_an_identical_asset_does_not_change_its_content_identity(self):
        self.assertEqual(self.identity("/tmp/a", "b" * 64), self.identity("/tmp/b", "b" * 64))

    def test_inconsistent_root_digest_is_rejected_even_after_resigning_contract(self):
        identity = self.identity("/tmp/a", "b" * 64)
        contract = build_dataset_contract("task", self.observation(), "a" * 64, "a" * 64,
            composed_assets={"robot": identity, "payload": identity})
        contract["robot_usd_sha256"] = "d" * 64
        contract.pop("sha256")
        contract["sha256"] = canonical_json_sha256(contract)
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_dataset_contract(contract)

    def test_referenced_layers_cannot_escape_the_bound_package(self):
        with self.assertRaisesRegex(ValueError, "inside the asset package"):
            build_asset_identity(Path("/tmp/asset/robot.usda"), {"/tmp/elsewhere.usda": "a" * 64})


if __name__ == "__main__":
    unittest.main()
