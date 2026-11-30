"""Reject incomplete/leaking training data and keep train/deploy transforms equal."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from granular_act import actor_inputs, denormalize_actions, normalize_actions, training_contract
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.granular_contract import IMAGE_KEY


def signed(contract):
    contract.pop("sha256", None)
    contract["sha256"] = canonical_json_sha256(contract)
    return contract


def fixture():
    windows = [{"parent_rollout_sha256": f"{index + 1:064x}", "initial_skill_state_group_sha256": f"{index + 20:064x}",
                "split": "train" if index < 6 else "validation" if index < 8 else "test",
                "learning_episode_index": index, "frames": 540, "start_frame": 0, "stop_frame_exclusive": 540}
               for index in range(10)]
    stats = {key: {"count": 3240, "mean": [0.] * dim, "std": [1.] * dim,
                   "min": [-1.] * dim, "max": [1.] * dim}
             for key, dim in (("observation.state", 23), ("action", 4))}
    return signed({"schema": "wheel_loader_granular_local_skill_contract_v1",
        "teacher_signature": {"sha256": "f" * 64},
        "training_inputs": [IMAGE_KEY, "observation.state"], "training_target": "action",
        "privileged_state_used": False, "validation_frames_used": 0, "test_frames_used": 0,
        "action_chunks_may_cross_episode_boundary": False, "windows": windows, "normalization": stats})


class GranularACTTest(unittest.TestCase):
    def test_complete_split_and_train_only_count(self):
        self.assertEqual(training_contract(fixture())["train_frames"], 3240)

    def test_three_canaries_do_not_authorize_training(self):
        contract = fixture()
        contract["windows"] = contract["windows"][:3]
        with self.assertRaises(ValueError):
            training_contract(signed(contract))

    def test_heldout_counts_and_privileged_inputs_are_rejected(self):
        contract = fixture()
        contract["normalization"]["action"]["count"] += 540
        with self.assertRaises(ValueError):
            training_contract(signed(contract))
        contract = fixture()
        contract["training_inputs"].append("sim.privileged_state")
        with self.assertRaises(ValueError):
            training_contract(signed(contract))

    def test_identical_initial_state_cannot_cross_splits(self):
        contract = fixture()
        contract["windows"][6]["initial_skill_state_group_sha256"] = contract["windows"][0]["initial_skill_state_group_sha256"]
        with self.assertRaises(ValueError):
            training_contract(signed(contract))

    def test_raw_camera_and_lerobot_image_use_equal_transforms(self):
        stats = fixture()["normalization"]
        state = torch.zeros(23)
        raw = torch.full((240, 320, 3), 127, dtype=torch.uint8)
        converted = raw.permute(2, 0, 1).float() / 255
        a = actor_inputs(state, raw, stats, "rgb_and_robot_state")
        b = actor_inputs(state, converted, stats, "rgb_and_robot_state")
        torch.testing.assert_close(a[IMAGE_KEY], b[IMAGE_KEY], rtol=0, atol=0)
        masked = actor_inputs(state, raw, stats, "masked_rgb_and_robot_state")
        self.assertFalse(bool(masked[IMAGE_KEY].any()))
        self.assertEqual(set(masked), {IMAGE_KEY, "observation.state"})

    def test_action_normalization_roundtrip(self):
        stats = fixture()["normalization"]
        stats["action"]["mean"] = [.1, .2, .3, .4]
        stats["action"]["std"] = [.5, .6, .7, 0]
        actions = torch.tensor([[.8, .7, .6, .4]])
        torch.testing.assert_close(denormalize_actions(normalize_actions(actions, stats), stats), actions)


if __name__ == "__main__":
    unittest.main()
