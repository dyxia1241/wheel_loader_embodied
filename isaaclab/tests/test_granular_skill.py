"""Meaningful boundary and leakage checks for local scoop learning data."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lerobot_bridge.granular_skill import (physical_rollout_fingerprint,
    train_only_window_stats, validate_parent_splits, verified_scoop_windows)


class GranularSkillTest(unittest.TestCase):
    def setUp(self):
        self.parent = "a" * 64
        self.arrays = {"observation.state": np.ones((600, 23)), "action": np.ones((600, 4)),
                       "sim.completed_cycles": np.full((600, 1), 2),
                       "sim.expert_phase": np.full((600, 1), 2),
                       "sim.privileged_state": np.zeros((600, 996)),
                       "sim.camera_pose": np.zeros((600, 7))}
        self.manifest = {
            "status": "complete", "milestone_success": True, "samples": 600, "whole_pile_completed": False,
            "scoops": {"3": {"start_step": 10, "stop_step": 550, "handoff": "reverse_clear",
                               "pile_selected_local_expert": {"accepted": True, "transport_retained_ids": [4, 5],
                                                               "required_particles": 2}}},
            "cycles": [{"cycle": 3, "step": 590, "new_ids": [4, 5], "lost_ids": []}],
        }

    def windows(self):
        return verified_scoop_windows(self.manifest, self.arrays, rollout_sha256=self.parent)

    def test_real_local_window_preserves_whole_task_failure(self):
        window = self.windows()[0]
        self.assertEqual(window["frames"], 540)
        self.assertFalse(window["whole_pile_success"])

    def test_checkpoint_global_steps_map_to_recorded_frame_indices(self):
        self.manifest["recording_origin_step"] = 7168
        self.manifest["scoops"]["3"]["start_step"] += 7168
        self.manifest["scoops"]["3"]["stop_step"] += 7168
        self.manifest["cycles"][0]["step"] += 7168
        window = self.windows()[0]
        self.assertEqual(window["start_frame"], 10)
        self.assertEqual(window["source_start_global_step"], 7178)

    def test_phase_or_trip_boundary_is_rejected(self):
        self.arrays["sim.expert_phase"][549] = 8
        with self.assertRaises(ValueError):
            self.windows()

    def test_lift_without_delivery_is_rejected(self):
        self.manifest["cycles"][0]["new_ids"] = [4, 6]
        with self.assertRaises(ValueError):
            self.windows()

    def test_parent_cannot_leak_across_splits(self):
        windows = self.windows()
        holdout = deepcopy(windows[0])
        holdout.update(split="test", start_frame=550, stop_frame_exclusive=600)
        with self.assertRaises(ValueError):
            validate_parent_splits(windows + [holdout])

    def test_normalization_excludes_holdout_and_prefix(self):
        windows = self.windows()
        self.arrays["observation.state"][:10] = 1000
        self.arrays["action"][550:] = 1000
        heldout = "b" * 64
        heldout_window = deepcopy(windows[0])
        heldout_window.update(parent_rollout_sha256=heldout, split="test")
        heldout_window["initial_skill_state_group_sha256"] = "d" * 64
        result = train_only_window_stats({self.parent: self.arrays, heldout: {
            "observation.state": np.full((600, 23), 9000), "action": np.full((600, 4), 9000)
        }}, windows + [heldout_window])
        self.assertEqual(result["normalization"]["observation.state"]["mean"], [1] * 23)
        self.assertEqual(result["normalization"]["action"]["mean"], [1] * 4)
        self.assertEqual(result["normalization"]["action"]["count"], 540)
        self.assertEqual(result["test_frames_used"], 0)
        self.assertFalse(result["formal_training_ready"])

    def test_duplicate_windows_are_rejected(self):
        windows = self.windows()
        with self.assertRaises(ValueError):
            validate_parent_splits(windows + windows)

    def test_identical_physics_cannot_become_a_new_holdout_manifest(self):
        windows = self.windows()
        group = "c" * 64
        windows[0]["physical_rollout_group_sha256"] = group
        holdout = deepcopy(windows[0])
        holdout.update(parent_rollout_sha256="b" * 64, split="test")
        with self.assertRaises(ValueError):
            validate_parent_splits(windows + [holdout])

    def test_physical_fingerprint_ignores_clock_prefix_but_detects_motion(self):
        arrays = {"sim.privileged_state": np.zeros((2, 996)), "action": np.zeros((2, 4))}
        before = physical_rollout_fingerprint(arrays)
        arrays["sim.privileged_state"][:, :3] = 10
        self.assertEqual(before, physical_rollout_fingerprint(arrays))
        arrays["sim.privileged_state"][1, 40] = 1
        self.assertNotEqual(before, physical_rollout_fingerprint(arrays))

    def test_same_initial_skill_cannot_leak_after_different_physical_rollout(self):
        windows = self.windows()
        other = deepcopy(windows[0])
        other.update(parent_rollout_sha256="b" * 64, physical_rollout_group_sha256="c" * 64, split="test")
        with self.assertRaises(ValueError):
            validate_parent_splits(windows + [other])


if __name__ == "__main__":
    unittest.main()
