"""Physical initialization checks for bounded local-task randomization."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lerobot_bridge.granular_randomization import build_spec, perturb_vehicle_entry, validate_spec


class RandomizationTest(unittest.TestCase):
    def fixture(self):
        return {"physics": {"root_pose": np.array([[1., 2., .8, 0., 0., 0., 1.]]),
                            "root_com_velocity": np.array([[1., 0., 0., 0., 0., 1.]]),
                            "joint_position": np.zeros((1, 3)), "particle_pose": np.ones((1, 160, 7))},
                "compatibility": {"loader_joints": ["steer", "boom_lift_joint", "bucket_tilt_joint"]},
                "task_tensors": {"position_targets": np.zeros((1, 3)), "_credited_delivery": np.zeros((1, 160))}}

    def test_zero_spec_preserves_physics(self):
        original = self.fixture()
        changed = perturb_vehicle_entry(original, build_spec("a" * 64, .3))
        for key in original["physics"]:
            np.testing.assert_array_equal(original["physics"][key], changed["physics"][key])

    def test_vehicle_change_preserves_material_and_original(self):
        original = self.fixture()
        changed = perturb_vehicle_entry(original, build_spec("a" * 64, .3, loader_x_m=.06, loader_y_m=.03))
        np.testing.assert_allclose(changed["physics"]["root_pose"][0, :3], [1.06, 2.03, .8])
        np.testing.assert_array_equal(changed["physics"]["particle_pose"], original["physics"]["particle_pose"])
        np.testing.assert_array_equal(original["physics"]["root_pose"][0, :2], [1, 2])

    def test_world_rotation_preserves_speed_and_unit_quaternion(self):
        changed = perturb_vehicle_entry(self.fixture(), build_spec("a" * 64, .3, loader_yaw_rad=.01))
        self.assertAlmostEqual(np.linalg.norm(changed["physics"]["root_pose"][0, 3:]), 1)
        self.assertAlmostEqual(np.linalg.norm(changed["physics"]["root_com_velocity"][0, :3]), 1)
        self.assertGreater(changed["physics"]["root_com_velocity"][0, 1], 0)

    def test_entry_raise_changes_both_targets_without_changing_pitch(self):
        changed = perturb_vehicle_entry(self.fixture(), build_spec("a" * 64, .3, entry_raise_rad=.008))
        np.testing.assert_allclose(changed["physics"]["joint_position"][0, 1:], [.008, .008])
        np.testing.assert_allclose(changed["task_tensors"]["position_targets"][0, 1:], [.008, .008])

    def test_unchecked_offsets_and_modified_specs_are_rejected(self):
        for values in ({"loader_x_m": .2}, {"entry_raise_rad": -.01}, {"loader_yaw_rad": float("nan")}):
            with self.assertRaises(ValueError):
                build_spec("a" * 64, .3, **values)
        spec = build_spec("a" * 64, .3)
        spec["offsets"]["loader_x_m"] = .01
        with self.assertRaises(ValueError):
            validate_spec(spec)


if __name__ == "__main__":
    unittest.main()
