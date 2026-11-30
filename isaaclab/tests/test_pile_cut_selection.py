"""CPU checks for bounded, material-dependent longitudinal cut selection."""

from pathlib import Path
import importlib.util
import sys
import types
import unittest

task_root = Path(__file__).resolve().parents[1] / "wheel_loader_task"
package = types.ModuleType("pile_cut_offline")
package.__path__ = [str(task_root)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location("pile_cut_offline.pile_cut_selection", task_root / "pile_cut_selection.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
select_cut_target = module.select_cut_target
source_support_height = module.source_support_height


class PileCutSelectionTest(unittest.TestCase):
    def bank(self, shift=0.0):
        return [[6.95 + shift + index * 0.08, 0.0,
                 source_support_height(6.95 + shift + index * 0.08) + 0.12] for index in range(12)]

    def test_source_translation_moves_the_cut_endpoint(self):
        original = select_cut_target(self.bank())
        shifted = select_cut_target(self.bank(0.3))
        self.assertAlmostEqual(shifted["target_x_m"] - original["target_x_m"], 0.3)

    def test_receiver_and_high_material_do_not_select_the_cut(self):
        bank = self.bank()
        distractors = [[8.0, -7.0, 0.3], [8.0, 0.0, 4.0]] * 30
        self.assertEqual(select_cut_target(bank), select_cut_target(bank + distractors))

    def test_far_bank_respects_reachable_endpoint(self):
        result = select_cut_target(self.bank(1.3))
        self.assertEqual(result["target_x_m"], 8.1)

    def test_sparse_material_uses_explicit_fallback(self):
        result = select_cut_target(self.bank()[:3])
        self.assertEqual(result["target_x_m"], 7.56)
        self.assertEqual(result["reason"], "insufficient_low_central_material")

    def test_subparticle_target_change_keeps_the_nominal_cut(self):
        result = select_cut_target(self.bank(-0.10))
        self.assertEqual(result["target_x_m"], 7.56)
        self.assertEqual(result["reason"], "within_nominal_particle_scale")

    def test_failed_load_allows_only_one_bounded_deeper_retry(self):
        target = module.recovery_cut_target(accepted=False, attempt=1, previous_target_m=7.56)
        self.assertAlmostEqual(target, 7.86)
        self.assertIsNone(module.recovery_cut_target(accepted=False, attempt=2, previous_target_m=target))
        self.assertIsNone(module.recovery_cut_target(accepted=True, attempt=1, previous_target_m=7.56))

    def test_recovery_never_extends_past_the_physical_guard_band(self):
        self.assertEqual(module.recovery_cut_target(accepted=False, attempt=1, previous_target_m=8.0), 8.10)
        self.assertIsNone(module.recovery_cut_target(accepted=False, attempt=1, previous_target_m=8.10))
        with self.assertRaises(ValueError):
            module.recovery_cut_target(accepted=False, attempt=1, previous_target_m=8.2)

    def test_recovery_lane_follows_cut_material_not_nearest_front_outliers(self):
        material = [[7.8, 1.35, source_support_height(7.8) + .125] for _ in range(8)]
        front_outliers = [[6.3, -.8, source_support_height(6.3) + .125] for _ in range(30)]
        result = module.select_recovery_lane(material + front_outliers, 7.86)
        self.assertEqual(result["lane_y_m"], .28)
        self.assertEqual(result["candidate_count"], 8)

    def test_empty_recovery_lane_keeps_the_center(self):
        self.assertEqual(module.select_recovery_lane([], 7.86)["lane_y_m"], 0)

    def test_source_entry_requires_the_bucket_at_material_height(self):
        self.assertTrue(module.entry_pose_ready(.07, .04, .035))
        self.assertFalse(module.entry_pose_ready(1.75, 1.65, .035))
        self.assertFalse(module.entry_pose_ready(.23, .20, .035))
        self.assertFalse(module.entry_pose_ready(-.01, .04, .035))
        self.assertFalse(module.entry_pose_ready(.07, -.01, .035))
        self.assertFalse(module.entry_pose_ready(.07, .04, .6))


if __name__ == "__main__":
    unittest.main()
