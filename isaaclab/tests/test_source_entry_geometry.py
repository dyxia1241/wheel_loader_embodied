"""Ensure physical backoff clears the rotating bucket, not just its current lip."""

import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "wheel_loader_task/source_recovery_setup.py"
spec = importlib.util.spec_from_file_location("source_entry_geometry_offline", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SourceEntryGeometryTest(unittest.TestCase):
    def test_full_rotating_reach_stays_behind_material(self):
        plan = module.clear_entry_backoff(-.44, 5.85, 8.05)
        self.assertLessEqual(plan["target_root_x_m"] + plan["maximum_forward_reach_m"], 5.85 - .10 + 1e-9)
        self.assertGreater(plan["retreat_distance_m"], .4)

    def test_already_clear_vehicle_still_performs_minimum_retreat(self):
        plan = module.clear_entry_backoff(-4, 6, 8)
        self.assertAlmostEqual(plan["retreat_distance_m"], .4)

    def test_unreachable_backoff_does_not_silently_reduce_clearance(self):
        with self.assertRaisesRegex(ValueError, "bounded retreat"):
            module.clear_entry_backoff(0, 4, 8)
        with self.assertRaises(ValueError):
            module.clear_entry_backoff(0, float("nan"), 8)


if __name__ == "__main__":
    unittest.main()
