"""Material depth selects the cut, while distant material cannot bypass the cap."""

import importlib.util
from pathlib import Path
import sys
import types
import unittest

root = Path(__file__).resolve().parents[1] / "wheel_loader_task"
package = types.ModuleType("greedy_planner_offline")
package.__path__ = [str(root)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location(package.__name__ + ".greedy_scoop_planner", root / "greedy_scoop_planner.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GreedyPlannerTest(unittest.TestCase):
    def bank(self, start):
        return [[start + i*.05, 0, module.source_support_height(start+i*.05)+.13] for i in range(10)]

    def test_deeper_material_moves_the_planned_cut(self):
        a = module.plan_greedy_cut(self.bank(7.2))
        b = module.plan_greedy_cut(self.bank(7.7))
        self.assertAlmostEqual(b["target_x_m"]-a["target_x_m"], .5)

    def test_far_material_respects_the_configured_limit(self):
        value = module.plan_greedy_cut(self.bank(10), maximum_cut_x_m=8.8)
        self.assertEqual(value["target_x_m"], 8.8)
        self.assertGreater(value["material_beyond_cut_limit"], 0)

    def test_default_does_not_stop_at_nine_metres_or_ignore_rear_material(self):
        value = module.plan_greedy_cut(self.bank(7.2) + self.bank(9.5))
        self.assertGreater(value["target_x_m"], 10.0)
        self.assertIsNone(value["explicit_depth_limit"])
        self.assertLessEqual(value["target_x_m"], module.rear_wall_cut_boundary())

    def test_back_wall_perched_particle_does_not_target_behind_the_wall(self):
        value = module.plan_greedy_cut([[11.01,0,1.635]] + self.bank(8))
        self.assertEqual(value["candidate_count"], 10)
        self.assertLess(value["target_x_m"], 9.0)

    def test_receiver_and_high_or_invalid_material_cannot_select_a_cut(self):
        self.assertFalse(module.plan_greedy_cut([[8,-7,.2],[8,0,4],[float("nan"),0,.2]])["feasible"])

    def test_entry_gate_checks_whole_bucket_and_vehicle_heading(self):
        self.assertTrue(module.source_entry_ready(-.6, -.118, .022, .14, -1.55, 1.35))
        self.assertFalse(module.source_entry_ready(-.6, -.118, .022, .14, -1.96, .85))
        self.assertFalse(module.source_entry_ready(-.6, .35, .022, .14, -1.55, 1.35))


if __name__ == "__main__":
    unittest.main()
