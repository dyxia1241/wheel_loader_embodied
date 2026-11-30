"""Check that progress reports cannot turn bounded partial transfers into success."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "scripts/analyze_whole_pile_continuation.py"
spec = importlib.util.spec_from_file_location("whole_pile_analysis_offline", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class WholePileAnalysisTest(unittest.TestCase):
    def report(self, trips):
        return {
            "schema": "wheel_loader_whole_pile_transfer_verification_v1", "success": False,
            "termination_reason": "productive_trip_budget_reached", "completed_cycles": trips,
            "whole_pile": {"initial_particles": 160, "required_stable_particles": 160,
                           "stable_delivered_particles": trips * 3, "transfer_fraction": trips * 3 / 160},
            "cycle_trace": [{"action_prefix_sha256": str(i), "cumulative_stable_particles": 3 * (i + 1)}
                            for i in range(trips)],
            "continuation": {"trips": [{"trip": i + 1, "delivered_particles_per_minute": 3 / (i + 1)}
                                       for i in range(trips)], "remaining_by_region": {}},
            "wheel_material_contact_violation": False, "final_out_of_bounds_particles": 0,
            "phase_trace": [],
        }

    def test_four_trip_milestone_does_not_pass_continuation(self):
        report = self.report(4)
        result = module.analyze(report, report)
        self.assertTrue(result["original_four_trip_action_prefix_matches"])
        self.assertFalse(result["continued_scooping_gate_passed"])
        self.assertFalse(result["whole_pile_success"])

    def test_later_trip_is_separate_from_whole_task_success(self):
        result = module.analyze(self.report(5), self.report(4))
        self.assertTrue(result["continued_scooping_gate_passed"])
        self.assertFalse(result["whole_pile_success"])

    def test_changed_prefix_or_safety_failure_does_not_pass(self):
        report = self.report(5)
        report["cycle_trace"][0]["action_prefix_sha256"] = "changed"
        self.assertFalse(module.analyze(report, self.report(4))["continued_scooping_gate_passed"])
        report = self.report(5)
        report["wheel_material_contact_violation"] = True
        self.assertFalse(module.analyze(report, self.report(4))["continued_scooping_gate_passed"])

    def test_partial_inventory_success_and_changed_task_are_rejected(self):
        report = self.report(5)
        report.update(success=True, termination_reason="success")
        with self.assertRaises(ValueError):
            module.analyze(report)
        report = self.report(5)
        report["whole_pile"]["required_stable_particles"] = 15
        with self.assertRaises(ValueError):
            module.analyze(report)


if __name__ == "__main__":
    unittest.main()
