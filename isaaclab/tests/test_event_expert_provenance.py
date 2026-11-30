"""Keep event-triggered expert dependencies separate from prior data cohorts."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lerobot_bridge.granular_skill import teacher_signature


class ExpertProvenanceTest(unittest.TestCase):
    def manifest(self, profile):
        names = ("pile_scoop_expert.py", "single_scoop_controller.py", "pile_cut_selection.py",
                 "event_driven_scoop_expert.py", "single_scoop_metrics.py")
        return {"teacher_profile": profile,
            "source_sha256": {"isaaclab/wheel_loader_task/" + name: str(index + 1) * 64
                              for index, name in enumerate(names)}}

    def test_new_profile_requires_event_logic_and_measurement_provenance(self):
        manifest = self.manifest("withdrawal_triggered_lift_v3")
        signature = teacher_signature(manifest)
        self.assertEqual(len(signature["source_sha256"]), 5)
        del manifest["source_sha256"]["isaaclab/wheel_loader_task/event_driven_scoop_expert.py"]
        with self.assertRaises(ValueError):
            teacher_signature(manifest)

    def test_previous_profile_remains_bound_to_its_previous_dependencies(self):
        manifest = self.manifest("inboard_fill_guarded_v2")
        signature = teacher_signature(manifest)
        manifest["source_sha256"]["isaaclab/wheel_loader_task/event_driven_scoop_expert.py"] = "f" * 64
        self.assertEqual(signature, teacher_signature(manifest))
        self.assertEqual(len(signature["source_sha256"]), 3)

    def test_unknown_profile_cannot_silently_use_the_old_dependency_list(self):
        with self.assertRaisesRegex(ValueError, "Unregistered expert profile"):
            teacher_signature(self.manifest("future_expert_v99"))


if __name__ == "__main__":
    unittest.main()
