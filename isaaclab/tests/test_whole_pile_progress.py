"""Check continuous-task accounting without importing the simulator."""

import importlib.util
from pathlib import Path
import sys
import unittest

path = Path(__file__).resolve().parents[1] / "wheel_loader_task/whole_pile_progress.py"
spec = importlib.util.spec_from_file_location("whole_pile_progress_offline", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class ProgressTest(unittest.TestCase):
    def test_repeat_preserves_prefix_and_handles_arbitrary_later_trips(self):
        eligible = lambda trip: module.uses_local_scoop(trip, (3, 4), repeat=True)
        self.assertFalse(eligible(1))
        self.assertFalse(eligible(2))
        self.assertTrue(all(eligible(trip) for trip in (3, 4, 5, 20, 160)))
        self.assertFalse(module.uses_local_scoop(5, (3, 4), repeat=False))

    def test_delivery_resets_stagnation_clock(self):
        progress = module.TransferProgress(160, 8, 180.0)
        self.assertIsNone(progress.update(time_s=179, completed_trips=0, stable_ids=set()))
        self.assertIsNone(progress.update(time_s=180, completed_trips=1, stable_ids={1, 2}))
        self.assertIsNone(progress.update(time_s=359, completed_trips=1, stable_ids={1, 2}))
        self.assertEqual(progress.update(time_s=360, completed_trips=1, stable_ids={1, 2}),
                         "stable_delivery_stagnation")

    def test_lost_deposit_is_not_hidden_by_equal_total(self):
        progress = module.TransferProgress(160, 8, 180.0)
        progress.update(time_s=1, completed_trips=1, stable_ids={1, 2})
        self.assertEqual(progress.update(time_s=2, completed_trips=1, stable_ids={2, 3}),
                         "previous_delivery_lost")
        self.assertEqual(progress.summary()["lost_delivery_ids"], [1])

    def test_four_trips_are_not_whole_pile_success(self):
        progress = module.TransferProgress(160, 8, 180.0)
        self.assertIsNone(progress.update(time_s=100, completed_trips=4, stable_ids=set(range(15))))
        self.assertEqual(progress.summary()["transfer_fraction"], 15 / 160)
        self.assertEqual(progress.update(time_s=200, completed_trips=8, stable_ids=set(range(25))),
                         "productive_trip_budget_reached")
        self.assertNotIn("success", progress.summary())

    def test_jostled_material_is_not_loss_or_new_delivery(self):
        progress = module.TransferProgress(160, 8, 180.0)
        progress.update(time_s=1, completed_trips=1, stable_ids={1, 2}, receiver_ids={1, 2})
        self.assertIsNone(progress.update(time_s=2, completed_trips=1, stable_ids={2}, receiver_ids={1, 2, 3}))
        self.assertEqual(progress.summary()["temporarily_unsettled_ids"], [1])
        self.assertIsNone(progress.update(time_s=100, completed_trips=1, stable_ids={1, 2}, receiver_ids={1, 2, 3}))
        self.assertEqual(progress.last_delivery_time_s, 1)
        self.assertEqual(progress.summary()["lost_delivery_ids"], [])
        self.assertEqual(progress.update(time_s=181, completed_trips=1, stable_ids={1, 2}, receiver_ids={1, 2}),
                         "stable_delivery_stagnation")

    def test_invalid_time_and_inventory_fail(self):
        progress = module.TransferProgress(160, 8, 180.0)
        progress.update(time_s=2, completed_trips=0, stable_ids=set())
        with self.assertRaises(ValueError):
            progress.update(time_s=1, completed_trips=0, stable_ids=set())
        with self.assertRaises(ValueError):
            progress.update(time_s=3, completed_trips=0, stable_ids={160})


if __name__ == "__main__":
    unittest.main()
