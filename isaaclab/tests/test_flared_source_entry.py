"""The repaired mouth stays connected to the original retaining walls."""

import importlib.util
import math
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "wheel_loader_task/granular_multicycle_layout.py"
spec = importlib.util.spec_from_file_location("flared_entry_layout_offline", path)
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)


class FlaredEntryTest(unittest.TestCase):
    def test_back_ends_join_unchanged_wall_and_front_opens_outwards(self):
        value = layout.flared_pocket_curb_layout()
        for name, sign in (("left_pocket_curb", 1), ("right_pocket_curb", -1)):
            part = value["sides"][name]
            w, _, _, z = part["rotation_wxyz"]
            yaw = 2 * math.atan2(z, w)
            half = part["size"][0] / 2
            x, y, _ = part["position"]
            self.assertAlmostEqual(x + half * math.cos(yaw), value["rear_x_m"])
            self.assertAlmostEqual(y + half * math.sin(yaw), sign * layout.APRON_SIDE_WALL_CENTER_ABS_Y)
            self.assertGreater(abs(y - half * math.sin(yaw)), abs(y + half * math.sin(yaw)))
            self.assertEqual(part["size"][1:], layout.PICKUP_RECOVERY_CURB_SIZE[1:])


if __name__ == "__main__":
    unittest.main()
