"""Pure geometry checks for the gravity-fed transfer apron."""

import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest


root = Path(__file__).resolve().parents[1] / "wheel_loader_task"
package = types.ModuleType("transfer_apron_offline")
package.__path__ = [str(root)]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location(package.__name__ + ".transfer_apron_layout",
    root / "transfer_apron_layout.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)


class GravityFunnelLayoutTest(unittest.TestCase):
    def test_channel_matches_bucket_with_bounded_clearance(self):
        bucket_width = 2.80
        self.assertGreater(layout.FUNNEL_CHANNEL_WIDTH_M, bucket_width)
        self.assertLessEqual(layout.FUNNEL_CHANNEL_WIDTH_M - bucket_width, 0.30 + 1e-9)
        self.assertGreater(layout.FUNNEL_OUTER_WIDTH_M, layout.FUNNEL_CHANNEL_WIDTH_M)

    def test_funnel_is_heavier_and_material_drains_in_both_axes(self):
        self.assertGreater(layout.FUNNEL_PARTICLE_MASS_KG, 3.5)
        self.assertEqual(layout.FUNNEL_PITCHES_DEG, (1, 32, 42))
        self.assertEqual(layout.FUNNEL_SIDE_PITCH_DEG, 55.0)
        x = 9.0
        centre = layout.support_height(x, 0.0, funnel=True)
        side = layout.support_height(x, layout.FUNNEL_OUTER_WIDTH_M / 2, funnel=True)
        expected = math.tan(math.radians(55)) * (
            layout.FUNNEL_OUTER_WIDTH_M - layout.FUNNEL_CHANNEL_WIDTH_M) / 2
        self.assertAlmostEqual(side - centre, expected)

    def test_all_160_particles_start_above_the_authored_funnel(self):
        particles = layout.particle_positions(funnel=True)
        self.assertEqual(len(particles), 160)
        self.assertTrue(any(abs(y) > layout.FUNNEL_CHANNEL_WIDTH_M / 2 for _, y, _ in particles))
        for x, y, z in particles:
            self.assertLessEqual(abs(y), layout.FUNNEL_OUTER_WIDTH_M / 2)
            self.assertGreater(z, layout.support_height(x, y, funnel=True))

    def test_compound_side_boxes_have_unit_quaternions(self):
        for sign in (-1, 1):
            for segment in layout.FUNNEL_SURFACE_SEGMENTS[1:]:
                geometry = layout.funnel_side_geometry(sign, *segment)
                self.assertTrue(all(value > 0 for value in geometry["size"]))
                self.assertAlmostEqual(sum(value * value for value in geometry["rotation_xyzw"]), 1.0)


if __name__ == "__main__":
    unittest.main()
