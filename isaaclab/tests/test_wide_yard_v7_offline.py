#!/usr/bin/env python3
"""Offline CPU unit tests for V7 Wide-Yard layout, multi-mode piles, heightmap, and gravel USDs."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from wheel_loader_task import wide_yard_v7_assets as v7_assets
from wheel_loader_task import wide_yard_v7_layout as v7_layout


class TestWideYardV7Offline(unittest.TestCase):
    def test_wide_bay_is_at_least_3x_bucket_width(self) -> None:
        inner_width = 2.0 * v7_layout.BAY_INNER_HALF_WIDTH_M
        self.assertGreaterEqual(inner_width, 8.4)
        self.assertGreaterEqual(inner_width / 2.80, 3.0)

    def test_all_pile_modes_non_overlapping_and_inside_bay(self) -> None:
        spacing = 0.190
        min_allowed_dist = 0.165  # > largest fractured rock outer collision clearance
        for mode in v7_layout.ALL_PILE_MODES:
            for count in (800, 1600, 2000):
                pts = np.asarray(
                    v7_layout.generate_pile_positions(count, mode=mode, spacing_m=spacing),
                    dtype=np.float64,
                )
                self.assertEqual(pts.shape, (count, 3))
                self.assertTrue(np.all(pts[:, 0] > v7_layout.BAY_FRONT_X_M))
                self.assertTrue(np.all(pts[:, 0] < v7_layout.BAY_BACK_X_M))
                self.assertTrue(np.all(np.abs(pts[:, 1]) < v7_layout.BAY_INNER_HALF_WIDTH_M))
                self.assertTrue(np.all(pts[:, 2] >= 0.10))

                # Verify zero initial interpenetration across all pairs.
                diff = pts[:, None, :] - pts[None, :, :]
                dist = np.linalg.norm(diff, axis=-1)
                np.fill_diagonal(dist, 999.0)
                self.assertGreater(
                    float(dist.min()),
                    min_allowed_dist,
                    msg=f"Overlap detected in mode={mode}, count={count}",
                )

    def test_twin_peak_has_empty_center_channel(self) -> None:
        for count in (800, 1600, 2000):
            pts = np.asarray(
                v7_layout.generate_pile_positions(count, mode="twin_peak_residual"),
                dtype=np.float32,
            )
            # Straight center corridor y in [-0.8, +0.8] must be empty so
            # straight-line blind policies fail while pile-aware policies steer left/right.
            center_mask = np.abs(pts[:, 1]) < 0.80
            self.assertEqual(int(np.sum(center_mask)), 0)
            self.assertGreater(int(np.sum(pts[:, 1] > 1.2)), count // 3)
            self.assertGreater(int(np.sum(pts[:, 1] < -1.2)), count // 3)

    def test_heightmap_fixed_shape_and_eccentric_asymmetry(self) -> None:
        left_pts = np.asarray(
            v7_layout.generate_pile_positions(600, mode="left_eccentric"),
            dtype=np.float32,
        )
        right_pts = np.asarray(
            v7_layout.generate_pile_positions(800, mode="right_eccentric"),
            dtype=np.float32,
        )
        lh, lc = v7_layout.compute_pile_heightmap_np(left_pts)
        rh, rc = v7_layout.compute_pile_heightmap_np(right_pts)
        expected_shape = (v7_layout.HEIGHTMAP_NX, v7_layout.HEIGHTMAP_NY)
        self.assertEqual(lh.shape, expected_shape)
        self.assertEqual(rh.shape, expected_shape)
        self.assertAlmostEqual(float(lc.sum()), 600.0)
        self.assertAlmostEqual(float(rc.sum()), 800.0)

        mid_y = v7_layout.HEIGHTMAP_NY // 2
        self.assertGreater(float(lc[:, mid_y:].sum()), float(lc[:, :mid_y].sum()) * 5.0)
        self.assertGreater(float(rc[:, :mid_y].sum()), float(rc[:, mid_y:].sum()) * 5.0)

    def test_gravel_usd_variants_build_on_cpu(self) -> None:
        paths = v7_assets.ensure_v7_gravel_assets()
        self.assertEqual(len(paths), 3)
        for spec in v7_assets.GRAVEL_VARIANTS:
            p = paths[spec.name]
            self.assertTrue(p.is_file(), f"Missing USD: {p}")
            self.assertGreater(p.stat().st_size, 500)
            self.assertLess(spec.nominal_diameter_m, 0.185)
            self.assertGreater(spec.nominal_diameter_m, 0.125)


if __name__ == "__main__":
    unittest.main()
