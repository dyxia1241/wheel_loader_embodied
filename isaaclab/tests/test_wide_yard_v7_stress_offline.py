#!/usr/bin/env python3
"""Offline unit tests for V7 W4 5-dimension robustness stress suite (pure CPU, zero Isaac Sim)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from wheel_loader_task.wide_yard_v7_stress_suite import (
    V7DelayPipeline,
    V7NoisyOdomPerturber,
    V7_STRESS_PROFILES,
    compose_v7_camera_quat_xyzw,
    get_v7_stress_profile,
    sun_quat_xyzw,
    v7_stress_suite_sha256,
)
from wheel_loader_task.wide_yard_v7_vision_contract import V7_CAMERA_MOUNT_QUAT_XYZW


class TestWideYardV7StressSuiteOffline(unittest.TestCase):
    def test_suite_registry_and_digest(self) -> None:
        self.assertGreaterEqual(len(V7_STRESS_PROFILES), 12)
        self.assertEqual(len(v7_stress_suite_sha256()), 64)
        p = get_v7_stress_profile("v7_physics_heavy_rough")
        self.assertTrue(p.requires_usd_scene_rebuild)
        self.assertAlmostEqual(p.rock_mass_scale, 1.45, places=3)

    def test_delay_pipeline_exact_fifo(self) -> None:
        pipe = V7DelayPipeline(obs_delay_steps=1, action_delay_steps=1)
        s0 = np.zeros(18, dtype=np.float32)
        r0 = np.zeros((240, 320, 3), dtype=np.uint8)
        hold = np.array([0.0, 0.0, -0.5, 0.5], dtype=np.float32)
        pipe.reset(s0, r0, hold)

        s1 = np.ones(18, dtype=np.float32)
        r1 = np.full((240, 320, 3), 50, dtype=np.uint8)
        out_s, out_r = pipe.step_obs(s1, r1)
        np.testing.assert_allclose(out_s, s0)
        self.assertEqual(int(out_r[0, 0, 0]), 0)

        a1 = np.array([0.8, 0.2, 0.1, -0.4], dtype=np.float32)
        out_a = pipe.step_action(a1)
        np.testing.assert_allclose(out_a, hold)

        s2 = np.full(18, 2.0, dtype=np.float32)
        r2 = np.full((240, 320, 3), 99, dtype=np.uint8)
        out_s2, out_r2 = pipe.step_obs(s2, r2)
        np.testing.assert_allclose(out_s2, s1)
        self.assertEqual(int(out_r2[0, 0, 0]), 50)

        a2 = np.array([-0.5, 0.0, 0.8, -0.9], dtype=np.float32)
        out_a2 = pipe.step_action(a2)
        np.testing.assert_allclose(out_a2, a1)

    def test_noisy_odom_perturber_preserves_proprio_channels(self) -> None:
        prof = get_v7_stress_profile("v7_odom_slip_under")
        pert = V7NoisyOdomPerturber(prof)
        pert.reset(rng_seed=123)

        clean = np.zeros(18, dtype=np.float32)
        clean[:11] = np.linspace(-0.5, 0.5, 11, dtype=np.float32)
        clean[11] = 4.0 / 8.0  # dx = 4.0 m
        clean[12] = 1.0 / 4.0  # dy = 1.0 m
        clean[13] = 0.0
        clean[14] = 1.0
        clean[15] = 4.0 / 8.0
        clean[16] = 1.0 / 4.0
        clean[17] = 0.3

        noisy = pert.perturb_state_18(clean)
        # Non-odom channels [0:11] and [17] MUST remain bit-identical!
        np.testing.assert_allclose(noisy[:11], clean[:11], atol=1e-7)
        self.assertAlmostEqual(float(noisy[17]), float(clean[17]), places=7)
        # Forward dx scaled by 0.85x should be noticeably smaller than 4.0/8.0 = 0.50!
        self.assertLess(float(noisy[11]), 0.47)
        self.assertGreater(pert.max_abs_dx_err_m, 0.3)

    def test_camera_and_sun_quaternions_are_unit(self) -> None:
        q_cam = compose_v7_camera_quat_xyzw(V7_CAMERA_MOUNT_QUAT_XYZW, (2.0, 3.0, -2.5))
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in q_cam)), 1.0, places=6)
        q_sun = sun_quat_xyzw(220.0, 16.0)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in q_sun)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
