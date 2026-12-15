"""Offline unit tests for the pre-registered Stage 3A stress suite."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from two_scoop_act import EntryLocalOdometryTracker
from wheel_loader_task.stage3_stress_suite import (
    BASELINE_CAMERA_QUAT_XYZW,
    DelayPipeline,
    NoisyEntryLocalOdometryTracker,
    SAFE_PILE_OFFSET_X_RANGE_M,
    SAFE_PILE_OFFSET_Y_RANGE_M,
    STAGE3A_PROFILES,
    apply_stage3a_profile_to_env_cfg,
    compose_camera_quat_xyzw,
    get_stage3a_profile,
    stage3a_suite_sha256,
    sun_quat_xyzw,
)


class Stage3AStressSuiteTests(unittest.TestCase):
    def test_preregistered_profiles_cover_all_four_dimensions_and_safe_bounds(self) -> None:
        names = [p.name for p in STAGE3A_PROFILES]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(STAGE3A_PROFILES), 9)
        dims = {p.dimension for p in STAGE3A_PROFILES}
        self.assertEqual(dims, {"lighting_camera", "physics_pile", "latency", "odom_slip"})
        self.assertEqual(len(stage3a_suite_sha256()), 64)

        for p in STAGE3A_PROFILES:
            if p.pile_xy_offset_m is not None:
                ox, oy = p.pile_xy_offset_m
                self.assertGreaterEqual(ox, SAFE_PILE_OFFSET_X_RANGE_M[0])
                self.assertLessEqual(ox, SAFE_PILE_OFFSET_X_RANGE_M[1])
                self.assertGreaterEqual(oy, SAFE_PILE_OFFSET_Y_RANGE_M[0])
                self.assertLessEqual(oy, SAFE_PILE_OFFSET_Y_RANGE_M[1])

    def test_compose_camera_quat_xyzw_pitch_composition(self) -> None:
        # Base is +32 deg pitch around Y; adding +3.5 deg around Y must yield 35.5 deg pitch.
        composed = compose_camera_quat_xyzw(BASELINE_CAMERA_QUAT_XYZW, (0.0, 3.5, 0.0))
        expected = (0.0, math.sin(math.radians(17.75)), 0.0, math.cos(math.radians(17.75)))
        for a, b in zip(composed, expected):
            self.assertAlmostEqual(a, b, places=6)

        # Sun quaternion must be unit length.
        q_sun = sun_quat_xyzw(218.0, 18.0)
        self.assertAlmostEqual(sum(v * v for v in q_sun), 1.0, places=6)

    def test_delay_pipeline_exact_fifo_and_hold_action(self) -> None:
        pipe = DelayPipeline(obs_delay_steps=2, action_delay_steps=2)
        s0 = np.zeros(23, dtype=np.float32)
        r0 = np.zeros((4, 4, 3), dtype=np.uint8)
        hold = np.array([0.0, -0.5, 0.25, 0.0], dtype=np.float32)
        pipe.reset(s0, r0, hold)

        obs_seen = []
        act_exec = []
        for t in range(5):
            st = np.full(23, float(t + 1), dtype=np.float32)
            rt = np.full((4, 4, 3), t + 1, dtype=np.uint8)
            so, ro = pipe.push_and_pop_obs(st, rt)
            obs_seen.append((int(so[0]), int(ro[0, 0, 0])))
            pa = np.full(4, float(t + 10), dtype=np.float32)
            ae = pipe.push_and_pop_action(pa)
            act_exec.append(float(ae[0]))

        # First 2 ticks see initial frame 0, then 1, 2, 3.
        self.assertEqual(obs_seen, [(0, 0), (0, 0), (1, 1), (2, 2), (3, 3)])
        # First 2 ticks execute hold action (0.0), then policy actions 10, 11, 12.
        self.assertEqual(act_exec, [0.0, 0.0, 10.0, 11.0, 12.0])

    def test_noisy_odom_matches_clean_when_unperturbed_and_is_deterministic(self) -> None:
        clean_profile = get_stage3a_profile("latency_2tick_67ms")
        clean_ref = EntryLocalOdometryTracker()
        clean_test = NoisyEntryLocalOdometryTracker(clean_profile)
        clean_ref.reset((5.0, 0.0), (1.0, 0.0))
        clean_test.reset((5.0, 0.0), (1.0, 0.0), rng_seed=123)

        raw = np.zeros(23, dtype=np.float32)
        raw[6], raw[7] = math.cos(0.1), math.sin(0.1)
        out_ref = clean_ref.build_v2_state(raw, (6.2, -0.15))
        out_test = clean_test.build_v2_state(raw, (6.2, -0.15))
        np.testing.assert_allclose(out_test, out_ref, atol=1e-6)

        noisy_profile = get_stage3a_profile("odom_slip_overestimate")
        t1 = NoisyEntryLocalOdometryTracker(noisy_profile)
        t2 = NoisyEntryLocalOdometryTracker(noisy_profile)
        t1.reset((5.0, 0.0), (1.0, 0.0), rng_seed=777)
        t2.reset((5.0, 0.0), (1.0, 0.0), rng_seed=777)
        for step in range(1, 25):
            raw_i = np.linspace(-0.5, 0.5, 23, dtype=np.float32)
            raw_i[6], raw_i[7] = 1.0, 0.0
            pos = (5.0 + 0.1 * step, 0.0)
            s1 = t1.build_v2_state(raw_i, pos)
            s2 = t2.build_v2_state(raw_i, pos)
            np.testing.assert_allclose(s1, s2, atol=0.0)
            # Proprio channels [0:19] must remain untouched.
            np.testing.assert_allclose(s1[:19], raw_i[:19], atol=0.0)
        # Overestimate profile (1.18x) must report noticeably larger dx than true 2.4 m.
        self.assertGreater(t1.last_dx_m, 2.55)
        self.assertGreater(t1.max_abs_dx_err_m, 0.20)
        self.assertGreater(t1.max_abs_dy_err_m, 0.04)

    def test_apply_profile_preserves_frozen_contract_when_isaaclab_available(self) -> None:
        try:
            from wheel_loader_task.two_scoop_transfer_contract import (
                validate_frozen_two_scoop_cfg,
            )
            from wheel_loader_task.two_scoop_vision_env import TwoScoopVisionEnvCfg
        except ImportError:
            self.skipTest("Isaac Lab not available in this Python environment.")

        for p in STAGE3A_PROFILES:
            if not p.requires_usd_scene_rebuild:
                continue
            cfg = TwoScoopVisionEnvCfg()
            applied = apply_stage3a_profile_to_env_cfg(cfg, p)
            self.assertEqual(applied["profile"], p.name)
            # Must still satisfy the exact frozen two-scoop acceptance contract!
            validate_frozen_two_scoop_cfg(cfg)

            if p.granule_mass_kg is not None:
                sample = next(iter(cfg.scene.payload_cubes.rigid_objects.values()))
                self.assertAlmostEqual(sample.spawn.mass_props.mass, p.granule_mass_kg, places=6)
                self.assertAlmostEqual(
                    sample.spawn.physics_material.static_friction,
                    p.granule_static_friction,
                    places=6,
                )

    def test_rim_safe_payload_cfg_is_opt_in_and_locks_bounds(self) -> None:
        try:
            from wheel_loader_task.two_scoop_local_rl_env_cfg import (
                TwoScoopLocalRLEnvCfg,
                apply_rim_safe_payload_cfg,
            )
        except ImportError:
            self.skipTest("Isaac Lab not available in this Python environment.")

        default_cfg = TwoScoopLocalRLEnvCfg()
        self.assertFalse(default_cfg.enable_rim_safe_payload)
        self.assertEqual(default_cfg.overheap_start_stones, 38)
        self.assertAlmostEqual(default_cfg.handoff_clean_bucket_rad, -0.72, places=6)

        rim_cfg = apply_rim_safe_payload_cfg(TwoScoopLocalRLEnvCfg())
        self.assertTrue(rim_cfg.enable_rim_safe_payload)
        self.assertEqual(rim_cfg.fill_highwater_cap, 27)
        self.assertEqual(rim_cfg.overheap_start_stones, 29)
        self.assertLessEqual(rim_cfg.handoff_clean_bucket_rad, -0.76)
        self.assertGreater(rim_cfg.handoff_max_bucket_cmd, rim_cfg.policy_min_bucket_action)


if __name__ == "__main__":
    unittest.main()
