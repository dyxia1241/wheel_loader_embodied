"""CPU unit tests for the V6 two-scoop ACT data/split/masking pipeline."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from two_scoop_act import (
    ACTION_DIM,
    EntryLocalOdometryTracker,
    IMAGE_HEIGHT,
    IMAGE_KEY,
    IMAGE_WIDTH,
    STATE_DIM,
    STATE_LAYOUT_V2,
    TwoScoopLocalDataset,
    V2_STATE_NORM_CLIP,
    V2_STATE_STD_FLOOR,
    actor_inputs,
    build_parent_seed_splits,
    compute_train_only_normalization,
    denormalize_actions,
    manifest_state_layout,
    normalize_actions,
    validate_manifest,
)


def _encode_jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_synthetic_dataset(root: Path, seeds: list[int], frames_per_ep: int = 40) -> dict:
    ep_dir = root / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    episodes = []
    ep_idx = 0
    for seed in seeds:
        for trip in (1, 2):
            rng = np.random.default_rng(seed * 100 + trip)
            states = rng.normal(loc=float(seed), scale=0.5, size=(frames_per_ep, STATE_DIM)).astype(np.float32)
            actions = rng.uniform(-0.5, 0.5, size=(frames_per_ep, ACTION_DIM)).astype(np.float32)
            # Tag terminal action cleanly to verify tail padding never crosses episodes.
            actions[-1] = np.array([0.11, -0.22, 0.33, -0.44], dtype=np.float32)
            jpegs = np.array(
                [
                    _encode_jpeg(
                        np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), (seed + trip * 10 + t) % 256, dtype=np.uint8)
                    )
                    for t in range(frames_per_ep)
                ],
                dtype=object,
            )
            fname = f"ep_{ep_idx:04d}_seed{seed}_trip{trip}.npz"
            np.savez(ep_dir / fname, state=states, action=actions, rgb_jpeg=jpegs)
            episodes.append(
                {
                    "episode_index": ep_idx,
                    "file": f"episodes/{fname}",
                    "seed": seed,
                    "trip_index": trip,
                    "frames": frames_per_ep,
                }
            )
            ep_idx += 1
    return {
        "schema": "wheel_loader_two_scoop_local_demos_v1",
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "frozen_contract_sha256": "deadbeef",
        "episodes": episodes,
    }


class TwoScoopActTests(unittest.TestCase):
    def test_refuses_frozen_eval_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _make_synthetic_dataset(Path(tmp), [42, 100, 101, 102, 103, 104, 105, 106])
            with self.assertRaisesRegex(ValueError, "forbidden frozen eval seeds"):
                validate_manifest(manifest)

    def test_parent_seed_split_and_train_only_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest = _make_synthetic_dataset(tmp_path, [100, 101, 102, 103, 104, 105, 106, 107])
            splits = build_parent_seed_splits(manifest, val_seed_count=2, test_seed_count=2, split_seed=2026)

            train_seeds = set(splits["seeds"]["train"])
            val_seeds = set(splits["seeds"]["validation"])
            test_seeds = set(splits["seeds"]["test"])
            self.assertEqual((len(train_seeds), len(val_seeds), len(test_seeds)), (4, 2, 2))
            self.assertTrue(train_seeds.isdisjoint(val_seeds))
            self.assertTrue(train_seeds.isdisjoint(test_seeds))
            self.assertTrue(val_seeds.isdisjoint(test_seeds))

            for split_name, ep_indices in splits["episodes"].items():
                expected_seeds = set(splits["seeds"][split_name])
                actual_seeds = {manifest["episodes"][i]["seed"] for i in ep_indices}
                self.assertEqual(actual_seeds, expected_seeds)
                self.assertEqual(len(ep_indices), 2 * len(expected_seeds))

            stats = compute_train_only_normalization(tmp_path, manifest, splits["episodes"]["train"])
            self.assertEqual(stats["observation.state"]["count"], 40 * len(splits["episodes"]["train"]))
            self.assertEqual(stats["action"]["count"], 40 * len(splits["episodes"]["train"]))

            train_states = np.concatenate(
                [
                    np.load(tmp_path / manifest["episodes"][i]["file"])["state"].astype(np.float64)
                    for i in splits["episodes"]["train"]
                ],
                axis=0,
            )
            self.assertTrue(np.allclose(stats["observation.state"]["mean"], train_states.mean(axis=0), atol=1e-10))

    def test_dataset_chunk_padding_never_crosses_episode_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest = _make_synthetic_dataset(tmp_path, [100, 101], frames_per_ep=40)
            ds = TwoScoopLocalDataset(tmp_path, manifest, [0, 1], chunk_size=30)
            self.assertEqual(len(ds), 80)

            item = ds.get_item(35)
            self.assertEqual(item["episode_index"], 0)
            self.assertEqual(item["frame_index"], 35)
            self.assertEqual(item["rgb"].shape, (IMAGE_HEIGHT, IMAGE_WIDTH, 3))
            self.assertEqual(item["action"].shape, (30, ACTION_DIM))
            self.assertFalse(item["action_is_pad"][:5].any())
            self.assertTrue(item["action_is_pad"][5:].all())
            self.assertTrue(np.allclose(item["action"][4], [0.11, -0.22, 0.33, -0.44]))
            self.assertTrue(np.allclose(item["action"][5:], [0.11, -0.22, 0.33, -0.44]))

    def test_actor_inputs_masking_and_action_roundtrip(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest = _make_synthetic_dataset(tmp_path, [100, 101, 102, 103, 104, 105, 106, 107], frames_per_ep=20)
            splits = build_parent_seed_splits(manifest)
            stats = compute_train_only_normalization(tmp_path, manifest, splits["episodes"]["train"])

            state = np.ones((2, STATE_DIM), dtype=np.float32) * 100.0
            rgb = np.full((2, IMAGE_HEIGHT, IMAGE_WIDTH, 3), 180, dtype=np.uint8)

            unmasked = actor_inputs(state, rgb, stats, "rgb_and_robot_state")
            masked = actor_inputs(state, rgb, stats, "masked_rgb_and_robot_state")

            self.assertTrue(torch.allclose(unmasked["observation.state"], masked["observation.state"]))
            self.assertEqual(tuple(unmasked[IMAGE_KEY].shape), (2, 3, IMAGE_HEIGHT, IMAGE_WIDTH))
            self.assertGreater(float(unmasked[IMAGE_KEY].abs().max()), 0.1)
            self.assertEqual(float(masked[IMAGE_KEY].abs().max()), 0.0)

            raw_actions = torch.tensor([[0.5, -0.2, 0.3, -0.4]], dtype=torch.float32)
            roundtrip = denormalize_actions(normalize_actions(raw_actions, stats), stats)
            self.assertTrue(torch.allclose(roundtrip, raw_actions, atol=1e-5))

    def test_entry_local_odometry_drops_prev_action_and_tracks_peak_dx(self) -> None:
        odom = EntryLocalOdometryTracker()
        # Start at (1.0, 2.0) facing +Y (0, 1)
        raw0 = np.arange(STATE_DIM, dtype=np.float32)
        raw0[6], raw0[7] = 0.0, 1.0
        raw0[19:23] = np.array([9.0, 8.0, 7.0, 6.0], dtype=np.float32)
        odom.reset((1.0, 2.0), (0.0, 1.0))

        # Move +3.0 m forward along +Y and +0.5 m left (-X), rotate +30 deg CCW
        raw1 = raw0.copy()
        raw1[6], raw1[7] = -0.5, float(np.sqrt(3.0) / 2.0)
        v2_push = odom.build_v2_state(raw1, (0.5, 5.0))
        self.assertTrue(np.allclose(v2_push[:19], raw1[:19]))
        self.assertAlmostEqual(float(v2_push[19]), 3.0 / 4.0, places=5)
        self.assertAlmostEqual(float(v2_push[20]), 0.5, places=5)
        self.assertAlmostEqual(float(v2_push[21]), 0.5, places=5)
        self.assertAlmostEqual(float(v2_push[22]), 3.0 / 4.0, places=5)

        # Reverse back to +1.8 m forward: max_dx must stay latched at 3.0 m
        v2_rev = odom.build_v2_state(raw1, (0.5, 3.8))
        self.assertAlmostEqual(float(v2_rev[19]), 1.8 / 4.0, places=5)
        self.assertAlmostEqual(float(v2_rev[22]), 3.0 / 4.0, places=5)

    def test_v2_std_floor_and_clip_prevent_zero_variance_explosion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest = _make_synthetic_dataset(tmp_path, [100, 101, 102, 103, 104, 105, 106, 107], frames_per_ep=12)
            manifest["schema"] = "wheel_loader_two_scoop_local_demos_v2"
            manifest["state_layout"] = STATE_LAYOUT_V2
            validate_manifest(manifest)
            self.assertEqual(manifest_state_layout(manifest), STATE_LAYOUT_V2)

            # Force dim 8 to be strictly constant zero across all episodes
            for ep in manifest["episodes"]:
                p = tmp_path / ep["file"]
                z = np.load(p, allow_pickle=True)
                st = z["state"].copy()
                st[:, 8] = 0.0
                np.savez(p, state=st, action=z["action"], rgb_jpeg=z["rgb_jpeg"])

            splits = build_parent_seed_splits(manifest)
            stats_v2 = compute_train_only_normalization(
                tmp_path,
                manifest,
                splits["episodes"]["train"],
                state_std_floor=V2_STATE_STD_FLOOR,
                state_norm_clip=V2_STATE_NORM_CLIP,
            )
            probe = np.zeros((1, STATE_DIM), dtype=np.float32)
            probe[0, 8] = 0.005  # tiny unseen PhysX ripple that exploded to +5000 in V1
            rgb = np.zeros((1, IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
            out = actor_inputs(probe, rgb, stats_v2, "rgb_and_robot_state")
            self.assertAlmostEqual(float(out["observation.state"][0, 8]), 0.005 / V2_STATE_STD_FLOOR, places=4)
            self.assertLessEqual(float(out["observation.state"].abs().max()), V2_STATE_NORM_CLIP)

    def test_dagger_takeover_trigger_and_stall_window_trimming(self) -> None:
        from two_scoop_act import should_trigger_dagger_takeover, trim_dagger_stall_window

        # Healthy progress never triggers takeover
        self.assertIsNone(should_trigger_dagger_takeover(89, max_dx_local_m=0.45, boom_rad=-0.15))
        self.assertIsNone(should_trigger_dagger_takeover(90, max_dx_local_m=1.40, boom_rad=-0.10))
        self.assertIsNone(should_trigger_dagger_takeover(240, max_dx_local_m=2.80, boom_rad=0.31))

        # Entry-mouth hesitation at 3.0s triggers entry_stall
        self.assertEqual(
            should_trigger_dagger_takeover(90, max_dx_local_m=0.48, boom_rad=-0.15),
            "entry_stall",
        )
        # Late hesitation to finish lifting at 8.0s triggers late_lift_stall
        self.assertEqual(
            should_trigger_dagger_takeover(240, max_dx_local_m=2.60, boom_rad=0.10),
            "late_lift_stall",
        )

        # Trimming keeps full episode when no takeover occurred
        self.assertEqual(trim_dagger_stall_window(210, None), 0)
        # Strict HG-DAgger defaults to pre_takeover_keep=0 (post-takeover frames only)
        self.assertEqual(trim_dagger_stall_window(280, 90), 90)
        self.assertEqual(trim_dagger_stall_window(280, 90, post_takeover_skip=3), 93)
        self.assertEqual(trim_dagger_stall_window(280, 90, pre_takeover_keep=20), 70)
        self.assertEqual(trim_dagger_stall_window(120, 10, pre_takeover_keep=20), 0)

    def test_curate_hg_dagger_post_takeover_removes_pre_takeover_and_carryover(self) -> None:
        import json
        from two_scoop_act import curate_hg_dagger_post_takeover_dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "dagger_raw"
            out = root / "dagger_clean"
            src.mkdir()
            man = _make_synthetic_dataset(src, [120, 121], frames_per_ep=100)
            man["schema"] = "wheel_loader_two_scoop_local_demos_v2"
            man["state_layout"] = STATE_LAYOUT_V2
            # Ep 0 had takeover at raw step 90 with prior_trim=70 -> local tk at 20
            man["episodes"][0]["dagger_takeover_step"] = 90
            man["episodes"][0]["dagger_trimmed_frames"] = 70
            # Ep 1..3 had no takeover
            for ep in man["episodes"][1:]:
                ep["dagger_takeover_step"] = None
                ep["dagger_trimmed_frames"] = 0
            (src / "manifest.json").write_text(json.dumps(man))

            curated = curate_hg_dagger_post_takeover_dataset(
                src, out, post_takeover_skip=3, min_kept_frames=50
            )
            self.assertEqual(curated["curated_from"]["trimmed_takeover_episodes"], 1)
            self.assertEqual(curated["curated_from"]["dropped_contaminated_frames"], 23)
            self.assertEqual(curated["episodes"][0]["frames"], 77)
            self.assertEqual(curated["episodes"][0]["dagger_trimmed_frames"], 93)
            self.assertEqual(curated["episodes"][1]["frames"], 100)
            self.assertTrue((out / curated["episodes"][1]["file"]).is_symlink())
            self.assertFalse((out / curated["episodes"][0]["file"]).is_symlink())
            with np.load(out / curated["episodes"][0]["file"], allow_pickle=True) as z:
                self.assertEqual(z["action"].shape[0], 77)

    def test_merge_demo_datasets_preserves_provenance_and_blocks_overlap(self) -> None:
        import json
        from two_scoop_act import merge_demo_datasets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d1 = root / "base"
            d2 = root / "dagger"
            out = root / "merged"
            d1.mkdir()
            d2.mkdir()
            m1 = _make_synthetic_dataset(d1, [100, 101, 102, 103], frames_per_ep=10)
            m2 = _make_synthetic_dataset(d2, [120, 121, 122, 123], frames_per_ep=12)
            for m, d in ((m1, d1), (m2, d2)):
                m["schema"] = "wheel_loader_two_scoop_local_demos_v2"
                m["state_layout"] = STATE_LAYOUT_V2
                (d / "manifest.json").write_text(json.dumps(m))

            merged = merge_demo_datasets([d1, d2], out)
            self.assertEqual(merged["total_episodes"], 16)
            self.assertEqual([ep["episode_index"] for ep in merged["episodes"]], list(range(16)))
            self.assertEqual(len(merged["sources"]), 2)
            for ep in merged["episodes"]:
                self.assertTrue((out / ep["file"]).exists())

            # Overlapping parent seeds across merged datasets must fail fast
            with self.assertRaises(ValueError):
                merge_demo_datasets([d1, d1], root / "dup_merged")

    def test_action_clamp_train_bounds_enforces_train_support_without_leakage(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest = _make_synthetic_dataset(tmp_path, [100, 101, 102, 103, 104, 105, 106, 107], frames_per_ep=12)
            splits = build_parent_seed_splits(manifest, val_seed_count=2, test_seed_count=2, split_seed=2026)

            # Inject extreme actions ONLY in validation episodes; train bounds must ignore them.
            for idx in splits["episodes"]["validation"]:
                p = tmp_path / manifest["episodes"][idx]["file"]
                z = np.load(p, allow_pickle=True)
                ac = z["action"].copy()
                ac[0] = np.array([-0.99, -0.99, -0.99, 0.99], dtype=np.float32)
                np.savez(p, state=z["state"], action=ac, rgb_jpeg=z["rgb_jpeg"])

            stats_unclamped = compute_train_only_normalization(
                tmp_path, manifest, splits["episodes"]["train"], action_clamp_train_bounds=False
            )
            stats_clamped = compute_train_only_normalization(
                tmp_path, manifest, splits["episodes"]["train"], action_clamp_train_bounds=True
            )
            self.assertFalse(stats_unclamped["action"].get("clamp_to_train_bounds", False))
            self.assertTrue(stats_clamped["action"]["clamp_to_train_bounds"])

            extreme_norm = torch.tensor([[-10.0, 10.0, -10.0, 10.0]], dtype=torch.float32)
            raw_unclamped = denormalize_actions(extreme_norm, stats_unclamped)[0]
            raw_clamped = denormalize_actions(extreme_norm, stats_clamped)[0]
            train_min = torch.tensor(stats_clamped["action"]["min"], dtype=torch.float32)
            train_max = torch.tensor(stats_clamped["action"]["max"], dtype=torch.float32)

            self.assertTrue(bool((raw_unclamped < train_min).any() or (raw_unclamped > train_max).any()))
            self.assertTrue(torch.allclose(raw_clamped, torch.tensor([train_min[0], train_max[1], train_min[2], train_max[3]])))
            self.assertGreater(float(train_min[2]), -0.90)
            self.assertLess(float(train_max[3]), 0.90)

    def test_stage3b_odom_augmentation_preserves_proprio_and_invariants(self) -> None:
        from two_scoop_act import STATE_LAYOUT_V1, apply_train_odom_augmentation

        rng = np.random.default_rng(123)
        states = np.zeros((32, STATE_DIM), dtype=np.float32)
        states[:, :19] = rng.normal(0.0, 0.5, size=(32, 19)).astype(np.float32)
        states[:, 19] = np.linspace(0.1, 0.8, 32, dtype=np.float32)
        states[:, 20] = np.linspace(-0.2, 0.2, 32, dtype=np.float32)
        states[:, 21] = np.linspace(-0.98, 0.98, 32, dtype=np.float32)
        states[:, 22] = states[:, 19] + 0.1

        aug = apply_train_odom_augmentation(states, rng, state_layout=STATE_LAYOUT_V2)
        self.assertTrue(np.allclose(aug[:, :19], states[:, :19]))
        self.assertFalse(np.allclose(aug[:, 19:23], states[:, 19:23]))
        self.assertTrue(bool(np.all(aug[:, 22] >= aug[:, 19] - 1e-6)))
        self.assertTrue(bool(np.all(np.abs(aug[:, 21]) <= 1.0)))

        with self.assertRaises(ValueError):
            apply_train_odom_augmentation(states, rng, state_layout=STATE_LAYOUT_V1)

    def test_stage3b_vision_augmentation_bounds_and_determinism(self) -> None:
        import torch
        from two_scoop_act import apply_train_vision_augmentation

        rng = np.random.default_rng(7)
        rgbs = rng.integers(30, 220, size=(8, IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
        g1 = torch.Generator(device="cpu").manual_seed(99)
        g2 = torch.Generator(device="cpu").manual_seed(99)
        out1 = apply_train_vision_augmentation(rgbs, device="cpu", generator=g1)
        out2 = apply_train_vision_augmentation(rgbs, device="cpu", generator=g2)

        self.assertEqual(tuple(out1.shape), (8, 3, IMAGE_HEIGHT, IMAGE_WIDTH))
        self.assertTrue(bool(torch.isfinite(out1).all()))
        self.assertGreaterEqual(float(out1.min()), 0.0)
        self.assertLessEqual(float(out1.max()), 1.0)
        self.assertTrue(torch.allclose(out1, out2))
        base = torch.as_tensor(rgbs).permute(0, 3, 1, 2).float() / 255.0
        self.assertGreater(float((out1 - base).abs().mean()), 0.02)

    def test_serve_resolve_checkpoint_path_falls_back_beside_report(self) -> None:
        from scripts.serve_two_scoop_act import resolve_checkpoint_path

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "repro_run"
            run_dir.mkdir()
            report_path = run_dir / "training_report.json"
            local_ckpt = run_dir / "best.pt"
            report_path.write_text("{}")
            local_ckpt.write_bytes(b"stub")

            stale_remote = "/nonexistent/old_machine/runs/repro_run/best.pt"
            self.assertEqual(resolve_checkpoint_path(report_path, stale_remote), local_ckpt.resolve())
            self.assertEqual(resolve_checkpoint_path(report_path, str(local_ckpt)), local_ckpt)


if __name__ == "__main__":
    unittest.main()
