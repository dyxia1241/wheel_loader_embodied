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


if __name__ == "__main__":
    unittest.main()
