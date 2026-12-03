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
    IMAGE_HEIGHT,
    IMAGE_KEY,
    IMAGE_WIDTH,
    STATE_DIM,
    TwoScoopLocalDataset,
    actor_inputs,
    build_parent_seed_splits,
    compute_train_only_normalization,
    denormalize_actions,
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


if __name__ == "__main__":
    unittest.main()
