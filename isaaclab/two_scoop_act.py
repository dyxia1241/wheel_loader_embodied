"""Shared data, split, normalization, and ACT policy utilities for V6 two-scoop local skills.

Strict anti-leakage guarantees:
1. Frozen evaluation seeds (42..46) are strictly forbidden in any training/val/test split.
2. Train / validation / test splits are grouped by parent episode `seed` so Trip 1 and
   Trip 2 windows from the same initial stone pile never cross split boundaries.
3. State and action normalization statistics are computed strictly from `train` frames only.
4. Action chunks never cross episode boundaries (tail steps are padded with the terminal
   action and marked in `action_is_pad`).
5. Both `rgb_and_robot_state` and `masked_rgb_and_robot_state` share identical contracts;
   only the post-normalized RGB tensor is zeroed in the masked ablation.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


# Must remain identical to wheel_loader_task.two_scoop_transfer_contract.FROZEN_EVAL_SEEDS
# without importing wheel_loader_task (which pulls in isaaclab, absent from env_act).
FROZEN_EVAL_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
MODES = ("rgb_and_robot_state", "masked_rgb_and_robot_state")
IMAGE_KEY = "observation.images.front"
STATE_DIM = 23
ACTION_DIM = 4
IMAGE_HEIGHT = 240
IMAGE_WIDTH = 320
FPS = 30

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_POLICY_CONFIG: dict[str, Any] = {
    "chunk_size": 30,
    "n_action_steps": 10,
    "vision_backbone": "resnet18",
    "pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1",
    "replace_final_stride_with_dilation": False,
    "pre_norm": False,
    "dim_model": 256,
    "n_heads": 8,
    "dim_feedforward": 1024,
    "feedforward_activation": "relu",
    "n_encoder_layers": 4,
    "n_decoder_layers": 1,
    "use_vae": True,
    "latent_dim": 32,
    "n_vae_encoder_layers": 4,
    "temporal_ensemble_coeff": None,
    "dropout": 0.1,
    "kl_weight": 10.0,
}


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_rgb_jpeg(raw: bytes | bytearray | memoryview) -> np.ndarray:
    with Image.open(io.BytesIO(bytes(raw))) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    if arr.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
        raise ValueError(f"Decoded RGB shape mismatch: expected {(IMAGE_HEIGHT, IMAGE_WIDTH, 3)}, got {arr.shape}.")
    return arr


def validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != "wheel_loader_two_scoop_local_demos_v1":
        raise ValueError(f"Unsupported demo manifest schema: {manifest.get('schema')!r}.")
    if manifest.get("state_dim") != STATE_DIM or manifest.get("action_dim") != ACTION_DIM:
        raise ValueError("Demo manifest state/action dimensions differ from V6 contract.")
    episodes = manifest.get("episodes", [])
    if not episodes:
        raise ValueError("Demo manifest contains zero verified episodes.")
    forbidden = {int(ep["seed"]) for ep in episodes}.intersection(FROZEN_EVAL_SEEDS)
    if forbidden:
        raise ValueError(f"Demo manifest contains forbidden frozen eval seeds: {sorted(forbidden)}.")
    indices = [int(ep["episode_index"]) for ep in episodes]
    if indices != list(range(len(episodes))):
        raise ValueError("Manifest episode indices must be contiguous 0..N-1.")


def build_parent_seed_splits(
    manifest: dict[str, Any],
    *,
    val_seed_count: int = 2,
    test_seed_count: int = 2,
    split_seed: int = 2026,
) -> dict[str, Any]:
    """Deterministically group episodes into disjoint parent-seed train/val/test splits."""
    validate_manifest(manifest)
    episodes = manifest["episodes"]
    seeds_sorted = sorted({int(ep["seed"]) for ep in episodes})
    needed = val_seed_count + test_seed_count + 4
    if len(seeds_sorted) < needed:
        raise ValueError(
            f"Need at least {needed} distinct non-eval seeds (4 train + {val_seed_count} val + {test_seed_count} test), "
            f"found {len(seeds_sorted)}."
        )

    rng = np.random.default_rng(int(split_seed))
    permuted = [int(s) for s in rng.permutation(seeds_sorted)]
    test_seeds = sorted(permuted[:test_seed_count])
    val_seeds = sorted(permuted[test_seed_count : test_seed_count + val_seed_count])
    train_seeds = sorted(permuted[test_seed_count + val_seed_count :])

    seed_to_split = {
        **{s: "train" for s in train_seeds},
        **{s: "validation" for s in val_seeds},
        **{s: "test" for s in test_seeds},
    }
    ep_splits: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for ep in episodes:
        ep_splits[seed_to_split[int(ep["seed"])]].append(int(ep["episode_index"]))

    assert not (set(train_seeds) & set(val_seeds))
    assert not (set(train_seeds) & set(test_seeds))
    assert not (set(val_seeds) & set(test_seeds))
    assert not (set(seeds_sorted) & set(FROZEN_EVAL_SEEDS))

    return {
        "split_seed": int(split_seed),
        "seeds": {"train": train_seeds, "validation": val_seeds, "test": test_seeds},
        "episodes": ep_splits,
    }


def compute_train_only_normalization(
    dataset_dir: Path,
    manifest: dict[str, Any],
    train_episode_indices: list[int],
) -> dict[str, dict[str, Any]]:
    """Compute state & action mean/std/min/max strictly from training episodes only."""
    validate_manifest(manifest)
    if not train_episode_indices:
        raise ValueError("train_episode_indices must be non-empty.")
    by_idx = {int(ep["episode_index"]): ep for ep in manifest["episodes"]}

    states_all: list[np.ndarray] = []
    actions_all: list[np.ndarray] = []
    for idx in train_episode_indices:
        ep = by_idx[int(idx)]
        data = np.load(dataset_dir / ep["file"], allow_pickle=True)
        st = np.asarray(data["state"], dtype=np.float64)
        ac = np.asarray(data["action"], dtype=np.float64)
        if st.ndim != 2 or st.shape[1] != STATE_DIM or ac.ndim != 2 or ac.shape[1] != ACTION_DIM or len(st) != len(ac):
            raise ValueError(f"Corrupt state/action arrays in {ep['file']}.")
        if not (np.isfinite(st).all() and np.isfinite(ac).all()):
            raise ValueError(f"Non-finite values in {ep['file']}.")
        states_all.append(st)
        actions_all.append(ac)

    st_cat = np.concatenate(states_all, axis=0)
    ac_cat = np.concatenate(actions_all, axis=0)

    def _summarize(arr: np.ndarray) -> dict[str, Any]:
        return {
            "count": int(arr.shape[0]),
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
        }

    return {
        "observation.state": _summarize(st_cat),
        "action": _summarize(ac_cat),
    }


class TwoScoopLocalDataset:
    """Fast in-memory JPEG-backed episode dataset for non-crossing ACT chunk sampling."""

    def __init__(
        self,
        dataset_dir: Path,
        manifest: dict[str, Any],
        episode_indices: list[int],
        *,
        chunk_size: int = 30,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.chunk_size = int(chunk_size)
        by_idx = {int(ep["episode_index"]): ep for ep in manifest["episodes"]}

        self.episode_indices: list[int] = [int(i) for i in episode_indices]
        self.episodes: list[dict[str, Any]] = []
        self.index_map: list[tuple[int, int]] = []

        for local_ep_id, ep_idx in enumerate(self.episode_indices):
            meta = by_idx[ep_idx]
            npz = np.load(self.dataset_dir / meta["file"], allow_pickle=True)
            states = np.asarray(npz["state"], dtype=np.float32)
            actions = np.asarray(npz["action"], dtype=np.float32)
            jpegs = [bytes(b) for b in npz["rgb_jpeg"]]
            n = len(states)
            if not (n == len(actions) == len(jpegs) and n > 0):
                raise ValueError(f"Mismatched episode lengths in {meta['file']}.")
            self.episodes.append(
                {
                    "episode_index": ep_idx,
                    "seed": int(meta["seed"]),
                    "trip_index": int(meta["trip_index"]),
                    "states": states,
                    "actions": actions,
                    "rgb_jpegs": jpegs,
                    "length": n,
                }
            )
            for frame_idx in range(n):
                self.index_map.append((local_ep_id, frame_idx))

    def __len__(self) -> int:
        return len(self.index_map)

    def get_item(self, flat_index: int) -> dict[str, Any]:
        local_ep_id, t = self.index_map[int(flat_index)]
        ep = self.episodes[local_ep_id]
        n = ep["length"]
        state = ep["states"][t]
        rgb = decode_rgb_jpeg(ep["rgb_jpegs"][t])

        # Slice chunk strictly within the current episode; pad tail with last action.
        end = min(n, t + self.chunk_size)
        valid_len = end - t
        chunk = np.empty((self.chunk_size, ACTION_DIM), dtype=np.float32)
        chunk[:valid_len] = ep["actions"][t:end]
        is_pad = np.zeros((self.chunk_size,), dtype=bool)
        if valid_len < self.chunk_size:
            chunk[valid_len:] = ep["actions"][n - 1]
            is_pad[valid_len:] = True

        return {
            "episode_index": ep["episode_index"],
            "frame_index": t,
            "state": state,
            "rgb": rgb,
            "action": chunk,
            "action_is_pad": is_pad,
        }


def make_policy_config(policy_values: dict[str, Any], device: str, *, load_backbone: bool = True):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig

    values = dict(policy_values)
    if not load_backbone:
        values["pretrained_backbone_weights"] = None
    return ACTConfig(
        **values,
        device=device,
        push_to_hub=False,
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
            IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, IMAGE_HEIGHT, IMAGE_WIDTH)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,)),
        },
    )


def actor_inputs(
    state,
    image,
    stats: dict[str, Any],
    mode: str,
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Normalize raw (23-D state, 240x320x3 uint8 RGB) for ACT; zero RGB in masked mode."""
    import torch

    if mode not in MODES:
        raise ValueError(f"Unknown ACT mode: {mode!r}. Expected one of {MODES}.")

    st = torch.as_tensor(state, device=device, dtype=torch.float32)
    img = torch.as_tensor(image, device=device)
    if st.ndim == 1:
        st = st.unsqueeze(0)
    if img.ndim == 3:
        if img.shape == (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
            img = img.permute(2, 0, 1)
        img = img.unsqueeze(0)
    elif img.ndim == 4 and img.shape[1:] == (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
        img = img.permute(0, 3, 1, 2)

    if img.dtype == torch.uint8:
        img = img.float() / 255.0
    else:
        img = img.float()

    if st.shape[1:] != (STATE_DIM,) or img.shape != (len(st), 3, IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError(f"ACT input shape mismatch: state={tuple(st.shape)}, img={tuple(img.shape)}.")
    if not bool(torch.isfinite(st).all() & torch.isfinite(img).all()):
        raise ValueError("Non-finite ACT input tensor.")
    if float(img.min()) < 0.0 or float(img.max()) > 1.00001:
        raise ValueError("RGB pixel values outside [0, 1].")

    s_mean = st.new_tensor(stats["observation.state"]["mean"])
    s_std = st.new_tensor(stats["observation.state"]["std"]).clamp_min(1e-6)
    st = (st - s_mean) / s_std

    i_mean = img.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    i_std = img.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    img = (img - i_mean) / i_std

    if mode == "masked_rgb_and_robot_state":
        img = torch.zeros_like(img)

    return {"observation.state": st, IMAGE_KEY: img}


def normalize_actions(actions, stats: dict[str, Any]):
    mean = actions.new_tensor(stats["action"]["mean"])
    std = actions.new_tensor(stats["action"]["std"]).clamp_min(1e-6)
    return (actions - mean) / std


def denormalize_actions(actions, stats: dict[str, Any]):
    mean = actions.new_tensor(stats["action"]["mean"])
    std = actions.new_tensor(stats["action"]["std"]).clamp_min(1e-6)
    return actions * std + mean


__all__ = [
    "ACTION_DIM",
    "DEFAULT_POLICY_CONFIG",
    "FPS",
    "IMAGE_HEIGHT",
    "IMAGE_KEY",
    "IMAGE_WIDTH",
    "MODES",
    "STATE_DIM",
    "TwoScoopLocalDataset",
    "actor_inputs",
    "build_parent_seed_splits",
    "canonical_sha256",
    "compute_train_only_normalization",
    "decode_rgb_jpeg",
    "denormalize_actions",
    "make_policy_config",
    "normalize_actions",
    "sha256_file",
    "validate_manifest",
]
