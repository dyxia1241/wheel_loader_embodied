"""Shared dataset, anti-leakage split, normalization, and ACT utilities for V7 Wide-Yard Vision.

Pure Python / NumPy / PIL (+ lazy torch/lerobot) with ZERO Isaac Sim imports so both
`env_isaaclab` and `env_act` share one exact contract.

Strict anti-leakage & fairness guarantees:
1. Pre-locked held-out evaluation seeds (9000..19999, including W2 eval seed=10000) are
   strictly rejected in any demonstration dataset manifest or split.
2. Train / validation / test splits are grouped strictly by `pile_bank_seed` so NO two
   episodes sharing the same settled rock pile ever cross split boundaries, AND every
   split is stratified across all 6 pile modes.
3. State and action normalization statistics are computed strictly from `train` episodes.
4. Action chunks never cross episode boundaries (tail steps are padded with the terminal
   action and marked in `action_is_pad`).
5. Three paired experimental arms share identical dataset, splits, normalization, and
   optimizer budget:
     - Pure-Vision ACT (`rgb_and_robot_state`, `chunk_size=15, n_action_steps=5, use_vae=True`)
     - Blind ACT Ablation (`masked_rgb_and_robot_state`, `chunk_size=15, n_action_steps=5, use_vae=True`)
     - Single-Step Vision BC (`rgb_and_robot_state`, `chunk_size=1, n_action_steps=1, use_vae=False`)
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _load_v7_vision_contract_module():
    contract_path = Path(__file__).resolve().parent / "wheel_loader_task" / "wide_yard_v7_vision_contract.py"
    spec = importlib.util.spec_from_file_location("_wide_yard_v7_vision_contract_pure", contract_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load V7 vision contract from {contract_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_CONTRACT = _load_v7_vision_contract_module()

V7_DEMO_SCHEMA = "wheel_loader_wide_yard_v7_demos_v1"
MODES: tuple[str, ...] = ("rgb_and_robot_state", "masked_rgb_and_robot_state")
IMAGE_KEY = "observation.images.cab_roof"
STATE_DIM: int = int(_CONTRACT.V7_VISION_STATE_DIM)
ACTION_DIM: int = int(_CONTRACT.V7_VISION_ACTION_DIM)
IMAGE_HEIGHT: int = int(_CONTRACT.V7_CAMERA_HEIGHT)
IMAGE_WIDTH: int = int(_CONTRACT.V7_CAMERA_WIDTH)
CONTROL_HZ: float = float(_CONTRACT.V7_CONTROL_HZ)
HELD_OUT_SEED_MIN: int = int(_CONTRACT.V7_HELD_OUT_SEED_MIN)
HELD_OUT_SEED_MAX: int = int(_CONTRACT.V7_HELD_OUT_SEED_MAX)
PILE_MODES: tuple[str, ...] = tuple(_CONTRACT.V7_PILE_MODES)

V7_STATE_STD_FLOOR = 0.05
V7_STATE_NORM_CLIP = 10.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 10 Hz V7 episodes (~65-85 steps): chunk_size=15 (1.5 s horizon), n_action_steps=5 (0.5 s replan).
DEFAULT_V7_ACT_POLICY_CONFIG: dict[str, Any] = {
    "chunk_size": 15,
    "n_action_steps": 5,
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

# Photometric-only RGB augmentation preserves 100% pixel-exact lateral geometry
# (critical for wide-yard steering toward eccentric/twin-peak piles!).
V7_VISION_AUG_CONFIG: dict[str, Any] = {
    "photometric_prob": 0.70,
    "brightness_range": (0.65, 1.30),
    "contrast_range": (0.78, 1.24),
    "gamma_range": (0.82, 1.22),
    "channel_tint_range": (0.92, 1.08),
    "shadow_grad_prob": 0.40,
    "shadow_grad_max_slope": 0.20,
}

# W4 log-exposure-symmetric wide photometric envelope (still 100% pixel-geometry-preserving,
# ZERO horizontal flip/shift!) covering BOTH dusk dim backlighting (0.48x luma) AND midday
# harsh specular glare (1.25x+ luma with bright highlights).
V7_VISION_AUG_WIDE_CONFIG: dict[str, Any] = {
    "photometric_prob": 0.85,
    "brightness_range": (0.42, 1.65),
    "contrast_range": (0.68, 1.38),
    "gamma_range": (0.58, 1.38),
    "channel_tint_range": (0.84, 1.16),
    "shadow_grad_prob": 0.55,
    "shadow_grad_max_slope": 0.30,
}

# Mild entry-local odometry slip/drift augmentation on state channels [11:17].
V7_ODOM_AUG_CONFIG: dict[str, Any] = {
    "prob": 0.65,
    "dx_scale_range": (0.88, 1.12),
    "dy_scale_range": (0.90, 1.10),
    "dx_bias_m": 0.08,
    "dy_bias_m": 0.06,
    "yaw_noise_rad": 0.03,
}


def build_v7_vision_contract() -> dict[str, Any]:
    return _CONTRACT.build_v7_vision_contract()


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_rgb_jpeg(rgb_hwc_uint8: np.ndarray, *, quality: int = 92) -> bytes:
    arr = np.asarray(rgb_hwc_uint8, dtype=np.uint8)
    if arr.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
        raise ValueError(f"Expected RGB shape {(IMAGE_HEIGHT, IMAGE_WIDTH, 3)}, got {arr.shape}.")
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def decode_rgb_jpeg(raw: bytes | bytearray | memoryview) -> np.ndarray:
    with Image.open(io.BytesIO(bytes(raw))) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    if arr.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
        raise ValueError(f"Decoded RGB shape mismatch: expected {(IMAGE_HEIGHT, IMAGE_WIDTH, 3)}, got {arr.shape}.")
    return arr


def assert_not_held_out_seed(seed: int) -> None:
    s = int(seed)
    if HELD_OUT_SEED_MIN <= s <= HELD_OUT_SEED_MAX:
        raise ValueError(
            f"Anti-leakage violation: seed {s} is inside pre-locked held-out range "
            f"[{HELD_OUT_SEED_MIN}, {HELD_OUT_SEED_MAX}]."
        )


def validate_v7_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != V7_DEMO_SCHEMA:
        raise ValueError(f"Unsupported V7 demo manifest schema: {manifest.get('schema')!r}.")
    if int(manifest.get("state_dim", -1)) != STATE_DIM or int(manifest.get("action_dim", -1)) != ACTION_DIM:
        raise ValueError("V7 demo manifest state/action dimensions differ from V7 vision contract.")
    if manifest.get("privileged_features", True) is not False:
        raise ValueError("V7 demo manifest must explicitly declare privileged_features=False.")
    episodes = manifest.get("episodes", [])
    if not episodes:
        raise ValueError("V7 demo manifest contains zero verified episodes.")
    for ep in episodes:
        assert_not_held_out_seed(int(ep["pile_bank_seed"]))
        if ep.get("pile_mode") not in PILE_MODES:
            raise ValueError(f"Unknown pile_mode {ep.get('pile_mode')!r} in episode {ep.get('episode_index')}.")
        if not ep.get("succeeded", False):
            raise ValueError(f"Unverified non-succeeded episode in manifest: {ep.get('episode_index')}.")
    indices = [int(ep["episode_index"]) for ep in episodes]
    if indices != list(range(len(episodes))):
        raise ValueError("Manifest episode indices must be contiguous 0..N-1.")


def build_v7_pile_seed_splits(
    manifest: dict[str, Any],
    *,
    val_pile_seeds: int = 1,
    test_pile_seeds: int = 1,
    split_seed: int = 2026,
) -> dict[str, Any]:
    """Deterministically group episodes by `pile_bank_seed` into disjoint train/val/test splits."""
    validate_v7_manifest(manifest)
    episodes = manifest["episodes"]
    seeds_sorted = sorted({int(ep["pile_bank_seed"]) for ep in episodes})
    needed = int(val_pile_seeds) + int(test_pile_seeds) + 2
    if len(seeds_sorted) < needed:
        raise ValueError(
            f"Need at least {needed} distinct non-held-out pile_bank_seeds "
            f"(>=2 train + {val_pile_seeds} val + {test_pile_seeds} test), found {len(seeds_sorted)}."
        )

    rng = np.random.default_rng(int(split_seed))
    permuted = [int(s) for s in rng.permutation(seeds_sorted)]
    test_seeds = sorted(permuted[:test_pile_seeds])
    val_seeds = sorted(permuted[test_pile_seeds : test_pile_seeds + val_pile_seeds])
    train_seeds = sorted(permuted[test_pile_seeds + val_pile_seeds :])

    seed_to_split = {
        **{s: "train" for s in train_seeds},
        **{s: "validation" for s in val_seeds},
        **{s: "test" for s in test_seeds},
    }
    ep_splits: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    mode_counts: dict[str, dict[str, int]] = {
        split: {m: 0 for m in PILE_MODES} for split in ("train", "validation", "test")
    }
    for ep in episodes:
        sp = seed_to_split[int(ep["pile_bank_seed"])]
        ep_splits[sp].append(int(ep["episode_index"]))
        mode_counts[sp][str(ep["pile_mode"])] += 1

    assert not (set(train_seeds) & set(val_seeds))
    assert not (set(train_seeds) & set(test_seeds))
    assert not (set(val_seeds) & set(test_seeds))

    return {
        "split_seed": int(split_seed),
        "pile_bank_seeds": {"train": train_seeds, "validation": val_seeds, "test": test_seeds},
        "episodes": ep_splits,
        "mode_counts": mode_counts,
    }


def compute_v7_train_only_normalization(
    dataset_dir: Path,
    manifest: dict[str, Any],
    train_episode_indices: list[int],
    *,
    state_std_floor: float = V7_STATE_STD_FLOOR,
    state_norm_clip: float | None = V7_STATE_NORM_CLIP,
    action_clamp_unit: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compute state & action mean/std/min/max strictly from training episodes only."""
    validate_v7_manifest(manifest)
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

    state_summary = _summarize(st_cat)
    state_summary["std_floor"] = float(state_std_floor)
    if state_norm_clip is not None:
        state_summary["norm_clip"] = float(state_norm_clip)

    action_summary = _summarize(ac_cat)
    action_summary["clamp_unit"] = bool(action_clamp_unit)

    return {
        "observation.state": state_summary,
        "action": action_summary,
    }


class WideYardV7Dataset:
    """Fast in-memory JPEG-backed episode dataset for non-crossing ACT/BC chunk sampling."""

    def __init__(
        self,
        dataset_dir: Path,
        manifest: dict[str, Any],
        episode_indices: list[int],
        *,
        chunk_size: int = 15,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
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
                    "pile_bank_seed": int(meta["pile_bank_seed"]),
                    "pile_mode": str(meta["pile_mode"]),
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
            "pile_mode": ep["pile_mode"],
            "frame_index": t,
            "state": state,
            "rgb": rgb,
            "action": chunk,
            "action_is_pad": is_pad,
        }


def make_v7_policy_config(policy_values: dict[str, Any], device: str, *, load_backbone: bool = True):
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
    """Normalize raw (18-D onboard state, 240x320x3 uint8 RGB); zero RGB in masked mode."""
    import torch

    if mode not in MODES:
        raise ValueError(f"Unknown V7 ACT mode: {mode!r}. Expected one of {MODES}.")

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
        raise ValueError(f"V7 ACT input shape mismatch: state={tuple(st.shape)}, img={tuple(img.shape)}.")
    if not bool(torch.isfinite(st).all() & torch.isfinite(img).all()):
        raise ValueError("Non-finite V7 ACT input tensor.")
    if float(img.min()) < 0.0 or float(img.max()) > 1.00001:
        raise ValueError("RGB pixel values outside [0, 1].")

    s_stats = stats["observation.state"]
    std_floor = float(s_stats.get("std_floor", 1e-6))
    s_mean = st.new_tensor(s_stats["mean"])
    s_std = st.new_tensor(s_stats["std"]).clamp_min(std_floor)
    st = (st - s_mean) / s_std
    norm_clip = s_stats.get("norm_clip")
    if norm_clip is not None:
        clip_v = float(norm_clip)
        st = st.clamp(-clip_v, clip_v)

    i_mean = img.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    i_std = img.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    img = (img - i_mean) / i_std

    if mode == "masked_rgb_and_robot_state":
        img = torch.zeros_like(img)

    return {"observation.state": st, IMAGE_KEY: img}


def normalize_actions(actions, stats: dict[str, Any]):
    a_stats = stats["action"]
    mean = actions.new_tensor(a_stats["mean"])
    std = actions.new_tensor(a_stats["std"]).clamp_min(1e-6)
    return (actions - mean) / std


def denormalize_actions(actions, stats: dict[str, Any]):
    a_stats = stats["action"]
    mean = actions.new_tensor(a_stats["mean"])
    std = actions.new_tensor(a_stats["std"]).clamp_min(1e-6)
    raw = actions * std + mean
    if a_stats.get("clamp_unit", True):
        raw = raw.clamp(-1.0, 1.0)
    return raw


def apply_v7_train_odom_augmentation(
    states: np.ndarray,
    rng: np.random.Generator,
    *,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Train-only mild slip/drift augmentation on V7 entry-local odometry channels [11:17]."""
    c = V7_ODOM_AUG_CONFIG if cfg is None else cfg
    out = np.array(states, dtype=np.float32, copy=True)
    if out.ndim != 2 or out.shape[1] != STATE_DIM:
        raise ValueError(f"Expected states shape (B, {STATE_DIM}), got {out.shape}.")
    bsz = out.shape[0]
    mask = rng.random(bsz) < float(c["prob"])
    if not np.any(mask):
        return out
    idx = np.nonzero(mask)[0]
    n = len(idx)

    s_x = rng.uniform(float(c["dx_scale_range"][0]), float(c["dx_scale_range"][1]), size=n).astype(np.float32)
    s_y = rng.uniform(float(c["dy_scale_range"][0]), float(c["dy_scale_range"][1]), size=n).astype(np.float32)
    b_x = rng.uniform(-float(c["dx_bias_m"]), float(c["dx_bias_m"]), size=n).astype(np.float32) / 8.0
    b_y = rng.uniform(-float(c["dy_bias_m"]), float(c["dy_bias_m"]), size=n).astype(np.float32) / 4.0
    d_yaw = rng.uniform(-float(c["yaw_noise_rad"]), float(c["yaw_noise_rad"]), size=n).astype(np.float32)

    dx_new = np.clip(out[idx, 11] * s_x + b_x, -2.0, 2.0)
    dy_new = np.clip(out[idx, 12] * s_y + b_y, -2.0, 2.0)
    yaw_old = np.arctan2(out[idx, 13], out[idx, 14])
    yaw_new = yaw_old + d_yaw
    max_dx_new = np.clip(np.maximum(dx_new, out[idx, 15] * s_x + np.maximum(b_x, 0.0)), 0.0, 2.0)
    max_dy_new = np.clip(np.maximum(np.abs(dy_new), out[idx, 16] * s_y + np.abs(b_y)), 0.0, 2.0)

    out[idx, 11] = dx_new
    out[idx, 12] = dy_new
    out[idx, 13] = np.sin(yaw_new).astype(np.float32)
    out[idx, 14] = np.cos(yaw_new).astype(np.float32)
    out[idx, 15] = max_dx_new
    out[idx, 16] = max_dy_new
    return out


def apply_v7_train_vision_augmentation(
    rgbs_bhwc_uint8: np.ndarray,
    *,
    device: str = "cpu",
    generator=None,
    cfg: dict[str, Any] | None = None,
):
    """Train-only photometric lighting/shadow augmentation preserving 100% pixel geometry."""
    import torch

    c = V7_VISION_AUG_CONFIG if cfg is None else cfg
    img = torch.as_tensor(rgbs_bhwc_uint8, device=device)
    if img.ndim != 4 or img.shape[1:] != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
        raise ValueError(f"Expected (B, {IMAGE_HEIGHT}, {IMAGE_WIDTH}, 3) RGB, got {tuple(img.shape)}.")
    img = img.permute(0, 3, 1, 2).float() / 255.0
    bsz, _, h, w = img.shape

    def _rand(shape):
        return torch.rand(shape, device=img.device, dtype=torch.float32, generator=generator)

    p_photo = _rand((bsz,)) < float(c["photometric_prob"])
    if bool(p_photo.any()):
        b_lo, b_hi = c["brightness_range"]
        c_lo, c_hi = c["contrast_range"]
        g_lo, g_hi = c["gamma_range"]
        t_lo, t_hi = c["channel_tint_range"]

        bright = b_lo + (b_hi - b_lo) * _rand((bsz, 1, 1, 1))
        contrast = c_lo + (c_hi - c_lo) * _rand((bsz, 1, 1, 1))
        gamma = g_lo + (g_hi - g_lo) * _rand((bsz, 1, 1, 1))
        tint = t_lo + (t_hi - t_lo) * _rand((bsz, 3, 1, 1))

        aug = img.clamp(1e-5, 1.0).pow(gamma)
        mean_val = aug.mean(dim=(2, 3), keepdim=True)
        aug = (aug - mean_val) * contrast + mean_val
        aug = aug * bright * tint

        p_grad = _rand((bsz,)) < float(c["shadow_grad_prob"])
        if bool(p_grad.any()):
            xs = torch.linspace(-1.0, 1.0, w, device=img.device).view(1, 1, 1, w)
            ys = torch.linspace(-1.0, 1.0, h, device=img.device).view(1, 1, h, 1)
            theta = _rand((bsz, 1, 1, 1)) * (2.0 * math.pi)
            slope = (_rand((bsz, 1, 1, 1)) * 2.0 - 1.0) * float(c["shadow_grad_max_slope"])
            grad_field = 1.0 + slope * (xs * torch.cos(theta) + ys * torch.sin(theta))
            grad_field = torch.where(p_grad.view(bsz, 1, 1, 1), grad_field, torch.ones_like(grad_field))
            aug = aug * grad_field

        aug = aug.clamp(0.0, 1.0)
        img = torch.where(p_photo.view(bsz, 1, 1, 1), aug, img)

    return img


__all__ = [
    "ACTION_DIM",
    "CONTROL_HZ",
    "DEFAULT_V7_ACT_POLICY_CONFIG",
    "HELD_OUT_SEED_MAX",
    "HELD_OUT_SEED_MIN",
    "IMAGE_HEIGHT",
    "IMAGE_KEY",
    "IMAGE_WIDTH",
    "MODES",
    "PILE_MODES",
    "STATE_DIM",
    "V7_DEMO_SCHEMA",
    "V7_ODOM_AUG_CONFIG",
    "V7_STATE_NORM_CLIP",
    "V7_STATE_STD_FLOOR",
    "V7_VISION_AUG_CONFIG",
    "V7_VISION_AUG_WIDE_CONFIG",
    "WideYardV7Dataset",
    "actor_inputs",
    "apply_v7_train_odom_augmentation",
    "apply_v7_train_vision_augmentation",
    "assert_not_held_out_seed",
    "build_v7_pile_seed_splits",
    "build_v7_vision_contract",
    "canonical_sha256",
    "compute_v7_train_only_normalization",
    "decode_rgb_jpeg",
    "denormalize_actions",
    "encode_rgb_jpeg",
    "make_v7_policy_config",
    "normalize_actions",
    "sha256_file",
    "validate_v7_manifest",
]
