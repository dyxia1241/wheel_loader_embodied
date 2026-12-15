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
STATE_LAYOUT_V1 = "proprio23_with_prev_action"
STATE_LAYOUT_V2 = "proprio19_entry_odom4"
STATE_LAYOUTS = (STATE_LAYOUT_V1, STATE_LAYOUT_V2)
SUPPORTED_DEMO_SCHEMAS = (
    "wheel_loader_two_scoop_local_demos_v1",
    "wheel_loader_two_scoop_local_demos_v2",
)
V2_STATE_STD_FLOOR = 0.05
V2_STATE_NORM_CLIP = 10.0
IMAGE_KEY = "observation.images.front"
STATE_DIM = 23
ACTION_DIM = 4
IMAGE_HEIGHT = 240
IMAGE_WIDTH = 320
FPS = 30


class EntryLocalOdometryTracker:
    """Strictly deployable local odometry relative to scoop-skill entry pose.

    Replaces the causal-confusion `prev_action` tail (`raw_state[19:23]`) with four
    wheel/IMU-observable signals latched when `EXECUTE_SCOOP_SKILL` begins:
      1. `dx_local / 4.0`: forward progress along entry heading (m)
      2. `dy_local / 1.0`: lateral offset from entry line (m)
      3. `sin(dyaw_local)`: yaw deviation from entry heading
      4. `max_dx_local / 4.0`: peak forward progress reached in this attempt (m)
    Zero global map coordinates and zero privileged pile/stone information.
    """

    def __init__(self) -> None:
        self._origin_xy: tuple[float, float] | None = None
        self._heading_xy: tuple[float, float] = (1.0, 0.0)
        self.max_dx_m: float = 0.0
        self.last_dx_m: float = 0.0

    def reset(self, root_xy: tuple[float, float], forward_xy: tuple[float, float]) -> None:
        fx, fy = float(forward_xy[0]), float(forward_xy[1])
        norm = float(np.hypot(fx, fy))
        if norm < 1e-6:
            hx, hy = 1.0, 0.0
        else:
            hx, hy = fx / norm, fy / norm
        self._origin_xy = (float(root_xy[0]), float(root_xy[1]))
        self._heading_xy = (hx, hy)
        self.max_dx_m = 0.0
        self.last_dx_m = 0.0

    def build_v2_state(
        self,
        raw_state_23: np.ndarray,
        root_xy: tuple[float, float],
    ) -> np.ndarray:
        raw = np.asarray(raw_state_23, dtype=np.float32)
        if raw.shape != (STATE_DIM,):
            raise ValueError(f"Expected raw state shape ({STATE_DIM},), got {raw.shape}.")
        if self._origin_xy is None:
            self.reset(root_xy, (float(raw[6]), float(raw[7])))
        x0, y0 = self._origin_xy
        hx, hy = self._heading_xy
        rx = float(root_xy[0]) - x0
        ry = float(root_xy[1]) - y0
        dx_local = rx * hx + ry * hy
        dy_local = -rx * hy + ry * hx

        fx, fy = float(raw[6]), float(raw[7])
        fnorm = float(np.hypot(fx, fy))
        if fnorm < 1e-6:
            sin_dyaw = 0.0
        else:
            cx, cy = fx / fnorm, fy / fnorm
            sin_dyaw = float(np.clip(hx * cy - hy * cx, -1.0, 1.0))

        if dx_local > self.max_dx_m:
            self.max_dx_m = float(dx_local)
        self.last_dx_m = float(dx_local)

        out = np.empty((STATE_DIM,), dtype=np.float32)
        out[:19] = raw[:19]
        out[19] = float(dx_local) / 4.0
        out[20] = float(dy_local) / 1.0
        out[21] = sin_dyaw
        out[22] = float(self.max_dx_m) / 4.0
        return out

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


def manifest_state_layout(manifest: dict[str, Any]) -> str:
    layout = str(manifest.get("state_layout", STATE_LAYOUT_V1))
    if layout not in STATE_LAYOUTS:
        raise ValueError(f"Unsupported manifest state_layout: {layout!r}. Expected one of {STATE_LAYOUTS}.")
    return layout


def validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") not in SUPPORTED_DEMO_SCHEMAS:
        raise ValueError(f"Unsupported demo manifest schema: {manifest.get('schema')!r}.")
    manifest_state_layout(manifest)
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
    *,
    state_std_floor: float = 1e-6,
    state_norm_clip: float | None = None,
    action_clamp_train_bounds: bool = False,
) -> dict[str, dict[str, Any]]:
    """Compute state & action mean/std/min/max strictly from training episodes only."""
    validate_manifest(manifest)
    if not train_episode_indices:
        raise ValueError("train_episode_indices must be non-empty.")
    if state_std_floor <= 0.0:
        raise ValueError(f"state_std_floor must be positive, got {state_std_floor}.")
    if state_norm_clip is not None and state_norm_clip <= 0.0:
        raise ValueError(f"state_norm_clip must be positive when set, got {state_norm_clip}.")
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
    if action_clamp_train_bounds:
        action_summary["clamp_to_train_bounds"] = True

    return {
        "observation.state": state_summary,
        "action": action_summary,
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


STAGE3B_VISION_AUG_CONFIG: dict[str, Any] = {
    "photometric_prob": 0.80,
    "brightness_range": (0.35, 1.35),
    "contrast_range": (0.70, 1.30),
    "gamma_range": (0.75, 1.35),
    "channel_tint_range": (0.88, 1.12),
    "shadow_grad_prob": 0.50,
    "shadow_grad_max_slope": 0.28,
    "affine_prob": 0.75,
    "max_rot_deg": 4.0,
    "max_translate_frac": 0.06,
    "scale_range": (0.93, 1.07),
}

STAGE3B_ODOM_AUG_CONFIG: dict[str, Any] = {
    "prob": 0.75,
    "dx_scale_range": (0.80, 1.22),
    "dy_scale_range": (0.85, 1.15),
    "dx_bias_m": 0.08,
    "dy_bias_m": 0.08,
    "sin_dyaw_noise": 0.06,
}


def apply_train_odom_augmentation(
    states: np.ndarray,
    rng: np.random.Generator,
    *,
    state_layout: str = STATE_LAYOUT_V2,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Train-only slip/drift augmentation on V2 entry-local odometry channels [19:23]."""
    if state_layout != STATE_LAYOUT_V2:
        raise ValueError(f"Odometry augmentation requires {STATE_LAYOUT_V2}, got {state_layout!r}.")
    c = STAGE3B_ODOM_AUG_CONFIG if cfg is None else cfg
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
    b_x = rng.uniform(-float(c["dx_bias_m"]), float(c["dx_bias_m"]), size=n).astype(np.float32) / 4.0
    b_y = rng.uniform(-float(c["dy_bias_m"]), float(c["dy_bias_m"]), size=n).astype(np.float32) / 1.0
    n_yaw = rng.uniform(-float(c["sin_dyaw_noise"]), float(c["sin_dyaw_noise"]), size=n).astype(np.float32)

    dx_new = out[idx, 19] * s_x + b_x
    max_dx_new = np.maximum(dx_new, out[idx, 22] * s_x + np.maximum(b_x, 0.0))
    dy_new = out[idx, 20] * s_y + b_y
    yaw_new = np.clip(out[idx, 21] + n_yaw, -1.0, 1.0)

    out[idx, 19] = dx_new
    out[idx, 20] = dy_new
    out[idx, 21] = yaw_new
    out[idx, 22] = max_dx_new
    return out


def apply_train_vision_augmentation(
    rgbs_bhwc_uint8: np.ndarray,
    *,
    device: str = "cpu",
    generator=None,
    cfg: dict[str, Any] | None = None,
):
    """Train-only photometric (dim/low-sun/tint/shadow) + mild camera-mount affine augmentation.

    Accepts ``(B, H, W, 3)`` uint8 RGB and returns ``(B, 3, H, W)`` float32 in ``[0, 1]``.
    """
    import math as _math
    import torch
    import torch.nn.functional as F

    c = STAGE3B_VISION_AUG_CONFIG if cfg is None else cfg
    img = torch.as_tensor(rgbs_bhwc_uint8, device=device)
    if img.ndim != 4 or img.shape[1:] != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
        raise ValueError(f"Expected (B, {IMAGE_HEIGHT}, {IMAGE_WIDTH}, 3) RGB, got {tuple(img.shape)}.")
    img = img.permute(0, 3, 1, 2).float() / 255.0
    bsz, _, h, w = img.shape

    def _rand(shape):
        return torch.rand(shape, device=img.device, dtype=torch.float32, generator=generator)

    # 1. Photometric lighting & directional shadow gradient
    p_photo = _rand((bsz,)) < float(c["photometric_prob"])
    if bool(p_photo.any()):
        b_lo, b_hi = c["brightness_range"]
        c_lo, c_hi = c["contrast_range"]
        g_lo, g_hi = c["gamma_range"]
        t_lo, t_hi = c["channel_tint_range"]

        bright = (b_lo + (b_hi - b_lo) * _rand((bsz, 1, 1, 1)))
        contrast = (c_lo + (c_hi - c_lo) * _rand((bsz, 1, 1, 1)))
        gamma = (g_lo + (g_hi - g_lo) * _rand((bsz, 1, 1, 1)))
        tint = (t_lo + (t_hi - t_lo) * _rand((bsz, 3, 1, 1)))

        aug = img.clamp(1e-5, 1.0).pow(gamma)
        mean_val = aug.mean(dim=(2, 3), keepdim=True)
        aug = (aug - mean_val) * contrast + mean_val
        aug = aug * bright * tint

        # Directional low-sun shadow / illumination gradient across the frame
        p_grad = _rand((bsz,)) < float(c["shadow_grad_prob"])
        if bool(p_grad.any()):
            xs = torch.linspace(-1.0, 1.0, w, device=img.device).view(1, 1, 1, w)
            ys = torch.linspace(-1.0, 1.0, h, device=img.device).view(1, 1, h, 1)
            theta = _rand((bsz, 1, 1, 1)) * (2.0 * _math.pi)
            slope = (_rand((bsz, 1, 1, 1)) * 2.0 - 1.0) * float(c["shadow_grad_max_slope"])
            grad_field = 1.0 + slope * (xs * torch.cos(theta) + ys * torch.sin(theta))
            grad_field = torch.where(p_grad.view(bsz, 1, 1, 1), grad_field, torch.ones_like(grad_field))
            aug = aug * grad_field

        aug = aug.clamp(0.0, 1.0)
        img = torch.where(p_photo.view(bsz, 1, 1, 1), aug, img)

    # 2. Mild camera-mount affine jitter (rotation, translation, zoom; border-padded)
    p_aff = _rand((bsz,)) < float(c["affine_prob"])
    if bool(p_aff.any()):
        max_rad = _math.radians(float(c["max_rot_deg"]))
        max_tr = float(c["max_translate_frac"]) * 2.0  # normalized [-1, 1] grid span = 2.0
        s_lo, s_hi = c["scale_range"]

        angles = (_rand((bsz,)) * 2.0 - 1.0) * max_rad
        scales = s_lo + (s_hi - s_lo) * _rand((bsz,))
        tx = (_rand((bsz,)) * 2.0 - 1.0) * max_tr
        ty = (_rand((bsz,)) * 2.0 - 1.0) * max_tr

        angles = torch.where(p_aff, angles, torch.zeros_like(angles))
        scales = torch.where(p_aff, scales, torch.ones_like(scales))
        tx = torch.where(p_aff, tx, torch.zeros_like(tx))
        ty = torch.where(p_aff, ty, torch.zeros_like(ty))

        inv_s = 1.0 / scales
        cos_a = torch.cos(angles) * inv_s
        sin_a = torch.sin(angles) * inv_s
        theta_mat = torch.zeros((bsz, 2, 3), device=img.device, dtype=torch.float32)
        theta_mat[:, 0, 0] = cos_a
        theta_mat[:, 0, 1] = -sin_a
        theta_mat[:, 0, 2] = tx
        theta_mat[:, 1, 0] = sin_a
        theta_mat[:, 1, 1] = cos_a
        theta_mat[:, 1, 2] = ty

        grid = F.affine_grid(theta_mat, size=img.size(), align_corners=False)
        img = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)

    return img


def normalize_actions(actions, stats: dict[str, Any]):
    mean = actions.new_tensor(stats["action"]["mean"])
    std = actions.new_tensor(stats["action"]["std"]).clamp_min(1e-6)
    return (actions - mean) / std


def denormalize_actions(actions, stats: dict[str, Any]):
    ac_stats = stats["action"]
    mean = actions.new_tensor(ac_stats["mean"])
    std = actions.new_tensor(ac_stats["std"]).clamp_min(1e-6)
    decoded = actions * std + mean
    if ac_stats.get("clamp_to_train_bounds", False):
        lo = actions.new_tensor(ac_stats["min"])
        hi = actions.new_tensor(ac_stats["max"])
        decoded = decoded.clamp(min=lo, max=hi)
    return decoded


def should_trigger_dagger_takeover(
    step_index: int,
    *,
    max_dx_local_m: float,
    boom_rad: float,
    entry_stall_step: int = 90,
    entry_min_dx_m: float = 1.15,
    late_stall_step: int = 240,
    lift_boom_threshold_rad: float = 0.28,
) -> str | None:
    """Return takeover reason if the vision student stalled, else None."""
    if step_index >= int(entry_stall_step) and float(max_dx_local_m) < float(entry_min_dx_m):
        return "entry_stall"
    if step_index >= int(late_stall_step) and float(boom_rad) < float(lift_boom_threshold_rad):
        return "late_lift_stall"
    return None


def trim_dagger_stall_window(
    total_steps: int,
    takeover_step: int | None,
    *,
    pre_takeover_keep: int = 0,
    post_takeover_skip: int = 0,
    min_kept_frames: int = 0,
) -> int:
    """Return inclusive start frame index for chunk-coherent HG-DAgger recovery.

    Strict HG-DAgger defaults to `pre_takeover_keep=0` so ACT chunks never train
    on student-executed stall frames before teacher takeover. `post_takeover_skip`
    can additionally skip the first action-repeat tick when teacher prev_action
    carried over from the stalled student.
    """
    if takeover_step is None:
        return 0
    keep = max(0, int(pre_takeover_keep))
    skip = max(0, int(post_takeover_skip))
    start = max(0, int(takeover_step) - keep + skip)
    if int(min_kept_frames) > 0 and int(total_steps) >= int(min_kept_frames):
        start = min(start, int(total_steps) - int(min_kept_frames))
    return min(start, max(0, int(total_steps)))


def curate_hg_dagger_post_takeover_dataset(
    source_dir: Path,
    output_dir: Path,
    *,
    post_takeover_skip: int = 3,
    min_kept_frames: int = 60,
) -> dict[str, Any]:
    """Curate a DAgger dataset to pure post-takeover teacher recovery trajectories.

    Non-takeover episodes are symlinked verbatim; takeover episodes are sliced so
    only frames at or after `(takeover_step - prior_trim + post_takeover_skip)`
    remain, eliminating pre-takeover stall frames and `prev_action` carryover.
    """
    import os

    src_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir).resolve()
    episodes_out = output_dir / "episodes"
    episodes_out.mkdir(parents=True, exist_ok=True)

    manifest_path = src_dir / "manifest.json"
    src_manifest = json.loads(manifest_path.read_text())
    validate_manifest(src_manifest)

    curated_episodes: list[dict[str, Any]] = []
    trimmed_takeovers = 0
    dropped_frames = 0

    for ep in src_manifest["episodes"]:
        src_ep_path = (src_dir / ep["file"]).resolve()
        if not src_ep_path.exists():
            raise FileNotFoundError(f"Missing source episode file: {src_ep_path}")
        ep_name = Path(ep["file"]).name
        dst_ep_path = episodes_out / ep_name
        if dst_ep_path.exists() or dst_ep_path.is_symlink():
            dst_ep_path.unlink()

        entry = dict(ep)
        tk_step = ep.get("dagger_takeover_step")
        if tk_step is None:
            os.symlink(src_ep_path, dst_ep_path)
        else:
            prior_trim = int(ep.get("dagger_trimmed_frames") or 0)
            local_tk = max(0, int(tk_step) - prior_trim)
            with np.load(src_ep_path, allow_pickle=True) as data:
                total_local = int(data["action"].shape[0])
                slice_start = trim_dagger_stall_window(
                    total_local,
                    local_tk,
                    pre_takeover_keep=0,
                    post_takeover_skip=int(post_takeover_skip),
                    min_kept_frames=int(min_kept_frames),
                )
                sliced = {k: data[k][slice_start:] for k in data.files}
            np.savez(dst_ep_path, **sliced)
            new_frames = int(sliced["action"].shape[0])
            dropped_frames += int(slice_start)
            trimmed_takeovers += 1
            entry["frames"] = new_frames
            entry["dagger_trimmed_frames"] = prior_trim + int(slice_start)
            entry["dagger_post_takeover_skip"] = int(post_takeover_skip)
        curated_episodes.append(entry)

    curated_manifest = dict(src_manifest)
    curated_manifest["curated_from"] = {
        "name": src_dir.name,
        "dir": str(src_dir),
        "manifest_sha256": sha256_file(manifest_path),
        "post_takeover_skip": int(post_takeover_skip),
        "trimmed_takeover_episodes": int(trimmed_takeovers),
        "dropped_contaminated_frames": int(dropped_frames),
    }
    curated_manifest["total_episodes"] = len(curated_episodes)
    curated_manifest["total_frames"] = int(sum(int(ep["frames"]) for ep in curated_episodes))
    curated_manifest["episodes"] = curated_episodes
    validate_manifest(curated_manifest)
    (output_dir / "manifest.json").write_text(json.dumps(curated_manifest, indent=2) + "\n")
    return curated_manifest


def merge_demo_datasets(
    source_dirs: list[Path],
    output_dir: Path,
    *,
    allow_overlapping_seeds: bool = False,
) -> dict[str, Any]:
    """Merge multiple verified local-demo datasets into one manifest via symlinks."""
    import os

    if not source_dirs:
        raise ValueError("source_dirs must be non-empty.")

    output_dir = output_dir.resolve()
    episodes_out = output_dir / "episodes"
    episodes_out.mkdir(parents=True, exist_ok=True)

    merged_episodes: list[dict[str, Any]] = []
    processed_seeds: set[int] = set()
    seen_seeds: set[int] = set()
    sources_meta: list[dict[str, Any]] = []
    base_manifest: dict[str, Any] | None = None

    for src_idx, raw_dir in enumerate(source_dirs):
        src_dir = Path(raw_dir).resolve()
        manifest_path = src_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        validate_manifest(manifest)

        if base_manifest is None:
            base_manifest = manifest
        else:
            for key in ("schema", "state_layout", "frozen_contract_sha256", "state_dim", "action_dim"):
                if manifest.get(key) != base_manifest.get(key):
                    raise ValueError(
                        f"Incompatible {key} across demo datasets: "
                        f"{manifest.get(key)!r} vs {base_manifest.get(key)!r}."
                    )

        src_seeds = {int(ep["seed"]) for ep in manifest["episodes"]}
        overlap = seen_seeds.intersection(src_seeds)
        if overlap and not allow_overlapping_seeds:
            raise ValueError(
                f"Overlapping parent seeds across merged datasets: {sorted(overlap)}."
            )
        seen_seeds.update(src_seeds)
        processed_seeds.update(int(s) for s in manifest.get("processed_seeds", src_seeds))

        for ep in manifest["episodes"]:
            src_ep_path = (src_dir / ep["file"]).resolve()
            if not src_ep_path.exists():
                raise FileNotFoundError(f"Missing source episode file: {src_ep_path}")
            new_idx = len(merged_episodes)
            ep_name = (
                f"ep_{new_idx:04d}_s{src_idx}_seed{int(ep['seed'])}"
                f"_trip{int(ep.get('trip_index', 1))}_att{int(ep.get('attempt_index', 1))}.npz"
            )
            dst_ep_path = episodes_out / ep_name
            if dst_ep_path.exists() or dst_ep_path.is_symlink():
                dst_ep_path.unlink()
            os.symlink(src_ep_path, dst_ep_path)

            entry = dict(ep)
            entry["episode_index"] = new_idx
            entry["file"] = f"episodes/{ep_name}"
            entry["source_dataset"] = src_dir.name
            merged_episodes.append(entry)

        sources_meta.append(
            {
                "name": src_dir.name,
                "dir": str(src_dir),
                "manifest_sha256": sha256_file(manifest_path),
                "teacher_type": manifest.get("teacher_type"),
                "episodes": len(manifest["episodes"]),
                "frames": int(sum(int(ep["frames"]) for ep in manifest["episodes"])),
                "seeds": sorted(src_seeds),
            }
        )

    assert base_manifest is not None
    merged_manifest = {
        "schema": base_manifest["schema"],
        "state_layout": base_manifest["state_layout"],
        "teacher_type": "privileged_rl_teacher_plus_dagger",
        "teacher_checkpoint": base_manifest.get("teacher_checkpoint"),
        "task_id": base_manifest.get("task_id"),
        "frozen_contract_sha256": base_manifest["frozen_contract_sha256"],
        "frozen_contract": base_manifest.get("frozen_contract"),
        "action_ranges": base_manifest.get("action_ranges"),
        "camera": base_manifest.get("camera"),
        "state_dim": base_manifest["state_dim"],
        "action_dim": base_manifest["action_dim"],
        "sources": sources_meta,
        "processed_seeds": sorted(processed_seeds),
        "total_episodes": len(merged_episodes),
        "total_frames": int(sum(int(ep["frames"]) for ep in merged_episodes)),
        "episodes": merged_episodes,
    }
    validate_manifest(merged_manifest)
    (output_dir / "manifest.json").write_text(json.dumps(merged_manifest, indent=2) + "\n")
    return merged_manifest


__all__ = [
    "ACTION_DIM",
    "DEFAULT_POLICY_CONFIG",
    "EntryLocalOdometryTracker",
    "FPS",
    "IMAGE_HEIGHT",
    "IMAGE_KEY",
    "IMAGE_WIDTH",
    "MODES",
    "STATE_DIM",
    "STATE_LAYOUTS",
    "STATE_LAYOUT_V1",
    "STATE_LAYOUT_V2",
    "SUPPORTED_DEMO_SCHEMAS",
    "TwoScoopLocalDataset",
    "V2_STATE_NORM_CLIP",
    "V2_STATE_STD_FLOOR",
    "actor_inputs",
    "build_parent_seed_splits",
    "canonical_sha256",
    "compute_train_only_normalization",
    "curate_hg_dagger_post_takeover_dataset",
    "decode_rgb_jpeg",
    "denormalize_actions",
    "make_policy_config",
    "manifest_state_layout",
    "merge_demo_datasets",
    "normalize_actions",
    "sha256_file",
    "should_trigger_dagger_takeover",
    "trim_dagger_stall_window",
    "validate_manifest",
]
