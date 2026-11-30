"""Shared data gates and actor transforms for the first granular ACT pilot."""

from __future__ import annotations

import numpy as np

from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.granular_contract import IMAGE_KEY
from lerobot_bridge.granular_skill import SKILL_INPUTS, validate_parent_splits


MODES = ("rgb_and_robot_state", "masked_rgb_and_robot_state")
MINIMUM_SPLIT_EPISODES = {"train": 6, "validation": 2, "test": 2}


def training_contract(contract: dict) -> dict:
    payload = {key: value for key, value in contract.items() if key != "sha256"}
    if contract.get("schema") != "wheel_loader_granular_local_skill_contract_v1" or contract.get("sha256") != canonical_json_sha256(payload):
        raise ValueError("Local-skill contract hash or schema is invalid.")
    if contract.get("training_inputs") != SKILL_INPUTS or contract.get("training_target") != "action":
        raise ValueError("ACT must consume only RGB and robot proprioception.")
    if not contract.get("teacher_signature", {}).get("sha256"):
        raise ValueError("Training requires a single frozen expert revision.")
    if (contract.get("privileged_state_used") is not False or contract.get("validation_frames_used") != 0
        or contract.get("test_frames_used") != 0 or contract.get("action_chunks_may_cross_episode_boundary") is not False):
        raise ValueError("Train-only normalization or episode boundaries did not pass.")
    windows = contract["windows"]
    validate_parent_splits(windows)
    splits = {split: [window["learning_episode_index"] for window in windows if window["split"] == split]
              for split in MINIMUM_SPLIT_EPISODES}
    indices = [window["learning_episode_index"] for window in windows]
    if sorted(indices) != list(range(len(windows))):
        raise ValueError("Learning episode indices must be unique and contiguous.")
    for split, minimum in MINIMUM_SPLIT_EPISODES.items():
        if len(splits[split]) < minimum:
            raise ValueError(f"The first pilot needs at least {minimum} independent {split} episodes.")
    if any(window["frames"] != 540 or not window.get("initial_skill_state_group_sha256") for window in windows):
        raise ValueError("Every episode needs a complete 18-second skill and an initial-state split group.")
    expected_rows = 540 * len(splits["train"])
    stats = contract["normalization"]
    for key, dimension in (("observation.state", 23), ("action", 4)):
        if stats[key]["count"] != expected_rows:
            raise ValueError("Normalization counts include frames outside training episodes.")
        for name in ("mean", "std", "min", "max"):
            value = np.asarray(stats[key][name], dtype=np.float64)
            if value.shape != (dimension,) or not np.isfinite(value).all():
                raise ValueError("Actor normalization shape or values are invalid.")
        if np.any(np.asarray(stats[key]["std"]) < 0):
            raise ValueError("Normalization standard deviations must be nonnegative.")
    return {"splits": splits, "normalization": stats, "train_frames": expected_rows}


def make_policy_config(values: dict, device: str, *, load_backbone: bool = True):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig

    policy = dict(values)
    if not load_backbone:
        policy["pretrained_backbone_weights"] = None
    return ACTConfig(**policy, device=device, push_to_hub=False,
        input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(23,)),
                        IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320))},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(4,))})


def actor_inputs(state, image, stats: dict, mode: str, *, device: str = "cpu") -> dict:
    import torch

    if mode not in MODES:
        raise ValueError("Unknown ACT vision comparison.")
    state = torch.as_tensor(state, device=device, dtype=torch.float32)
    image = torch.as_tensor(image, device=device)
    if state.ndim == 1:
        state = state.unsqueeze(0)
    if image.ndim == 3:
        if image.shape == (240, 320, 3):
            image = image.permute(2, 0, 1)
        image = image.unsqueeze(0)
    if image.dtype == torch.uint8:
        image = image.float() / 255.0
    else:
        image = image.float()
    if state.shape[1:] != (23,) or image.shape != (len(state), 3, 240, 320):
        raise ValueError("ACT input dimensions differ from the camera/robot contract.")
    if not bool(torch.isfinite(state).all() & torch.isfinite(image).all()) or float(image.min()) < 0 or float(image.max()) > 1.00001:
        raise ValueError("Invalid raw actor observations.")
    mean = state.new_tensor(stats["observation.state"]["mean"])
    std = state.new_tensor(stats["observation.state"]["std"]).clamp_min(1e-6)
    state = (state - mean) / std
    image = (image - image.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)) / image.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    if mode == "masked_rgb_and_robot_state":
        image = torch.zeros_like(image)
    return {"observation.state": state, IMAGE_KEY: image}


def normalize_actions(actions, stats: dict):
    return (actions - actions.new_tensor(stats["action"]["mean"])) / actions.new_tensor(stats["action"]["std"]).clamp_min(1e-6)


def denormalize_actions(actions, stats: dict):
    return actions * actions.new_tensor(stats["action"]["std"]).clamp_min(1e-6) + actions.new_tensor(stats["action"]["mean"])
