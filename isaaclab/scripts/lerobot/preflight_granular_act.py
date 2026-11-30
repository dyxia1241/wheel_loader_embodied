#!/usr/bin/env python3
"""Check real local-scoop observations against ACT on CPU, with no training."""

import argparse
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.granular_contract import IMAGE_KEY
from lerobot_bridge.granular_skill import SKILL_INPUTS, validate_parent_splits
from lerobot_bridge.staging import sha256_file, sha256_tree
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--conversion-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    expected_execution = {"device": "cpu", "num_threads": 2, "training_started": False,
                          "optimizer_created": False, "backward_called": False, "optimizer_steps": 0}
    if config.get("schema") != "wheel_loader_granular_local_act_preflight_v1" or config["execution"] != expected_execution:
        raise ValueError("Only the CPU no-training preflight configuration is accepted.")
    if (config.get("fps"), config.get("actor_state_dim"), config.get("action_dim")) != (30, 23, 4):
        raise ValueError("ACT input or control timing contract changed.")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    conversion = json.loads(args.conversion_report.read_text())
    if not conversion.get("passed"):
        raise ValueError("Local dataset conversion must pass before policy preflight.")
    root = Path(conversion["dataset_dir"])
    digest, _, _ = sha256_tree(root)
    if digest != conversion["dataset_tree_sha256"]:
        raise ValueError("The converted dataset changed after validation.")
    contract = json.loads((root / "meta/local_scoop_contract.json").read_text())
    if contract["training_inputs"] != SKILL_INPUTS or contract["training_target"] != "action":
        raise ValueError("The actor must not consume simulator diagnostics.")
    validate_parent_splits(contract["windows"])
    weights = torch.hub.get_dir() + "/checkpoints/resnet18-f37072fd.pth"
    if not Path(weights).is_file():
        raise FileNotFoundError("The cached ResNet18 weights are required for this offline preflight.")
    policy_config = ACTConfig(
        **config["policy"], device="cpu", push_to_hub=False,
        input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(23,)),
                        IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320))},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(4,))},
    )
    policy = ACTPolicy(policy_config).eval()
    data = LeRobotDataset("local/wheel_loader_granular_local_scoop_v1", root=root, video_backend="pyav",
                          delta_timestamps={"action": [index / 30 for index in range(30)]})
    state_stats = contract["normalization"]["observation.state"]
    mean, std = torch.tensor(state_stats["mean"]), torch.tensor(state_stats["std"]).clamp_min(1e-6)
    outputs = []
    boundary_checks = []
    with torch.inference_mode():
        for window in contract["windows"]:
            index = sum(prior["frames"] for prior in contract["windows"]
                        if prior["learning_episode_index"] < window["learning_episode_index"])
            observation = data[index]
            final_row = data[index + window["frames"] - 1]
            if tuple(final_row["action"].shape) != (30, 4) or int(final_row["action_is_pad"].sum()) != 29:
                raise ValueError("Action chunks crossed a certified local episode boundary.")
            if not torch.equal(final_row["action"], final_row["action"][0].expand(30, 4)):
                raise ValueError("Padded targets contain actions from the next local episode.")
            boundary_checks.append({"learning_episode_index": window["learning_episode_index"],
                                    "padded_targets_at_final_frame": 29, "crosses_local_boundary": False})
            state = ((observation["observation.state"] - mean) / std).unsqueeze(0).float()
            rgb = observation[IMAGE_KEY].unsqueeze(0).float()
            image_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            image_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            image = (rgb - image_mean) / image_std
            for mode in config["comparison"]:
                if mode not in ("rgb_and_robot_state", "masked_rgb_and_robot_state"):
                    raise ValueError("Unknown controlled vision comparison.")
                inputs = {"observation.state": state, IMAGE_KEY: image if mode == "rgb_and_robot_state" else torch.zeros_like(image)}
                actions = policy.predict_action_chunk(inputs)
                if tuple(actions.shape) != (1, 30, 4) or not bool(torch.isfinite(actions).all()):
                    raise ValueError("ACT produced an invalid local action chunk.")
                outputs.append({"learning_episode_index": window["learning_episode_index"], "mode": mode,
                                "action_shape": list(actions.shape), "all_finite": True})
    report = {
        "schema": "wheel_loader_granular_local_act_preflight_report_v1", "passed": True,
        "config_sha256": sha256_file(args.config), "source_script_sha256": sha256_file(Path(__file__)),
        "dataset_tree_sha256": digest, "local_contract_sha256": contract["sha256"],
        "device": "cpu", "policy_parameters": sum(parameter.numel() for parameter in policy.parameters()),
        "actor_inputs": SKILL_INPUTS, "privileged_state_used": False,
        "predicted_horizon_s": 1.0, "executed_chunk_s": 0.1,
        "pretrained_vision_only": True, "trained_manipulation_policy": False,
        "cached_backbone_sha256": sha256_file(Path(weights)), "checks": outputs,
        "action_chunk_boundary_checks": boundary_checks,
        "formal_training_ready": contract["formal_training_ready"], **expected_execution,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("passed", "policy_parameters", "formal_training_ready", "training_started")}))


if __name__ == "__main__":
    main()
