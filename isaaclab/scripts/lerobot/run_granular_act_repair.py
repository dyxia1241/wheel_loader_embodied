#!/usr/bin/env python3
"""Run one bounded startup-balanced ACT repair, without using test episodes."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from granular_act import MODES, actor_inputs, denormalize_actions, make_policy_config, normalize_actions, training_contract
from granular_sampling import POOL_NAMES, sample_training_rows, training_pools
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.granular_contract import IMAGE_KEY
from lerobot_bridge.staging import sha256_file, sha256_tree
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    payload = {key: value for key, value in plan.items() if key != "sha256"}
    if plan.get("status") != "ready" or plan.get("sha256") != canonical_json_sha256(payload):
        raise ValueError("Training requires a ready, signed preparation plan.")
    if plan.get("sampling_protocol") != "equal_initial_early_transition_uniform_v1":
        raise ValueError("The repair requires its explicitly registered sampling protocol.")
    if not 1 <= plan["maximum_optimizer_steps"] <= 1000 or plan["batch_size"] != 2 or plan["num_workers"] != 0:
        raise ValueError("The first local pilot must stay within its bounded training budget.")
    for name, digest in plan["source_sha256"].items():
        if sha256_file(PROJECT_ROOT / name) != digest:
            raise ValueError("Preparation source changed after its plan was signed.")
    processes = subprocess.check_output(["ps", "-eo", "comm=,args="], text=True).splitlines()
    if any(line.split(maxsplit=1)[0].startswith("python") and "isaaclab/scripts/" in line
           and any(name in line for name in ("collect_granular", "run_granular_multicycle", "run_scoop_recovery", "run_single_scoop", "deploy_granular"))
           for line in processes if line.strip()):
        raise RuntimeError("The ACT pilot cannot start while Isaac is active.")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the isolated CUDA ACT environment for this bounded pilot.")
    root = Path(plan["dataset_dir"])
    if sha256_tree(root)[0] != plan["dataset_tree_sha256"]:
        raise ValueError("Training dataset changed after preparation.")
    contract = json.loads((root / "meta/local_scoop_contract.json").read_text())
    gate = training_contract(contract)
    if gate["splits"] != plan["splits"] or gate["normalization"] != plan["normalization"]:
        raise ValueError("Splits or train-only normalizers differ from the frozen plan.")
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT_ROOT / "isaaclab/runs"):
        raise ValueError("Use a fresh pilot output directory under isaaclab/runs.")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(plan["training_seed"])
    np.random.seed(plan["training_seed"])
    rng = np.random.default_rng(plan["training_seed"])
    data = LeRobotDataset("local/wheel_loader_granular_local_scoop_v1", root=root, video_backend="pyav",
                          delta_timestamps={"action": [index / 30 for index in range(30)]})
    offsets = np.cumsum([0] + [window["frames"] for window in contract["windows"]])
    rows_for = lambda split, stride: np.concatenate([np.arange(offsets[ep], offsets[ep + 1], stride)
                                                    for ep in plan["splits"][split]])
    train_rows = rows_for("train", 1)
    pools = training_pools(contract["windows"], np.asarray(data.hf_dataset["action"]))
    if any(not np.isin(value, train_rows).all() for value in pools.values()):
        raise ValueError("A non-training row entered a balanced sampling pool.")
    sampling_counts = np.zeros(len(POOL_NAMES), dtype=int)
    validation_rows = rows_for("validation", plan["validation_frame_stride"])
    startup_validation_rows = np.concatenate([offsets[ep] + np.array([0, 3, 10, 20, 30])
                                             for ep in plan["splits"]["validation"]])
    policy = ACTPolicy(make_policy_config(plan["policy"], "cuda")).to("cuda")
    initial_weights = hashlib.sha256()
    for name, value in policy.state_dict().items():
        initial_weights.update(name.encode())
        initial_weights.update(value.detach().cpu().numpy().tobytes())
    initial_weights_sha256 = initial_weights.hexdigest()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=plan["optimizer_lr"], weight_decay=plan["weight_decay"])
    statistics = plan["normalization"]
    best_mae = float("inf")
    started = time.perf_counter()
    updates = 0

    def batch(indices):
        rows = [data[int(index)] for index in indices]
        inputs = actor_inputs(torch.stack([row["observation.state"] for row in rows]),
                              torch.stack([row[IMAGE_KEY] for row in rows]), statistics, args.mode, device="cuda")
        target = torch.stack([row["action"] for row in rows]).to("cuda")
        inputs["action"] = normalize_actions(target, statistics)
        inputs["action_is_pad"] = torch.stack([row["action_is_pad"] for row in rows]).to("cuda")
        return inputs, target

    def evaluate(indices):
        errors = []
        with torch.inference_mode():
            for start in range(0, len(indices), 2):
                inputs, target = batch(indices[start:start + 2])
                predictions = denormalize_actions(policy.predict_action_chunk(inputs), statistics)
                mask = (~inputs["action_is_pad"]).unsqueeze(-1).expand_as(target)
                errors.append(torch.abs(predictions - target)[mask].detach().cpu().numpy())
        return float(np.concatenate(errors).mean())

    try:
        with (output / "metrics.jsonl").open("w") as stream:
            for step in range(1, plan["maximum_optimizer_steps"] + 1):
                indices, categories = sample_training_rows(rng, pools)
                sampling_counts += np.bincount(categories, minlength=len(POOL_NAMES))
                if any(int(data.hf_dataset[int(index)]["episode_index"]) not in plan["splits"]["train"] for index in indices):
                    raise ValueError("A non-training episode reached the optimizer.")
                inputs, _ = batch(indices)
                policy.train()
                optimizer.zero_grad(set_to_none=True)
                loss, details = policy(inputs)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Non-finite ACT loss.")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), plan["gradient_clip_norm"])
                if not bool(torch.isfinite(gradient_norm)):
                    raise RuntimeError("Non-finite ACT gradients.")
                optimizer.step()
                updates += 1
                if step == 1 or step % 50 == 0:
                    entry = {"step": step, "loss": float(loss.detach()), "gradient_norm": float(gradient_norm),
                             "wall_seconds": time.perf_counter() - started, **details}
                    stream.write(json.dumps(entry) + "\n")
                    stream.flush()
                    print(f"Granular ACT {args.mode} step={step} loss={entry['loss']:.5f}", flush=True)
                if step % plan["validation_every_steps"] == 0 or step == plan["maximum_optimizer_steps"]:
                    mae = evaluate(validation_rows)
                    startup_mae = evaluate(startup_validation_rows)
                    selection_score = (mae + startup_mae) / 2
                    stream.write(json.dumps({"step": step, "validation_action_mae": mae,
                        "validation_startup_action_mae": startup_mae, "selection_score": selection_score}) + "\n")
                    stream.flush()
                    if selection_score < best_mae:
                        best_mae = selection_score
                        torch.save({"state_dict": policy.state_dict(), "mode": args.mode,
                                    "policy": plan["policy"], "normalization": statistics,
                                    "plan_sha256": plan["sha256"], "step": step}, output / "best.pt")
            saved = torch.load(output / "best.pt", map_location="cuda", weights_only=True)
            policy.load_state_dict(saved["state_dict"], strict=True)
            validation_mae = evaluate(validation_rows)
            startup_mae = evaluate(startup_validation_rows)
        report = {"schema": "wheel_loader_granular_act_pilot_result_v1", "passed": True,
            "mode": args.mode, "plan_sha256": plan["sha256"], "optimizer_steps": updates,
            "best_checkpoint_step": saved["step"], "validation_action_mae": validation_mae,
            "validation_startup_action_mae": startup_mae, "checkpoint_selection_score": best_mae,
            "test_action_mae": None, "test_evaluated": False, "test_used_for_checkpoint_selection": False,
            "sampling_protocol": plan["sampling_protocol"],
            "sample_counts": dict(zip(POOL_NAMES, sampling_counts.tolist())),
            "checkpoint": str(output / "best.pt"), "checkpoint_sha256": sha256_file(output / "best.pt"),
            "policy_parameters": sum(parameter.numel() for parameter in policy.parameters()),
            "initial_weights_sha256": initial_weights_sha256,
            "source_script_sha256": sha256_file(Path(__file__)), "training_started": True,
            "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "wall_seconds": time.perf_counter() - started, "closed_loop_success_validated": False}
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except Exception as error:
        (output / "report.json").write_text(json.dumps({"passed": False, "error": str(error),
            "optimizer_steps": updates, "training_started": True, "traceback": traceback.format_exc()}) + "\n")
        raise


if __name__ == "__main__":
    main()
