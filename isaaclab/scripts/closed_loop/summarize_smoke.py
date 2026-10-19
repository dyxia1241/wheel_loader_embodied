#!/usr/bin/env python3
"""Combine closed-loop smoke stage reports into one compact handoff report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser(description="Summarize the wheel-loader closed-loop smoke run.")
parser.add_argument("--log-dir", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--hard-cases", type=Path, required=True)
parser.add_argument("--evaluation", type=Path, required=True)
parser.add_argument("--release-candidate", type=Path, required=True)
parser.add_argument("--peak-gpu-mib", type=int, required=True)
parser.add_argument("--minimum-memory-gib", type=int, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()


def load(name: str) -> dict:
    value = json.loads((args.log_dir / name).read_text(encoding="utf-8"))
    if value.get("status") != "passed":
        raise ValueError(f"Stage report {name} did not pass.")
    return value


def main() -> None:
    collect = load("collect.json")
    validate = load("validate.json")
    replay = load("replay.json")
    deploy = load("deploy.json")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    hard_cases = json.loads(args.hard_cases.read_text(encoding="utf-8"))
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    release_candidate = json.loads(args.release_candidate.read_text(encoding="utf-8"))
    if evaluation.get("status") != "passed":
        raise ValueError("Evaluation report did not pass.")
    if release_candidate.get("status") != "candidate" or release_candidate.get("deployed") is not False:
        raise ValueError("Release record is not a non-deployed candidate.")

    summary = {
        "status": "passed",
        "scope": "minimal_state_only_closed_loop_smoke",
        "task_id": deploy["task_id"],
        "collection": {
            "episodes": collect["episodes"],
            "steps": collect["total_steps"],
            "dataset_bytes": args.dataset.stat().st_size,
        },
        "validation": {
            "schema": validate["schema"],
            "episodes": validate["episodes"],
        },
        "replay": {
            "success": replay["success"],
            "max_observation_error": replay["max_observation_error"],
            "max_joint_position_error": replay["max_joint_position_error"],
            "max_object_position_error": replay["max_object_position_error"],
        },
        "training": {
            "model_type": manifest["model_type"],
            "device": manifest["device"],
            "samples": manifest["samples"],
            "train_rmse": manifest["train_rmse"],
            "holdout_rmse": manifest["holdout_rmse"],
            "model_bytes": args.model.stat().st_size,
        },
        "deployment": {
            "seeds": deploy["seeds"],
            "episodes": deploy["episodes"],
            "success_rate": deploy["success_rate"],
            "mean_steps": deploy["mean_steps"],
            "integrity": deploy["integrity"],
            "runtime": deploy["runtime"],
            "hard_case_count": hard_cases["count"],
        },
        "evaluation": {
            "status": evaluation["status"],
            "metrics": evaluation["metrics"],
            "failed_gates": evaluation["failed_gates"],
        },
        "release": {
            "status": release_candidate["status"],
            "deployed": release_candidate["deployed"],
            "model_sha256": release_candidate["model_sha256"],
        },
        "resources": {
            "peak_total_gpu_memory_mib": args.peak_gpu_mib,
            "minimum_available_system_memory_gib": args.minimum_memory_gib,
            "cameras_enabled": False,
            "large_model_loaded": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("CLOSED_LOOP_SUMMARY_PASS " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
