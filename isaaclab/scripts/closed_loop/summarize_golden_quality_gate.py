#!/usr/bin/env python3
"""Combine golden quality-gate reports without running training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser(description="Summarize the golden trajectory quality gate.")
parser.add_argument("--expert-report", type=Path, required=True)
parser.add_argument("--collection-report", type=Path, required=True)
parser.add_argument("--validation-report", type=Path, required=True)
parser.add_argument("--replay-report", type=Path, required=True)
parser.add_argument("--formal-min-episodes", type=int, default=20)
parser.add_argument("--peak-gpu-mib", type=int, required=True)
parser.add_argument("--minimum-memory-gib", type=int, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()


def load_passed(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "passed":
        raise ValueError(f"Quality-gate input did not pass: {path}.")
    return value


def main() -> None:
    if not 1 <= args.formal_min_episodes <= 50:
        raise ValueError("--formal-min-episodes must be between 1 and 50.")
    expert = load_passed(args.expert_report)
    collection = load_passed(args.collection_report)
    validation = load_passed(args.validation_report)
    replay = load_passed(args.replay_report)
    task_ids = {item["task_id"] for item in (expert, collection, validation, replay)}
    contract_hashes = {
        item["task_contract_sha256"] for item in (expert, collection, validation, replay)
    }
    dataset_hashes = {
        item["dataset_sha256"] for item in (collection, validation, replay)
    }
    if len(task_ids) != 1 or len(contract_hashes) != 1 or len(dataset_hashes) != 1:
        raise ValueError("Quality-gate reports are not bound to one task, contract, and dataset.")
    if collection["episodes"] != validation["episodes"] or validation["episodes"] != replay["episodes"]:
        raise ValueError("Collection, validation, and replay episode counts differ.")

    episode_count = int(validation["episodes"])
    formal_gate_passed = (
        episode_count >= args.formal_min_episodes
        and float(expert["success_rate"]) >= float(expert["minimum_success_rate"])
        and len(replay["episode_results"]) == episode_count
    )
    summary = {
        "schema": "wheel_loader_golden_quality_gate_summary_v1",
        "status": "passed",
        "scope": "formal" if formal_gate_passed else "minimal_smoke",
        "formal_gate_passed": formal_gate_passed,
        "formal_minimum_episodes": args.formal_min_episodes,
        "ready_for_large_scale_collection": formal_gate_passed,
        "task_id": next(iter(task_ids)),
        "task_contract_sha256": next(iter(contract_hashes)),
        "dataset_sha256": next(iter(dataset_hashes)),
        "expert_validation": {
            "episodes": expert["episodes"],
            "successes": expert["successes"],
            "success_rate": expert["success_rate"],
        },
        "golden_dataset": {
            "episodes": validation["episodes"],
            "total_steps": validation["total_steps"],
            "bytes": collection["dataset_bytes"],
            "seeds": validation["seeds"],
        },
        "deterministic_replay": {
            "episodes": replay["episodes"],
            "absolute_tolerance": replay["absolute_tolerance"],
            "max_errors": replay["max_errors"],
        },
        "resources": {
            "peak_total_gpu_memory_mib": args.peak_gpu_mib,
            "minimum_available_system_memory_gib": args.minimum_memory_gib,
            "headless": True,
            "num_envs": 1,
            "cameras_enabled": False,
        },
        "training": {
            "started": False,
            "optimizer_steps": 0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("GOLDEN_QUALITY_GATE_PASS " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
