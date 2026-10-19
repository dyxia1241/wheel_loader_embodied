#!/usr/bin/env python3
"""Summarize the bounded golden-data fit, deployment, and evaluation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--formal-gate", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--fit-report", type=Path, required=True)
parser.add_argument("--preflight", type=Path, required=True)
parser.add_argument("--deployment", type=Path, required=True)
parser.add_argument("--evaluation", type=Path, required=True)
parser.add_argument("--release-candidate", type=Path, required=True)
parser.add_argument("--peak-gpu-mib", type=int, required=True)
parser.add_argument("--minimum-memory-gib", type=int, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    formal = load(args.formal_gate)
    manifest = load(args.manifest)
    fit = load(args.fit_report)
    preflight = load(args.preflight)
    deployment = load(args.deployment)
    evaluation = load(args.evaluation)
    candidate = load(args.release_candidate)
    if formal.get("formal_gate_passed") is not True:
        raise ValueError("Formal golden-data gate did not pass.")
    if fit.get("status") != "passed" or preflight.get("status") != "ready":
        raise ValueError("Fit or deployment preflight did not pass.")
    if deployment.get("status") != "passed" or evaluation.get("status") != "passed":
        raise ValueError("Simulator deployment or evaluation gates did not pass.")
    if candidate.get("status") != "candidate" or candidate.get("deployed") is not False:
        raise ValueError("Release record is not a non-deployed candidate.")
    model_hashes = {
        manifest["model_sha256"],
        fit["model_sha256"],
        preflight["integrity"]["model_sha256"],
        deployment["integrity"]["model_sha256"],
        evaluation["policy"]["model_sha256"],
        candidate["model_sha256"],
    }
    dataset_hashes = {
        formal["dataset_sha256"],
        manifest["dataset_sha256"],
        fit["dataset_sha256"],
        preflight["integrity"]["dataset_sha256"],
        deployment["integrity"]["dataset_sha256"],
        evaluation["policy"]["dataset_sha256"],
        candidate["dataset_sha256"],
    }
    contract_hashes = {
        formal["task_contract_sha256"],
        manifest["task_contract_sha256"],
        fit["task_contract_sha256"],
        preflight["integrity"]["task_contract_sha256"],
        deployment["integrity"]["task_contract_sha256"],
        evaluation["policy"]["task_contract_sha256"],
        candidate["task_contract_sha256"],
    }
    if len(model_hashes) != 1 or len(dataset_hashes) != 1 or len(contract_hashes) != 1:
        raise ValueError("Golden overfit artifacts do not share one model, dataset, and task contract.")

    summary = {
        "schema": "wheel_loader_golden_overfit_summary_v1",
        "status": "passed",
        "task_id": manifest["task_id"],
        "model_sha256": next(iter(model_hashes)),
        "dataset_sha256": next(iter(dataset_hashes)),
        "task_contract_sha256": next(iter(contract_hashes)),
        "fit": {
            "method": manifest["fit_method"],
            "device": manifest["device"],
            "gradient_steps": manifest["gradient_steps"],
            "linear_solves": manifest["linear_solves"],
            "train_episodes": fit["train_episodes"],
            "validation_episodes": fit["validation_episodes"],
            "train_rmse": manifest["train_rmse"],
            "holdout_rmse": manifest["holdout_rmse"],
        },
        "deployment": {
            "seeds": deployment["seeds"],
            "episodes": deployment["episodes"],
            "success_rate": deployment["success_rate"],
            "fallback_rate": deployment["runtime"]["fallback_rate"],
            "latency_p95_ms": deployment["runtime"]["latency_p95_ms"],
            "hard_case_count": sum(
                item["termination_reason"] != "success"
                for item in deployment["episode_results"]
            ),
        },
        "evaluation": {
            "status": evaluation["status"],
            "failed_gates": evaluation["failed_gates"],
            "metrics": evaluation["metrics"],
        },
        "release": {
            "status": candidate["status"],
            "deployed": candidate["deployed"],
        },
        "resources": {
            "peak_total_gpu_memory_mib": args.peak_gpu_mib,
            "minimum_available_system_memory_gib": args.minimum_memory_gib,
            "large_model_loaded": False,
            "cameras_enabled": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("GOLDEN_OVERFIT_PASS " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
