#!/usr/bin/env python3
"""Apply explicit fit-error gates to the tiny CPU behavior-cloning policy."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--max-train-rmse", type=float, default=1.0e-3)
parser.add_argument("--max-holdout-rmse", type=float, default=5.0e-3)
parser.add_argument("--report", type=Path, required=True)
args = parser.parse_args()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from closed_loop import load_json, validate_policy_artifacts  # noqa: E402


def main() -> None:
    if not 0.0 < args.max_train_rmse <= 1.0 or not 0.0 < args.max_holdout_rmse <= 1.0:
        raise ValueError("Fit RMSE thresholds must be in (0, 1].")
    manifest = load_json(args.manifest)
    integrity = validate_policy_artifacts(
        manifest,
        args.model,
        dataset_path=args.dataset,
        expected_task_id="Isaac-WheelLoader-Fixed-Scoop-Direct-v0",
        expected_observation_dim=28,
        expected_action_dim=2,
        expected_control_dt=1.0 / 30.0,
    )
    if manifest.get("dataset_schema") != "wheel_loader_golden_dataset_v1":
        raise ValueError("Overfit validation requires the golden dataset schema.")
    if manifest.get("device") != "cpu" or manifest.get("fit_method") != "closed_form_ridge":
        raise ValueError("Overfit validation requires the bounded CPU closed-form fit.")
    if manifest.get("gradient_steps") != 0 or manifest.get("linear_solves") != 1:
        raise ValueError("Unexpected training execution accounting.")
    train_rmse = float(manifest.get("train_rmse", math.inf))
    holdout_rmse = float(manifest.get("holdout_rmse", math.inf))
    if not math.isfinite(train_rmse) or not math.isfinite(holdout_rmse):
        raise ValueError("Fit report contains a non-finite RMSE.")
    gates = [
        {
            "name": "maximum_train_rmse",
            "actual": train_rmse,
            "threshold": args.max_train_rmse,
            "passed": train_rmse <= args.max_train_rmse,
        },
        {
            "name": "maximum_holdout_rmse",
            "actual": holdout_rmse,
            "threshold": args.max_holdout_rmse,
            "passed": holdout_rmse <= args.max_holdout_rmse,
        },
    ]
    passed = all(gate["passed"] for gate in gates)
    report = {
        "schema": "wheel_loader_bc_fit_validation_v1",
        "status": "passed" if passed else "failed",
        "task_id": manifest["task_id"],
        "model_sha256": manifest["model_sha256"],
        "dataset_sha256": manifest["dataset_sha256"],
        "task_contract_sha256": manifest["task_contract_sha256"],
        "fit_method": manifest["fit_method"],
        "device": manifest["device"],
        "train_episodes": len(manifest["train_episodes"]),
        "validation_episodes": len(manifest["validation_episodes"]),
        "train_samples": manifest["samples"],
        "validation_samples": manifest["validation_samples"],
        "integrity": integrity,
        "gates": gates,
        "failed_gates": [gate["name"] for gate in gates if not gate["passed"]],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError(f"Tiny behavior-cloning fit did not pass: {report['failed_gates']}.")
    print("BC_FIT_VALIDATION_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
