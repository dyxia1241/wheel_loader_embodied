#!/usr/bin/env python3
"""Execute the registered, serial, frozen-actor entry-preparation comparison."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.staging import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if plan["sha256"] != canonical_json_sha256({k: v for k, v in plan.items() if k != "sha256"}):
        raise ValueError("The registered comparison plan changed.")
    if sha256_file(Path(plan["training_report"])) != plan["training_report_sha256"]:
        raise ValueError("The frozen actor report changed.")
    root = args.plan.resolve().parent
    reference = Path(plan["expert_grader_reference"])
    if not json.loads(reference.read_text()).get("passed"):
        raise ValueError("The expert grading reference did not pass.")
    results = []
    for case in plan["cases"]:
        for name, digest in plan["source_sha256"].items():
            if sha256_file(PROJECT_ROOT / name) != digest:
                raise ValueError("A registered execution source changed.")
        if sha256_file(Path(case["direct_report"])) != case["direct_report_sha256"]:
            raise ValueError("A direct comparison result changed.")
        folder = Path(case["prepared_output_dir"])
        report = folder / "report.json"
        if not report.exists():
            (root / "progress.json").write_text(json.dumps({"status": "running", "case": case["name"],
                "completed_cases": [r["name"] for r in results]}) + "\n")
            print(f"Evaluating prepared case {case['name']}", flush=True)
            subprocess.run([sys.executable, str(PROJECT_ROOT / "isaaclab/scripts/lerobot/evaluate_granular_act_development.py"),
                "--execution-plan", str(PROJECT_ROOT / "isaaclab/logs/granular_act_pilot_dataset_v2/execution.json"),
                "--case", case["name"], "--training-report", plan["training_report"],
                "--output-dir", str(folder), "--prepare-entry", "--grader-reference", str(reference)],
                cwd=PROJECT_ROOT, check=True)
        measured = json.loads(report.read_text())
        prep = measured.get("entry_preparation")
        if (not measured.get("evaluation_completed") or not prep or not prep["ready"]
            or prep["qualified_lift_peak_count"] != 0 or prep["readiness_span_seconds"] < .1 - 1e-6
            or measured["initial_state_sha256"] != case["initial_state_sha256"]
            or measured["policy"]["checkpoint_sha256"] != plan["checkpoint_sha256"]):
            raise ValueError("Preserve the incomplete/mismatched case before a versioned retry.")
        if max(row["chassis_displacement_m"] for row in prep["telemetry"]) > .1:
            raise ValueError("The registered preparation displacement bound was exceeded.")
        with np.load(folder / "artifacts/trajectory.npz") as trajectory:
            owner, action = trajectory["controller"], trajectory["action"]
            actor_steps = int((owner == 1).sum())
            if not np.allclose(action[owner == 0, 0], 0., atol=1e-7):
                raise ValueError("Preparation commanded nonzero wheel speed.")
            if actor_steps != measured["local_policy_control_steps"] or int((owner == 0).sum()) != prep["steps"]:
                raise ValueError("Logged controller ownership is inconsistent.")
        completion = measured.get("completion") or {}
        results.append({"name": case["name"], "split": case["split"],
            "direct_passed": case["direct_passed"], "prepared_passed": measured["passed"],
            "preparation_seconds": prep["seconds"], "preparation_steps": prep["steps"],
            "readiness_span_seconds": prep["readiness_span_seconds"],
            "preparation_qualified_lift_peak": 0, "actor_steps": actor_steps,
            "certified_delivered": len(completion.get("certified_delivered_ids", [])),
            "new_receiver_particles": len(completion.get("new_ids", [])),
            "report": str(report), "resources": measured["resources"]})
        (root / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results[-1]), flush=True)
    summary = {"schema": "wheel_loader_stationary_entry_comparison_result_v1", "evaluation_completed": True,
        "plan_sha256": plan["sha256"], "checkpoint_sha256": plan["checkpoint_sha256"], "cases": results,
        "direct_successes": sum(r["direct_passed"] for r in results),
        "prepared_successes": sum(r["prepared_passed"] for r in results), "case_count": len(results),
        "training_started": False, "test_episodes_evaluated": False, "whole_pile_success_validated": False,
        "runner_sha256": sha256_file(Path(__file__))}
    (root / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "progress.json").write_text(json.dumps({"status": "finished", "evaluation_completed": True}) + "\n")
    print(f"COMPARISON COMPLETE direct={summary['direct_successes']}/4 prepared={summary['prepared_successes']}/4", flush=True)


if __name__ == "__main__":
    main()
