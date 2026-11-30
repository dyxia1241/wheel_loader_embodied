#!/usr/bin/env python3
"""Collect registered heldout cases in isolated, serial, memory-guarded processes."""

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.granular_contract import load_staged_episode
from lerobot_bridge.granular_randomization import validate_spec
from lerobot_bridge.granular_skill import teacher_signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if plan.get("schema") not in ("wheel_loader_granular_pilot_holdout_execution_v1", "wheel_loader_granular_pilot_execution_v2"):
        raise ValueError("Expected the registered holdout execution plan.")
    if plan["sha256"] != canonical_json_sha256({key: value for key, value in plan.items() if key != "sha256"}):
        raise ValueError("Execution plan changed after registration.")
    root = args.plan.parent
    collection_mode = plan.get("collection_mode", "collect-local-rgb")
    if collection_mode not in ("collect-local-rgb", "collect-event-rgb"):
        raise ValueError("Unknown registered collector mode.")
    status_path = root / "collection_progress.json"
    completed = []
    child = None
    interrupted = False

    def terminate(signum, _frame):
        nonlocal interrupted
        interrupted = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    for case in plan["cases"]:
        spec = json.loads(Path(case["randomization_spec"]).read_text())
        validate_spec(spec)
        if spec["sha256"] != case["randomization_sha256"]:
            raise ValueError("A case specification changed after registration.")
        report = Path(case["report"])
        staging = report.parent / "staging"
        if report.exists():
            previous = json.loads(report.read_text())
            if not previous.get("passed"):
                raise ValueError(f"Preserve the failed case before an explicit versioned retry: {case['name']}")
            manifest, _ = load_staged_episode(staging)
            if manifest["randomization"]["sha256"] != spec["sha256"]:
                raise ValueError("Existing case was collected from a different specification.")
            if plan.get("teacher_signature_sha256") and teacher_signature(manifest)["sha256"] != plan["teacher_signature_sha256"]:
                raise ValueError("Existing case uses a different expert revision.")
            completed.append(case["name"])
            continue
        status_path.write_text(json.dumps({"status": "running", "current_case": case["name"],
            "completed_cases": completed, "execution_plan_sha256": plan["sha256"]}, indent=2) + "\n")
        report.parent.mkdir(parents=True, exist_ok=True)
        command = [str(PROJECT_ROOT / "isaaclab/run_single_scoop_assay.sh"), collection_mode,
                   "--fixture", case["fixture"], "--randomization", case["randomization_spec"]]
        if plan.get("teacher_profile") == "inboard_fill_guarded_v2":
            command.append("--adaptive-loading")
        environment = dict(__import__("os").environ)
        environment["SINGLE_SCOOP_REPORT"] = str(report)
        print(f"Collecting registered case {case['name']}", flush=True)
        with (report.parent / "console.log").open("w") as log:
            child = subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            code = child.wait()
        child = None
        if code or interrupted:
            status_path.write_text(json.dumps({"status": "failed" if not interrupted else "interrupted",
                "current_case": case["name"], "completed_cases": completed, "exit_code": code}, indent=2) + "\n")
            raise SystemExit(code or 130)
        outcome = json.loads(report.read_text())
        manifest, _ = load_staged_episode(staging)
        if not outcome.get("passed") or manifest["randomization"]["sha256"] != spec["sha256"]:
            raise ValueError("The physical case did not satisfy its frozen specification.")
        if plan.get("teacher_signature_sha256") and teacher_signature(manifest)["sha256"] != plan["teacher_signature_sha256"]:
            raise ValueError("Expert source changed during the cohort.")
        completed.append(case["name"])
        print(f"Verified {case['name']}: {len(outcome['completion']['new_ids'])} deliveries", flush=True)
    status_path.write_text(json.dumps({"status": "finished", "passed": True, "completed_cases": completed,
        "execution_plan_sha256": plan["sha256"], "training_started": False}, indent=2) + "\n")


if __name__ == "__main__":
    main()
