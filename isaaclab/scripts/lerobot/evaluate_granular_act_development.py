#!/usr/bin/env python3
"""Evaluate one trained actor on a registered training or validation condition."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.staging import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-entry", action="store_true")
    parser.add_argument("--grader-reference", type=Path)
    parser.add_argument("--expert-profile", choices=("timed", "event"), default="timed")
    args = parser.parse_args()
    execution = json.loads(args.execution_plan.read_text())
    if execution["sha256"] != canonical_json_sha256({k: v for k, v in execution.items() if k != "sha256"}):
        raise ValueError("The registered scenario plan changed.")
    matches = [case for case in execution["cases"] if case["name"] == args.case]
    if len(matches) != 1 or matches[0]["split"] not in ("train", "validation"):
        raise ValueError("Development accepts only originally registered train/validation conditions.")
    case = matches[0]
    staging = Path(case["report"]).parent / "staging"
    manifest = json.loads((staging / "manifest.json").read_text())
    if manifest["randomization"]["sha256"] != case["randomization_sha256"]:
        raise ValueError("The initial condition differs from its registered specification.")
    reference = (args.grader_reference.resolve() if args.grader_reference else PROJECT_ROOT /
        "isaaclab/logs/granular_act_pilot_evaluation_v1/source030_expert_control/report.json")
    grader = json.loads(reference.read_text())
    if (not grader.get("passed") or not grader.get("evaluation_completed")
        or grader.get("expert_profile", "timed") != args.expert_profile):
        raise ValueError("An actual successful scripted control is required before learned scoring.")
    unused_reference_sources = []
    for name, digest in {**grader["source_sha256"], **manifest["source_sha256"]}.items():
        if name.endswith("/entry_preparation.py") and not grader.get("prepare_entry_requested", False):
            # This reference executed no preparation. The tested dispatch,
            # physical grader, task and asset sources remain mandatory matches.
            unused_reference_sources.append(name)
            continue
        if sha256_file(PROJECT_ROOT / name) != digest:
            raise ValueError("The previously checked simulation/grader source changed; revalidate its expert control.")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    server, child = None, None
    address = Path(f"/tmp/wheel_loader_granular_act_dev_{os.getpid()}.sock")

    def stop(signum, _frame):
        for process in (child, server):
            if process is not None and process.poll() is None:
                process.terminate()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONUNBUFFERED="1")
    try:
        with (root / "server.log").open("w") as server_log, (root / "console.log").open("w") as log:
            server = subprocess.Popen([str(PROJECT_ROOT.parent / "env_act/bin/python"),
                str(PROJECT_ROOT / "isaaclab/scripts/lerobot/serve_granular_act.py"),
                "--training-report", str(args.training_report.resolve()), "--socket", str(address),
                "--report", str(root / "server_report.json")], cwd=PROJECT_ROOT,
                env=environment, stdout=server_log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 60
            while not address.exists():
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("CPU ACT server did not become ready.")
                time.sleep(.1)
            command = [str(PROJECT_ROOT / "isaaclab/run_granular_local_evaluation.sh"),
                "--staging-dir", str(staging), "--actor", "act", "--socket", str(address),
                "--training-report", str(args.training_report.resolve()), "--output-dir", str(root / "artifacts"),
                "--report", str(root / "report.json")]
            run_environment = dict(os.environ)
            if args.prepare_entry:
                if args.expert_profile != "timed":
                    raise ValueError("The optional prepared-driver experiment uses its registered timed profile.")
                if not any(name.endswith("/deploy_granular_prepared_act.py") for name in grader["source_sha256"]):
                    raise ValueError("Prepared ACT requires an expert grader control from the prepared driver.")
                command.append("--prepare-entry")
                run_environment["GRANULAR_EVALUATION_RUNNER"] = "deploy_granular_prepared_act.py"
            else:
                command += ["--expert-profile", args.expert_profile]
            child = subprocess.Popen(command, cwd=PROJECT_ROOT, env=run_environment, stdout=log, stderr=subprocess.STDOUT)
            code = child.wait()
            child = None
            if code or not (root / "report.json").exists():
                raise RuntimeError("Development rollout failed to complete; inspect console/report.")
            if server.wait(timeout=15):
                raise RuntimeError("CPU policy server failed to shut down cleanly.")
        result = json.loads((root / "report.json").read_text())
        serving = json.loads((root / "server_report.json").read_text())
        if not result.get("evaluation_completed") or not serving["passed"] or serving["privileged_features_received"]:
            raise RuntimeError("The measured rollout did not pass the execution/interface gates.")
        result.update(development_case=case["name"], development_split=case["split"],
            test_cases_evaluated=False, expert_grader_reference=str(reference),
            grader_reference_unused_source_dependencies=unused_reference_sources,
            expert_grader_reference_sha256=sha256_file(reference))
        (root / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"case": case["name"], "passed": result["passed"], "stop_reason": result["stop_reason"],
            "new_delivered": len((result.get("completion") or {}).get("new_ids", []))}), flush=True)
    finally:
        for process in (child, server):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    main()
