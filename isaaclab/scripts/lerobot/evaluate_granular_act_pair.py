#!/usr/bin/env python3
"""Run a scripted grader canary, then paired ACT evaluations on frozen cases."""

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
from granular_act import MODES
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.staging import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--training-plan", type=Path, required=True)
    parser.add_argument("--rgb-training-report", type=Path, required=True)
    parser.add_argument("--masked-training-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expert-profile", choices=("timed", "event"), default="timed")
    parser.add_argument("--grader-reference", type=Path)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    execution = json.loads(args.execution_plan.read_text())
    training_plan = json.loads(args.training_plan.read_text())
    for value in (execution, training_plan):
        if value["sha256"] != canonical_json_sha256({k: v for k, v in value.items() if k != "sha256"}):
            raise ValueError("A frozen experiment plan changed.")
    reports = dict(zip(MODES, (args.rgb_training_report.resolve(), args.masked_training_report.resolve())))
    initial_weights = set()
    for mode, path in reports.items():
        value = json.loads(path.read_text())
        initial_weights.add(value.get("initial_weights_sha256"))
        if (not value.get("passed") or value["mode"] != mode or value["plan_sha256"] != training_plan["sha256"]
            or value.get("optimizer_steps", 0) < 1 or sha256_file(Path(value["checkpoint"])) != value["checkpoint_sha256"]):
            raise ValueError("Both modes require actually trained checkpoints from the same frozen plan.")
    if len(initial_weights) != 1 or None in initial_weights:
        raise ValueError("The paired comparison requires identical model initialization.")
    if args.test_only and args.grader_reference is None:
        raise ValueError("Final test-only evaluation requires a verified expert control reference.")
    cases = [case for case in execution["cases"] if case["split"] == "test" or
             (not args.test_only and case["name"] == "source030")]
    if len(cases) != (2 if args.test_only else 3) or sum(case["split"] == "test" for case in cases) != 2:
        raise ValueError("Use one seen control and the two originally registered test cases.")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    plan = {"schema": "wheel_loader_granular_act_evaluation_plan_v1", "cases": cases,
        "training_plan_sha256": training_plan["sha256"], "training_reports": {m: str(p) for m, p in reports.items()},
        "modes": list(MODES), "sim_seed": 42, "num_envs": 1, "expert_fallback_allowed": False,
        "expert_profile": args.expert_profile, "test_only": args.test_only}
    plan["sha256"] = canonical_json_sha256(plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    child, server = None, None

    def stop(signum, _frame):
        for process in (child, server):
            if process is not None and process.poll() is None:
                process.terminate()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def rollout(case, mode=None):
        nonlocal child, server
        name = case["name"] + ("_" + mode if mode else "_expert_control")
        folder = root / name
        folder.mkdir()
        report = folder / "report.json"
        staging = Path(case["report"]).parent / "staging"
        command = [str(PROJECT_ROOT / "isaaclab/run_granular_local_evaluation.sh"),
            "--staging-dir", str(staging), "--actor", "act" if mode else "expert_control",
            "--output-dir", str(folder / "artifacts"), "--report", str(report),
            "--expert-profile", args.expert_profile]
        server_log = None
        try:
            if mode:
                address = Path(f"/tmp/wheel_loader_granular_act_{os.getpid()}_{name}.sock")
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                    HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONUNBUFFERED="1")
                server_log = (folder / "server.log").open("w")
                server = subprocess.Popen([str(PROJECT_ROOT.parent / "env_act/bin/python"),
                    str(PROJECT_ROOT / "isaaclab/scripts/lerobot/serve_granular_act.py"),
                    "--training-report", str(reports[mode]), "--socket", str(address),
                    "--report", str(folder / "server_report.json")], cwd=PROJECT_ROOT,
                    env=environment, stdout=server_log, stderr=subprocess.STDOUT)
                deadline = time.monotonic() + 60
                while not address.exists():
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("CPU ACT server failed to become ready.")
                    time.sleep(.1)
                command += ["--socket", str(address), "--training-report", str(reports[mode])]
            (root / "progress.json").write_text(json.dumps({"status": "running", "case": name}) + "\n")
            print(f"Evaluating {name}", flush=True)
            with (folder / "console.log").open("w") as log:
                child = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
                code = child.wait()
            child = None
            if code or not report.exists():
                raise RuntimeError(f"Evaluation process failed for {name}; inspect its console/report.")
            result = json.loads(report.read_text())
            if not result.get("evaluation_completed"):
                raise RuntimeError("An incomplete rollout cannot be scored as a policy result.")
            if server is not None:
                if server.wait(timeout=15):
                    raise RuntimeError("CPU ACT server did not shut down cleanly.")
                serving = json.loads((folder / "server_report.json").read_text())
                if not serving["passed"] or serving["privileged_features_received"]:
                    raise RuntimeError("The local actor interface did not pass its isolation gate.")
            return {"case": case["name"], "split": case["split"], "mode": mode or "expert_control",
                "passed": result["passed"], "report": str(report), "stop_reason": result["stop_reason"],
                "new_delivered": len((result.get("completion") or {}).get("new_ids", [])),
                "retained_at_handoff": len((result.get("local_handoff") or {}).get("transport_retained_ids", [])),
                "clipped_local_action_rows": result["clipped_local_action_rows"],
                "initial_state_sha256": result["initial_state_sha256"]}
        finally:
            for process in (child, server):
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            child, server = None, None
            if server_log is not None:
                server_log.close()

    if args.grader_reference:
        reference = json.loads(args.grader_reference.read_text())
        if (not reference.get("passed") or not reference.get("evaluation_completed")
            or reference.get("expert_profile", "timed") != args.expert_profile):
            raise ValueError("The expert reference was not verified for this profile.")
        source_control = next(case for case in execution["cases"] if case["name"] == "source030")
        source_initial = Path(source_control["report"]).parent / "staging/initial_state.pt"
        if reference["initial_state_sha256"] != sha256_file(source_initial):
            raise ValueError("The expert control used a different registered initial condition.")
        for name, digest in reference["source_sha256"].items():
            if sha256_file(PROJECT_ROOT / name) != digest:
                raise ValueError("The checked expert grader source changed.")
        control = {"passed": True, "report": str(args.grader_reference.resolve()),
            "reference_sha256": sha256_file(args.grader_reference), "reused": True}
    else:
        control = rollout(next(case for case in cases if case["name"] == "source030"))
    if not control["passed"]:
        raise RuntimeError("The independent grader must pass a known expert rollout before learned evaluation.")
    scores = []
    for mode in MODES:
        for case in cases:
            scores.append(rollout(case, mode))
            (root / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    for case in cases:
        pair = [score for score in scores if score["case"] == case["name"]]
        if len({score["initial_state_sha256"] for score in pair}) != 1:
            raise ValueError("The paired actors did not receive the same initial physics state.")
    summary = {mode: {"heldout_successes": sum(score["passed"] for score in scores if score["mode"] == mode and score["split"] == "test"),
        "heldout_cases": 2, "heldout_new_delivered": sum(score["new_delivered"] for score in scores if score["mode"] == mode and score["split"] == "test")}
        for mode in MODES}
    (root / "report.json").write_text(json.dumps({"schema": "wheel_loader_granular_act_paired_evaluation_v1",
        "evaluation_completed": True, "plan_sha256": plan["sha256"], "expert_control": control,
        "scores": scores, "summary": summary, "test_used_for_checkpoint_selection": False,
        "expert_fallback_used": False, "whole_pile_success_validated": False}, indent=2) + "\n")
    (root / "progress.json").write_text(json.dumps({"status": "finished", "evaluation_completed": True}) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
