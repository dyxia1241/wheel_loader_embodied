#!/usr/bin/env python3
"""Run the bounded state-triggered expert data/ACT/evaluation candidate pipeline."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.staging import sha256_file, sha256_tree
from lerobot_bridge.contract import canonical_json_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--wait-collector-pid", type=int)
    parser.add_argument("--failed-training-rollout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=args.resume)
    execution = json.loads(args.execution_plan.read_text())
    if execution["sha256"] != canonical_json_sha256({k: v for k, v in execution.items() if k != "sha256"}):
        raise ValueError("The registered execution plan changed.")
    if execution.get("teacher_profile") != "withdrawal_triggered_lift_v3":
        raise ValueError("This candidate pipeline requires the registered event expert cohort.")
    scripts = PROJECT_ROOT / "isaaclab/scripts/lerobot"
    cpu = PROJECT_ROOT.parent / "env_lerobot/bin/python"
    child = None
    state = {"schema": "wheel_loader_event_ACT_pipeline_progress_v1", "stage": "registered",
        "status": "running", "execution_plan": str(args.execution_plan.resolve()),
        "sim_seed": 42, "num_envs": 1, "training_started": False, "test_gate_open": False,
        "whole_pile_success_validated": False}
    if args.resume and (root / "progress.json").exists():
        previous = json.loads((root / "progress.json").read_text())
        with (root / "resume_history.jsonl").open("a") as history:
            history.write(json.dumps(previous) + "\n")
        state.update(previous, status="running", test_gate_open=False)
    contract = {"execution_plan_sha256": sha256_file(args.execution_plan),
        "failed_training_report_sha256": sha256_file(args.failed_training_rollout / "report.json")}
    contract_path = root / "run_contract.json"
    if args.resume:
        if not contract_path.exists() or json.loads(contract_path.read_text()) != contract:
            raise ValueError("Resume requires the same registered cohort and measured training failure.")
    else:
        contract_path.write_text(json.dumps(contract, indent=2) + "\n")
    receipt_path = root / "stage_receipts.json"
    receipts = json.loads(receipt_path.read_text()) if args.resume and receipt_path.exists() else {}

    def update(stage, **values):
        state.update(stage=stage, **values)
        (root / "progress.json").write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps({"stage": stage, **values}), flush=True)

    def stop(signum, _frame):
        if child is not None and child.poll() is None:
            child.terminate()
        update("interrupted", status="interrupted")
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def run(stage, command, environment=None, report=None, required=None):
        nonlocal child
        for name, digest in source_hashes.items():
            if sha256_file(PROJECT_ROOT / name) != digest:
                raise ValueError("Candidate source changed during execution.")
        if args.resume and report is not None and report.exists():
            cached = json.loads(report.read_text())
            if not all(cached.get(key) == value for key, value in (required or {}).items()):
                raise ValueError(f"Preserve the unsuccessful/incomplete {stage} before an explicit versioned retry.")
            if stage in receipts and receipts[stage]["report_sha256"] != sha256_file(report):
                raise ValueError("A completed stage report changed after its receipt.")
            if "checkpoint" in cached and sha256_file(Path(cached["checkpoint"])) != cached["checkpoint_sha256"]:
                raise ValueError("The completed trained checkpoint changed.")
            update(stage + "_reused", status="running")
            return
        update(stage, status="running")
        with (root / (stage + ".log")).open("w") as log:
            child = subprocess.Popen([str(value) for value in command], cwd=PROJECT_ROOT,
                env=environment, stdout=log, stderr=subprocess.STDOUT)
            code = child.wait()
        child = None
        if code:
            raise RuntimeError(f"Stage {stage} failed; inspect its preserved log and result report.")
        if report is not None:
            result = json.loads(report.read_text())
            if not all(result.get(key) == value for key, value in (required or {}).items()):
                raise ValueError(f"Stage {stage} exited without its required verified outcome.")
            receipts[stage] = {"report": str(report), "report_sha256": sha256_file(report)}
            receipt_path.write_text(json.dumps(receipts, indent=2) + "\n")

    source_paths = list((PROJECT_ROOT / "isaaclab/wheel_loader_task").glob("*.py")) + [
        Path(__file__), scripts / "collect_granular_event_canary.py", scripts / "collect_granular_event_intervention.py",
        scripts / "prepare_granular_pilot_cohort.py", scripts / "run_granular_act_repair.py",
        scripts / "deploy_granular_local_act.py", scripts / "serve_granular_act.py",
        scripts / "evaluate_granular_act_development.py", scripts / "evaluate_granular_act_pair.py",
        scripts / "convert_granular_skill.py", scripts / "preflight_granular_act.py",
        scripts / "prepare_granular_act_training.py", scripts / "run_granular_pilot_collection.py",
        PROJECT_ROOT / "isaaclab/granular_act.py", PROJECT_ROOT / "isaaclab/granular_sampling.py",
        PROJECT_ROOT / "isaaclab/lerobot_bridge/granular_skill.py",
        PROJECT_ROOT / "isaaclab/run_granular_event_intervention.sh",
        PROJECT_ROOT / "isaaclab/run_granular_act_pilot.sh", PROJECT_ROOT / "isaaclab/run_granular_local_evaluation.sh"]
    source_hashes = {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in source_paths}
    snapshot_manifest = root / "source_snapshot/manifest.json"
    if args.resume:
        if json.loads(snapshot_manifest.read_text())["source_sha256"] != source_hashes:
            raise ValueError("Resume requires the same frozen candidate sources.")
    else:
        for name in source_hashes:
            target = root / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT_ROOT / name, target)
        snapshot_manifest.write_text(json.dumps({"source_sha256": source_hashes}, indent=2) + "\n")
    try:
        if args.wait_collector_pid:
            update("waiting_for_registered_collector", collector_pid=args.wait_collector_pid)
            try:
                collector = psutil.Process(args.wait_collector_pid)
                if not any(value.endswith("run_granular_pilot_collection.py") for value in collector.cmdline()):
                    raise ValueError("The supplied PID does not belong to the registered collector.")
                if not any(Path(value).resolve() == args.execution_plan.resolve() for value in collector.cmdline()):
                    raise ValueError("The collector PID belongs to a different execution plan.")
                created, deadline = collector.create_time(), time.monotonic() + 3600
                while collector.is_running() and collector.status() != psutil.STATUS_ZOMBIE and collector.create_time() == created:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Collector remains active; preserve and re-poll its actual handle.")
                    time.sleep(1)
            except psutil.NoSuchProcess:
                pass
        progress = json.loads(args.execution_plan.with_name("collection_progress.json").read_text())
        if (not progress.get("passed") or progress["status"] != "finished"
            or set(progress["completed_cases"]) != {case["name"] for case in execution["cases"]}):
            raise ValueError("The complete registered cohort did not pass; training remains closed.")
        for name, digest in source_hashes.items():
            if sha256_file(PROJECT_ROOT / name) != digest:
                raise ValueError("Candidate source changed while its cohort was being collected.")
        nominal = next(case for case in execution["cases"] if case["name"] == "source030")
        # The old failed training rollout binds the exact original initial
        # checkpoint, so replay that initial state rather than a fresh render.
        failure = json.loads((args.failed_training_rollout / "report.json").read_text())
        original_fixture = PROJECT_ROOT / "isaaclab/logs/granular_act_pilot_dataset_v2/train/source030/staging/initial_state.pt"
        if sha256_file(original_fixture) != failure["initial_state_sha256"]:
            raise ValueError("Intervention initial state differs from the measured training failure.")
        intervention = root / "intervention"
        run("expert_intervention", [PROJECT_ROOT / "isaaclab/run_granular_event_intervention.sh",
            "--fixture", original_fixture, "--failed-evaluation", args.failed_training_rollout.resolve(),
            "--report", intervention / "report.json"], report=intervention / "report.json", required={"passed": True})
        prepared = root / "prepared"
        run("prepare_data", [cpu, scripts / "prepare_granular_pilot_cohort.py",
            "--execution-plan", args.execution_plan.resolve(), "--intervention-staging", intervention / "staging",
            "--dataset-dir", PROJECT_ROOT / "isaaclab/data/lerobot/wheel_loader_granular_local_event_v1",
            "--output-dir", prepared], report=prepared / "training_plan.json", required={"status": "ready"})
        training_plan = prepared / "training_plan.json"
        frozen_training = json.loads(training_plan.read_text())
        if frozen_training["sha256"] != canonical_json_sha256({k: v for k, v in frozen_training.items() if k != "sha256"}):
            raise ValueError("The prepared training plan changed.")
        if sha256_tree(Path(frozen_training["dataset_dir"]))[0] != frozen_training["dataset_tree_sha256"]:
            raise ValueError("The prepared dataset changed before training/resume.")
        model_reports = {}
        for suffix, mode in (("rgb", "rgb_and_robot_state"), ("masked", "masked_rgb_and_robot_state")):
            output = PROJECT_ROOT / "isaaclab/runs" / ("granular_local_act_event_v1_" + suffix)
            update("train_" + suffix + "_requested", training_started=None, training_requested=True)
            run("train_" + suffix, [PROJECT_ROOT / "isaaclab/run_granular_act_pilot.sh",
                "--plan", training_plan, "--mode", mode, "--output-dir", output],
                dict(os.environ, GRANULAR_ACT_RUNNER="run_granular_act_repair.py"), report=output / "report.json",
                required={"passed": True, "optimizer_steps": 1000, "mode": mode, "plan_sha256": frozen_training["sha256"]})
            model_reports[suffix] = output / "report.json"
            update("train_" + suffix + "_complete", training_started=True)
        trained_arms = [json.loads(path.read_text()) for path in model_reports.values()]
        if len({value.get("initial_weights_sha256") for value in trained_arms}) != 1 or any(
            value.get("initial_weights_sha256") is None for value in trained_arms):
            raise ValueError("The paired candidate arms did not share initial weights.")
        control = root / "expert_control"
        run("verify_grader", [PROJECT_ROOT / "isaaclab/run_granular_local_evaluation.sh",
            "--staging-dir", Path(nominal["report"]).parent / "staging", "--actor", "expert_control",
            "--expert-profile", "event", "--output-dir", control / "artifacts", "--report", control / "report.json"],
            report=control / "report.json", required={"passed": True, "evaluation_completed": True, "expert_profile": "event"})
        reference = control / "report.json"
        if not json.loads(reference.read_text()).get("passed"):
            raise ValueError("The event expert did not pass the independent physical grader.")
        development = []
        for suffix, model_report in model_reports.items():
            for case_name in ("source030", "validation015", "validation045"):
                folder = root / "development" / (suffix + "_" + case_name)
                run("develop_" + suffix + "_" + case_name, [cpu, scripts / "evaluate_granular_act_development.py",
                    "--execution-plan", args.execution_plan.resolve(), "--case", case_name,
                    "--training-report", model_report, "--grader-reference", reference,
                    "--expert-profile", "event", "--output-dir", folder], report=folder / "report.json",
                    required={"evaluation_completed": True})
                result = json.loads((folder / "report.json").read_text())
                expected_model = json.loads(model_report.read_text())
                expected_case = next(item for item in execution["cases"] if item["name"] == case_name)
                expected_initial = Path(expected_case["report"]).parent / "staging/initial_state.pt"
                if (result["policy"]["checkpoint_sha256"] != expected_model["checkpoint_sha256"]
                    or result["initial_state_sha256"] != sha256_file(expected_initial)):
                    raise ValueError("A development result used the wrong model or initial state.")
                development.append({"mode": suffix, "case": case_name, "passed": result["passed"],
                    "report": str(folder / "report.json"), "stop_reason": result["stop_reason"]})
                (root / "development_scores.json").write_text(json.dumps(development, indent=2) + "\n")
                if case_name == "source030" and not result["passed"]:
                    break
        complete_development = len(development) == 6 and all(row["passed"] for row in development)
        if not complete_development:
            update("development_gate_failed", status="needs_policy_iteration", development=development,
                test_gate_open=False, final_test_evaluation_completed=False)
            return
        update("development_gate_passed", test_gate_open=True)
        run("final_test_comparison", [cpu, scripts / "evaluate_granular_act_pair.py",
            "--execution-plan", args.execution_plan.resolve(), "--training-plan", training_plan,
            "--rgb-training-report", model_reports["rgb"], "--masked-training-report", model_reports["masked"],
            "--expert-profile", "event", "--grader-reference", reference, "--test-only",
            "--output-dir", root / "final_test"], report=root / "final_test/report.json",
            required={"evaluation_completed": True})
        update("bounded_candidate_evaluated", status="finished", final_test_evaluation_completed=True,
            final_test_report=str(root / "final_test/report.json"))
    except Exception as error:
        update("execution_failed", status="failed", error=str(error), test_gate_open=False)
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()


if __name__ == "__main__":
    main()
