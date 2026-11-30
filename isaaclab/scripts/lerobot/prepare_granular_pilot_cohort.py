#!/usr/bin/env python3
"""Convert a completed registered cohort and bind bounded ACT training to it."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.granular_contract import load_staged_episode
from lerobot_bridge.granular_skill import teacher_signature
from lerobot_bridge.staging import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--intervention-staging", type=Path)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    execution = json.loads(args.execution_plan.read_text())
    if execution["sha256"] != canonical_json_sha256({k: v for k, v in execution.items() if k != "sha256"}):
        raise ValueError("The registered execution plan changed.")
    progress = json.loads(args.execution_plan.with_name("collection_progress.json").read_text())
    expected = {case["name"] for case in execution["cases"]}
    if not progress.get("passed") or progress["status"] != "finished" or set(progress["completed_cases"]) != expected:
        raise ValueError("The complete registered cohort must pass before conversion or training preparation.")
    rollouts = []
    for case in execution["cases"]:
        report = json.loads(Path(case["report"]).read_text())
        staging = Path(case["report"]).parent / "staging"
        manifest, _ = load_staged_episode(staging)
        if (not report.get("passed") or manifest["randomization"]["sha256"] != case["randomization_sha256"]
            or teacher_signature(manifest)["sha256"] != execution["teacher_signature_sha256"]):
            raise ValueError("A registered physical result, initial condition or expert revision did not match.")
        rollouts.append({"name": case["name"], "staging_dir": str(staging.resolve()), "split": case["split"]})
    if args.intervention_staging:
        manifest, _ = load_staged_episode(args.intervention_staging)
        if (manifest.get("intervention_provenance", {}).get("source_split") != "train"
            or teacher_signature(manifest)["sha256"] != execution["teacher_signature_sha256"]):
            raise ValueError("The intervention must come from training and the same frozen expert revision.")
        rollouts.append({"name": "verified_training_intervention", "staging_dir": str(args.intervention_staging.resolve()), "split": "train"})
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    conversion_plan = {"schema": "wheel_loader_granular_local_dataset_plan_v1",
        "execution_plan_sha256": execution["sha256"], "rollouts": rollouts}
    (output / "conversion_plan.json").write_text(json.dumps(conversion_plan, indent=2) + "\n")
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONUNBUFFERED="1")
    cpu = PROJECT_ROOT.parent / "env_lerobot/bin/python"
    act = PROJECT_ROOT.parent / "env_act/bin/python"
    scripts = PROJECT_ROOT / "isaaclab/scripts/lerobot"
    config = PROJECT_ROOT / "isaaclab/configs/act/granular_local_smoke_v1.json"
    commands = [
        [str(cpu), str(scripts / "convert_granular_skill.py"), "--plan", str(output / "conversion_plan.json"),
         "--output-dir", str(args.dataset_dir.resolve()), "--report", str(output / "conversion.json")],
        [str(act), str(scripts / "preflight_granular_act.py"), "--config", str(config),
         "--conversion-report", str(output / "conversion.json"), "--report", str(output / "act_cpu_preflight.json")],
        [str(cpu), str(scripts / "prepare_granular_act_training.py"), "--config", str(config),
         "--conversion-report", str(output / "conversion.json"), "--output", str(output / "training_base_plan.json")],
    ]
    for index, command in enumerate(commands):
        with (output / f"preparation_{index}.log").open("w") as log:
            subprocess.run(command, cwd=PROJECT_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    base = json.loads((output / "training_base_plan.json").read_text())
    if base.get("status") != "ready":
        raise ValueError("The data gate did not authorize bounded training.")
    plan = {key: value for key, value in base.items() if key != "sha256"}
    plan.update(parent_plan_sha256=base["sha256"], purpose="bounded_state_triggered_expert_comparison",
        sampling_protocol="equal_initial_early_transition_uniform_v1",
        checkpoint_selection="mean_of_uniform_and_startup_validation_action_mae", test_evaluation_allowed=False)
    for path in (Path(__file__), scripts / "run_granular_act_repair.py",
                 PROJECT_ROOT / "isaaclab/granular_sampling.py", PROJECT_ROOT / "isaaclab/run_granular_act_pilot.sh"):
        plan["source_sha256"][str(path.relative_to(PROJECT_ROOT))] = sha256_file(path)
    plan["sha256"] = canonical_json_sha256(plan)
    (output / "training_plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "ready", "episodes": len(rollouts), "train_frames": plan["train_frames"],
        "splits": {name: len(indices) for name, indices in plan["splits"].items()}, "training_started": False}))


if __name__ == "__main__":
    main()
