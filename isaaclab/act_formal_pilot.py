"""Contracts and helpers for the bounded formal ACT pilot."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from lerobot_bridge import sha256_file, sha256_tree
from lerobot_bridge.contract import canonical_json_sha256


ACT_FORMAL_CONFIG_SCHEMA = "wheel_loader_hopper_act_formal_config_v1"
ACT_FORMAL_CONFIG_SCHEMA_V2 = "wheel_loader_hopper_act_formal_config_v2"
ACT_FORMAL_CONFIG_SCHEMAS = {ACT_FORMAL_CONFIG_SCHEMA, ACT_FORMAL_CONFIG_SCHEMA_V2}
ACT_FORMAL_PLAN_SCHEMA = "wheel_loader_hopper_act_formal_plan_v1"
ACT_TRAIN_VIEW_SCHEMA = "wheel_loader_hopper_act_train_view_v1"


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def write_json(path: str | Path, value: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def resolve_project_path(project_root: Path, value: str) -> Path:
    path = (project_root / value).resolve()
    if not path.is_relative_to(project_root.resolve()):
        raise ValueError(f"ACT formal path leaves the project root: {value}.")
    return path


def git_commit(project_root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def validate_config(config: dict[str, Any]) -> None:
    if config.get("schema") not in ACT_FORMAL_CONFIG_SCHEMAS:
        raise ValueError("Unsupported formal ACT configuration schema.")
    dataset = config.get("dataset", {})
    train = dataset.get("train_episodes")
    validation = dataset.get("validation_episodes")
    test = dataset.get("test_episodes")
    if not all(isinstance(value, list) and value for value in (train, validation, test)):
        raise ValueError("Formal ACT requires non-empty train/validation/test splits.")
    combined = train + validation + test
    if sorted(combined) != list(range(30)) or len(set(combined)) != 30:
        raise ValueError("Formal ACT splits must partition exactly 30 episodes.")
    if len(train) != 24 or len(validation) != 3 or len(test) != 3:
        raise ValueError("Formal ACT split counts must remain 24/3/3.")
    if (
        dataset.get("fps") != 15
        or dataset.get("image_shape_chw") != [3, 240, 320]
        or dataset.get("state_dim") != 23
        or dataset.get("action_dim") != 4
    ):
        raise ValueError("Formal ACT dataset dimensions differ from the deployable contract.")
    policy_start_frame = dataset.get("policy_start_frame", 0)
    if not isinstance(policy_start_frame, int) or not 0 <= policy_start_frame <= 120:
        raise ValueError("ACT policy_start_frame is outside the bounded range.")
    if config.get("schema") == ACT_FORMAL_CONFIG_SCHEMA_V2:
        deployment = config.get("deployment", {})
        if (
            policy_start_frame != 48
            or deployment.get("policy_start_frame") != policy_start_frame
            or deployment.get("control_steps_per_sample") != 2
            or deployment.get("warmup_control_steps") != 96
            or deployment.get("warmup_control_steps")
            != policy_start_frame * deployment.get("control_steps_per_sample", 0)
        ):
            raise ValueError("Formal ACT v2 settle crop and deployment warm-up disagree.")
        warmup_action = deployment.get("warmup_action")
        if (
            not isinstance(warmup_action, list)
            or len(warmup_action) != 4
            or not all(isinstance(value, (int, float)) and -1.0 <= value <= 1.0 for value in warmup_action)
        ):
            raise ValueError("Formal ACT v2 warm-up action is invalid.")

    policy = config.get("policy", {})
    if policy.get("type") != "act" or policy.get("device") != "cuda":
        raise ValueError("The formal pilot requires a CUDA ACT policy.")
    if not 1 <= int(policy.get("n_action_steps", 0)) <= int(policy.get("chunk_size", 0)) <= 60:
        raise ValueError("ACT action horizon is outside the bounded range.")
    if policy.get("vision_backbone") != "resnet18":
        raise ValueError("The first formal pilot is pinned to ResNet-18.")

    phases = config.get("phases", {})
    for name, maximum_steps in (("canary", 200), ("pilot", 5000)):
        phase = phases.get(name, {})
        if (
            phase.get("batch_size") not in (1, 2, 4)
            or phase.get("num_workers") != 0
            or not 1 <= int(phase.get("steps", 0)) <= maximum_steps
            or not 1 <= int(phase.get("validation_samples", 0)) <= 512
            or not 1 <= int(phase.get("save_freq", 0)) <= int(phase.get("steps", 0))
        ):
            raise ValueError(f"Formal ACT {name} settings exceed the bounded policy.")
    if not set(phases["canary"]["episodes"]).issubset(set(train)):
        raise ValueError("The ACT canary may only use formal training episodes.")
    if phases["pilot"]["episodes"] != train:
        raise ValueError("The formal ACT pilot must use all and only training episodes.")

    resources = config.get("resources", {})
    if (
        resources.get("minimum_free_gpu_mib", 0) < 14336
        or resources.get("maximum_total_gpu_mib", 99999) > 18432
        or resources.get("minimum_available_system_memory_gib", 0) < 16.0
        or not 0.4 <= float(resources.get("per_process_memory_fraction", 0)) <= 0.65
        or not 1 <= int(resources.get("omp_num_threads", 0)) <= 4
        or resources.get("isaac_concurrency_allowed") is not False
    ):
        raise ValueError("Formal ACT resource gates are too permissive.")


def train_only_stats(normalization: dict[str, Any]) -> dict[str, Any]:
    if (
        normalization.get("status") != "passed"
        or normalization.get("leakage_audit")
        != {
            "full_dataset_meta_stats_ignored": True,
            "validation_frames_used": 0,
            "test_frames_used": 0,
            "passed": True,
        }
        or normalization.get("training_started") is not False
    ):
        raise ValueError("Strict train-only normalization did not pass its leakage audit.")
    source = normalization["normalization"]
    state = source["observation.state"]
    action = source["action"]
    image = source["observation.images.policy_camera"]
    if state["shape"] != [23] or action["shape"] != [4]:
        raise ValueError("Normalization dimensions differ from the formal ACT contract.")
    if state["count"] != action["count"] or state["count"] != normalization["split"]["train_frames"]:
        raise ValueError("State/action normalization counts disagree with the train split.")
    return {
        "observation.images.policy_camera": {
            "mean": [[[float(value)]] for value in image["mean"]],
            "std": [[[float(value)]] for value in image["std"]],
            "count": [0],
        },
        "observation.state": {
            field: state[field] for field in ("mean", "std", "min", "max")
        }
        | {"count": [state["count"]]},
        "action": {field: action[field] for field in ("mean", "std", "min", "max")}
        | {"count": [action["count"]]},
    }


def build_plan(project_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    validate_config(config)
    dataset_cfg = config["dataset"]
    source_root = resolve_project_path(project_root, dataset_cfg["source_root"])
    train_view_root = resolve_project_path(project_root, dataset_cfg["train_view_root"])
    plan_path = resolve_project_path(project_root, dataset_cfg["randomization_plan"])
    validation_path = resolve_project_path(project_root, dataset_cfg["validation_report"])
    normalization_path = resolve_project_path(project_root, dataset_cfg["normalization_report"])
    validation = load_json(validation_path)
    normalization = load_json(normalization_path)
    randomization_plan = load_json(plan_path)
    train_view = load_json(train_view_root / "meta" / "act_train_view.json")

    source_tree_sha256, source_files, source_bytes = sha256_tree(source_root)
    view_tree_sha256, view_files, view_bytes = sha256_tree(train_view_root)
    expected_splits = {
        "train": dataset_cfg["train_episodes"],
        "validation": dataset_cfg["validation_episodes"],
        "test": dataset_cfg["test_episodes"],
    }
    policy_start_frame = int(dataset_cfg.get("policy_start_frame", 0))
    observed_splits = {name: [] for name in expected_splits}
    for episode in randomization_plan["episodes"]:
        observed_splits[episode["split"]].append(episode["episode_index"])
    if observed_splits != expected_splits:
        raise ValueError("ACT config splits differ from the frozen randomization plan.")
    if (
        validation.get("status") != "passed"
        or validation.get("episodes") != 30
        or validation.get("split_counts") != {"train": 24, "validation": 3, "test": 3}
        or validation.get("dataset_tree_sha256") != source_tree_sha256
        or validation.get("dataset_bytes") != source_bytes
        or Path(validation.get("dataset_dir", "")).resolve() != source_root
        or validation.get("action_dim") != 4
        or validation.get("deployable_state_dim") != 23
        or validation.get("privileged_state_excluded_from_training") is not True
    ):
        raise ValueError("Formal validation report is incompatible with ACT training.")
    if (
        normalization["source"]["dataset_tree_sha256"] != source_tree_sha256
        or normalization["source"]["validation_report_sha256"] != sha256_file(validation_path)
        or normalization["source"]["plan_sha256"] != randomization_plan["sha256"]
        or normalization["split"]["train_episodes"] != expected_splits["train"]
        or normalization["split"]["validation_episodes_excluded"] != expected_splits["validation"]
        or normalization["split"]["test_episodes_excluded"] != expected_splits["test"]
        or int(normalization["split"].get("minimum_frame_index", 0))
        != policy_start_frame
    ):
        raise ValueError("Normalization provenance or split binding is invalid.")
    expected_stats = train_only_stats(normalization)
    actual_stats = load_json(train_view_root / "meta" / "stats.json")
    if actual_stats != expected_stats:
        raise ValueError("ACT train view does not contain the strict train-only statistics.")
    if (
        train_view.get("schema") != ACT_TRAIN_VIEW_SCHEMA
        or train_view.get("source_dataset_tree_sha256") != source_tree_sha256
        or train_view.get("normalization_report_sha256") != sha256_file(normalization_path)
        or train_view.get("validation_report_sha256") != sha256_file(validation_path)
        or int(train_view.get("policy_start_frame", 0)) != policy_start_frame
        or train_view.get("train_frames") != normalization["split"]["train_frames"]
    ):
        raise ValueError("ACT train view provenance is invalid.")

    return {
        "schema": ACT_FORMAL_PLAN_SCHEMA,
        "status": "ready",
        "source_git_commit": git_commit(project_root),
        "config": config,
        "config_sha256": canonical_json_sha256(config),
        "source_dataset": {
            "directory": str(source_root),
            "tree_sha256": source_tree_sha256,
            "files": source_files,
            "bytes": source_bytes,
        },
        "train_view": {
            "directory": str(train_view_root),
            "tree_sha256": view_tree_sha256,
            "files": view_files,
            "bytes": view_bytes,
            "stats_sha256": sha256_file(train_view_root / "meta" / "stats.json"),
        },
        "randomization_plan": {
            "path": str(plan_path),
            "sha256": randomization_plan["sha256"],
        },
        "validation_report": {
            "path": str(validation_path),
            "sha256": sha256_file(validation_path),
        },
        "normalization_report": {
            "path": str(normalization_path),
            "sha256": sha256_file(normalization_path),
            "train_frames": normalization["split"]["train_frames"],
            "source_train_frames": normalization["split"].get(
                "source_train_frames", normalization["split"]["train_frames"]
            ),
            "policy_start_frame": policy_start_frame,
            "excluded_prefix_frames": normalization["split"].get(
                "excluded_prefix_frames", 0
            ),
            "validation_frames_used": normalization["leakage_audit"]["validation_frames_used"],
            "test_frames_used": normalization["leakage_audit"]["test_frames_used"],
        },
        "splits": expected_splits,
        "training_started": False,
        "optimizer_steps": 0,
    }


def verify_plan(project_root: Path, config: dict[str, Any], plan: dict[str, Any]) -> None:
    expected = build_plan(project_root, config)
    if plan != expected:
        raise ValueError("Stored formal ACT plan differs from current immutable inputs.")


def checkpoint_sha256(checkpoint_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(path for path in checkpoint_dir.rglob("*") if path.is_file()):
        digest.update(path.relative_to(checkpoint_dir).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


__all__ = [
    "ACT_FORMAL_CONFIG_SCHEMA",
    "ACT_FORMAL_CONFIG_SCHEMA_V2",
    "ACT_FORMAL_CONFIG_SCHEMAS",
    "ACT_FORMAL_PLAN_SCHEMA",
    "ACT_TRAIN_VIEW_SCHEMA",
    "build_plan",
    "checkpoint_sha256",
    "load_json",
    "resolve_project_path",
    "train_only_stats",
    "validate_config",
    "verify_plan",
    "write_json",
]
