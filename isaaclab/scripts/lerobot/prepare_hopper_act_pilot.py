#!/usr/bin/env python3
"""Create or verify the zero-training ACT pilot plan."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from act_pilot import build_act_pilot_plan, load_json, resolve_project_path  # noqa: E402
from lerobot_bridge import sha256_tree  # noqa: E402


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    config = load_json(args.config)
    dataset = config["dataset"]
    conversion_path = resolve_project_path(PROJECT_ROOT, dataset["conversion_report"])
    validation_path = resolve_project_path(PROJECT_ROOT, dataset["validation_report"])
    plan = build_act_pilot_plan(
        PROJECT_ROOT,
        config,
        load_json(conversion_path),
        load_json(validation_path),
    )
    tree_sha256, file_count, dataset_bytes = sha256_tree(Path(plan["dataset"]["directory"]))
    if (
        tree_sha256 != plan["dataset"]["tree_sha256"]
        or dataset_bytes != plan["dataset"]["bytes"]
    ):
        raise ValueError("ACT pilot dataset changed after validation.")
    plan["dataset"]["files"] = file_count
    if args.verify_only:
        existing = load_json(args.output)
        if existing != plan:
            raise ValueError("Stored ACT pilot plan differs from current inputs.")
        label = "ACT_PILOT_PLAN_VERIFIED"
    else:
        write_json(args.output, plan)
        label = "ACT_PILOT_PLAN_READY"
    print(
        label
        + " "
        + json.dumps(
            {
                "train_episodes": plan["splits"]["train"]["episodes"],
                "holdout_episodes": plan["splits"]["holdout"]["episodes"],
                "optimizer_steps": plan["optimizer_steps"],
                "training_started": plan["training_started"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
