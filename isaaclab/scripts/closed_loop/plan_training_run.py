#!/usr/bin/env python3
"""Create a validated training plan without importing or running a trainer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root / "isaaclab"))
    from closed_loop import TRAINING_CONFIG_SCHEMA, build_training_plan, load_config

    config = load_config(args.config, TRAINING_CONFIG_SCHEMA)
    plan = build_training_plan(config, args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(
        "TRAINING_PLAN_READY "
        + json.dumps(
            {
                "status": plan["status"],
                "optimizer_steps_executed": plan["optimizer_steps_executed"],
                "dataset_sha256": plan["dataset"]["sha256"],
                "splits": plan["splits"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
