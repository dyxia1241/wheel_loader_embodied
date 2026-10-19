#!/usr/bin/env python3
"""Validate a golden trajectory dataset without starting Isaac Sim."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


parser = argparse.ArgumentParser(description="Validate a wheel-loader golden dataset.")
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--seeds", type=int, nargs="+")
parser.add_argument("--min-episodes", type=int, default=1)
parser.add_argument("--report", type=Path, required=True)
args = parser.parse_args()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from closed_loop import validate_golden_dataset  # noqa: E402


TASK_ID = "Isaac-WheelLoader-Fixed-Scoop-Direct-v0"


def main() -> None:
    report = validate_golden_dataset(
        args.dataset,
        expected_task_id=TASK_ID,
        expected_seeds=args.seeds,
        min_episodes=args.min_episodes,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("GOLDEN_DATASET_VALIDATION_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
