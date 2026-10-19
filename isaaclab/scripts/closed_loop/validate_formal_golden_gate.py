#!/usr/bin/env python3
"""Require a passed formal golden-data gate before any fit is executed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--summary", type=Path, required=True)
parser.add_argument("--dataset", type=Path, required=True)
args = parser.parse_args()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from closed_loop import sha256_file  # noqa: E402


def main() -> None:
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if summary.get("schema") != "wheel_loader_golden_quality_gate_summary_v1":
        raise ValueError("Expected a golden quality-gate summary v1.")
    if summary.get("status") != "passed" or summary.get("formal_gate_passed") is not True:
        raise ValueError("Formal golden quality gate has not passed.")
    if summary.get("ready_for_large_scale_collection") is not True:
        raise ValueError("Formal summary is not marked ready for the next stage.")
    dataset_sha256 = sha256_file(args.dataset)
    if summary.get("dataset_sha256") != dataset_sha256:
        raise ValueError("Formal summary is bound to a different dataset.")
    print(
        "FORMAL_GOLDEN_GATE_VERIFIED "
        + json.dumps(
            {
                "dataset_sha256": dataset_sha256,
                "episodes": summary["golden_dataset"]["episodes"],
                "task_contract_sha256": summary["task_contract_sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
