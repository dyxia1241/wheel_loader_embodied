#!/usr/bin/env python3
"""Apply locked offline gates to an existing simulator deployment report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--deployment-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root / "isaaclab"))
    from closed_loop import (
        EVALUATION_CONFIG_SCHEMA,
        evaluate_deployment_report,
        load_config,
        load_json,
        sha256_file,
    )

    config = load_config(args.config, EVALUATION_CONFIG_SCHEMA)
    deployment_report = load_json(args.deployment_report)
    report = evaluate_deployment_report(config, deployment_report)
    report["source_deployment_report_sha256"] = sha256_file(args.deployment_report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "EVALUATION_GATES_" + report["status"].upper() + " "
        + json.dumps(
            {
                "status": report["status"],
                "metrics": report["metrics"],
                "failed_gates": report["failed_gates"],
            },
            ensure_ascii=False,
        )
    )
    if report["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
