#!/usr/bin/env python3
"""Validate a policy bundle for deployment without starting Isaac Sim."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root / "isaaclab"))
    from closed_loop import (
        DEPLOYMENT_CONFIG_SCHEMA,
        build_deployment_preflight,
        load_config,
        load_json,
    )

    config = load_config(args.config, DEPLOYMENT_CONFIG_SCHEMA)
    manifest = load_json(args.manifest)
    report = build_deployment_preflight(config, manifest, args.model, args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "DEPLOYMENT_PREFLIGHT_READY "
        + json.dumps(
            {
                "status": report["status"],
                "simulator_started": report["simulator_started"],
                "actions_sent": report["actions_sent"],
                "integrity": report["integrity"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
