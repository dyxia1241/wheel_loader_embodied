#!/usr/bin/env python3
"""Register a passed policy as a candidate; do not deploy or promote it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root / "isaaclab"))
    from closed_loop import build_release_candidate, load_json, sha256_file

    candidate = build_release_candidate(
        load_json(args.manifest),
        load_json(args.preflight),
        load_json(args.evaluation),
    )
    candidate["source_reports"] = {
        "preflight_sha256": sha256_file(args.preflight),
        "evaluation_sha256": sha256_file(args.evaluation),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    print(
        "RELEASE_CANDIDATE_REGISTERED "
        + json.dumps(
            {
                "status": candidate["status"],
                "deployed": candidate["deployed"],
                "model_sha256": candidate["model_sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
