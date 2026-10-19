#!/usr/bin/env python3
"""Aggregate isolated per-seed mobile-scoop reports into one smoke report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize_reports(reports: list[dict], input_paths: list[Path]) -> dict:
    """Validate and combine compatible per-seed reports."""
    if not reports:
        raise ValueError("At least one per-seed report is required")
    reference = reports[0]
    stable_keys = (
        "schema",
        "task_id",
        "policy",
        "headless",
        "cameras_enabled",
        "device",
        "num_envs",
        "observation_dim",
        "action_dim",
        "control_dt",
        "asset_digest",
        "loader_usd",
        "payload_usd",
        "reset_seed_method",
    )
    for report in reports[1:]:
        mismatches = [key for key in stable_keys if report.get(key) != reference.get(key)]
        if mismatches:
            raise ValueError(f"Per-seed reports disagree on: {', '.join(mismatches)}")

    seeds = [seed for report in reports for seed in report["seeds"]]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Per-seed reports contain duplicate seeds")
    episode_results = [
        episode for report in reports for episode in report["episode_results"]
    ]
    successes = sum(int(episode["success"]) for episode in episode_results)
    all_succeeded = successes == len(episode_results)
    summary = {key: reference[key] for key in stable_keys}
    summary.update(
        {
            "status": "passed" if all_succeeded else "failed",
            "execution": "isolated_sequential_seed_processes",
            "seeds": seeds,
            "episodes": len(episode_results),
            "successes": successes,
            "success_rate": successes / len(episode_results),
            "wall_seconds": round(sum(report["wall_seconds"] for report in reports), 3),
            "peak_process_rss_gib": max(
                report["peak_process_rss_gib"] for report in reports
            ),
            "episode_results": episode_results,
            "source_reports": [str(path.resolve()) for path in input_paths],
        }
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    summary = summarize_reports(reports, args.inputs)
    all_succeeded = summary["status"] == "passed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("MOBILE_SCOOP_TASK_SUMMARY " + json.dumps(summary, ensure_ascii=False))
    if not all_succeeded:
        raise RuntimeError(
            f"State-feedback expert failed {summary['episodes'] - summary['successes']}/"
            f"{summary['episodes']} isolated episodes."
        )


if __name__ == "__main__":
    main()
