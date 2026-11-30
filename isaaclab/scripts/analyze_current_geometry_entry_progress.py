#!/usr/bin/env python3
"""Summarize matched-start engineering probes without claiming a success rate."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    names = ["current_geometry_prepared_expert_v1", "current_geometry_clear_entry_v1",
             "current_geometry_face_entry_v1", "current_geometry_distance_cut_v1"]
    rows, reference = [], None
    for name in names:
        path = args.log_root / name / "report.json"
        report = json.loads(path.read_text())
        checkpoint = path.parent / "checkpoints/before_trip_1.pt"
        snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if reference is None:
            reference = snapshot["physics"]
        same_start = all(torch.equal(value, snapshot["physics"][key]) for key, value in reference.items())
        if not same_start or not report["from_initial_reset"]:
            raise ValueError("Engineering comparisons require identical exposed initial physical state.")
        if not report["asset_geometry_audit"]["passed"]:
            raise ValueError("All compared runs must use geometry matching the declared scene.")
        prep = report["entry_preparations"][0]
        handoff = report["local_handoffs"][0]["result"] if report["local_handoffs"] else None
        rows.append({"name": name, "report": str(path.resolve()),
            "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "exposed_start_physics_exactly_equal": same_start,
            "entry_pose_ready": prep["ready"], "entry_blade_clearance_m": prep["lip_clearance_m"],
            "local_skill_attempted": handoff is not None,
            "withdrawal_verified_particles": 0 if handoff is None else handoff["metrics"]["stable_retained_count"],
            "local_skill_accepted": False if handoff is None else handoff["accepted"],
            "stable_receiver_particles": report["stable_delivered_particles"],
            "certified_delivered_particles": sum(len(row["certified_delivered_ids"]) for row in report["completions"]),
            "passed": report["passed"], "whole_pile_success": report["whole_pile_success"]})
    result = {"schema": "wheel_loader_matched_entry_progress_v1", "seed": 42, "num_envs": 1,
        "actual_bucket_width_m": 2.8, "first_trip_required_load": 6, "first_trip_required_delivery": 5,
        "comparison_scope": "One engineering probe per configuration from equal exposed start physics; not a success-rate estimate.",
        "whole_pile_success_validated": False, "configurations": rows}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = ["Fixed retreat", "Clear full reach", "+ Low approach", "+ Distance budget"]
    colors = ["#b96d69", "#739eb1", "#5f95a6", "#3e8c75"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), constrained_layout=True)
    xs = np.arange(4)
    axes[0].axhspan(4.5, 12, color="#3e8c75", alpha=.10, label="Native entry height band")
    bars = axes[0].bar(xs, [r["entry_blade_clearance_m"] * 100 for r in rows], color=colors, width=.65)
    axes[0].bar_label(bars, fmt="%.1f cm", padding=4)
    axes[0].set(xticks=xs, xticklabels=labels, ylabel="Blade clearance (cm)", ylim=(0, 29), title="Establish the entry pose before scooping")
    axes[0].legend(fontsize=8, loc="upper right")
    bars = axes[1].bar(xs, [r["withdrawal_verified_particles"] for r in rows], color=colors, width=.65)
    axes[1].bar_label(bars, padding=4)
    axes[1].axhline(6, linestyle="--", color="#a36b39", linewidth=1.3, label="Unchanged first-trip load requirement: 6")
    axes[1].text(0, .6, "Preparation\nblocked", ha="center", fontsize=8)
    axes[1].text(3, 7, "6 certified deliveries\n9 stable in receiver", ha="center", color="#286f5c", fontsize=10)
    axes[1].set(xticks=xs, xticklabels=labels, ylabel="Withdrawn, supported particles", ylim=(0, 9), title="Verified load and complete first-trip outcome")
    axes[1].legend(fontsize=8, loc="upper left")
    for axis in axes:
        axis.tick_params(axis="x", labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.15)
        axis.set_axisbelow(True)
    fig.suptitle("Geometry-consistent 2.8 m loader | seed 42 | matched exposed start state", fontsize=12)
    fig.savefig(args.output_dir / "entry_progress.png", dpi=160)
    plt.close(fig)
    print(json.dumps({"matched_configurations": len(rows), "first_trip_certified_delivered": rows[-1]["certified_delivered_particles"],
        "first_trip_stable_receiver": rows[-1]["stable_receiver_particles"], "whole_pile_success": False}))


if __name__ == "__main__":
    main()
