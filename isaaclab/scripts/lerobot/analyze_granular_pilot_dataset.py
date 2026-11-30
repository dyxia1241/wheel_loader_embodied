#!/usr/bin/env python3
"""Summarize physical delivery and actual cut dependence in the frozen pilot."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases, trajectories, images, states = [], {}, {}, {}
    for case in json.loads(args.execution_plan.read_text())["cases"]:
        path = Path(case["report"])
        report = json.loads(path.read_text())
        if not report.get("passed"):
            raise ValueError("Summarize the entire registered successful cohort, without dropping failed cases.")
        staging = path.parent / "staging"
        local = report["local_handoff"]
        telemetry = local["metrics"]["telemetry"]
        rollback = next((row for row in telemetry if row["stage"] == "floor_rollback"), None)
        cases.append({"name": case["name"], "split": case["split"], "source_shift_m": case["source_shift_m"],
            "selected_cut_target_x_m": report["cut_target_x_m"], "extended_cut": local["extended_cut"],
            "actual_lip_x_at_rollback_m": rollback["lip_xyz_m"][0] if rollback else None,
            "retained_at_handoff": len(local["transport_retained_ids"]),
            "new_delivered": len(report["completion"]["new_ids"]), "resources": report["resources"]})
        if case["name"] in ("source000", "source030", "source060"):
            with np.load(staging / "episode.npz") as data:
                trajectories[case["name"]] = data["action"][:540].copy()
                states[case["name"]] = data["observation.state"][0].copy()
            images[case["name"]] = np.array(Image.open(staging / "local_0000.png"), dtype=np.float32)
    matched = [case for case in cases if case["name"] in trajectories]
    cut_span = float(np.ptp([case["actual_lip_x_at_rollback_m"] for case in matched]))
    state_span = max(float(np.abs(value - states["source030"]).max()) for value in states.values())
    dependence = {
        "matched_source_cases": [case["name"] for case in matched],
        "initial_robot_state_max_difference": state_span,
        "actual_cut_endpoint_span_m": cut_span,
        "near_common_deep_cut": cut_span < .05 and all(case["extended_cut"] for case in matched),
        "image_mean_absolute_difference_from_source030": {
            name: float(np.abs(value - images["source030"]).mean()) for name, value in images.items()},
        "action_mean_absolute_difference_from_source030": {
            name: float(np.abs(value - trajectories["source030"]).mean()) for name, value in trajectories.items()},
        "vision_necessity_demonstrated": False,
        "interpretation": "Different scene images and expert commands alone do not prove that vision is necessary. "
            "The shared deep-cut behavior must be considered when interpreting the paired learned-policy evaluation.",
    }
    result = {"schema": "wheel_loader_granular_pilot_cohort_analysis_v1", "cases": cases,
        "split_counts": {split: sum(case["split"] == split for case in cases) for split in ("train", "validation", "test")},
        "matched_condition_analysis": dependence, "whole_pile_success_validated": False}
    (args.output_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    names = [case["name"] for case in cases]
    colors = [{"train": "#348abd", "validation": "#e6a23c", "test": "#8955a7"}[case["split"]] for case in cases]
    axes[0, 0].bar(range(len(cases)), [case["new_delivered"] for case in cases], color=colors)
    axes[0, 0].set_xticks(range(len(cases)), names, rotation=55, ha="right", fontsize=8)
    axes[0, 0].set_ylabel("New stable deliveries")
    axes[0, 0].set_title("Expert cohort: individual scoop + delivery")
    x = [case["source_shift_m"] for case in matched]
    axes[0, 1].plot(x, [case["selected_cut_target_x_m"] for case in matched], "o--", label="Selected target")
    axes[0, 1].plot(x, [case["actual_lip_x_at_rollback_m"] for case in matched], "s-", label="Actual lip at curl start")
    axes[0, 1].set(xlabel="Source translation (m)", ylabel="World x (m)", title="Actual cut is similar across source positions")
    axes[0, 1].legend()
    for name, actions in trajectories.items():
        axes[1, 0].plot(np.arange(540) / 30, actions[:, 0], label=name)
    axes[1, 0].set(xlabel="Local skill time (s)", ylabel="Normalized wheel command", title="Executed expert commands")
    axes[1, 0].legend()
    panorama = np.concatenate([images[name].astype(np.uint8) for name in ("source000", "source030", "source060")], axis=1)
    axes[1, 1].imshow(panorama)
    axes[1, 1].set_title("Same initial robot state; source shifts 0.00 / 0.30 / 0.60 m")
    axes[1, 1].axis("off")
    fig.suptitle("Local ACT pilot data audit - local success is separate from full-pile completion", fontsize=13)
    fig.savefig(args.output_dir / "pilot_overview.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"episodes": len(cases), "actual_cut_endpoint_span_m": cut_span,
        "initial_robot_state_max_difference": state_span, "vision_necessity_demonstrated": False}))


if __name__ == "__main__":
    main()
