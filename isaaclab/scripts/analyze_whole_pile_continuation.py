#!/usr/bin/env python3
"""Report transfer progress and remaining material without relabeling partial success."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def analyze(report: dict, reference: dict | None = None) -> dict:
    if report.get("schema") != "wheel_loader_whole_pile_transfer_verification_v1":
        raise ValueError("Expected a whole-pile verification report.")
    pile = report["whole_pile"]
    if pile["initial_particles"] != 160 or pile["required_stable_particles"] != 160:
        raise ValueError("The original 160-particle task contract must be preserved.")
    if bool(report["success"]) != (report["termination_reason"] == "success"):
        raise ValueError("Task outcome and termination reason disagree.")
    if report["success"] and pile["stable_delivered_particles"] != 160:
        raise ValueError("A partial transfer cannot be whole-pile success.")
    continuation = report["continuation"]
    trips = continuation["trips"]
    if len(trips) != report["completed_cycles"] or len(report["cycle_trace"]) != len(trips):
        raise ValueError("Cycle metrics do not describe every completed trip.")
    prefix_matches = None
    if reference is not None:
        if len(reference["cycle_trace"]) < 4:
            raise ValueError("The regression reference must contain four complete trips.")
        prefix_matches = len(trips) >= 4 and all(
            report["cycle_trace"][i]["action_prefix_sha256"] == reference["cycle_trace"][i]["action_prefix_sha256"]
            and report["cycle_trace"][i]["cumulative_stable_particles"] == reference["cycle_trace"][i]["cumulative_stable_particles"]
            for i in range(4)
        )
    progress = continuation.get("progress", {})
    lost_ids = sorted(set(progress.get("lost_delivery_ids", [])))
    safe = not (report["wheel_material_contact_violation"] or report["final_out_of_bounds_particles"]
                or lost_ids or report["termination_reason"] in (
                    "wheel_material_contact", "hopper_safety_violation", "invalid_state", "previous_delivery_lost"))
    local_scoops = continuation.get("local_scoops", [])
    local_summary = []
    for scoop in local_scoops:
        local = scoop["pile_selected_local_expert"]
        metrics = local["metrics"]
        local_summary.append({
            "trip": scoop["trip"], "attempt": scoop.get("attempt", 1),
            "accepted": local["accepted"], "cut_target_x_m": local["cut_target_x_m"],
            "required_particles": local["required_particles"],
            "nominal_peak_count": metrics["nominal_peak_count"],
            "deep_peak_count": metrics["deep_peak_count"],
            "qualified_lift_peak_count": metrics["qualified_lift_peak_count"],
            "transport_retained_ids": local["transport_retained_ids"],
            "retry_scheduled": scoop.get("retry_scheduled", False),
        })
    rejected = [scoop for scoop in local_summary if not scoop["accepted"]]
    first_drop = next((trip["trip"] for before, trip in zip(trips, trips[1:])
                       if trip["delivered_particles_per_minute"] < before["delivered_particles_per_minute"]), None)
    source_trace = [row for row in report["phase_trace"] if row["cycle"] == report["completed_cycles"]]
    return {
        "schema": "wheel_loader_whole_pile_progress_analysis_v1", "whole_pile_success": report["success"],
        "termination_reason": report["termination_reason"], "completed_trips": len(trips),
        "stable_delivered": pile["stable_delivered_particles"], "initial_particles": 160,
        "transfer_fraction": pile["transfer_fraction"], "safe": safe,
        "continued_beyond_four": len(trips) > 4,
        "original_four_trip_action_prefix_matches": prefix_matches,
        "continued_scooping_gate_passed": safe and len(trips) > 4 and prefix_matches is not False,
        "first_trip_with_lower_delivery_rate_than_previous": first_drop,
        "trips": trips, "remaining_by_region": continuation["remaining_by_region"],
        "local_scoops": local_summary, "rejected_scoops": rejected,
        "unfinished_trip_last_trace": source_trace[-1] if source_trace else None,
        "lost_delivery_ids": lost_ids, "training_started": False,
        "next_stage_data_gate": "requires_expert_checks_on_designed_randomized_conditions",
    }


def plot(report: dict, analysis: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    curve = report["continuation"].get("progress", {}).get("cumulative_delivery_curve", [])
    if curve:
        times = [row["time_s"] for row in curve] + [report["simulated_seconds"]]
        counts = [row["stable_delivered"] for row in curve] + [analysis["stable_delivered"]]
    else:
        times = [0] + [row["time_s"] for row in report["cycle_trace"]] + [report["simulated_seconds"]]
        counts = [0] + [row["cumulative_stable_particles"] for row in report["cycle_trace"]] + [analysis["stable_delivered"]]
    axes[0, 0].step(times, counts, where="post", color="#2b7896", linewidth=2)
    axes[0, 0].set(xlabel="Simulation time (s)", ylabel="Stable deliveries",
                   title=f"Transferred {analysis['stable_delivered']}/160 ({analysis['transfer_fraction']:.1%})")
    trips = analysis["trips"]
    xs = [trip["trip"] for trip in trips]
    bars = axes[0, 1].bar(xs, [trip["delivered_particles"] for trip in trips], color="#4b9477")
    axes[0, 1].bar_label(bars, padding=3)
    axes[0, 1].set(xlabel="Productive trip", ylabel="Particles", xticks=xs, title="Delivered per trip")
    axes[1, 0].plot(xs, [trip["delivered_particles_per_minute"] for trip in trips], "o-", color="#b47738")
    axes[1, 0].set(xlabel="Productive trip", ylabel="Particles / minute", xticks=xs, title="Whole-trip throughput")
    colors = {"feed_ramp": "#709e72", "pickup_apron": "#dfb365", "front_pocket": "#bc785a",
              "yard": "#b45757", "bucket": "#9464a5", "receiver_unsettled": "#518bab"}
    for region, color in colors.items():
        positions = [particle["position_xyz_m"] for particle in report["whole_pile"]["undelivered_particles"]
                     if particle["region"] == region]
        if positions:
            axes[1, 1].scatter([p[0] for p in positions], [p[1] for p in positions], s=16,
                               alpha=0.75, label=f"{region}: {len(positions)}", color=color)
    axes[1, 1].set(xlabel="x (m)", ylabel="y (m)", title="Remaining material, top view", aspect="equal")
    axes[1, 1].legend(fontsize=7, loc="best")
    for axis in axes.flat:
        axis.grid(alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Seed 42 continuous transfer | {analysis['termination_reason']} | whole-pile success: {analysis['whole_pile_success']}", fontsize=11)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    reference = json.loads(args.reference.read_text()) if args.reference else None
    result = analyze(report, reference)
    result["source_report"] = str(args.report.resolve())
    result["source_report_sha256"] = hashlib.sha256(args.report.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(report, result, args.output_dir / "transfer_progress.png")
    print(json.dumps({key: result[key] for key in ("completed_trips", "stable_delivered", "whole_pile_success", "continued_scooping_gate_passed")}))


if __name__ == "__main__":
    main()
