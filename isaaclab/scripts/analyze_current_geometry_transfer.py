#!/usr/bin/env python3
"""Measure repeated transfer, trip timing and remaining material from saved physics."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import torch


def analyze(path):
    report = json.loads(path.read_text())
    if report.get("schema") != "wheel_loader_current_geometry_expert_canary_v1" or not report["from_initial_reset"]:
        raise ValueError("Use a fresh current-geometry expert report.")
    if not report["asset_geometry_audit"]["passed"] or report["initial_particles"] != 160:
        raise ValueError("The physical geometry and inventory contract must match.")
    if report["terminal_snapshot_after_auto_reset"] or report["terminal_snapshot"] is None:
        raise ValueError("A terminal snapshot from the same episode is required.")
    state_path = Path(report["terminal_snapshot"]["path"])
    if hashlib.sha256(state_path.read_bytes()).hexdigest() != report["terminal_snapshot"]["sha256"]:
        raise ValueError("Terminal state digest changed.")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    stable = set(state["extras"]["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist())
    if len(stable) != report["stable_delivered_particles"]:
        raise ValueError("Terminal physics and reported deliveries disagree.")
    completions = report["completions"]
    if len(completions) != report["completed_canary_trips"]:
        raise ValueError("Completed trip accounting is incomplete.")
    if report["whole_pile_success"] and len(stable) != 160:
        raise ValueError("Partial delivery is not whole-pile success.")
    positions = state["physics"]["particle_pose"][0, :, :3] - state["compatibility"]["env_origins"][0]
    in_bucket = state["task_tensors"]["_contained"][0]
    layout = runpy.run_path(str(Path(__file__).resolve().parents[1] / "wheel_loader_task/granular_multicycle_layout.py"))
    front = layout["PICKUP_APRON_FRONT_LIP_CENTER"][0] - layout["PICKUP_APRON_FRONT_LIP_SIZE"][0] / 2
    apron_front = layout["PICKUP_APRON_CENTER"][0] - layout["PICKUP_APRON_SIZE"][0] / 2
    apron_rear = layout["PICKUP_APRON_CENTER"][0] + layout["PICKUP_APRON_SIZE"][0] / 2
    rear = layout["FEED_RAMP_CENTER"][0] + layout["FEED_RAMP_SIZE"][0] / 2
    remaining = []
    counts = dict.fromkeys(["front_pocket", "pickup_apron", "feed_ramp", "yard", "bucket"], 0)
    for particle_id, xyz in enumerate(positions.tolist()):
        if particle_id in stable:
            continue
        x, y, z = xyz
        region = "bucket" if bool(in_bucket[particle_id]) else (
            "yard" if abs(y) > layout["PICKUP_APRON_SIZE"][1] / 2 or not front <= x <= rear else (
            "front_pocket" if x < apron_front else "pickup_apron" if x <= apron_rear else "feed_ramp"))
        counts[region] += 1
        remaining.append({"id": particle_id, "position_xyz_m": xyz, "region": region})
    trips, union, previous_end = [], set(), 0
    for index, completion in enumerate(completions):
        new_ids = set(completion["new_delivered_ids"])
        certified = set(completion["certified_delivered_ids"])
        if union & new_ids or not certified <= new_ids or not completion["previous_delivery_preserved"]:
            raise ValueError("Trip delivery certificates overlap or lost prior deliveries.")
        union |= new_ids
        if report["passed"] and not union <= stable:
            raise ValueError("A passed rollout lost a completed delivery.")
        prep = report["entry_preparations"][index]
        handoff = report["local_handoffs"][index]["result"]
        checkpoint = path.parent / "checkpoints" / f"before_trip_{index + 1}.pt"
        before = torch.load(checkpoint, map_location="cpu", weights_only=False)
        start = int(before["task_tensors"]["episode_length_buf"][0])
        dt = report["simulated_seconds"] / report["steps"]
        end = completion["steps"]
        prep_steps = prep["steps"]
        local_steps = round(handoff["local_action_window_s"] / dt)
        phases = {"return_and_approach_s": (start - previous_end) * dt,
                  "entry_preparation_s": prep_steps * dt, "local_scoop_s": local_steps * dt,
                  "transport_and_dump_s": (end - start - prep_steps - local_steps) * dt}
        trips.append({"trip": index + 1, "new_delivered": len(new_ids), "certified_delivered": len(certified),
            "cumulative_delivered": completion["cumulative_stable_delivered"],
            "trip_seconds": (end - previous_end) * dt, "phases": phases,
            "first_trip_prefix_sha256": completion["action_prefix_sha256"]})
        previous_end = end
    result = {"schema": "wheel_loader_current_geometry_transfer_analysis_v1", "source_report": str(path.resolve()),
        "source_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "passed_canary": report["passed"],
        "whole_pile_success": report["whole_pile_success"], "completed_trips": len(trips), "stable_delivered": len(stable),
        "initial_particles": 160, "remaining_by_region": counts, "trips": trips,
        "remaining_particles": remaining, "timing_note": "First trip starts at reset; later trips include return travel.",
        "safety": report["safety"], "resources": report.get("resources")}
    return result


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), constrained_layout=True)
    trips = result["trips"]
    xs = np.arange(1, len(trips) + 1)
    times, cumulative, elapsed = [0], [0], 0
    for row in trips:
        elapsed += row["trip_seconds"]
        times.append(elapsed)
        cumulative.append(row["cumulative_delivered"])
    axes[0, 0].step(times, cumulative, where="post", color="#367b96", linewidth=2)
    axes[0, 0].scatter(times[1:], cumulative[1:], color="#367b96", s=30)
    axes[0, 0].set(xlabel="Simulation time (s)", ylabel="Stable receiver particles", title="Cumulative transfer")
    axes[0, 1].bar(xs - .18, [r["new_delivered"] for r in trips], width=.36, label="All new deliveries", color="#6b9daf")
    axes[0, 1].bar(xs + .18, [r["certified_delivered"] for r in trips], width=.36, label="Certified load delivered", color="#3e8c75")
    axes[0, 1].set(xticks=xs, xlabel="Trip", ylabel="Particles", title="Delivered per trip")
    axes[0, 1].legend(fontsize=8)
    bottom = np.zeros(len(trips))
    for key, label, color in [("return_and_approach_s", "Return / approach", "#b5c8d3"),
            ("entry_preparation_s", "Clear / lower / approach face", "#d9b277"),
            ("local_scoop_s", "Local scoop", "#5f9b87"), ("transport_and_dump_s", "Transport / dump", "#668da8")]:
        values = np.array([row["phases"][key] for row in trips])
        axes[1, 0].bar(xs, values, bottom=bottom, color=color, label=label)
        bottom += values
    axes[1, 0].set(xticks=xs, xlabel="Trip", ylabel="Simulation seconds", title="Whole-trip timing; first trip has no return")
    axes[1, 0].legend(fontsize=7, loc="upper left")
    for region, color in [("front_pocket", "#ca9a5c"), ("pickup_apron", "#7a9e67"), ("feed_ramp", "#5a8fa4"),
                          ("yard", "#b86b68"), ("bucket", "#916fa3")]:
        points = [row["position_xyz_m"] for row in result["remaining_particles"] if row["region"] == region]
        if points:
            axes[1, 1].scatter([p[0] for p in points], [p[1] for p in points], s=17, color=color, alpha=.8,
                label=f"{region}: {len(points)}")
    axes[1, 1].set(xlabel="World x (m)", ylabel="World y (m)", title="Remaining material, top view")
    axes[1, 1].legend(fontsize=7)
    for axis in axes.flat:
        axis.grid(alpha=.15)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    fig.suptitle(f"2.8 m loader | seed 42 | {result['stable_delivered']}/160 delivered | whole-pile success: {result['whole_pile_success']}", fontsize=12)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, args.output_dir / "transfer_progress.png")
    print(json.dumps({key: result[key] for key in ("completed_trips", "stable_delivered", "remaining_by_region", "whole_pile_success")}))


if __name__ == "__main__":
    main()
