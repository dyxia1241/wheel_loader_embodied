#!/usr/bin/env python3
"""Plot measured recovery geometry without mistaking bucket overlaps for payload."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def analyze(path: Path, asset_audit: Path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    geometry, stages = arrays["control_geometry"], arrays["stage"]
    audit = json.loads(asset_audit.read_text())
    rows = []
    for stage in dict.fromkeys(stages):
        indices = np.flatnonzero(stages == stage)
        if stage.startswith("setup_"):
            continue
        index = int(indices[-1])
        relative = arrays["particle_bucket"][index]
        rows.append({
            "stage": str(stage), "last_row": index,
            "lip_xyz_clearance": geometry[index, :3].tolist(),
            "floor_clearance_m": float(geometry[index, 3]),
            "plate_pitch_rad": float(geometry[index, 4]),
            "inboard_count": int(geometry[index, 5]),
            "near_front_count": int(((relative[:, 0] >= 1.53) & (relative[:, 0] <= 2.5)
                & (abs(relative[:, 1]) <= 1.25) & (relative[:, 2] >= -.30)
                & (relative[:, 2] <= .62)).sum()),
        })
    return arrays, {"schema": "wheel_loader_recovery_geometry_analysis_v1",
        "trajectory": str(path.resolve()), "trajectory_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "asset_geometry_audit": str(asset_audit.resolve()),
        "actual_floor_width_m": audit["actual_floor_width_m"],
        "stage_endpoints": rows, "peak_inboard_count": int(geometry[:, 5].max()),
        "qualified_payload_must_be_read_from_physical_report": True,
        "restored_checkpoint_is_not_an_uninterrupted_task_run": True}


def plot(arrays, report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), constrained_layout=True)
    stages = arrays["stage"]
    insertion = np.flatnonzero(stages == "insert")
    rolling = np.flatnonzero(stages == "floor_rollback")
    withdrawal = np.flatnonzero(stages == "retreat")
    indices = [int(insertion[-1]), int(rolling[len(rolling) // 2]), int(withdrawal[-1])]
    for axis, index in zip(axes[0], indices):
        relative = arrays["particle_bucket"][index]
        visible = (abs(relative[:, 1]) <= 1.25) & (relative[:, 0] >= -.2) & (relative[:, 0] <= 2.8)
        inside = abs(relative[:, 1]) <= report["actual_floor_width_m"] / 2
        for mask, color, label in [(visible & inside, "#d49a51", "Within actual floor width"),
                                  (visible & ~inside, "#ba6c75", "Outside actual floor width")]:
            points = relative[mask]
            axis.scatter(points[:, 0], points[:, 2], s=55, color=color, alpha=.8, label=label)
        axis.add_patch(Rectangle((0, -.50), 1.5, .12, color="#526b80"))
        axis.add_patch(Rectangle((0, -.45), .16, .8, color="#526b80"))
        corners = np.array([[-.4, -.04], [.4, -.04], [.4, .04], [-.4, .04]])
        angle = .55
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        axis.add_patch(Polygon(corners @ rotation.T + [1.86, -.23], color="#526b80"))
        axis.add_patch(Rectangle((.2, -.3), 1.33, .7, fill=False, linestyle="--", color="#31876c"))
        axis.set(xlim=(-.15, 2.8), ylim=(-1, .8), aspect="equal", xlabel="Bucket x (m)", ylabel="Bucket z (m)",
            title=f"{stages[index]} | t={index / 30:.1f} s | inner={int(arrays['control_geometry'][index, 5])}")
    times = np.arange(len(stages)) / 30
    geometry = arrays["control_geometry"]
    valid = (geometry[:, 0] > 0) & ~np.isin(stages, ["shared_transport_lift", "route"])
    axes[1, 0].plot(times, np.where(valid, geometry[:, 2], np.nan), label="Blade clearance")
    axes[1, 0].plot(times, np.where(valid, geometry[:, 3], np.nan), label="Floor clearance")
    axes[1, 0].set(xlabel="Time incl. setup (s)", ylabel="Clearance (m)", ylim=(-.08, .7), title="Measured clearances")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot(times, geometry[:, 5], color="#31876c")
    axes[1, 1].set(xlabel="Time incl. setup (s)", ylabel="Particles", title="Native inner-region counter (diagnostic only)")
    initial = arrays["particle_world"][0]
    final = arrays["particle_world"][-1]
    valid = np.ones(len(initial), dtype=bool)
    valid[arrays["initial_delivered_ids"]] = False
    axes[1, 2].scatter(initial[valid, 0], initial[valid, 1], s=12, alpha=.45, label="Before recovery")
    axes[1, 2].scatter(final[valid, 0], final[valid, 1], s=12, alpha=.7, label="After recovery")
    axes[1, 2].set(xlabel="World x (m)", ylabel="World y (m)", title="Undelivered material, top view")
    axes[1, 2].legend(fontsize=8)
    for axis in axes.flat:
        axis.grid(alpha=.15)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Sixth-trip recovery | actual floor width {report['actual_floor_width_m']:.1f} m | measured geometry diagnostic", fontsize=12)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--asset-audit", type=Path, required=True)
    args = parser.parse_args()
    arrays, result = analyze(args.trajectory, args.asset_audit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(arrays, result, args.output_dir / "bucket_geometry.png")
    (args.output_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
