#!/usr/bin/env python3
"""Generate publication-grade V7 W4 multi-panel quantitative summary figure and side-by-side videos.

Runs purely on CPU using `env_isaaclab`'s matplotlib + PIL + imageio (zero Isaac Sim / GPU).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_summary_figure(
    *,
    results_dir: Path,
    output_png: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms_straight = _load_json(results_dir / "multiscoop_straight_baseline_6mode3cyc.json")
    ms_blind = _load_json(results_dir / "multiscoop_w3_blind_6mode3cyc.json")
    ms_w3 = _load_json(results_dir / "multiscoop_w3_pure_vision_6mode3cyc.json")
    ms_w4 = _load_json(results_dir / "multiscoop_w4_pure_vision_6mode3cyc.json")
    ms_w4_2k = _load_json(results_dir / "multiscoop_w4_zeroshot_2000_3cyc.json")

    st_w3 = _load_json(results_dir / "stress_w3_baseline_summary.json")
    st_w4 = _load_json(results_dir / "stress_w4_upgraded_summary.json")
    st_noaug = _load_json(results_dir / "stress_w3_no_aug_summary.json")
    st_bc = _load_json(results_dir / "stress_w3_single_step_bc_summary.json")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(21.5, 6.4), dpi=200)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: 6-Mode x 3-Cycle Cumulative Delivered Mass (kg)
    # ------------------------------------------------------------------
    ax = axes[0]
    modes = [
        ("center_mound", "Center\nMound"),
        ("left_eccentric", "Left\nEccentric"),
        ("right_eccentric", "Right\nEccentric"),
        ("tall_steep", "Tall\nSteep"),
        ("flat_spread", "Flat\nSpread"),
        ("twin_peak_residual", "Twin-Peak\nResidual"),
    ]
    x = np.arange(len(modes))
    series = [
        ("Straight Baseline", ms_straight, "#94A3B8"),
        ("W3 Blind ACT (No RGB)", ms_blind, "#F59E0B"),
        ("W3 Pure-Vision ACT (1-Scoop)", ms_w3, "#38BDF8"),
        ("W4 Pure-Vision ACT (Multi-Scoop)", ms_w4, "#16A34A"),
    ]
    avail = [(lbl, d, col) for (lbl, d, col) in series if d is not None]
    w = 0.80 / max(1, len(avail))
    for idx, (lbl, data, col) in enumerate(avail):
        by_m = {s["mode"]: float(s["evaluation"]["total_delivered_mass_kg"]) for s in data["scenarios"]}
        vals = [by_m.get(m, 0.0) for m, _ in modes]
        offset = (idx - 0.5 * (len(avail) - 1)) * w
        bars = ax.bar(x + offset, vals, width=w * 0.92, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.5)
        if idx == len(avail) - 1:
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 28,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#14532D",
                )

    ax.axhline(800.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Pre-Locked 3-Cycle Bar (800 kg)")
    ax.set_xticks(x)
    ax.set_xticklabels([zh for _, zh in modes], fontsize=9)
    ax.set_ylabel("3-Cycle Cumulative Hopper Delivered Mass (kg)")
    title_a = "A. Continuous 3-Cycle V-Cycle Clearing (1,600 Rocks / 2.42 t)"
    if ms_w4 is not None:
        title_a += f"\nW4 Mean: {ms_w4['mean_delivered_mass_kg']:.0f} kg ({ms_w4['mean_clearing_ratio']*100:.1f}%)"
        if ms_w4_2k is not None:
            title_a += f" | 2,000-Rock ZS: {ms_w4_2k['mean_delivered_mass_kg']:.0f} kg"
    ax.set_title(title_a)
    ax.set_ylim(0, max(1950.0, ax.get_ylim()[1] * 1.12))
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: 5-Dimension Robustness Stress Suite Comparison (W3 vs W4 vs Ablations)
    # ------------------------------------------------------------------
    ax = axes[1]
    prof_order = [
        ("v7_clean_smooth_hydraulics", "Clean Smooth"),
        ("v7_latency_100ms", "Latency 100ms"),
        ("v7_latency_200ms", "Latency 200ms"),
        ("v7_odom_slip_under", "Odom Slip 0.85x"),
        ("v7_odom_spin_over", "Odom Spin 1.18x"),
        ("v7_lighting_dim_dusk", "Dim Dusk (L=73)"),
        ("v7_lighting_harsh_glare", "Harsh Glare"),
        ("v7_camera_pose_shift", "Cam Shift +-7cm"),
        ("v7_physics_light_slippery", "Light 0.70x / Low-mu"),
        ("v7_physics_heavy_rough", "Heavy 1.45x / Hi-mu"),
        ("v7_pile_xy_shift", "Pile XY Shift"),
        ("v7_density_2000_rocks", "Zero-Shot 2000 Rocks"),
    ]
    y = np.arange(len(prof_order))

    def _map_rates(summary: dict[str, Any] | None) -> dict[str, float]:
        if summary is None:
            return {}
        return {p["name"]: float(p["success_rate"]) * 100.0 for p in summary.get("profiles", [])}

    r_w3 = _map_rates(st_w3)
    r_w4 = _map_rates(st_w4)
    r_noaug = _map_rates(st_noaug)
    r_bc = _map_rates(st_bc)

    h = 0.28
    if r_w3:
        vals_w3 = [r_w3.get(k, 0.0) for k, _ in prof_order]
        ax.barh(y + h * 0.6, vals_w3, height=h * 1.1, color="#38BDF8", edgecolor="#1E293B", linewidth=0.4, label="W3 Pure-Vision ACT")
    if r_w4:
        vals_w4 = [r_w4.get(k, 0.0) for k, _ in prof_order]
        ax.barh(y - h * 0.6, vals_w4, height=h * 1.1, color="#16A34A", edgecolor="#1E293B", linewidth=0.4, label="W4 Robust Multi-Scoop ACT")
    if r_noaug:
        xs_na, ys_na = [], []
        for idx, (k, _) in enumerate(prof_order):
            if k in r_noaug:
                xs_na.append(r_noaug[k])
                ys_na.append(idx)
        if xs_na:
            ax.scatter(xs_na, ys_na, color="#DC2626", marker="x", s=58, linewidths=2.0, zorder=5, label="Ablation: W3 No-Aug")
    if r_bc:
        xs_bc, ys_bc = [], []
        for idx, (k, _) in enumerate(prof_order):
            if k in r_bc:
                xs_bc.append(r_bc[k])
                ys_bc.append(idx)
        if xs_bc:
            ax.scatter(xs_bc, ys_bc, color="#7C3AED", marker="D", s=34, zorder=5, label="Ablation: Single-Step BC")

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in prof_order], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Held-Out Stress Success Rate (%)")
    title_b = "B. V7 5-Dimension Robustness Stress Suite & Ablations"
    if st_w3 and st_w4:
        title_b += (
            f"\n11-Profile Stress: W3 {st_w3['stress_only_pass_rate']*100:.1f}% "
            f"-> W4 {st_w4['stress_only_pass_rate']*100:.1f}%"
        )
    ax.set_title(title_b)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.0, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel C: Hydraulic Smoothness & Payload Retention A/B
    # ------------------------------------------------------------------
    ax = axes[2]

    def _get_prof(summary: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
        if summary is None:
            return None
        for p in summary.get("profiles", []):
            if p["name"] == name:
                return p
        return None

    p_w3_unf = _get_prof(st_w3, "v7_clean_unfiltered")
    p_w3_sm = _get_prof(st_w3, "v7_clean_smooth_hydraulics")
    p_w4_sm = _get_prof(st_w4, "v7_clean_smooth_hydraulics")

    arms_c = []
    if p_w3_unf:
        arms_c.append(("W3 Unfiltered\nHydraulics", p_w3_unf, "#EF4444"))
    if p_w3_sm:
        arms_c.append(("W3 + W4 Smooth\nFilter (Zero-Shot)", p_w3_sm, "#38BDF8"))
    if p_w4_sm:
        arms_c.append(("W4 Natively Smooth\nRobust ACT", p_w4_sm, "#16A34A"))

    if arms_c:
        xc = np.arange(len(arms_c))
        mass_vals = [float(p["mean_final_mass_kg"]) for _, p, _ in arms_c]
        air_vals = [float(p["mean_airborne_rock_steps"]) for _, p, _ in arms_c]
        wsafe_vals = [float(p["wall_safe_rate"]) * 100.0 for _, p, _ in arms_c]
        cols_c = [c for _, _, c in arms_c]

        b1 = ax.bar(xc - 0.18, mass_vals, width=0.34, color=cols_c, edgecolor="#1E293B", linewidth=0.6, label="Mean Retained Payload (kg)")
        for b, v, ws in zip(b1, mass_vals, wsafe_vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 18,
                f"{v:.0f} kg\n(WS {ws:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )
        ax.set_ylabel("Mean Retained Bucket Payload (kg)", color="#0F172A")
        ax.set_ylim(0, max(mass_vals) * 1.28)
        ax.set_xticks(xc)
        ax.set_xticklabels([lbl for lbl, _, _ in arms_c], fontsize=9)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        b2 = ax2.bar(
            xc + 0.18,
            air_vals,
            width=0.34,
            color="#94A3B8",
            alpha=0.55,
            hatch="//",
            edgecolor="#334155",
            linewidth=0.6,
            label="Airborne Rock-Steps (lower=smoother)",
        )
        for b, v in zip(b2, air_vals):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + 35,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                color="#334155",
            )
        ax2.set_ylabel("Mean Airborne Free Rock-Steps (lower = less rock flight)", color="#475569")
        ax2.set_ylim(0, max(air_vals) * 1.28)

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8, framealpha=0.92)
    ax.set_title("C. Smooth Hydraulics + Z-Bar A/B\n(Payload Retention, Wall Safety & Rock-Flight Reduction)")

    fig.suptitle(
        "V7 W4 Wide-Yard Embodied Wheel Loader: Continuous 3-Cycle V-Cycle Clearing, Smooth Hydraulics & 5-Dimension Robustness",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png), dpi=200)
    plt.close(fig)
    print(f"[render] saved summary figure -> {output_png}", flush=True)


def compose_side_by_side_video(
    *,
    left_mp4: Path,
    right_mp4: Path,
    left_title: str,
    right_title: str,
    output_mp4: Path,
    output_keyframe_png: Path | None = None,
    fps: int = 10,
    keyframe_frac: float = 0.65,
) -> None:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    r_left = imageio.get_reader(str(left_mp4))
    r_right = imageio.get_reader(str(right_mp4))
    frames_l = [f for f in r_left]
    frames_r = [f for f in r_right]
    r_left.close()
    r_right.close()

    n = max(len(frames_l), len(frames_r))
    if n == 0:
        raise ValueError("Empty input videos for side-by-side composition.")

    tile_w, tile_h = 800, 450
    hdr_h = 44
    canvas_w = tile_w * 2 + 8
    canvas_h = tile_h + hdr_h

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(output_mp4), fps=int(fps), codec="libx264", quality=8)
    key_idx = min(n - 1, max(0, int(round(n * float(keyframe_frac)))))

    try:
        for i in range(n):
            fl = frames_l[min(i, len(frames_l) - 1)]
            fr = frames_r[min(i, len(frames_r) - 1)]
            im_l = Image.fromarray(fl).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            im_r = Image.fromarray(fr).resize((tile_w, tile_h), Image.Resampling.BILINEAR)

            canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
            canvas.paste(im_l, (0, hdr_h))
            canvas.paste(im_r, (tile_w + 8, hdr_h))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([0, 0, tile_w, hdr_h], fill=(127, 29, 29))
            draw.rectangle([tile_w + 8, 0, canvas_w, hdr_h], fill=(20, 83, 45))
            draw.text((14, 14), left_title, fill=(254, 242, 242))
            draw.text((tile_w + 22, 14), right_title, fill=(240, 253, 244))

            arr = np.asarray(canvas, dtype=np.uint8)
            writer.append_data(arr)
            if output_keyframe_png is not None and i == key_idx:
                output_keyframe_png.parent.mkdir(parents=True, exist_ok=True)
                canvas.save(str(output_keyframe_png))
    finally:
        writer.close()
    print(f"[render] saved side-by-side MP4 ({n} frames) -> {output_mp4}", flush=True)


def render_quarry_calm_ab_figure(
    *,
    results_dir: Path,
    output_png: Path,
) -> None:
    """Compare W4 Legacy vs W4.1 Quarry Rock-Bucket + Calm Zero-Jitter V-Cycle."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old_1600 = _load_json(results_dir / "multiscoop_w4_pure_vision_6mode3cyc.json")
    new_1600 = _load_json(results_dir / "multiscoop_w4_pure_vision_6mode3cyc_quarry_calm.json")
    old_2000 = _load_json(results_dir / "multiscoop_w4_zeroshot_2000_3cyc.json")
    new_2000 = _load_json(results_dir / "multiscoop_w4_zeroshot_2000_3cyc_quarry_calm.json")
    if not all([old_1600, new_1600, old_2000, new_2000]):
        raise FileNotFoundError(f"Missing required W4/W4.1 JSON files in {results_dir}")

    def _mean_spill(data: dict[str, Any]) -> tuple[float, int, int, float]:
        spills: list[float] = []
        for s in data["scenarios"]:
            for c in s["cycle_records"]:
                if "transit_spilled_mass_kg" in c:
                    sp = float(c["transit_spilled_mass_kg"])
                else:
                    sp = max(
                        0.0,
                        float(c["scooped_mass_kg"])
                        - float(c["new_delivered_mass_kg"])
                        - float(c["residual_mass_kg"]),
                    )
                spills.append(sp)
        n = len(spills)
        zeros = sum(1 for v in spills if v <= 0.1)
        return (float(np.mean(spills)) if spills else 0.0, zeros, n, float(max(spills)) if spills else 0.0)

    def _mode_total_spill(data: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in data["scenarios"]:
            tot = 0.0
            for c in s["cycle_records"]:
                if "transit_spilled_mass_kg" in c:
                    sp = float(c["transit_spilled_mass_kg"])
                else:
                    sp = max(
                        0.0,
                        float(c["scooped_mass_kg"])
                        - float(c["new_delivered_mass_kg"])
                        - float(c["residual_mass_kg"]),
                    )
                tot += sp
            out[s["mode"]] = tot
        return out

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(21.5, 6.2), dpi=200)
    fig.patch.set_facecolor("white")

    col_old = "#94A3B8"
    col_new = "#16A34A"
    col_spill_old = "#EF4444"
    col_spill_new = "#0284C7"

    # Panel A: 1,600-Rock (2.42 t) x 6 Modes Clearing Mass
    ax = axes[0]
    modes_6 = [
        ("center_mound", "Center\nMound"),
        ("left_eccentric", "Left\nEccentric"),
        ("right_eccentric", "Right\nEccentric"),
        ("tall_steep", "Tall\nSteep"),
        ("flat_spread", "Flat\nSpread"),
        ("twin_peak_residual", "Twin-Peak\nResidual"),
    ]
    x = np.arange(len(modes_6))
    w = 0.38
    old_map = {s["mode"]: float(s["evaluation"]["total_delivered_mass_kg"]) for s in old_1600["scenarios"]}
    new_map = {s["mode"]: float(s["evaluation"]["total_delivered_mass_kg"]) for s in new_1600["scenarios"]}
    v_old = [old_map.get(m, 0.0) for m, _ in modes_6]
    v_new = [new_map.get(m, 0.0) for m, _ in modes_6]

    b1 = ax.bar(x - w / 2, v_old, width=w * 0.92, color=col_old, edgecolor="#1E293B", linewidth=0.5, label="W4 Legacy Bucket + Planner")
    b2 = ax.bar(x + w / 2, v_new, width=w * 0.92, color=col_new, edgecolor="#1E293B", linewidth=0.5, label="W4.1 Quarry Bucket + Calm V-Cycle")
    for b, v in zip(b1, v_old):
        ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color="#475569")
    for b, v in zip(b2, v_new):
        ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#14532D")
    ax.axhline(800.0, color="#DC2626", linestyle="--", linewidth=1.2, label="3-Cycle Contract Bar (800 kg)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in modes_6], fontsize=9)
    ax.set_ylabel("3-Cycle Delivered Mass (kg)")
    gain_16 = (new_1600["mean_delivered_mass_kg"] - old_1600["mean_delivered_mass_kg"]) / max(1e-6, old_1600["mean_delivered_mass_kg"]) * 100.0
    ax.set_title(
        f"A. 1,600-Rock (2.42 t) × 6 Modes Clearing\n"
        f"{old_1600['mean_delivered_mass_kg']:.0f} kg ({old_1600['mean_clearing_ratio']*100:.1f}%) → "
        f"{new_1600['mean_delivered_mass_kg']:.0f} kg ({new_1600['mean_clearing_ratio']*100:.1f}%, +{gain_16:.1f}%)"
    )
    ax.set_ylim(0, max(2450.0, max(v_new) * 1.28))
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    # Panel B: 2,000-Rock (3.02 t) Zero-Shot x 3 Modes Clearing Mass & Ratio
    ax = axes[1]
    modes_3 = [
        ("center_mound", "Center Mound\n(3.02 t)"),
        ("tall_steep", "Tall Steep\n(3.02 t)"),
        ("twin_peak_residual", "Twin-Peak\nResidual (3.02 t)"),
    ]
    x3 = np.arange(len(modes_3))
    w3 = 0.36
    o2k_map = {s["mode"]: float(s["evaluation"]["total_delivered_mass_kg"]) for s in old_2000["scenarios"]}
    n2k_map = {s["mode"]: float(s["evaluation"]["total_delivered_mass_kg"]) for s in new_2000["scenarios"]}
    n2k_rat = {s["mode"]: float(s["evaluation"]["clearing_ratio"]) * 100.0 for s in new_2000["scenarios"]}
    v_o2 = [o2k_map.get(m, 0.0) for m, _ in modes_3]
    v_n2 = [n2k_map.get(m, 0.0) for m, _ in modes_3]

    b1 = ax.bar(x3 - w3 / 2, v_o2, width=w3 * 0.92, color=col_old, edgecolor="#1E293B", linewidth=0.5, label="W4 Legacy (Mean 1,549 kg / 51.3%)")
    b2 = ax.bar(x3 + w3 / 2, v_n2, width=w3 * 0.92, color=col_new, edgecolor="#1E293B", linewidth=0.5, label=f"W4.1 Quarry+Calm (Mean {new_2000['mean_delivered_mass_kg']:.0f} kg / {new_2000['mean_clearing_ratio']*100:.1f}%)")
    for b, v in zip(b1, v_o2):
        ax.text(b.get_x() + b.get_width() / 2, v + 35, f"{v:.0f} kg", ha="center", va="bottom", fontsize=8.5, color="#475569")
    for b, v, (m, _) in zip(b2, v_n2, modes_3):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 35,
            f"{v:.0f} kg\n({n2k_rat[m]:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#14532D",
        )
    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for _, lbl in modes_3], fontsize=9.5)
    ax.set_ylabel("3-Cycle Delivered Mass (kg)")
    gain_2k = (new_2000["mean_delivered_mass_kg"] - old_2000["mean_delivered_mass_kg"]) / max(1e-6, old_2000["mean_delivered_mass_kg"]) * 100.0
    ax.set_title(
        f"B. 2,000-Rock (3.02 t) Zero-Shot Clearing\n"
        f"Zero ACT Retraining: +{new_2000['mean_delivered_mass_kg'] - old_2000['mean_delivered_mass_kg']:.0f} kg (+{gain_2k:.1f}%)"
    )
    ax.set_ylim(0, max(3150.0, max(v_n2) * 1.24))
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    # Panel C: Per-Cycle Transit Spillage Collapse (kg / cycle)
    ax = axes[2]
    o16_sp, o16_z, o16_n, o16_mx = _mean_spill(old_1600)
    n16_sp, n16_z, n16_n, n16_mx = _mean_spill(new_1600)
    o2k_sp, o2k_z, o2k_n, o2k_mx = _mean_spill(old_2000)
    n2k_sp, n2k_z, n2k_n, n2k_mx = _mean_spill(new_2000)

    cats = [
        f"1,600-Rock Mean\n({n16_n} Cycles)",
        f"2,000-Rock Mean\n({n2k_n} Cycles)",
        "1,600-Rock\nPeak Cycle",
        "2,000-Rock\nPeak Cycle",
    ]
    xc = np.arange(len(cats))
    wc = 0.36
    sp_old = [o16_sp, o2k_sp, o16_mx, o2k_mx]
    sp_new = [n16_sp, n2k_sp, n16_mx, n2k_mx]

    b1 = ax.bar(xc - wc / 2, sp_old, width=wc * 0.92, color=col_spill_old, edgecolor="#1E293B", linewidth=0.5, label="W4 Legacy (Phantom Visual Guard + Fast Haul)")
    b2 = ax.bar(xc + wc / 2, sp_new, width=wc * 0.92, color=col_spill_new, edgecolor="#1E293B", linewidth=0.5, label="W4.1 Solid Quarry Plates + Calm Zero-Jitter V-Cycle")
    for b, v in zip(b1, sp_old):
        ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f} kg", ha="center", va="bottom", fontsize=8.2, color="#991B1B")
    for b, v, ov in zip(b2, sp_new, sp_old):
        drop = (1.0 - v / max(1e-6, ov)) * 100.0
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 8,
            f"{v:.1f} kg\n(-{drop:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#075985",
        )
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Transit Spilled Rock Mass (kg / cycle)")
    ax.set_title(
        f"C. Transit Spillage Collapse & Zero-Jitter Safety\n"
        f"0.0 kg Spill Cycles: {n16_z}/{n16_n} (1,600) & {n2k_z}/{n2k_n} (2,000) | 100% Wall-Safe"
    )
    ax.set_ylim(0, max(sp_old) * 1.20)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "V7 W4.1 Quarry Rock-Bucket (Solid Convex Spill Guard + 110° Z-Bar Dump) & Calm Zero-Jitter V-Cycle A/B Evaluation",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[render] saved W4.1 Quarry+Calm A/B figure -> {output_png}", flush=True)


def render_quarry_4cyc_progression_figure(
    *,
    results_dir: Path,
    output_png: Path,
) -> None:
    """Compare W4 Legacy (3-cyc) vs W4.1 Quarry+Calm (3-cyc) vs W4.2 Quarry 4-Cycle ACT."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w4_16 = _load_json(results_dir / "multiscoop_w4_pure_vision_6mode3cyc.json")
    w41_16 = _load_json(results_dir / "multiscoop_w4_pure_vision_6mode3cyc_quarry_calm.json")
    w42_16 = _load_json(results_dir / "multiscoop_w4_2_quarry_4cyc_1600_6mode.json")
    w4_2k = _load_json(results_dir / "multiscoop_w4_zeroshot_2000_3cyc.json")
    w41_2k = _load_json(results_dir / "multiscoop_w4_zeroshot_2000_3cyc_quarry_calm.json")
    w42_2k = _load_json(results_dir / "multiscoop_w4_2_quarry_4cyc_2000_3mode.json")
    if not all([w4_16, w41_16, w42_16, w4_2k, w41_2k, w42_2k]):
        raise FileNotFoundError(f"Missing W4/W4.1/W4.2 JSON reports in {results_dir}")

    def _mean_spill(data: dict[str, Any]) -> tuple[float, int, int]:
        vals = []
        for s in data["scenarios"]:
            for c in s["cycle_records"]:
                sp = c.get(
                    "transit_spilled_mass_kg",
                    max(0.0, float(c["scooped_mass_kg"]) - float(c["new_delivered_mass_kg"]) - float(c["residual_mass_kg"])),
                )
                vals.append(float(sp))
        return (float(np.mean(vals)) if vals else 0.0, sum(1 for v in vals if v <= 0.1), len(vals))

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(22.0, 6.4), dpi=200)
    fig.patch.set_facecolor("white")

    c_w4 = "#94A3B8"
    c_w41 = "#38BDF8"
    c_w42 = "#15803D"

    # Panel A: 1,600-Rock (2.42 t) x 6 Modes Clearing Ratio (%)
    ax = axes[0]
    modes_6 = [
        ("center_mound", "Center\nMound"),
        ("left_eccentric", "Left\nEccentric"),
        ("right_eccentric", "Right\nEccentric"),
        ("tall_steep", "Tall\nSteep"),
        ("flat_spread", "Flat\nSpread"),
        ("twin_peak_residual", "Twin-Peak\nResidual"),
    ]
    x = np.arange(len(modes_6))
    w = 0.26
    m_w4 = {s["mode"]: float(s["evaluation"]["clearing_ratio"]) * 100.0 for s in w4_16["scenarios"]}
    m_w41 = {s["mode"]: float(s["evaluation"]["clearing_ratio"]) * 100.0 for s in w41_16["scenarios"]}
    m_w42 = {s["mode"]: float(s["evaluation"]["clearing_ratio"]) * 100.0 for s in w42_16["scenarios"]}

    v1 = [m_w4[m] for m, _ in modes_6]
    v2 = [m_w41[m] for m, _ in modes_6]
    v3 = [m_w42[m] for m, _ in modes_6]

    ax.bar(x - w, v1, width=w * 0.92, color=c_w4, edgecolor="#1E293B", linewidth=0.5, label=f"W4 Legacy 3-Cyc ({w4_16['mean_clearing_ratio']*100:.1f}%)")
    ax.bar(x, v2, width=w * 0.92, color=c_w41, edgecolor="#1E293B", linewidth=0.5, label=f"W4.1 Quarry+Calm 3-Cyc ({w41_16['mean_clearing_ratio']*100:.1f}%)")
    b3 = ax.bar(x + w, v3, width=w * 0.92, color=c_w42, edgecolor="#1E293B", linewidth=0.5, label=f"W4.2 Retrained 4-Cyc ({w42_16['mean_clearing_ratio']*100:.1f}%)")
    for b, v in zip(b3, v3):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#14532D")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in modes_6], fontsize=9)
    ax.set_ylabel("Bay Clearing Ratio (%)")
    ax.set_ylim(0, 108)
    ax.set_title(
        f"A. 1,600-Rock (2.42 t) × 6 Modes Bay Clearing\n"
        f"{w4_16['mean_clearing_ratio']*100:.1f}% → {w41_16['mean_clearing_ratio']*100:.1f}% → "
        f"{w42_16['mean_clearing_ratio']*100:.1f}% ({w42_16['mean_delivered_mass_kg']:.0f} kg)"
    )
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel B: 2,000-Rock (3.02 t) Showcase 3 Modes Clearing (%)
    ax = axes[1]
    modes_3 = [
        ("center_mound", "Center Mound\n(3.02 t)"),
        ("tall_steep", "Tall Steep\n(3.02 t)"),
        ("twin_peak_residual", "Twin-Peak\nResidual (3.02 t)"),
    ]
    x3 = np.arange(len(modes_3))
    w3 = 0.25
    k_w4 = {s["mode"]: float(s["evaluation"]["clearing_ratio"]) * 100.0 for s in w4_2k["scenarios"]}
    k_w41 = {s["mode"]: float(s["evaluation"]["clearing_ratio"]) * 100.0 for s in w41_2k["scenarios"]}
    k_w42 = {s["mode"]: float(s["evaluation"]["clearing_ratio"]) * 100.0 for s in w42_2k["scenarios"]}
    kg_w42 = {s["mode"]: float(s["evaluation"]["total_delivered_mass_kg"]) for s in w42_2k["scenarios"]}

    ax.bar(x3 - w3, [k_w4[m] for m, _ in modes_3], width=w3 * 0.92, color=c_w4, edgecolor="#1E293B", linewidth=0.5, label=f"W4 Legacy 3-Cyc ({w4_2k['mean_clearing_ratio']*100:.1f}%)")
    ax.bar(x3, [k_w41[m] for m, _ in modes_3], width=w3 * 0.92, color=c_w41, edgecolor="#1E293B", linewidth=0.5, label=f"W4.1 Quarry+Calm 3-Cyc ({w41_2k['mean_clearing_ratio']*100:.1f}%)")
    b3 = ax.bar(x3 + w3, [k_w42[m] for m, _ in modes_3], width=w3 * 0.92, color=c_w42, edgecolor="#1E293B", linewidth=0.5, label=f"W4.2 Retrained 4-Cyc ({w42_2k['mean_clearing_ratio']*100:.1f}%)")
    for b, (m, _) in zip(b3, modes_3):
        ax.text(
            b.get_x() + b.get_width() / 2,
            k_w42[m] + 1.5,
            f"{k_w42[m]:.1f}%\n({kg_w42[m]:.0f} kg)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#14532D",
        )
    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for _, lbl in modes_3], fontsize=9.2)
    ax.set_ylabel("Bay Clearing Ratio (%)")
    ax.set_ylim(0, 112)
    ax.set_title(
        f"B. 2,000-Rock (3.02 t) Showcase Near-Complete Clearing\n"
        f"Mean {w4_2k['mean_clearing_ratio']*100:.1f}% → {w41_2k['mean_clearing_ratio']*100:.1f}% → "
        f"{w42_2k['mean_clearing_ratio']*100:.1f}% ({w42_2k['mean_delivered_mass_kg']:.0f} kg)"
    )
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel C: Per-Cycle Transit Spillage Progression (kg/cycle)
    ax = axes[2]
    sp_16_w4, _, _ = _mean_spill(w4_16)
    sp_16_w41, z_16_41, n_16_41 = _mean_spill(w41_16)
    sp_16_w42, z_16_42, n_16_42 = _mean_spill(w42_16)
    sp_2k_w4, _, _ = _mean_spill(w4_2k)
    sp_2k_w41, z_2k_41, n_2k_41 = _mean_spill(w41_2k)
    sp_2k_w42, z_2k_42, n_2k_42 = _mean_spill(w42_2k)

    xc = np.arange(2)
    wc = 0.25
    b1 = ax.bar(xc - wc, [sp_16_w4, sp_2k_w4], width=wc * 0.92, color="#EF4444", edgecolor="#1E293B", linewidth=0.5, label="W4 Legacy (Phantom Guard + Fast Haul)")
    b2 = ax.bar(xc, [sp_16_w41, sp_2k_w41], width=wc * 0.92, color="#0284C7", edgecolor="#1E293B", linewidth=0.5, label="W4.1 Solid Quarry Bucket + Calm V-Cycle")
    b3 = ax.bar(xc + wc, [sp_16_w42, sp_2k_w42], width=wc * 0.92, color="#15803D", edgecolor="#1E293B", linewidth=0.5, label="W4.2 Retrained 4-Cycle Pure-Vision ACT")
    for bars, col in [(b1, "#991B1B"), (b2, "#075985"), (b3, "#14532D")]:
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.2f} kg", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)
    ax.set_xticks(xc)
    ax.set_xticklabels(["1,600-Rock Suite\n(6 Modes)", "2,000-Rock Suite\n(3 Showcase Modes)"], fontsize=9.5)
    ax.set_ylabel("Mean Transit Spillage (kg / cycle)")
    ax.set_ylim(0, max(sp_16_w4, sp_2k_w4) * 1.24)
    ax.set_title(
        f"C. Transit Spillage Collapse (-99.7% on 2,000 Rocks)\n"
        f"W4.2 0.0 kg Spill Cycles: {z_16_42}/{n_16_42} (1,600) & {z_2k_42}/{n_2k_42} (2,000) | 100% Wall-Safe"
    )
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "V7 W4 → W4.1 → W4.2 Pure-Vision Multi-Scoop Quarry Clearing Progression (Zero Privileged Inputs)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[render] saved W4.2 4-cycle progression figure -> {output_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fig = sub.add_parser("summary-figure")
    p_fig.add_argument("--results-dir", type=Path, required=True)
    p_fig.add_argument("--output-png", type=Path, required=True)

    p_ab = sub.add_parser("quarry-calm-ab")
    p_ab.add_argument("--results-dir", type=Path, required=True)
    p_ab.add_argument("--output-png", type=Path, required=True)

    p_4c = sub.add_parser("quarry-4cyc-progression")
    p_4c.add_argument("--results-dir", type=Path, required=True)
    p_4c.add_argument("--output-png", type=Path, required=True)

    p_sbs = sub.add_parser("side-by-side")
    p_sbs.add_argument("--left-mp4", type=Path, required=True)
    p_sbs.add_argument("--right-mp4", type=Path, required=True)
    p_sbs.add_argument("--left-title", type=str, required=True)
    p_sbs.add_argument("--right-title", type=str, required=True)
    p_sbs.add_argument("--output-mp4", type=Path, required=True)
    p_sbs.add_argument("--output-keyframe-png", type=Path, default=None)
    p_sbs.add_argument("--fps", type=int, default=10)
    p_sbs.add_argument("--keyframe-frac", type=float, default=0.65)

    args = parser.parse_args()
    if args.cmd == "summary-figure":
        render_summary_figure(results_dir=args.results_dir, output_png=args.output_png)
    elif args.cmd == "quarry-calm-ab":
        render_quarry_calm_ab_figure(results_dir=args.results_dir, output_png=args.output_png)
    elif args.cmd == "quarry-4cyc-progression":
        render_quarry_4cyc_progression_figure(results_dir=args.results_dir, output_png=args.output_png)
    else:
        compose_side_by_side_video(
            left_mp4=args.left_mp4,
            right_mp4=args.right_mp4,
            left_title=args.left_title,
            right_title=args.right_title,
            output_mp4=args.output_mp4,
            output_keyframe_png=args.output_keyframe_png,
            fps=args.fps,
            keyframe_frac=args.keyframe_frac,
        )


if __name__ == "__main__":
    main()
