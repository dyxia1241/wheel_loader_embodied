#!/usr/bin/env python3
"""Make a presentation figure from the consolidated transfer report."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    rows = data["rounds"]
    if not rows:
        raise ValueError("The figure needs at least one completed round.")
    new = [row["new_delivered"] for row in rows]
    delivered = data["terminal_stable_delivered"]
    total = data["initial_particles"]
    remaining = total - delivered
    teal, dark, grey, pale = "#087E80", "#172C41", "#486176", "#E7EDF3"
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "sans-serif"], "axes.unicode_minus": False})
    fig = plt.figure(figsize=(12.8, 5.3), facecolor="white")
    left, right = fig.add_gridspec(1, 2, left=.08, right=.95, bottom=.22, top=.70,
        width_ratios=[1.45, 1], wspace=.30).subplots()
    fig.text(.06, .90, "整堆转运实测", color=dark, fontsize=24, weight="bold")
    scope = "从初始状态连续运行" if data["fresh_uninterrupted_rollout"] else "分段恢复验证"
    fig.text(.06, .82, f"固定种子 {data['seed']}  ·  {scope}", color=grey, fontsize=12)

    left.set_title("每铲新增稳定送达", loc="left", fontsize=15, color=dark, pad=10)
    left.set_axisbelow(True)
    left.yaxis.grid(True, color=pale, linewidth=1)
    rounds = [str(row["round"]) for row in rows]
    bars = left.bar(rounds, new, width=.53, color=teal)
    left.bar_label(bars, padding=5, color=dark, weight="bold", fontsize=12)
    left.set_ylim(0, max(new) * 1.25 + 1)
    left.set_xlabel("完成的转运回合", labelpad=8, color=grey)
    left.set_ylabel("颗粒数", labelpad=8, color=grey)
    left.tick_params(length=0, labelcolor=grey, pad=7)
    for spine in left.spines.values():
        spine.set_visible(False)

    right.set_axis_off()
    right.text(0, .99, "整堆完成度", color=dark, fontsize=15, va="top", transform=right.transAxes)
    right.text(0, .80, f"{delivered} / {total}", color=teal, fontsize=27, weight="bold",
        va="top", transform=right.transAxes)
    right.barh(.47, total, height=.10, color=pale)
    right.barh(.47, delivered, height=.10, color=teal)
    right.set_xlim(0, total)
    right.set_ylim(0, 1)
    right.text(0, .31, f"已完成 {len(rows)} 回合   ·   尚余 {remaining} 颗", color=grey,
        fontsize=12, va="top", transform=right.transAxes)
    fig.text(.06, .06, "稳定送达按颗粒编号核对，以在接料斗内稳定停留为准。",
        color=grey, fontsize=10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
