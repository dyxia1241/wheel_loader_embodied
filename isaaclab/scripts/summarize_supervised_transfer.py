#!/usr/bin/env python3
"""Combine explicitly resumed, ordered transfer segments without claiming a fresh rollout."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    rounds, segments = [], []
    completed, delivered, elapsed = 0, 0, 0.0
    peak_gpu = 0
    for path in args.reports:
        report = json.loads(path.read_text())
        if not report.get("supervised_greedy") or report["seed"] != 42 or report["initial_particles"] != 160:
            raise ValueError(f"Not a compatible supervised transfer segment: {path}")
        if report["initial_completed_cycles"] != completed or report["initial_stable_delivered_particles"] != delivered:
            raise ValueError(f"Segment does not continue the preceding counts: {path}")
        if any(report["safety"].values()):
            raise ValueError(f"Unsafe segment cannot extend the verified round list: {path}")
        for row in report["completions"]:
            if row["trip"] != completed + 1 or not row["previous_delivery_preserved"]:
                raise ValueError(f"Non-consecutive or destructive transfer round: {path}")
            new = len(row["new_delivered_ids"])
            if row["cumulative_stable_delivered"] != delivered + new:
                raise ValueError(f"Delivery inventory mismatch: {path}")
            rounds.append({"round": row["trip"], "new_delivered": new,
                "certified_delivered": len(row["certified_delivered_ids"]),
                "cumulative_delivered": row["cumulative_stable_delivered"],
                "elapsed_simulated_seconds": round(elapsed + row["steps"] / 30, 3),
                "planned_cut_x_m": row.get("planned_cut_x_m"),
                "actual_cut_x_m": row.get("actual_cut_x_m"),
                "cut_stop_reason": row.get("cut_stop_reason"), "source_report": str(path.resolve())})
            completed, delivered = row["trip"], row["cumulative_stable_delivered"]
        elapsed += report["simulated_seconds"]
        peak_gpu = max(peak_gpu, report.get("resources", {}).get("peak_total_gpu_mib", 0))
        segments.append({"report": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "from_initial_reset": report["from_initial_reset"], "input_checkpoint": report["input_checkpoint"],
            "stop_reason": report["stop_reason"], "simulated_seconds": report["simulated_seconds"]})
    last = report
    summary = {"schema": "wheel_loader_supervised_transfer_summary_v1", "seed": 42,
        "initial_particles": 160, "completed_rounds": completed,
        "delivered_after_completed_rounds": delivered,
        "terminal_stable_delivered": last["stable_delivered_particles"],
        "remaining_at_terminal": 160-last["stable_delivered_particles"],
        "whole_pile_success": last["whole_pile_success"],
        "fresh_uninterrupted_rollout": len(segments) == 1 and segments[0]["from_initial_reset"],
        "executed_simulated_seconds_including_failed_returns": round(elapsed, 3),
        "peak_reported_total_gpu_mib": peak_gpu,
        "segments_missing_resource_peak": [str(path.resolve()) for path in args.reports
            if "peak_total_gpu_mib" not in json.loads(path.read_text()).get("resources", {})],
        "last_stop_reason": last["stop_reason"],
        "rounds": rounds, "segments": segments}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    with (args.output_dir / "rounds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rounds[0]) if rounds else ["round"])
        writer.writeheader()
        writer.writerows(rounds)
    lines = ["# 单种子整堆转运实测", "", "固定种子 42，160 颗物料，单环境、无相机、无训练。",
        "分段恢复记录保留了物料状态；这不等于从头连续运行一次的验证。" if len(segments)>1 else "从初始状态运行。",
        "", "| 回合 | 本轮新增送达 | 累计送达 | 实际切入 x / m | 停止切入原因 |",
        "|---:|---:|---:|---:|---|"]
    for row in rounds:
        actual = row["actual_cut_x_m"]
        lines.append(f"| {row['round']} | {row['new_delivered']} | {row['cumulative_delivered']} | "
            f"{actual:.3f} | {row['cut_stop_reason']} |" if actual is not None else
            f"| {row['round']} | {row['new_delivered']} | {row['cumulative_delivered']} | 未记录 | 未记录 |")
    lines += ["", f"已完成 {completed} 回合；终态稳定送达 {last['stable_delivered_particles']}/160 颗。",
        f"整堆完成：{'是' if last['whole_pile_success'] else '否'}；最终停止原因：`{last['stop_reason']}`。",
        f"已记录各段的显存峰值最大为 {peak_gpu} MiB；手动停止段未取得完整峰值。",
        "", "各段来源与检查点见 summary.json。"]
    (args.output_dir / "report.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({key: value for key, value in summary.items() if key not in ("rounds", "segments")}))


if __name__ == "__main__":
    main()
