#!/usr/bin/env python3
"""Validate and plot the paired headless cut-selection experiment."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path


def combine_independent_reports(paths: list[Path]) -> dict:
    reports = [json.loads(path.read_text()) for path in paths]
    combined = copy.deepcopy(reports[0])
    cases = {}
    sources = []
    for path, report in zip(paths, reports, strict=True):
        for key in ("mode", "seed", "particle_count", "asset_digest", "protocol"):
            if report[key] != combined[key]:
                raise ValueError(f"Independent reports disagree on {key}.")
        sources.append({"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        for case in report["cases"]:
            if len(case["trials"]) != 1:
                raise ValueError("Independent report merge requires one arm per case.")
            shift = case["source_shift_m"]
            if shift not in cases:
                cases[shift] = {**case, "trials": []}
            target = cases[shift]
            if case["source_fixture_sha256"] != target["source_fixture_sha256"]:
                raise ValueError("Paired policies used different fixtures.")
            trial = copy.deepcopy(case["trials"][0])
            if trial["arm"] in [previous["arm"] for previous in target["trials"]]:
                raise ValueError("Duplicate arm for one source fixture.")
            trial["source_report"] = sources[-1]
            target["trials"].append(trial)
    combined["cases"] = [cases[shift] for shift in sorted(cases)]
    combined["independent_process_sources"] = sources
    combined["resources"] = {
        "peak_total_gpu_mib": max(report["resources"]["peak_total_gpu_mib"] for report in reports),
        "minimum_available_memory_gib": min(report["resources"]["minimum_available_memory_gib"] for report in reports),
    }
    combined.pop("totals", None)
    combined.pop("policy_filter", None)
    return combined


def analyze(report: dict) -> dict:
    if report.get("mode") != "adapt-cut" or report.get("particle_count") != 160:
        raise ValueError("Expected a 160-particle adapt-cut report.")
    rows = []
    for case in report["cases"]:
        trials = {trial["arm"]: trial for trial in case["trials"]}
        if set(trials) != {"fixed", "pile_selected"}:
            raise ValueError("Each source fixture must contain both policies.")
        if trials["fixed"]["initial_vehicle_pose"] != trials["pile_selected"]["initial_vehicle_pose"]:
            raise ValueError("Paired vehicle poses differ.")
        for arm, trial in trials.items():
            handoff = trial["handoff"]
            safe = not any(trial["safety"].values()) and trial["previous_delivery_preserved"]
            retained = handoff["metrics"]["stable_retained_count"] if handoff else 0
            tracked_delivery = sorted(set(handoff["transport_retained_ids"]).intersection(
                trial["new_stable_delivery_ids"]
            )) if handoff else []
            successful = (
                safe and trial["completed_trip"] and handoff is not None
                and len(tracked_delivery) >= handoff["required_particles"]
            )
            rows.append({
                "source_shift_m": case["source_shift_m"], "arm": arm,
                "cut_target_x_m": trial["cut_target_x_m"],
                "withdrawal_retained_particles": retained,
                "transport_qualified_particles": len(handoff["transport_retained_ids"]) if handoff else 0,
                "raw_stable_delivery_count": trial["new_stable_delivery_count"],
                "safe_stable_delivery_count": trial["new_stable_delivery_count"] if safe else 0,
                "safe": safe, "successful_transfer": successful,
                "same_ids_retained_and_delivered": tracked_delivery,
                "completion_seconds": trial["completion_seconds"],
                "stop_reason": trial["stop_reason"],
            })
    totals = {}
    for arm in ("fixed", "pile_selected"):
        selected = [row for row in rows if row["arm"] == arm]
        totals[arm] = {
            "trials": len(selected),
            "safe_stable_delivered_particles": sum(row["safe_stable_delivery_count"] for row in selected),
            "safe_successful_transfers": sum(row["successful_transfer"] for row in selected),
            "unsafe_trials": sum(not row["safe"] for row in selected),
        }
    nominal = next((case for case in report["cases"] if case["source_shift_m"] == 0.0), None)
    nominal_hashes_match = None
    if nominal is not None:
        nominal_hashes_match = len(set(trial["action_sha256"] for trial in nominal["trials"])) == 1
    return {"schema": "pile_cut_comparison_summary_v1", "rows": rows, "totals": totals,
            "resources": report["resources"], "protocol": report["protocol"],
            "checks": {
                "paired_vehicle_poses_equal": True,
                "all_budgets_80_seconds": all(trial["budget_seconds"] == 80.0 for case in report["cases"] for trial in case["trials"]),
                "nominal_action_hash_preserved": nominal_hashes_match,
            },
            "scope": "Controlled source offsets at seed 42, privileged particle positions, one attempt per fixture."}


def render(summary: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    offsets = sorted(set(row["source_shift_m"] for row in summary["rows"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    fields = ("withdrawal_retained_particles", "safe_stable_delivery_count")
    titles = ("Retained after withdrawal", "Safely delivered within 80 seconds")
    for axis, field, title in zip(axes, fields, titles, strict=True):
        for index, (arm, label, color) in enumerate((
            ("fixed", "Fixed endpoint", "#cb8838"), ("pile_selected", "Pile-selected endpoint", "#286eab")
        )):
            rows = [next(row for row in summary["rows"] if row["arm"] == arm and row["source_shift_m"] == offset)
                    for offset in offsets]
            xs = [position + (index - 0.5) * 0.34 for position in range(len(offsets))]
            bars = axis.bar(xs, [row[field] for row in rows], width=0.31, label=label, color=color)
            for bar, row in zip(bars, rows, strict=True):
                axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12, str(row[field]), ha="center", fontsize=11)
                if not row["safe"]:
                    bar.set_hatch("///")
                    axis.text(bar.get_x() + bar.get_width() / 2, max(bar.get_height() / 2, 0.75), "X", ha="center", color="#a3212b", fontweight="bold")
        axis.set_xticks(range(len(offsets)), [f"+{offset:.2f}" for offset in offsets])
        axis.set_xlabel("Source shift along slope (m)")
        axis.set_ylabel("Particles")
        axis.set_title(title, fontsize=12)
        axis.set_ylim(0, max(row[field] for row in summary["rows"]) + 1.3)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.20)
    axes[0].legend(frameon=False, fontsize=9)
    title = "Pile geometry and cut selection"
    if summary.get("initial_delivery_counts_reproduced") is False:
        title += " - initial paired run"
    fig.suptitle(title, fontsize=16)
    fig.text(0.5, 0.025, "Seed 42 | Privileged particle positions | X marks a safety-terminated rollout", ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--paired-report", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--repeat-report", action="append", type=Path, default=[])
    args = parser.parse_args()
    output_dir = args.output_dir or args.report.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.paired_report:
        combined = combine_independent_reports([args.report, *args.paired_report])
        analyze(combined)  # Validate every pair before writing the merged report.
        merged_path = output_dir / "paired_report.json"
        merged_path.write_text(json.dumps(combined, indent=2, allow_nan=False) + "\n")
        payload = merged_path.read_bytes()
    else:
        payload = args.report.read_bytes()
    summary = analyze(json.loads(payload))
    summary["source_report_sha256"] = hashlib.sha256(payload).hexdigest()
    checks = []
    original = json.loads(payload)
    for repeat_path in args.repeat_report:
        repeated_bytes = repeat_path.read_bytes()
        repeated = json.loads(repeated_bytes)
        for case in repeated["cases"]:
            source = next(case0 for case0 in original["cases"] if case0["source_shift_m"] == case["source_shift_m"])
            source_hash = source.get("source_fixture_sha256", source["fixture_sha256"])
            for trial in case["trials"]:
                reference = next(trial0 for trial0 in source["trials"] if trial0["arm"] == trial["arm"])
                checks.append({
                    "report": str(repeat_path), "report_sha256": hashlib.sha256(repeated_bytes).hexdigest(),
                    "source_shift_m": case["source_shift_m"], "arm": trial["arm"],
                    "source_fixture_hash_matched": case.get("source_fixture_sha256") == source_hash,
                    "retained_particles": trial["handoff"]["metrics"]["stable_retained_count"] if trial["handoff"] else 0,
                    "delivered_particles": trial["new_stable_delivery_count"],
                    "initial_delivered_particles": reference["new_stable_delivery_count"],
                    "safe": not any(trial["safety"].values()) and trial["previous_delivery_preserved"],
                    "stop_reason": trial["stop_reason"],
                })
    summary["repetition_checks"] = checks
    summary["initial_delivery_counts_reproduced"] = all(
        check["source_fixture_hash_matched"] and check["safe"]
        and check["delivered_particles"] == check["initial_delivered_particles"] for check in checks
    ) if checks else None
    path = output_dir / "comparison_summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    render(summary, output_dir / "comparison.png")
    print(json.dumps(summary["totals"], indent=2))


if __name__ == "__main__":
    main()
