#!/usr/bin/env python3
"""Compare scoop actions across the first two evolving-pile cycles."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ACTION_NAMES = ("drive", "steering", "boom", "bucket")
ACTION_LABELS = (
    "Drive command",
    "Steering command",
    "Boom command",
    "Bucket command",
)
PHASE_GROUPS = {
    1: "Approach",
    2: "Capture",
    3: "Capture",
    4: "Retry",
    5: "Retry",
    6: "Capture",
    7: "Lift",
    8: "End",
}
PHASE_GROUP_ORDER = ("Approach", "Capture", "Retry", "Lift")


def _round(value: float, digits: int = 5) -> float:
    return round(float(value), digits)


def _validate_report(report: dict[str, Any]) -> None:
    if report.get("status") != "passed" or report.get("success") is not True:
        raise ValueError("Progress analysis requires a passed episode report")
    if int(report.get("completed_cycles", 0)) < 2:
        raise ValueError("Progress analysis requires at least two completed cycles")
    if int(report.get("action_dim", 0)) != len(ACTION_NAMES):
        raise ValueError("Expected the four-dimensional wheel-loader action")
    if not report.get("phase_trace"):
        raise ValueError("Episode report has no phase trace")
    cycles = report.get("cycles", {})
    required_cycle_metrics = (
        "cycle_loaded_particles",
        "cycle_delivered_particles",
        "cycle_spilled_particles",
        "cycle_duration_s",
        "cycle_pile_height_start_m",
        "cycle_pile_height_end_m",
        "cycle_source_particles_start",
        "cycle_source_particles_end",
        "cycle_action_abs_integral",
        "cycle_action_variation",
    )
    missing = [key for key in required_cycle_metrics if key not in cycles]
    if missing:
        raise ValueError(f"Episode report is missing cycle metrics: {missing}")


def extract_scoop_window(
    report: dict[str, Any], cycle_index: int
) -> list[dict[str, Any]]:
    """Return phase 1 through phase 7 for one physical scoop."""
    trace = [
        sample
        for sample in report["phase_trace"]
        if int(sample["cycle"]) == cycle_index
    ]
    try:
        start_index = next(
            index for index, sample in enumerate(trace) if int(sample["phase"]) == 1
        )
        end_index = next(
            index
            for index, sample in enumerate(trace[start_index:], start_index)
            if int(sample["phase"]) == 8
        )
    except StopIteration as exc:
        raise ValueError(
            f"Cycle {cycle_index + 1} does not contain a complete scoop window"
        ) from exc
    window = trace[start_index : end_index + 1]
    if len(window) < 2:
        raise ValueError(f"Cycle {cycle_index + 1} scoop window is too short")
    return window


def _phase_transitions(
    window: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    transitions: list[dict[str, Any]] = []
    previous_phase: int | None = None
    for sample in window:
        phase = int(sample["phase"])
        if phase == previous_phase:
            continue
        transitions.append(
            {
                "phase": phase,
                "phase_name": str(sample["phase_name"]),
                "time_s": float(sample["time_s"]),
            }
        )
        previous_phase = phase
    return transitions


def _phase_durations(window: list[dict[str, Any]]) -> dict[str, float]:
    durations: dict[str, float] = defaultdict(float)
    for sample, following in zip(window, window[1:]):
        duration = max(0.0, float(following["time_s"]) - float(sample["time_s"]))
        durations[str(sample["phase_name"])] += duration
    return {name: _round(duration) for name, duration in durations.items()}


def _coarse_phase_durations(window: list[dict[str, Any]]) -> dict[str, float]:
    durations = {name: 0.0 for name in PHASE_GROUP_ORDER}
    for sample, following in zip(window, window[1:]):
        group = PHASE_GROUPS.get(int(sample["phase"]))
        if group not in durations:
            continue
        duration = max(0.0, float(following["time_s"]) - float(sample["time_s"]))
        durations[group] += duration
    return {name: _round(duration) for name, duration in durations.items()}


def _action_statistics(window: list[dict[str, Any]]) -> dict[str, Any]:
    integrals = [0.0] * len(ACTION_NAMES)
    variation = [0.0] * len(ACTION_NAMES)
    duration_s = float(window[-1]["time_s"]) - float(window[0]["time_s"])
    for sample, following in zip(window, window[1:]):
        delta_t = max(0.0, float(following["time_s"]) - float(sample["time_s"]))
        action = [float(value) for value in sample["command_action"]]
        next_action = [float(value) for value in following["command_action"]]
        for channel in range(len(ACTION_NAMES)):
            integrals[channel] += abs(action[channel]) * delta_t
            variation[channel] += abs(next_action[channel] - action[channel])
    mean_abs = [value / duration_s for value in integrals]
    return {
        "time_weighted_abs_integral": {
            name: _round(value) for name, value in zip(ACTION_NAMES, integrals)
        },
        "time_weighted_mean_abs": {
            name: _round(value) for name, value in zip(ACTION_NAMES, mean_abs)
        },
        "sampled_total_variation": {
            name: _round(value) for name, value in zip(ACTION_NAMES, variation)
        },
    }


def analyze_report(
    report: dict[str, Any],
    *,
    source_report: str,
    source_sha256: str,
) -> dict[str, Any]:
    """Build a machine-readable comparison of the first two scoop windows."""
    _validate_report(report)
    cycle_metrics = report["cycles"]
    cycle_analyses: list[dict[str, Any]] = []
    windows: list[list[dict[str, Any]]] = []
    for cycle_index in range(2):
        window = extract_scoop_window(report, cycle_index)
        windows.append(window)
        transitions = _phase_transitions(window)
        phase_durations = _phase_durations(window)
        coarse_durations = _coarse_phase_durations(window)
        duration_s = float(window[-1]["time_s"]) - float(window[0]["time_s"])
        cycle_duration_s = float(cycle_metrics["cycle_duration_s"][cycle_index])
        cycle_analyses.append(
            {
                "cycle": cycle_index + 1,
                "pile_state": "full_pile" if cycle_index == 0 else "depleted_pile",
                "source_interaction_start_step": int(window[0]["step"]),
                "source_interaction_end_step": int(window[-1]["step"]),
                "source_interaction_start_s": _round(window[0]["time_s"]),
                "source_interaction_end_s": _round(window[-1]["time_s"]),
                "source_interaction_duration_s": _round(duration_s),
                "source_interaction_fraction_of_cycle": _round(
                    duration_s / cycle_duration_s
                ),
                "trace_samples": len(window),
                "capture_attempts": sum(
                    transition["phase"] in (2, 6) for transition in transitions
                ),
                "reverse_retry_entries": sum(
                    transition["phase"] == 4 for transition in transitions
                ),
                "phase_sequence": [
                    transition["phase_name"] for transition in transitions
                ],
                "phase_durations_s": phase_durations,
                "coarse_phase_durations_s": coarse_durations,
                "max_contained_particles": max(
                    int(sample["contained_particles"]) for sample in window
                ),
                "max_capture_core_particles": max(
                    int(sample["capture_core_particles"]) for sample in window
                ),
                "pile_height_start_m": _round(
                    cycle_metrics["cycle_pile_height_start_m"][cycle_index]
                ),
                "pile_height_end_m": _round(
                    cycle_metrics["cycle_pile_height_end_m"][cycle_index]
                ),
                "source_particles_start": int(
                    cycle_metrics["cycle_source_particles_start"][cycle_index]
                ),
                "source_particles_end": int(
                    cycle_metrics["cycle_source_particles_end"][cycle_index]
                ),
                "loaded_particles": int(
                    cycle_metrics["cycle_loaded_particles"][cycle_index]
                ),
                "delivered_particles": int(
                    cycle_metrics["cycle_delivered_particles"][cycle_index]
                ),
                "spilled_particles": int(
                    cycle_metrics["cycle_spilled_particles"][cycle_index]
                ),
                "cycle_duration_s": _round(cycle_duration_s),
                "whole_cycle_action_abs_integral": {
                    name: _round(value)
                    for name, value in zip(
                        ACTION_NAMES,
                        cycle_metrics["cycle_action_abs_integral"][cycle_index],
                    )
                },
                "whole_cycle_action_variation": {
                    name: _round(value)
                    for name, value in zip(
                        ACTION_NAMES,
                        cycle_metrics["cycle_action_variation"][cycle_index],
                    )
                },
                "source_window_action": _action_statistics(window),
            }
        )

    first, second = cycle_analyses
    duration_ratio = (
        second["source_interaction_duration_s"]
        / first["source_interaction_duration_s"]
    )
    start_height_drop = first["pile_height_start_m"] - second["pile_height_start_m"]
    analysis = {
        "schema": "granular_multicycle_progress_analysis_v1",
        "status": "passed",
        "scope": "first_two_source_interaction_windows_phase_1_through_phase_7",
        "source_report": source_report,
        "source_report_sha256": source_sha256,
        "task_id": report["task_id"],
        "profile": report["profile"],
        "seed": int(report["seed"]),
        "granular_asset_digest": report["granular_asset_digest"],
        "headless": bool(report["headless"]),
        "cameras_enabled": bool(report["cameras_enabled"]),
        "training_started": bool(report["training_started"]),
        "cycles": cycle_analyses,
        "comparison": {
            "source_interaction_duration_ratio_cycle2_over_cycle1": _round(
                duration_ratio
            ),
            "capture_attempt_ratio_cycle2_over_cycle1": _round(
                second["capture_attempts"] / first["capture_attempts"]
            ),
            "cycle2_retry_time_s": _round(
                second["coarse_phase_durations_s"]["Retry"]
            ),
            "cycle2_retry_time_fraction_of_source_interaction": _round(
                second["coarse_phase_durations_s"]["Retry"]
                / second["source_interaction_duration_s"]
            ),
            "pile_start_height_drop_m": _round(start_height_drop),
            "pile_start_height_drop_fraction": _round(
                start_height_drop / first["pile_height_start_m"]
            ),
            "loaded_particle_change": (
                second["loaded_particles"] - first["loaded_particles"]
            ),
        },
    }
    return analysis


def _coarse_segments(window: list[dict[str, Any]]) -> list[tuple[float, float, str]]:
    origin = float(window[0]["time_s"])
    segments: list[tuple[float, float, str]] = []
    active_group = PHASE_GROUPS.get(int(window[0]["phase"]), "End")
    segment_start = 0.0
    for sample in window[1:]:
        group = PHASE_GROUPS.get(int(sample["phase"]), "End")
        relative_time = float(sample["time_s"]) - origin
        if group == active_group:
            continue
        if active_group in PHASE_GROUP_ORDER and relative_time > segment_start:
            segments.append((segment_start, relative_time, active_group))
        segment_start = relative_time
        active_group = group
    return segments


def render_action_trace(
    report: dict[str, Any], analysis: dict[str, Any], output_path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    windows = [extract_scoop_window(report, index) for index in range(2)]
    phase_colors = {
        "Approach": "#6B7280",
        "Capture": "#2563EB",
        "Retry": "#DC2626",
        "Lift": "#16A34A",
    }
    action_colors = ("#111827", "#7C3AED", "#0F766E", "#D97706")
    fig, axes = plt.subplots(
        5,
        2,
        figsize=(15.5, 11.0),
        sharex="col",
        gridspec_kw={"height_ratios": [0.42, 1.0, 1.0, 1.0, 1.0]},
        constrained_layout=True,
    )
    fig.suptitle(
        "Progress-conditioned scoop actions — fixed seed 42",
        fontsize=17,
        fontweight="bold",
    )
    for column, (window, cycle) in enumerate(zip(windows, analysis["cycles"])):
        time = [
            float(sample["time_s"]) - float(window[0]["time_s"])
            for sample in window
        ]
        duration = cycle["source_interaction_duration_s"]
        timeline = axes[0, column]
        for start, end, group in _coarse_segments(window):
            timeline.barh(
                0,
                end - start,
                left=start,
                height=0.6,
                color=phase_colors[group],
                edgecolor="none",
            )
        timeline.set_xlim(0.0, duration)
        timeline.set_ylim(-0.5, 0.5)
        timeline.set_yticks([])
        timeline.grid(False)
        timeline.spines[["left", "right", "top"]].set_visible(False)
        timeline.set_title(
            f"Cycle {cycle['cycle']} · {cycle['pile_state'].replace('_', ' ')}\n"
            f"{duration:.1f} s · {cycle['capture_attempts']} capture attempt(s) · "
            f"pile {cycle['pile_height_start_m']:.3f} m",
            fontsize=12,
        )
        for row, (name, label, color) in enumerate(
            zip(ACTION_NAMES, ACTION_LABELS, action_colors), start=1
        ):
            axis = axes[row, column]
            values = [float(sample["command_action"][row - 1]) for sample in window]
            axis.step(time, values, where="post", color=color, linewidth=1.6)
            axis.axhline(0.0, color="#9CA3AF", linewidth=0.7)
            axis.set_ylim(-1.05, 1.05)
            axis.set_xlim(0.0, duration)
            axis.grid(axis="both", color="#D1D5DB", linewidth=0.55, alpha=0.65)
            if column == 0:
                axis.set_ylabel(f"{label}\n(normalized)")
            axis.spines[["right", "top"]].set_visible(False)
        axes[-1, column].set_xlabel("Time since source approach (s)")

    handles = [Patch(facecolor=phase_colors[name], label=name) for name in PHASE_GROUP_ORDER]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def render_progress_summary(analysis: dict[str, Any], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cycles = analysis["cycles"]
    labels = ("Cycle 1\nfull pile", "Cycle 2\ndepleted pile")
    colors = ("#2563EB", "#D97706")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), constrained_layout=True)
    comparison = analysis["comparison"]
    fig.suptitle(
        "Evolving-pile scoop comparison — fixed seed 42\n"
        "Cycle 2 source interaction was "
        f"{comparison['source_interaction_duration_ratio_cycle2_over_cycle1']:.2f}× "
        "longer after the pile start height dropped by "
        f"{comparison['pile_start_height_drop_m']:.3f} m",
        fontsize=17,
        fontweight="bold",
    )

    outcome_axis = axes[0, 0]
    outcome_names = ("Loaded", "Delivered", "Spilled")
    outcome_x = np.arange(len(outcome_names))
    width = 0.34
    for index, cycle in enumerate(cycles):
        values = (
            cycle["loaded_particles"],
            cycle["delivered_particles"],
            cycle["spilled_particles"],
        )
        bars = outcome_axis.bar(
            outcome_x + (index - 0.5) * width,
            values,
            width,
            label=labels[index].replace("\n", " "),
            color=colors[index],
        )
        outcome_axis.bar_label(bars, padding=2)
    outcome_axis.set_xticks(outcome_x, outcome_names)
    outcome_axis.set_ylabel("Particles")
    outcome_axis.set_title("Physical outcome")
    outcome_axis.legend(frameon=False)
    outcome_axis.spines[["right", "top"]].set_visible(False)
    outcome_axis.grid(axis="y", color="#D1D5DB", linewidth=0.55, alpha=0.65)

    pile_axis = axes[0, 1]
    pile_x = np.arange(2)
    for index, cycle in enumerate(cycles):
        values = (cycle["pile_height_start_m"], cycle["pile_height_end_m"])
        pile_axis.plot(
            pile_x,
            values,
            marker="o",
            markersize=7,
            linewidth=2.0,
            color=colors[index],
            label=labels[index].replace("\n", " "),
        )
        for x_value, value in zip(pile_x, values):
            pile_axis.annotate(
                f"{value:.3f} m",
                (x_value, value),
                xytext=(0, 8 if index == 0 else -14),
                textcoords="offset points",
                ha="center",
                color=colors[index],
            )
    pile_axis.set_xticks(pile_x, ("Before cycle", "After cycle"))
    pile_axis.set_ylabel("Maximum source height (m)")
    pile_axis.set_title("Pile evolution")
    all_heights = [
        value
        for cycle in cycles
        for value in (cycle["pile_height_start_m"], cycle["pile_height_end_m"])
    ]
    pile_axis.set_ylim(min(all_heights) - 0.04, max(all_heights) + 0.04)
    pile_axis.legend(frameon=False)
    pile_axis.spines[["right", "top"]].set_visible(False)
    pile_axis.grid(axis="y", color="#D1D5DB", linewidth=0.55, alpha=0.65)

    duration_axis = axes[1, 0]
    durations = [cycle["source_interaction_duration_s"] for cycle in cycles]
    duration_bars = duration_axis.bar(labels, durations, color=colors, width=0.55)
    for bar, cycle in zip(duration_bars, cycles):
        duration_axis.annotate(
            f"{cycle['source_interaction_duration_s']:.1f} s\n"
            f"{cycle['capture_attempts']} capture attempt(s)\n"
            f"{cycle['reverse_retry_entries']} reverse retries",
            (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )
    duration_axis.set_ylabel("Source interaction time (s)")
    duration_axis.set_title("Scoop difficulty")
    duration_axis.set_ylim(0, max(durations) * 1.27)
    duration_axis.spines[["right", "top"]].set_visible(False)
    duration_axis.grid(axis="y", color="#D1D5DB", linewidth=0.55, alpha=0.65)

    action_axis = axes[1, 1]
    action_x = np.arange(len(ACTION_NAMES))
    for index, cycle in enumerate(cycles):
        duration_s = cycle["cycle_duration_s"]
        values = [
            cycle["whole_cycle_action_abs_integral"][name] / duration_s
            for name in ACTION_NAMES
        ]
        action_axis.bar(
            action_x + (index - 0.5) * width,
            values,
            width,
            label=labels[index].replace("\n", " "),
            color=colors[index],
        )
    action_axis.set_xticks(action_x, ("Drive", "Steering", "Boom", "Bucket"))
    action_axis.set_ylabel("Mean absolute normalized command")
    action_axis.set_title("Whole-cycle action intensity")
    action_axis.legend(frameon=False)
    action_axis.spines[["right", "top"]].set_visible(False)
    action_axis.grid(axis="y", color="#D1D5DB", linewidth=0.55, alpha=0.65)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_report = (
        Path(__file__).resolve().parents[1]
        / "logs"
        / "granular_multicycle"
        / "single_seed_multicycle_feasibility.json"
    )
    parser.add_argument("--report", type=Path, default=default_report)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    report_path = args.report.resolve()
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else report_path.parent / "analysis"
    )
    analysis = analyze_report(
        report,
        source_report=str(report_path),
        source_sha256=hashlib.sha256(report_bytes).hexdigest(),
    )
    analysis_path = output_dir / "granular_two_cycle_progress_analysis.json"
    action_path = output_dir / "granular_two_cycle_action_trace.png"
    summary_path = output_dir / "granular_two_cycle_progress_summary.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    render_action_trace(report, analysis, action_path)
    render_progress_summary(analysis, summary_path)
    print(
        "GRANULAR_PROGRESS_ANALYSIS_PASS "
        + json.dumps(
            {
                "analysis": str(analysis_path),
                "action_figure": str(action_path),
                "summary_figure": str(summary_path),
                "comparison": analysis["comparison"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
