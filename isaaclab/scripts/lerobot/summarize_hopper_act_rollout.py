#!/usr/bin/env python3
"""Compare one ACT rollout trace with its successful expert episode."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from act_formal_pilot import load_json, write_json  # noqa: E402
from lerobot_bridge import load_hopper_staged_episode, sha256_file  # noqa: E402


ACTION_NAMES = ("wheel", "steering", "boom", "bucket")


def action_statistics(actions: np.ndarray) -> dict[str, Any]:
    return {
        "mean": actions.mean(axis=0).tolist(),
        "minimum": actions.min(axis=0).tolist(),
        "maximum": actions.max(axis=0).tolist(),
        "mean_absolute": np.abs(actions).mean(axis=0).tolist(),
        "fraction_absolute_over_0_2": (np.abs(actions) > 0.2).mean(axis=0).tolist(),
    }


def nearest_expert_diagnostics(
    actual_state: np.ndarray,
    actual_action: np.ndarray,
    expert_state: np.ndarray,
    expert_action: np.ndarray,
    state_std: np.ndarray,
) -> dict[str, Any]:
    nearest_indices: list[np.ndarray] = []
    nearest_distances: list[np.ndarray] = []
    safe_std = np.maximum(state_std, 1.0e-6)
    normalized_expert = expert_state / safe_std
    for start in range(0, len(actual_state), 64):
        normalized_actual = actual_state[start : start + 64] / safe_std
        distances = np.linalg.norm(
            normalized_actual[:, None, :] - normalized_expert[None, :, :], axis=-1
        )
        indices = np.argmin(distances, axis=1)
        nearest_indices.append(indices)
        nearest_distances.append(distances[np.arange(len(indices)), indices])
    indices = np.concatenate(nearest_indices)
    distances = np.concatenate(nearest_distances)
    action_error = np.abs(actual_action - expert_action[indices])
    return {
        "normalized_state_distance_mean": float(distances.mean()),
        "normalized_state_distance_p95": float(np.quantile(distances, 0.95)),
        "nearest_expert_sample_minimum": int(indices.min()),
        "nearest_expert_sample_maximum": int(indices.max()),
        "nearest_expert_sample_final": int(indices[-1]),
        "action_l1_mean": float(action_error.mean()),
        "action_l1_per_dimension": action_error.mean(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment-report", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--expert-staging", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    deployment = load_json(args.deployment_report)
    if deployment.get("status") != "passed":
        raise ValueError("ACT deployment did not complete normally.")
    if deployment.get("trace", {}).get("sha256") != sha256_file(args.trace):
        raise ValueError("ACT deployment report is not bound to the supplied trace.")
    manifest, expert = load_hopper_staged_episode(args.expert_staging)
    episode_spec = manifest.get("episode_randomization", {})
    if int(episode_spec.get("episode_index", -1)) != int(deployment["episode_index"]):
        raise ValueError("Expert staging and ACT rollout use different episodes.")
    normalization = load_json(args.normalization)
    if normalization.get("status") != "passed":
        raise ValueError("Train-only normalization report did not pass.")

    with np.load(args.trace, allow_pickle=False) as archive:
        trace = {key: np.asarray(archive[key]) for key in archive.files}
    expected = {
        "control_step",
        "sim_time_s",
        "camera_frame",
        "state",
        "raw_action",
        "action",
        "root_position_local",
        "root_heading_rad",
        "contained_count",
        "lifted_contained_count",
        "pickup_zone_count",
        "feed_zone_count",
        "delivered_count",
        "image_mean",
        "image_std",
        "inference_ms",
        "server_clipped",
    }
    if set(trace) != expected:
        raise ValueError(f"Unexpected ACT trace fields: {sorted(trace)}")
    samples = len(trace["action"])
    if samples != deployment["policy_queries"] or trace["state"].shape != (samples, 23):
        raise ValueError("ACT trace sample count or state shape is invalid.")

    state_stats = normalization["normalization"]["observation.state"]
    state_min = np.asarray(state_stats["min"], dtype=np.float32)
    state_max = np.asarray(state_stats["max"], dtype=np.float32)
    state_std = np.asarray(state_stats["std"], dtype=np.float32)
    outside = (trace["state"] < state_min) | (trace["state"] > state_max)
    # The first privileged fields store root position divided by ten.
    expert_root = expert["privileged_state"][:, :3] * 10.0
    actual_root = trace["root_position_local"]
    nearest = nearest_expert_diagnostics(
        trace["state"],
        trace["action"],
        expert["observation_state"],
        expert["action"],
        state_std,
    )

    phase_zero = np.flatnonzero(expert["expert_phase"] == 0)
    phase_one = np.flatnonzero(expert["expert_phase"] == 1)
    if len(phase_zero) < 8 or len(phase_one) < 8:
        raise ValueError("Expert reference lacks the settle-to-approach transition.")
    settle_tail = phase_zero[-8:]
    approach_head = phase_one[:8]
    normalized_state = expert["observation_state"] / np.maximum(state_std, 1.0e-6)
    transition_distances = np.linalg.norm(
        normalized_state[settle_tail, None, :]
        - normalized_state[None, approach_head, :],
        axis=-1,
    )
    nearest_transition = np.argmin(transition_distances, axis=1)
    paired_distances = transition_distances[
        np.arange(len(settle_tail)), nearest_transition
    ]
    paired_approach = approach_head[nearest_transition]
    paired_wheel_delta = np.abs(
        expert["action"][settle_tail, 0] - expert["action"][paired_approach, 0]
    )
    transition_aliasing = {
        "settle_tail_samples": settle_tail.tolist(),
        "approach_match_samples": paired_approach.tolist(),
        "normalized_state_distance_mean": float(paired_distances.mean()),
        "normalized_state_distance_maximum": float(paired_distances.max()),
        "wheel_action_delta_mean": float(paired_wheel_delta.mean()),
        "settle_wheel_action_mean": float(expert["action"][settle_tail, 0].mean()),
        "approach_wheel_action_mean": float(
            expert["action"][paired_approach, 0].mean()
        ),
        "episode_time_or_phase_in_actor_state": False,
    }

    expert_phase_counts = {
        str(int(phase)): int(np.sum(expert["expert_phase"] == phase))
        for phase in np.unique(expert["expert_phase"])
    }
    actual_max_contained = int(trace["contained_count"].max())
    actual_max_pickup = int(trace["pickup_zone_count"].max())
    actual_x_excursion = float(actual_root[:, 0].max() - actual_root[0, 0])
    expert_x_excursion = float(expert_root[:, 0].max() - expert_root[0, 0])
    findings: list[str] = []
    if actual_max_contained == 0:
        findings.append("payload_acquisition_never_started")
    if actual_max_pickup < int(expert["contained_count"].max()):
        findings.append("insufficient_pickup_zone_engagement")
    if actual_x_excursion < 0.7 * expert_x_excursion:
        findings.append("forward_approach_excursion_below_expert")
    if float(outside.mean()) > 0.01:
        findings.append("closed_loop_state_left_training_range")
    if int(trace["server_clipped"].sum()) > 0:
        findings.append("raw_actions_required_safety_clipping")
    if nearest["action_l1_mean"] > 0.15:
        findings.append("actions_disagree_with_nearest_expert_states")
    policy_start_frame = int(
        deployment.get("deployment_contract", {}).get("policy_start_frame", 0)
    )
    if (
        policy_start_frame == 0
        and transition_aliasing["normalized_state_distance_mean"] < 0.05
        and transition_aliasing["wheel_action_delta_mean"] > 0.25
    ):
        findings.append("settle_to_approach_observation_action_aliasing")
    if deployment.get("hopper_safety_violation") is True:
        findings.append("post_acquisition_hopper_safety_violation")

    if actual_max_contained == 0:
        primary_failure = "pre_scoop_acquisition_failure"
        recommended_next_data = (
            "Add targeted approach and scoop recovery demonstrations before expanding the dataset."
        )
    elif deployment.get("hopper_safety_violation") is True:
        primary_failure = "post_acquisition_hopper_safety_failure"
        recommended_next_data = (
            "Add targeted post-acquisition transport and dump demonstrations with larger hopper "
            "clearance margins; retain the existing settle crop and warm-up contract."
        )
    else:
        primary_failure = "post_acquisition_task_failure"
        recommended_next_data = (
            "Add targeted post-acquisition recovery demonstrations around the first failed phase."
        )
    report = {
        "schema": "wheel_loader_hopper_act_rollout_diagnosis_v1",
        "status": "passed",
        "episode_index": deployment["episode_index"],
        "split": deployment["split"],
        "checkpoint_sha256": deployment["checkpoint_sha256"],
        "deployment_contract": deployment.get("deployment_contract", {}),
        "primary_failure": primary_failure,
        "findings": findings,
        "actual_rollout": {
            "samples": samples,
            "root_position_start": actual_root[0].tolist(),
            "root_position_final": actual_root[-1].tolist(),
            "root_position_minimum": actual_root.min(axis=0).tolist(),
            "root_position_maximum": actual_root.max(axis=0).tolist(),
            "forward_x_excursion": actual_x_excursion,
            "max_pickup_zone_count": actual_max_pickup,
            "max_contained_count": actual_max_contained,
            "max_lifted_contained_count": int(trace["lifted_contained_count"].max()),
            "max_delivered_count": int(trace["delivered_count"].max()),
            "action_statistics": action_statistics(trace["action"]),
            "raw_action_statistics": action_statistics(trace["raw_action"]),
            "server_clipped_samples": int(trace["server_clipped"].sum()),
            "state_outside_train_range_fraction": float(outside.mean()),
            "samples_with_any_state_outside_train_range_fraction": float(
                outside.any(axis=1).mean()
            ),
        },
        "expert_reference": {
            "samples": len(expert["action"]),
            "success": bool(expert["success"][-1]),
            "root_position_start": expert_root[0].tolist(),
            "root_position_final": expert_root[-1].tolist(),
            "root_position_minimum": expert_root.min(axis=0).tolist(),
            "root_position_maximum": expert_root.max(axis=0).tolist(),
            "forward_x_excursion": expert_x_excursion,
            "max_contained_count": int(expert["contained_count"].max()),
            "max_delivered_count": int(expert["delivered_count"].max()),
            "phase_sample_counts": expert_phase_counts,
            "action_statistics": action_statistics(expert["action"]),
        },
        "nearest_expert_state_comparison": nearest,
        "settle_to_approach_aliasing": transition_aliasing,
        "recommended_next_data": recommended_next_data,
        "training_started": False,
    }
    write_json(args.report, report)
    print("ACT_ROLLOUT_DIAGNOSIS_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
