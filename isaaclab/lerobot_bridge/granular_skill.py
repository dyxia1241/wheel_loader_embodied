"""Verified local scoop windows and parent-rollout-safe learning statistics."""

from __future__ import annotations

import hashlib

import numpy as np

from .granular_contract import FPS, IMAGE_KEY
from .contract import canonical_json_sha256


SKILL_SCHEMA = "wheel_loader_granular_local_scoop_windows_v1"
SKILL_INPUTS = [IMAGE_KEY, "observation.state"]


def teacher_signature(manifest: dict) -> dict:
    profile = manifest.get("teacher_profile", "pile_selected_v1")
    if profile not in ("pile_selected_v1", "inboard_fill_guarded_v2", "withdrawal_triggered_lift_v3"):
        raise ValueError("Unregistered expert profile; bind all action dependencies before dataset export.")
    filenames = ["pile_scoop_expert.py", "single_scoop_controller.py"]
    if profile == "inboard_fill_guarded_v2":
        filenames.append("pile_cut_selection.py")
    if profile == "withdrawal_triggered_lift_v3":
        filenames += ["pile_cut_selection.py", "event_driven_scoop_expert.py", "single_scoop_metrics.py"]
    hashes = {}
    for filename in filenames:
        matches = [value for path, value in manifest["source_sha256"].items() if path.endswith("/" + filename)]
        if len(matches) != 1 or len(matches[0]) != 64:
            raise ValueError("Expert provenance is incomplete.")
        hashes[filename] = matches[0]
    signature = {"profile": profile, "source_sha256": hashes}
    signature["sha256"] = canonical_json_sha256(signature)
    return signature


def physical_rollout_fingerprint(arrays: dict[str, np.ndarray]) -> str:
    """Identical physical re-recordings must not become independent holdouts."""
    digest = hashlib.sha256()
    for value in (arrays["sim.privileged_state"][:, 3:], arrays["action"]):
        value = np.ascontiguousarray(value, dtype=np.float32)
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def initial_skill_fingerprint(arrays: dict[str, np.ndarray], frame: int) -> str:
    """Group identical skill starts even when contact caches later diverge."""
    digest = hashlib.sha256()
    for value in (arrays["observation.state"][frame], arrays["sim.privileged_state"][frame, 36:],
                  arrays["sim.camera_pose"][frame]):
        if not np.isfinite(value).all():
            raise ValueError("Initial skill state contains non-finite values.")
        # Tiny reconstruction differences must not create a new holdout.
        quantized = np.rint(np.asarray(value, dtype=np.float64) / 1e-4).astype(np.int64)
        digest.update(quantized.tobytes())
    return digest.hexdigest()


def verified_scoop_windows(manifest: dict, arrays: dict[str, np.ndarray], *, rollout_sha256: str,
                           split: str = "train") -> list[dict]:
    """Use executed control intervals, then require their certified IDs to arrive."""
    if split not in ("train", "validation", "test") or len(rollout_sha256) != 64:
        raise ValueError("A valid parent rollout and split are required.")
    if manifest.get("status") != "complete" or not manifest.get("milestone_success"):
        raise ValueError("Local demonstrations require a verified parent rollout.")
    if any(cycle.get("lost_ids") for cycle in manifest["cycles"]):
        raise ValueError("A demonstration cannot lose earlier deposits.")
    windows = []
    for trip_string, scoop in sorted(manifest["scoops"].items(), key=lambda item: int(item[0])):
        trip = int(trip_string)
        local = scoop.get("pile_selected_local_expert")
        if local is None:
            continue
        if not local.get("accepted") or scoop.get("handoff") != "reverse_clear":
            raise ValueError(f"Trip {trip} did not pass its physical handoff.")
        origin = manifest.get("recording_origin_step", 0)
        start, stop = scoop["start_step"] - origin, scoop["stop_step"] - origin
        if not (0 <= start < stop <= manifest["samples"]) or stop - start != 18 * FPS:
            raise ValueError(f"Trip {trip} has an invalid executed local interval.")
        if not np.all(arrays["sim.completed_cycles"][start:stop, 0] == trip - 1):
            raise ValueError("A local window crossed a trip boundary.")
        if not np.all(arrays["sim.expert_phase"][start:stop, 0] == 2):
            raise ValueError("A local window contains route-controller actions.")
        completion = next((entry for entry in manifest["cycles"] if entry["cycle"] == trip), None)
        if completion is None or completion["step"] <= scoop["stop_step"]:
            raise ValueError("Local handoff must precede a verified delivery.")
        confirmed = sorted(set(local["transport_retained_ids"]).intersection(completion["new_ids"]))
        if len(confirmed) < local["required_particles"]:
            raise ValueError("Certified load was not subsequently delivered.")
        windows.append({
            "parent_rollout_sha256": rollout_sha256, "split": split, "trip": trip,
            "start_frame": start, "stop_frame_exclusive": stop, "frames": stop - start,
            "duration_s": (stop - start) / FPS, "retained_and_delivered_ids": confirmed,
            "source_start_global_step": scoop["start_step"],
            "initial_skill_state_group_sha256": initial_skill_fingerprint(arrays, start),
            "local_handoff_verified": True, "whole_pile_success": manifest["whole_pile_completed"],
        })
    if not windows:
        raise ValueError("No verified local scoop intervals are available.")
    return windows


def validate_parent_splits(windows: list[dict]) -> None:
    assignments = {}
    occupied = {}
    for window in windows:
        parent, split = window["parent_rollout_sha256"], window["split"]
        if split not in ("train", "validation", "test"):
            raise ValueError("Unknown learning split.")
        groups = ["parent:" + parent]
        for key in ("physical_rollout_group_sha256", "initial_skill_state_group_sha256"):
            if key in window:
                groups.append(key + ":" + window[key])
        for group in groups:
            if group in assignments and assignments[group] != split:
                raise ValueError("Shared parent rollouts or identical initial skill states cannot cross learning splits.")
            assignments[group] = split
        interval = (window["start_frame"], window["stop_frame_exclusive"])
        if interval[0] < 0 or interval[1] <= interval[0]:
            raise ValueError("Invalid local interval.")
        if any(interval[0] < end and interval[1] > start for start, end in occupied.get(parent, [])):
            raise ValueError("Duplicated or overlapping local intervals would reweight training data.")
        occupied.setdefault(parent, []).append(interval)


def train_only_window_stats(rollouts: dict[str, dict[str, np.ndarray]], windows: list[dict]) -> dict:
    """Only robot state/action rows in training windows contribute numeric statistics."""
    validate_parent_splits(windows)
    training = [window for window in windows if window["split"] == "train"]
    if not training:
        raise ValueError("At least one training window is required.")
    result = {}
    for key, dimension in (("observation.state", 23), ("action", 4)):
        rows = np.concatenate([
            rollouts[window["parent_rollout_sha256"]][key][window["start_frame"]:window["stop_frame_exclusive"]]
            for window in training
        ]).astype(np.float64)
        if rows.ndim != 2 or rows.shape[1] != dimension or not np.isfinite(rows).all():
            raise ValueError("Invalid robot state/action rows.")
        result[key] = {"count": len(rows), "mean": rows.mean(axis=0).tolist(),
                       "std": rows.std(axis=0).tolist(), "min": rows.min(axis=0).tolist(),
                       "max": rows.max(axis=0).tolist()}
    parents = {split: sorted({window["parent_rollout_sha256"] for window in windows
                              if window["split"] == split}) for split in ("train", "validation", "test")}
    return {"normalization": result, "parent_rollouts": parents,
            "initial_skill_state_groups": {
                split: sorted({window["initial_skill_state_group_sha256"] for window in windows
                               if window["split"] == split and "initial_skill_state_group_sha256" in window})
                for split in ("train", "validation", "test")},
            "split_unit": "physical_parent_rollout", "validation_frames_used": 0, "test_frames_used": 0,
            "privileged_state_used": False,
            "formal_training_ready": all(parents.values()), "training_started": False}
