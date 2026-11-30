"""Versioned RGB demonstration contract for granular multi-trip transfer."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from .contract import LEROBOT_PIN, canonical_json_sha256
from .hopper_contract import HOPPER_DEPLOYABLE_STATE_NAMES, HOPPER_ACTION_NAMES
from .staging import load_json, sha256_file
from .granular_randomization import validate_spec


IMAGE_KEY = "observation.images.policy_camera"
STAGING_SCHEMA = "wheel_loader_granular_video_staging_v1"
DATASET_SCHEMA = "wheel_loader_granular_lerobot_contract_v1"
LOCAL_STAGING_SCHEMA = "wheel_loader_granular_local_video_staging_v1"
LOCAL_DATASET_SCHEMA = "wheel_loader_granular_local_lerobot_contract_v1"
LOCAL_RECORDING_SCOPE = "checkpoint_local_skill_through_verified_delivery"
TASK_PROMPT = "Transfer material from the sloped pile into the hopper."
FPS = 30
FEATURES = {
    IMAGE_KEY: {"dtype": "video", "shape": [240, 320, 3], "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": [23], "names": list(HOPPER_DEPLOYABLE_STATE_NAMES)},
    "action": {"dtype": "float32", "shape": [4], "names": list(HOPPER_ACTION_NAMES)},
    "sim.privileged_state": {"dtype": "float32", "shape": [996], "names": None},
    "sim.timestamp_s": {"dtype": "float32", "shape": [1], "names": ["simulation_time_s"]},
    "sim.camera_frame": {"dtype": "int64", "shape": [1], "names": ["camera_frame"]},
    "sim.camera_intrinsics": {"dtype": "float32", "shape": [9], "names": None},
    "sim.camera_pose": {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "qx", "qy", "qz", "qw"]},
    "sim.expert_phase": {"dtype": "int64", "shape": [1], "names": ["expert_phase"]},
    "sim.completed_cycles": {"dtype": "int64", "shape": [1], "names": ["completed_cycles"]},
    "next.reward": {"dtype": "float32", "shape": [1], "names": ["interval_reward"]},
    "next.done": {"dtype": "bool", "shape": [1], "names": ["recording_boundary"]},
    "next.truncated": {"dtype": "bool", "shape": [1], "names": ["recording_truncated"]},
    "next.success": {"dtype": "bool", "shape": [1], "names": ["whole_pile_success"]},
    "sim.milestone_success": {"dtype": "bool", "shape": [1], "names": ["four_trip_milestone"]},
    "next.stable_delivered": {"dtype": "int64", "shape": [1], "names": ["stable_delivered_particles"]},
}


def build_dataset_contract(task_id: str, observation_contract: dict, robot_sha256: str, payload_sha256: str,
                           *, recording_scope: str = "initial_reset_through_four_productive_trips",
                           composed_assets: dict | None = None) -> dict:
    if recording_scope not in ("initial_reset_through_four_productive_trips", LOCAL_RECORDING_SCOPE):
        raise ValueError("Unknown granular recording scope.")
    local = recording_scope == LOCAL_RECORDING_SCOPE
    features = deepcopy(FEATURES)
    if local:
        features["sim.milestone_success"]["names"] = ["local_skill_and_delivery_milestone"]
    contract = {
        "schema": LOCAL_DATASET_SCHEMA if local else DATASET_SCHEMA, "lerobot_version": LEROBOT_PIN, "lerobot_format": "v3.0",
        "task_id": task_id, "task_prompt": TASK_PROMPT, "fps": FPS,
        "control_hz": 30, "control_steps_per_sample": 1,
        "recording_scope": recording_scope,
        "recording_boundary_is_truncation": True,
        "whole_pile_success_requires_stable_particles": 160,
        "features": features,
        "training_inputs": [IMAGE_KEY, "observation.state"], "training_target": "action",
        "privileged_features": ["sim.privileged_state"],
        "observation_contract": observation_contract,
        "observation_contract_sha256": observation_contract["sha256"],
        "robot_usd_sha256": robot_sha256, "payload_usd_sha256": payload_sha256,
    }
    if composed_assets is not None:
        contract["asset_identity_scope"] = "composed_usd_layers_v1"
        contract["composed_assets"] = deepcopy(composed_assets)
        _validate_composed_assets(contract)
    contract["sha256"] = canonical_json_sha256(contract)
    return contract


def _validate_composed_assets(contract: dict) -> None:
    from .asset_contract import validate_asset_identity

    assets = contract.get("composed_assets")
    if contract.get("asset_identity_scope") != "composed_usd_layers_v1" or not isinstance(assets, dict) or set(assets) != {"robot", "payload"}:
        raise ValueError("Both robot and payload composed asset identities are required.")
    for kind, key in (("robot", "robot_usd_sha256"), ("payload", "payload_usd_sha256")):
        identity = assets[kind]
        validate_asset_identity(identity)
        if identity["layer_sha256"][identity["root_usd"]] != contract[key]:
            raise ValueError("Top-level USD and composed asset identity disagree.")


def validate_dataset_contract(contract: dict) -> str:
    payload = {key: value for key, value in contract.items() if key != "sha256"}
    local = contract.get("schema") == LOCAL_DATASET_SCHEMA
    if contract.get("schema") not in (DATASET_SCHEMA, LOCAL_DATASET_SCHEMA) or canonical_json_sha256(payload) != contract.get("sha256"):
        raise ValueError("Granular dataset schema or hash is invalid.")
    if "asset_identity_scope" in contract or "composed_assets" in contract:
        _validate_composed_assets(contract)
    features = deepcopy(FEATURES)
    if local:
        features["sim.milestone_success"]["names"] = ["local_skill_and_delivery_milestone"]
    if contract.get("features") != features or contract.get("fps") != FPS or contract.get("lerobot_version") != LEROBOT_PIN:
        raise ValueError("Granular feature or timing contract drifted.")
    if contract.get("control_hz") != 30 or contract.get("control_steps_per_sample") != 1:
        raise ValueError("Granular action and image clocks must match each control tick.")
    expected_scope = LOCAL_RECORDING_SCOPE if local else "initial_reset_through_four_productive_trips"
    if contract.get("recording_scope") != expected_scope or not contract.get("recording_boundary_is_truncation"):
        raise ValueError("Granular recording scope drifted.")
    if contract.get("whole_pile_success_requires_stable_particles") != 160:
        raise ValueError("Whole-pile success requires the complete initial inventory.")
    if contract.get("training_inputs") != [IMAGE_KEY, "observation.state"] or contract.get("privileged_features") != ["sim.privileged_state"]:
        raise ValueError("Granular actor input contract drifted.")
    observation = contract["observation_contract"]
    observed_payload = {key: value for key, value in observation.items() if key != "sha256"}
    if canonical_json_sha256(observed_payload) != observation["sha256"] or observation["sha256"] != contract["observation_contract_sha256"]:
        raise ValueError("Observation interface hash is invalid.")
    if observation.get("physical_action_ranges") != [[-1.05, 1.05], [-0.48, 0.48], [-0.17, 0.45], [-1.04, 1.30]]:
        raise ValueError("Granular action ranges drifted.")
    if observation.get("actor_state_dim") != 23 or observation.get("privileged_qa_dim") != 996:
        raise ValueError("Granular actor and diagnostic dimensions drifted.")
    return contract["sha256"]


def load_staged_episode(root: Path) -> tuple[dict, dict[str, np.ndarray]]:
    root = Path(root)
    manifest = load_json(root / "manifest.json")
    local = manifest.get("schema") == LOCAL_STAGING_SCHEMA
    if manifest.get("schema") not in (STAGING_SCHEMA, LOCAL_STAGING_SCHEMA) or manifest.get("status") != "complete":
        raise ValueError("Expected one complete granular staging recording.")
    validate_dataset_contract(manifest["dataset_contract"])
    if local != (manifest["dataset_contract"]["schema"] == LOCAL_DATASET_SCHEMA):
        raise ValueError("Recording origin and dataset scope disagree.")
    if local and (not isinstance(manifest.get("recording_origin_step"), int) or manifest["recording_origin_step"] < 0):
        raise ValueError("Local recordings require their original simulation control step.")
    if manifest.get("randomization") is not None:
        validate_spec(manifest["randomization"])
        if not local or manifest["randomization"]["fixture_sha256"] != manifest["checkpoint_sha256"]:
            raise ValueError("Initial randomization and source checkpoint disagree.")
        if sha256_file(root / "initial_state.pt") != manifest.get("initial_state_sha256"):
            raise ValueError("Randomized initial state changed after collection.")
    for name in ("episode.npz", "policy_camera.mp4"):
        if sha256_file(root / name) != manifest["artifacts"][name]["sha256"]:
            raise ValueError(f"Staging artifact hash mismatch for {name}.")
    with np.load(root / "episode.npz", allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    fields = {key: value for key, value in FEATURES.items() if key != IMAGE_KEY}
    samples = manifest["samples"]
    if arrays.keys() != fields.keys() or not 2 <= samples <= 14400:
        raise ValueError("Staging fields or sample count drifted.")
    for key, feature in fields.items():
        value = arrays[key]
        if value.shape != (samples, *feature["shape"]) or value.dtype != np.dtype(feature["dtype"]):
            raise ValueError(f"Invalid staging array for {key}.")
        if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
            raise ValueError(f"Non-finite staging values for {key}.")
    if np.max(np.abs(arrays["action"])) > 1.00001:
        raise ValueError("Actions exceed normalized bounds.")
    if not np.allclose(np.diff(arrays["sim.timestamp_s"][:, 0]), 1 / FPS, atol=1e-3):
        raise ValueError("Staging timestamps drifted from the control rate.")
    if not np.all(np.diff(arrays["sim.camera_frame"][:, 0]) == 1):
        raise ValueError("Staging camera frames do not match control ticks.")
    if arrays["next.done"][:-1].any() or not bool(arrays["next.done"][-1, 0]):
        raise ValueError("The recording has an invalid terminal boundary.")
    if not bool(arrays["next.truncated"][-1, 0]) or not bool(arrays["sim.milestone_success"][-1, 0]):
        raise ValueError("The recording's declared physical milestone was not verified.")
    if manifest["whole_pile_completed"] != bool(arrays["next.success"][-1, 0]):
        raise ValueError("Whole-pile completion differs from the recorded transition.")
    return manifest, arrays
