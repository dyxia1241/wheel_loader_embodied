"""Bounded, reproducible vehicle and entry-pose changes before local recording."""

from copy import deepcopy
import math

from .contract import canonical_json_sha256


SCHEMA = "wheel_loader_granular_local_randomization_v1"
RANGES = {
    "loader_x_m": (-0.08, 0.08), "loader_y_m": (-0.04, 0.04),
    "loader_yaw_rad": (-0.012, 0.012), "entry_raise_rad": (0.0, 0.012),
    "entry_pitch_rad": (-0.006, 0.006),
}


def build_spec(fixture_sha256: str, source_shift_m: float, **offsets) -> dict:
    if set(offsets) - RANGES.keys():
        raise ValueError("Unknown local randomization parameter.")
    spec = {"schema": SCHEMA, "fixture_sha256": fixture_sha256, "source_shift_m": source_shift_m,
            "offsets": {name: float(offsets.get(name, 0.0)) for name in RANGES},
            "sim_seed": 42, "application": "before_recording_only"}
    spec["sha256"] = canonical_json_sha256(spec)
    validate_spec(spec)
    return spec


def validate_spec(spec: dict) -> None:
    payload = {key: value for key, value in spec.items() if key != "sha256"}
    if spec.get("schema") != SCHEMA or spec.get("sha256") != canonical_json_sha256(payload):
        raise ValueError("Invalid local randomization schema or hash.")
    if (spec.get("sim_seed") != 42 or spec.get("application") != "before_recording_only"
        or not isinstance(spec.get("fixture_sha256"), str) or len(spec["fixture_sha256"]) != 64):
        raise ValueError("Randomization must bind the fixed-seed source fixture.")
    if not isinstance(spec.get("source_shift_m"), (int, float)) or not 0 <= spec["source_shift_m"] <= .60:
        raise ValueError("Source fixture must be inside the checked longitudinal range.")
    if spec.get("offsets", {}).keys() != RANGES.keys():
        raise ValueError("Randomization fields changed.")
    for name, (minimum, maximum) in RANGES.items():
        value = spec["offsets"][name]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"Out-of-range local randomization: {name}.")


def perturb_vehicle_entry(snapshot: dict, spec: dict) -> dict:
    """Return a copy; material and credited deposits remain in their source fixture."""
    validate_spec(spec)
    changed = deepcopy(snapshot)
    physics, offsets = changed["physics"], spec["offsets"]
    pose = physics["root_pose"]
    if tuple(pose.shape) != (1, 7):
        raise ValueError("Local randomization requires one environment.")
    pose[0, 0] += offsets["loader_x_m"]
    pose[0, 1] += offsets["loader_y_m"]
    yaw = offsets["loader_yaw_rad"]
    if yaw:
        x, y, z, w = map(float, pose[0, 3:7])
        cosine, sine = math.cos(yaw / 2), math.sin(yaw / 2)
        rotated = (cosine * x - sine * y, sine * x + cosine * y,
                   cosine * z + sine * w, cosine * w - sine * z)
        for index, value in enumerate(rotated, 3):
            pose[0, index] = value
        velocity = physics["root_com_velocity"]
        cosine, sine = math.cos(yaw), math.sin(yaw)
        for column in (0, 3):
            vx, vy = float(velocity[0, column]), float(velocity[0, column + 1])
            velocity[0, column] = cosine * vx - sine * vy
            velocity[0, column + 1] = sine * vx + cosine * vy
    names = changed["compatibility"]["loader_joints"]
    boom, bucket = names.index("boom_lift_joint"), names.index("bucket_tilt_joint")
    raise_delta = offsets["entry_raise_rad"]
    bucket_delta = raise_delta - offsets["entry_pitch_rad"]
    physics["joint_position"][0, boom] += raise_delta
    physics["joint_position"][0, bucket] += bucket_delta
    changed["task_tensors"]["position_targets"][0, 1] += raise_delta
    changed["task_tensors"]["position_targets"][0, 2] += bucket_delta
    return changed
