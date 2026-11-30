"""Actor and diagnostic interfaces for granular material transfer."""

import hashlib
import json
import math

from .hopper_vision_contract import build_hopper_camera_contract

CAMERA_POSITION_M = (1.0, 0.0, 4.25)
CAMERA_QUATERNION_XYZW = (0.0, math.sin(math.radians(16.0)), 0.0, math.cos(math.radians(16.0)))


def build_whole_pile_vision_contract() -> dict:
    camera = build_hopper_camera_contract()
    camera.pop("sha256")
    camera["schema"] = "wheel_loader_granular_policy_camera_v1"
    camera["frame_id"] = "wheel_loader/base_link/granular_policy_camera"
    camera["mount"]["position_m"] = list(CAMERA_POSITION_M)
    camera["mount"]["quaternion_xyzw"] = list(CAMERA_QUATERNION_XYZW)
    camera["timing"]["camera_hz"] = 30.0
    camera["timing"]["sample_mode"] = "one_frame_per_control_tick"
    camera["timing"]["sensor_update_period_s"] = 0.0
    camera["timing"]["capture_trigger"] = "lazy_observation_query_after_control_step"
    contract = {
        "schema": "wheel_loader_whole_pile_rgb_observation_v1",
        "camera": camera,
        "control_hz": 30,
        "dataset_fps": 30,
        "control_steps_per_sample": 1,
        "actor_state_slice": [3, 26],
        "actor_state_dim": 23,
        "actor_state_semantics": "robot_proprioception_and_previous_action",
        "privileged_qa_dim": 996,
        "training_inputs": ["observation.images.policy_camera", "observation.state"],
        "training_target": "action",
        "privileged_features": ["sim.privileged_state"],
        "action_names": ["wheel_velocity", "articulation_steering", "boom_position", "bucket_position"],
        "physical_action_ranges": [[-1.05, 1.05], [-0.48, 0.48], [-0.17, 0.45], [-1.04, 1.30]],
        "expert_input": "privileged_simulation_state",
        "rgb_shape": [240, 320, 3],
        "rgb_dtype": "uint8",
    }
    payload = json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    contract["sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    return contract
