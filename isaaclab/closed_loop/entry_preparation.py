"""Stationary robot/terrain-only blade preparation before a learned scoop."""

import math

import torch
from isaaclab.utils.math import quat_apply
from wheel_loader_task.pile_cut_selection import entry_pose_ready
from wheel_loader_task.single_scoop_controller import LipScoopController, _apron_height, _clamp


class StationaryBladePreparation:
    def __init__(self, task):
        self.task = task
        # Reuse calibrated robot geometry and its two-axis local IK. We never
        # call the scoop controller's action, lane selection or material query.
        self.geometry = LipScoopController(task, "seam_roll")
        self.initial_root = task.loader.data.root_pos_w.torch[0].clone()
        self.steering = float(task.loader.data.joint_pos.torch[0, task.steering_joint_ids[0]])
        self.bias = 0.
        self.pitch_bias = 0.
        self.ready_ticks = 0
        self.required_ready_samples = max(2, math.ceil(.1 / task.step_dt - 1e-6) + 1)
        self.steps = 0
        self.telemetry = []

    def action(self):
        task, g = self.task, self.geometry
        data = task.loader.data
        steering, boom, bucket = (float(v) for v in data.joint_pos.torch[0, list(g._joint_ids)].tolist())
        bodies, quats = data.body_pos_w.torch[0], data.body_quat_w.torch[0]
        rotated = quat_apply(quats[g._bucket_id].expand(5, -1), g._blade_local)
        blade = (bodies[g._bucket_id] - g._origin + rotated[:3]).tolist()
        g.lip_clearance_m = min(point[2] - _apron_height(point[0]) for point in blade)
        axis = rotated[3].tolist()
        g.plate_pitch_rad = math.atan2(axis[2], math.hypot(*axis[:2]))
        floor_offset = quat_apply(quats[g._bucket_id].expand(4, -1), g._floor_local)
        floor = (bodies[g._bucket_id] - g._origin + floor_offset).tolist()
        g.floor_clearance_m = min(point[2] - _apron_height(point[0]) for point in floor)
        displacement = float(torch.linalg.vector_norm(data.root_pos_w.torch[0] - self.initial_root))
        ready = entry_pose_ready(g.lip_clearance_m, g.floor_clearance_m, g.plate_pitch_rad)
        self.ready_ticks = self.ready_ticks + 1 if ready else 0
        self.telemetry.append({"step": self.steps, "lip_clearance_m": g.lip_clearance_m,
            "floor_clearance_m": g.floor_clearance_m, "plate_pitch_rad": g.plate_pitch_rad,
            "chassis_displacement_m": displacement, "ready": ready})
        if displacement > .10:
            raise RuntimeError("Stationary blade preparation displaced the chassis by more than 0.10 m.")
        if self.ready_ticks >= self.required_ready_samples:
            return None
        if self.steps >= round(3.25 / task.step_dt):
            raise RuntimeError("Stationary blade preparation did not reach the existing entry-readiness condition.")
        boom_axis = -quat_apply(quats[g._front_id].unsqueeze(0), g._front_local_y)[0]
        boom_gain = float(torch.linalg.cross(boom_axis, bodies[g._bucket_id] - bodies[g._boom_body_id] + rotated[1])[2])
        bucket_gain = float(torch.linalg.cross(rotated[4], rotated[1])[2])
        clearance_target = .108
        self.pitch_bias = _clamp(self.pitch_bias + .8 * (-.05 - g.plate_pitch_rad) * task.step_dt, -.06, .06)
        boom_target, bucket_target = g._blade_targets(boom, bucket, boom_gain, bucket_gain,
            clearance_target, -.05 + self.pitch_bias)
        self.bias = _clamp(self.bias + .55 * (.066 - g.lip_clearance_m) * task.step_dt, 0., .10)
        boom_target = _clamp(boom_target + self.bias, *task.cfg.boom_target_range)
        bucket_target = _clamp(bucket_target + self.bias, *task.cfg.bucket_target_range)
        self.steps += 1
        tensor = data.joint_pos.torch
        return task._targets_to_actions(tensor.new_zeros(1), tensor.new_tensor([boom_target]),
            tensor.new_tensor([bucket_target]), steering=tensor.new_tensor([self.steering]))

    def summary(self):
        return {"steps": self.steps, "seconds": self.steps * self.task.step_dt,
            "ready": self.ready_ticks >= self.required_ready_samples,
            "consecutive_ready_samples": self.ready_ticks,
            "readiness_span_seconds": max(0, self.ready_ticks - 1) * self.task.step_dt,
            "wheel_command_rad_s": 0., "material_features_used_by_preparation": False,
            "telemetry": self.telemetry}
