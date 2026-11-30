"""Reach the empty side of the material face while holding the native entry pose."""

import itertools

import torch
from isaaclab.utils.math import quat_apply

from .pile_cut_selection import entry_pose_ready
from .single_scoop_controller import LipScoopController, _clamp


class ClearSourceEntryController(LipScoopController):
    def __init__(self, task, *, cut_target_x_m, entry_x_m, bucket_collisions=None):
        super().__init__(task, "seam_roll", cut_target_x_m=cut_target_x_m)
        self.entry_x_m = entry_x_m
        self._edge_setup_timeout_s = 8.0
        self._envelope_local = None
        self._alignment_steer = None
        self.lateral_envelope = None
        if bucket_collisions is not None:
            corners = [corner for row in bucket_collisions for corner in
                itertools.product(*zip(row["minimum_xyz_m"], row["maximum_xyz_m"]))]
            self._envelope_local = torch.tensor(corners, device=task.device)

    def _measure_envelope(self):
        if self._envelope_local is None:
            return None
        task = self.task
        data = task.loader.data
        position = data.body_pos_w.torch[0, task.bucket_body_id] - task.scene.env_origins[0]
        quaternion = data.body_quat_w.torch[0, task.bucket_body_id]
        points = quat_apply(quaternion.expand(len(self._envelope_local), -1), self._envelope_local) + position
        minimum, maximum = float(points[:, 1].min()), float(points[:, 1].max())
        self.lateral_envelope = {"minimum_y_m": minimum, "maximum_y_m": maximum,
            "source_inner_abs_y_m": 1.75, "required_margin_m": .05,
            "fits": max(abs(minimum), abs(maximum)) <= 1.70,
            "centre_y_m": (minimum + maximum) / 2,
            "centre_x_m": float((points[:, 0].min() + points[:, 0].max()) / 2)}
        return self.lateral_envelope

    def _transition(self, stage, elapsed):
        envelope = self._measure_envelope() if stage == "insert" else None
        if stage == "insert" and (self.lip_x < self.entry_x_m or envelope is not None and not envelope["fits"]):
            # Readiness at the lowering site is not readiness at the source.
            # Remain in preparation until the low bucket reaches the face.
            return
        super()._transition(stage, elapsed)

    def action(self, step):
        action = super().action(step)
        envelope = self._measure_envelope()
        ready = entry_pose_ready(self.lip_clearance_m, self.floor_clearance_m, self.plate_pitch_rad)
        if self.stage == "set_edge" and ready and envelope is not None and not envelope["fits"]:
            task = self.task
            steering = float(task.loader.data.joint_pos.torch[0, task.steering_joint_ids[0]])
            root_x = float(task.loader.data.root_pos_w.torch[0, 0] - task.scene.env_origins[0, 0])
            lever = max(1.0, envelope["centre_x_m"] - root_x)
            self._alignment_steer = _clamp(steering - _clamp(envelope["centre_y_m"] / lever, -.12, .12), -.38, .38)
        if self._alignment_steer is not None:
            action[:, 1] = self.task._normalize_target(action.new_full((1,), self._alignment_steer), self.task.cfg.steering_target_range)
        if self.stage == "set_edge" and self.lip_x < self.entry_x_m and entry_pose_ready(
            self.lip_clearance_m, self.floor_clearance_m, self.plate_pitch_rad
        ) and (envelope is None or envelope["fits"]):
            wheel = .35
            wheel *= _clamp((self.wheel_clearance_ahead_m - .095) / .15, 0, 1)
            wheel *= _clamp((self.lip_clearance_m + .004) / .025, 0, 1)
            wheel *= _clamp((self.floor_clearance_m + .007) / .020, 0, 1)
            action[:, 0] = self.task._normalize_target(action.new_full((1,), wheel), self.task.cfg.wheel_target_range)
        return action
