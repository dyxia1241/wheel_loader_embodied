"""Physically retreat and lower an empty bucket before a bounded recovery scoop."""

from __future__ import annotations

import math


def clear_entry_backoff(start_x: float, source_front_x: float, reach_m: float,
                        *, margin_m: float = .10, maximum_retreat_m: float = 2.5) -> dict:
    """Keep the whole rotating bucket reach behind the nearest source material."""
    if not all(math.isfinite(value) for value in (start_x, source_front_x, reach_m, margin_m, maximum_retreat_m)):
        raise ValueError("Entry geometry must be finite.")
    if reach_m <= 0 or margin_m < 0 or maximum_retreat_m < .4:
        raise ValueError("Invalid entry-clearance limits.")
    target = min(start_x - .4, source_front_x - reach_m - margin_m)
    distance = start_x - target
    if distance > maximum_retreat_m:
        raise ValueError("A material-clear entry exceeds the bounded retreat corridor.")
    return {"target_root_x_m": target, "retreat_distance_m": distance,
        "source_front_x_m": source_front_x, "maximum_forward_reach_m": reach_m, "margin_m": margin_m}


class SourceRecoverySetup:
    def __init__(self, task, cut_target_x_m: float, *, bucket_radius_m: float | None = None,
                 approach_material_face: bool = False, bucket_collisions=None,
                 maximum_retreat_m: float = 2.5):
        from .single_scoop_controller import LipScoopController

        self.task = task
        self.start_x = float(task.loader.data.root_pos_w.torch[0, 0])
        joints = task.loader.data.joint_pos.torch
        self.boom = float(joints[0, task.boom_joint_ids[0]])
        self.bucket = float(joints[0, task.bucket_joint_ids[0]])
        self.steering = float(joints[0, task.steering_joint_ids[0]])
        self.edge = LipScoopController(task, "seam_roll", cut_target_x_m=cut_target_x_m)
        self.backoff = None
        self.target_root_x = self.start_x - .40
        self.retreat_budget_s = 4.0
        self.trace = []
        self.maximum_retreat_m = 0.0
        self.entry_approach_x_m = None
        self.refresh_material_face = getattr(task.cfg, "transfer_apron_v1", False)
        if approach_material_face and bucket_radius_m is None:
            raise ValueError("Material-face approach requires a geometry-cleared lowering site.")
        if bucket_radius_m is not None:
            bodies = task.loader.data.body_pos_w.torch[0]
            root = task.loader.data.root_pos_w.torch[0]
            boom_pivot = bodies[task.loader.body_names.index("boom_link")]
            bucket_pivot = bodies[task.bucket_body_id]
            # Triangle inequality bounds any pitch of the boom and bucket;
            # collider corner radius comes from the composed asset audit.
            reach = float((boom_pivot - root).norm() + (bucket_pivot - boom_pivot).norm()) + bucket_radius_m
            front = self._material_front_x()
            if front is None:
                raise ValueError("No source material remains in the bounded entry corridor.")
            self.backoff = clear_entry_backoff(self.start_x, front, reach,
                maximum_retreat_m=maximum_retreat_m)
            self.target_root_x = self.backoff["target_root_x_m"]
            self.retreat_budget_s = max(10.0, 1.3 * self.backoff["retreat_distance_m"] / (.35 * .8))
            if approach_material_face:
                from .clear_source_entry_controller import ClearSourceEntryController
                self.entry_approach_x_m = front - float(task.scene.env_origins[0, 0]) - .10
                self.edge = ClearSourceEntryController(task, cut_target_x_m=cut_target_x_m,
                    entry_x_m=self.entry_approach_x_m, bucket_collisions=bucket_collisions)
        self.lower_start_step = None
        self.result = None

    def _material_front_x(self):
        task = self.task
        particle_world = task.cubes.data.body_pos_w.torch[0]
        particle_local = particle_world - task.scene.env_origins[0]
        active = (~task._credited_delivery[0] & ~task._in_hopper[0]
            & (particle_local[:, 0] >= 5.6) & (particle_local[:, 0] <= 11.3)
            & (particle_local[:, 1].abs() <= 1.9))
        if not bool(active.any()):
            return None
        # Bound rotated particles by their collision-box circumradius.
        return float(particle_world[active, 0].min()) - math.sqrt(3) * task.cfg.particle_collision_half_extent_m

    def action(self, step: int):
        task = self.task
        root_x = float(task.loader.data.root_pos_w.torch[0, 0])
        self.maximum_retreat_m = max(self.maximum_retreat_m, self.start_x - root_x)
        if self.lower_start_step is None:
            if root_x <= self.target_root_x:
                self.lower_start_step = step
            elif step * task.step_dt >= self.retreat_budget_s:
                self.result = {"ready": False, "reason": "retreat_distance_not_reached", "steps": step}
                return None
            else:
                joints = task.loader.data.joint_pos.torch
                action = task._targets_to_actions(joints.new_full((1,), -.35),
                    joints.new_full((1,), self.boom), joints.new_full((1,), self.bucket),
                    steering=joints.new_full((1,), self.steering))
                task._expert_actions.copy_(action)
                return action
        if self.refresh_material_face and self.entry_approach_x_m is not None:
            front = self._material_front_x()
            if front is not None:
                # Slumping can move the face toward the vehicle while the
                # bucket is being prepared. Hand off before contacting it
                # rather than waiting at a stale, now obstructed waypoint.
                local_front = front - float(task.scene.env_origins[0, 0])
                self.edge.entry_x_m = min(self.entry_approach_x_m, local_front - .10)
        action = self.edge.action(step - self.lower_start_step)
        if (step - self.lower_start_step) % 6 == 0:
            joints = task.loader.data.joint_pos.torch[0]
            self.trace.append({"step": step, "root_x_m": root_x,
                "boom_rad": float(joints[task.boom_joint_ids[0]]),
                "bucket_rad": float(joints[task.bucket_joint_ids[0]]),
                "action": action[0].tolist(), "lip_clearance_m": self.edge.lip_clearance_m,
                "floor_clearance_m": self.edge.floor_clearance_m,
                "plate_pitch_rad": self.edge.plate_pitch_rad, "stage": self.edge.stage})
            self.trace[-1]["lateral_envelope"] = getattr(self.edge, "lateral_envelope", None)
        if self.edge.stage in ("insert", "hold"):
            self.result = {"ready": self.edge.stage == "insert", "reason": "entry_pose_verified"
                if self.edge.stage == "insert" else "entry_pose_timeout", "steps": step,
                "retreat_m": self.start_x - root_x, "lip_clearance_m": self.edge.lip_clearance_m,
                "floor_clearance_m": self.edge.floor_clearance_m,
                "clear_entry_backoff": self.backoff, "lowering_trace": self.trace,
                "maximum_retreat_m": self.maximum_retreat_m,
                "entry_approach_x_m": self.entry_approach_x_m,
                "effective_entry_approach_x_m": getattr(self.edge, "entry_x_m", None),
                "final_lip_x_m": self.edge.lip_x,
                "lateral_envelope": getattr(self.edge, "lateral_envelope", None)}
            return None
        task._expert_actions.copy_(action)
        return action
