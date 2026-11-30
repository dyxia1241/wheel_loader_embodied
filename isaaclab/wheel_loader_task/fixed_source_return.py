"""Finish each return in the clear yard, on a fixed approach line."""

import math

from isaaclab.utils.math import quat_apply

from .greedy_scoop_planner import source_entry_ready


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class FixedSourceReturn:
    """Straighten, track the yard centreline, then centre the stopped bucket."""

    RETREAT_X_M = -4.45

    def __init__(self, task, bucket_corners):
        self.task = task
        self.bucket_corners = bucket_corners
        self.stage = "straighten_in_yard"
        self.start_step = int(task.episode_length_buf[0])
        self.still_ticks = 0
        self.boom = .22
        self.hold_steering = 0.0
        joints = task.loader.data.joint_pos.torch[0]
        self.bucket = float(joints[task.bucket_joint_ids[0]])
        self.result = None
        self.trace = []

    def action(self):
        task = self.task
        loader = task.loader.data
        step = int(task.episode_length_buf[0]) - self.start_step
        elapsed = step * task.step_dt
        x, y, _ = (loader.root_pos_w.torch[0] - task.scene.env_origins[0]).tolist()
        speed = float(loader.root_lin_vel_w.torch[0, :2].norm())
        q = loader.root_quat_w.torch[0]
        axis = task.actions.new_tensor([1.0, 0.0, 0.0])
        rear_axis = quat_apply(q, axis)
        front_axis = quat_apply(loader.body_quat_w.torch[0, task.front_chassis_body_id], axis)
        rear = math.atan2(float(rear_axis[1]), float(rear_axis[0]))
        front = math.atan2(float(front_axis[1]), float(front_axis[0]))
        steer = float(loader.joint_pos.torch[0, task.steering_joint_ids[0]])
        bucket_pos = loader.body_pos_w.torch[0, task.bucket_body_id] - task.scene.env_origins[0]
        bucket_q = loader.body_quat_w.torch[0, task.bucket_body_id]
        corners = quat_apply(bucket_q.expand(len(self.bucket_corners), -1), self.bucket_corners) + bucket_pos
        min_y, max_y = float(corners[:, 1].amin()), float(corners[:, 1].amax())
        pose = {"step": step, "stage": self.stage, "x_m": x, "y_m": y, "rear_heading_rad": rear,
            "front_heading_rad": front, "steering_rad": steer, "speed_m_s": speed,
            "bucket_y_bounds_m": [min_y, max_y]}
        if step % 9 == 0:
            self.trace.append(pose)
        if elapsed >= 30.0 or x > -.80:
            self.result = {**pose, "ready": False, "reason": "fixed_return_pose_not_reached"}
            return None
        wheel, steering = 0.0, 0.0
        if self.stage == "straighten_in_yard" and abs(steer) <= .045 and speed <= .045:
            self.stage = "extend_yard"
        if self.stage == "extend_yard":
            if x <= self.RETREAT_X_M:
                self.stage = "track_centerline"
            else:
                wheel = -.32
        if self.stage == "track_centerline":
            geometrically_ready = source_entry_ready(x, rear, front, steer, min_y, max_y)
            if geometrically_ready:
                self.hold_steering = steer
                self.stage = "verify_stopped_pose"
            else:
                bucket_centre_y = (min_y + max_y) / 2
                bucket_centre_x = float(corners[:, 0].mean())
                heading = math.atan2(-bucket_centre_y, max(1.0, 5.78 - bucket_centre_x))
                steering = max(-.38, min(.38, 1.6 * _wrap(heading - front)))
                wheel = .42 if x < -2.2 else max(.14, min(.32, .55 * (-1.35 - x)))
        if self.stage == "verify_stopped_pose":
            if speed <= .035 and abs(steer - self.hold_steering) <= .025:
                centre_y = (min_y + max_y) / 2
                reach = max(1.0, float(corners[:, 0].mean()) - x)
                correction = max(-.10, min(.10, centre_y / reach))
                self.hold_steering = max(-.30, min(.30, steer - correction))
            steering = self.hold_steering
            ready = (speed <= .035 and abs(steer - steering) <= .025
                and source_entry_ready(x, rear, front, steer, min_y, max_y))
            self.still_ticks = self.still_ticks + 1 if ready else 0
            if self.still_ticks >= 3:
                self.result = {**pose, "ready": True, "reason": "fixed_return_pose_verified"}
                return None
        scalar = task.actions.new_tensor
        action = task._targets_to_actions(scalar([wheel]), scalar([self.boom]), scalar([self.bucket]),
            steering=scalar([steering]))
        task._expert_actions.copy_(action)
        return action
