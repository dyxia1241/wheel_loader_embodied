"""V4 task: gravity-fed scoop, articulated V turn, and fixed-hopper unloading."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply

from .gravity_feed_layout import FEED_ZONE_X_RANGE, PICKUP_ZONE_X_RANGE
from .hopper_layout import (
    HOPPER_CHASSIS_CLEARANCE_M,
    hopper_layout_with_offset,
)
from .wheel_loader_gravity_feed_env import WheelLoaderGravityFeedEnv

if TYPE_CHECKING:
    from .wheel_loader_hopper_env_cfg import WheelLoaderHopperEnvCfg


EXPERT_PHASE_NAMES = (
    "feed_settle",
    "approach_source",
    "curl",
    "load_check",
    "reverse_retry",
    "retry_approach",
    "retry_curl",
    "lift",
    "reverse_clear",
    "turn_to_hopper",
    "approach_hopper",
    "dump",
    "delivery_settle",
)


class WheelLoaderHopperEnv(WheelLoaderGravityFeedEnv):
    """Deliver payloads into a physical hopper using the loader articulation."""

    cfg: WheelLoaderHopperEnvCfg

    @staticmethod
    def _resolve_hopper_layout(
        cfg: WheelLoaderHopperEnvCfg,
    ) -> dict[str, tuple[float, ...] | float]:
        """Resolve V4 geometry while allowing an isolated V5 override."""

        nominal_center = hopper_layout_with_offset()["center_xy"]
        if not isinstance(nominal_center, tuple):
            raise TypeError("Nominal hopper center must be a tuple.")
        hopper_offset = (
            float(cfg.hopper_center_xy[0]) - nominal_center[0],
            float(cfg.hopper_center_xy[1]) - nominal_center[1],
        )
        return hopper_layout_with_offset(hopper_offset)

    def __init__(
        self,
        cfg: WheelLoaderHopperEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        if cfg.scene.num_envs != 1 and not getattr(cfg, "allow_multi_env", False):
            raise ValueError("The resource-safe V4 hopper task currently supports one environment.")
        self._hopper_layout = self._resolve_hopper_layout(cfg)
        self._hopper_center_xy = self._hopper_layout["center_xy"]
        self._hopper_outer_x_range = self._hopper_layout["outer_x_range"]
        self._hopper_outer_y_range = self._hopper_layout["outer_y_range"]
        self._hopper_interior_x_range = self._hopper_layout["interior_x_range"]
        self._hopper_interior_y_range = self._hopper_layout["interior_y_range"]
        self._hopper_interior_z_range = self._hopper_layout["interior_z_range"]
        super().__init__(cfg, render_mode, **kwargs)

        # Fixed joints are merged by the URDF importer, so the rear chassis is
        # represented by ``base_link`` in the articulation body list.
        body_names = list(self.loader.body_names)
        self.front_chassis_body_id = body_names.index("front_chassis_link")
        self.rear_chassis_body_id = body_names.index("base_link")
        self.wheel_body_ids = [
            body_id
            for body_id, body_name in enumerate(body_names)
            if body_name.endswith("_wheel_link")
        ]
        if len(self.wheel_body_ids) != 4:
            raise ValueError("V4 clearance monitoring requires four wheel bodies.")

        cube_count = self.cubes.num_bodies
        self._in_hopper = torch.zeros(
            (self.num_envs, cube_count), dtype=torch.bool, device=self.device
        )
        self._delivered = torch.zeros_like(self._in_hopper)
        self._ever_entered_hopper = torch.zeros_like(self._in_hopper)
        self._delivered_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._max_delivered_count = torch.zeros_like(self._delivered_count)
        self._delivery_hold_count = torch.zeros_like(self._delivered_count)
        self._delivery_hold_steps_required = max(
            1, round(self.cfg.delivery_hold_s / self.step_dt)
        )
        self._hopper_clearance = torch.full(
            (self.num_envs,), 100.0, device=self.device
        )
        self._minimum_hopper_clearance = torch.full_like(
            self._hopper_clearance, 100.0
        )
        self._hopper_safety_violation = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._compute_hopper_state()
        self._compute_hopper_clearance()

    def _targets_to_actions(
        self,
        wheel: torch.Tensor,
        boom: torch.Tensor,
        bucket: torch.Tensor,
        steering: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if steering is None:
            steering = torch.zeros_like(wheel)
        return torch.stack(
            (
                self._normalize_target(wheel, self.cfg.wheel_target_range),
                self._normalize_target(steering, self.cfg.steering_target_range),
                self._normalize_target(boom, self.cfg.boom_target_range),
                self._normalize_target(bucket, self.cfg.bucket_target_range),
            ),
            dim=-1,
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.previous_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -1.0, 1.0)

        wheel_min, wheel_max = self.cfg.wheel_target_range
        steering_min, steering_max = self.cfg.steering_target_range
        boom_min, boom_max = self.cfg.boom_target_range
        bucket_min, bucket_max = self.cfg.bucket_target_range
        self.wheel_targets[:] = (
            wheel_min + 0.5 * (self.actions[:, 0] + 1.0) * (wheel_max - wheel_min)
        ).unsqueeze(-1)
        self.position_targets[:, 0] = steering_min + 0.5 * (
            self.actions[:, 1] + 1.0
        ) * (steering_max - steering_min)
        self.position_targets[:, 1] = boom_min + 0.5 * (
            self.actions[:, 2] + 1.0
        ) * (boom_max - boom_min)
        self.position_targets[:, 2] = bucket_min + 0.5 * (
            self.actions[:, 3] + 1.0
        ) * (bucket_max - bucket_min)

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        if not hasattr(self, "_delivered_count"):
            return
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._in_hopper[env_ids] = False
        self._delivered[env_ids] = False
        self._ever_entered_hopper[env_ids] = False
        self._delivered_count[env_ids] = 0
        self._max_delivered_count[env_ids] = 0
        self._delivery_hold_count[env_ids] = 0
        self._hopper_clearance[env_ids] = 100.0
        self._minimum_hopper_clearance[env_ids] = 100.0
        self._hopper_safety_violation[env_ids] = False

    def _compute_hopper_state(self) -> None:
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        cube_speed = torch.linalg.vector_norm(self._cube_velocities, dim=-1)
        self._in_hopper[:] = (
            (cube_local[..., 0] >= self._hopper_interior_x_range[0])
            & (cube_local[..., 0] <= self._hopper_interior_x_range[1])
            & (cube_local[..., 1] >= self._hopper_interior_y_range[0])
            & (cube_local[..., 1] <= self._hopper_interior_y_range[1])
            & (cube_local[..., 2] >= self._hopper_interior_z_range[0])
            & (cube_local[..., 2] <= self._hopper_interior_z_range[1])
        )
        self._ever_entered_hopper |= self._in_hopper
        self._delivered[:] = (
            self._in_hopper
            & (~self._contained)
            & (cube_local[..., 2] <= self.cfg.delivered_center_height_max)
            & (cube_speed <= self.cfg.delivered_speed_max)
        )
        self._delivered_count[:] = self._delivered.sum(dim=-1)
        self._max_delivered_count[:] = torch.maximum(
            self._max_delivered_count, self._delivered_count
        )

    def _compute_hopper_clearance(self) -> None:
        root_pos = self.loader.data.root_pos_w.torch
        root_quat = self.loader.data.root_quat_w.torch
        front_quat = self.loader.data.body_quat_w.torch[:, self.front_chassis_body_id]
        rear_center = root_pos + quat_apply(
            root_quat,
            torch.tensor((-1.5, 0.0, 0.0), device=self.device).repeat(
                self.num_envs, 1
            ),
        )
        front_center = root_pos + quat_apply(
            front_quat,
            torch.tensor((1.5, 0.0, 0.0), device=self.device).repeat(
                self.num_envs, 1
            ),
        )
        wheel_centers = self.loader.data.body_pos_w.torch[:, self.wheel_body_ids]
        proxy_positions = torch.cat(
            (rear_center.unsqueeze(1), front_center.unsqueeze(1), wheel_centers),
            dim=1,
        )
        proxy_local = proxy_positions - self.scene.env_origins.unsqueeze(1)
        half_x = 0.5 * (
            self._hopper_outer_x_range[1] - self._hopper_outer_x_range[0]
        )
        half_y = 0.5 * (
            self._hopper_outer_y_range[1] - self._hopper_outer_y_range[0]
        )
        dx = torch.clamp(
            torch.abs(proxy_local[..., 0] - self._hopper_center_xy[0]) - half_x,
            min=0.0,
        )
        dy = torch.clamp(
            torch.abs(proxy_local[..., 1] - self._hopper_center_xy[1]) - half_y,
            min=0.0,
        )
        radii = torch.tensor(
            (1.60, 1.60, 0.82, 0.82, 0.82, 0.82), device=self.device
        )
        clearances = torch.sqrt(dx.square() + dy.square()) - radii
        self._hopper_clearance[:] = clearances.min(dim=-1).values
        self._minimum_hopper_clearance[:] = torch.minimum(
            self._minimum_hopper_clearance, self._hopper_clearance
        )
        self._hopper_safety_violation |= (
            self._hopper_clearance < HOPPER_CHASSIS_CLEARANCE_M
        )

    def _compute_feed_state(self) -> None:
        """Keep feeder metrics while excluding correctly received payloads from spill."""
        super()._compute_feed_state()
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        x_position = cube_local[..., 0]
        y_position = cube_local[..., 1]
        hopper_column = (
            (x_position >= self._hopper_outer_x_range[0])
            & (x_position <= self._hopper_outer_x_range[1])
            & (y_position >= self._hopper_outer_y_range[0])
            & (y_position <= self._hopper_outer_y_range[1])
        )
        spilled = (
            (torch.abs(y_position) > 11.5)
            | (x_position > FEED_ZONE_X_RANGE[1] + 0.50)
            | ((x_position < PICKUP_ZONE_X_RANGE[0] - 0.55) & (~self._contained))
        ) & (~hopper_column)
        self._spill_count[:] = spilled.sum(dim=-1)

    def _get_rewards(self) -> torch.Tensor:
        reward = super()._get_rewards()
        self._compute_hopper_state()
        self._compute_hopper_clearance()
        delivery_progress = torch.clamp(
            self._delivered_count.float() / self.cfg.minimum_delivered_cubes,
            0.0,
            1.0,
        )
        clearance_deficit = torch.clamp(
            HOPPER_CHASSIS_CLEARANCE_M - self._hopper_clearance,
            min=0.0,
        )
        task_reward = (
            self.cfg.hopper_reward_scale * delivery_progress
            + self.cfg.clearance_penalty_scale * clearance_deficit
        ) * self.step_dt
        task_reward += (
            self.cfg.unsafe_clearance_penalty
            * self._hopper_safety_violation.float()
        )
        reward += task_reward
        self._episode_reward_sum += task_reward
        self.extras["task_metrics"].update(
            {
                "in_hopper_count": self._in_hopper.sum(dim=-1),
                "delivered_mask": self._delivered.clone(),
                "delivered_count": self._delivered_count.clone(),
                "max_delivered_count": self._max_delivered_count.clone(),
                "ever_entered_hopper_count": self._ever_entered_hopper.sum(dim=-1),
                "delivery_hold_steps": self._delivery_hold_count.clone(),
                "hopper_clearance": self._hopper_clearance.clone(),
                "minimum_hopper_clearance": self._minimum_hopper_clearance.clone(),
                "hopper_safety_violation": self._hopper_safety_violation.clone(),
                "hopper_center_xy": torch.tensor(
                    self._hopper_center_xy, device=self.device
                ).repeat(self.num_envs, 1),
            }
        )
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_task_state()
        self._compute_feed_state()
        self._compute_hopper_state()
        self._compute_hopper_clearance()
        candidate_success = self._delivered_count >= self.cfg.minimum_delivered_cubes
        self._delivery_hold_count[:] = torch.where(
            candidate_success,
            self._delivery_hold_count + 1,
            torch.zeros_like(self._delivery_hold_count),
        )
        self._episode_succeeded |= (
            self._delivery_hold_count >= self._delivery_hold_steps_required
        )

        root_local = self.loader.data.root_pos_w.torch - self.scene.env_origins
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        root_out = (
            (root_local[:, 0] < -5.0)
            | (root_local[:, 0] > 13.0)
            | (torch.abs(root_local[:, 1]) > 13.0)
            | (root_local[:, 2] < -0.5)
            | (root_local[:, 2] > 5.0)
        )
        cube_out = (
            (torch.abs(cube_local[..., 0]) > 16.0)
            | (torch.abs(cube_local[..., 1]) > 15.0)
            | (cube_local[..., 2] < -0.5)
            | (cube_local[..., 2] > 8.0)
        ).any(dim=-1)
        self._out_of_bounds[:] = root_out | cube_out
        terminated = (
            self._episode_succeeded
            | self._hopper_safety_violation
            | self._out_of_bounds
            | (~self._task_state_valid)
        )
        time_out = self.episode_length_buf >= self.max_episode_length
        return terminated, time_out

    @staticmethod
    def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def _hopper_heading_error(self) -> torch.Tensor:
        root_local = self.loader.data.root_pos_w.torch - self.scene.env_origins
        root_forward = quat_apply(
            self.loader.data.body_quat_w.torch[:, self.front_chassis_body_id],
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(
                self.num_envs, 1
            ),
        )
        heading = torch.atan2(root_forward[:, 1], root_forward[:, 0])
        target_x = torch.full_like(root_local[:, 0], self._hopper_center_xy[0])
        target_y = torch.full_like(root_local[:, 1], self._hopper_center_xy[1])
        desired_heading = torch.atan2(
            target_y - root_local[:, 1], target_x - root_local[:, 0]
        )
        return self._wrap_angle(desired_heading - heading)

    def state_feedback_expert_action(self) -> torch.Tensor:
        """Use V2 acquisition, then a bounded target-directed V turn and dump."""
        if bool((self._expert_phase < 8).any().item()):
            action = super().state_feedback_expert_action()
        else:
            action = self._expert_actions.clone()
            self._compute_task_state()
            self._compute_feed_state()
        self._compute_hopper_state()
        self._compute_hopper_clearance()

        current_step = self.episode_length_buf.long()
        phase_elapsed = current_step - self._expert_phase_start_step
        root_local = self.loader.data.root_pos_w.torch - self.scene.env_origins
        heading_error = self._hopper_heading_error()

        reverse_timeout_steps = round(
            self.cfg.expert_reverse_clear_timeout_s / self.step_dt
        )
        turn_timeout_steps = round(self.cfg.expert_turn_timeout_s / self.step_dt)
        approach_timeout_steps = round(
            self.cfg.expert_approach_timeout_s / self.step_dt
        )
        dump_timeout_steps = round(self.cfg.expert_dump_timeout_s / self.step_dt)

        leave_reverse = (self._expert_phase == 8) & (
            (root_local[:, 0] <= self.cfg.expert_reverse_clear_x)
            | (phase_elapsed >= reverse_timeout_steps)
        )
        self._advance_expert_phase(leave_reverse, 9, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        leave_turn = (self._expert_phase == 9) & (
            (torch.abs(heading_error) <= 0.38)
            | (phase_elapsed >= turn_timeout_steps)
        )
        self._advance_expert_phase(leave_turn, 10, current_step)

        payload_over_hopper = (
            self._in_hopper | (
                (self._cube_positions[..., 0] - self.scene.env_origins[:, None, 0]
                    >= self._hopper_interior_x_range[0])
                & (self._cube_positions[..., 0] - self.scene.env_origins[:, None, 0]
                    <= self._hopper_interior_x_range[1])
                & (self._cube_positions[..., 1] - self.scene.env_origins[:, None, 1]
                    >= self._hopper_interior_y_range[0])
                & (self._cube_positions[..., 1] - self.scene.env_origins[:, None, 1]
                    <= self._hopper_interior_y_range[1])
            )
        ) & self._contained
        phase_elapsed = current_step - self._expert_phase_start_step
        leave_approach = (self._expert_phase == 10) & (
            (payload_over_hopper.sum(dim=-1) >= self.cfg.minimum_delivered_cubes)
            | (phase_elapsed >= approach_timeout_steps)
        )
        self._advance_expert_phase(leave_approach, 11, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        payload_released = self._contained_count < self.cfg.minimum_delivered_cubes
        leave_dump = (self._expert_phase == 11) & (
            (
                (self._ever_entered_hopper.sum(dim=-1) >= self.cfg.minimum_delivered_cubes)
                & payload_released
            )
            | (phase_elapsed >= dump_timeout_steps)
        )
        self._advance_expert_phase(leave_dump, 12, current_step)

        if not bool((self._expert_phase >= 8).any().item()):
            return action

        wheel = torch.zeros(self.num_envs, device=self.device)
        steering = torch.zeros_like(wheel)
        boom = torch.full((self.num_envs,), 0.42, device=self.device)
        bucket = torch.full((self.num_envs,), -0.40, device=self.device)

        reverse = self._expert_phase == 8
        turn = self._expert_phase == 9
        approach = self._expert_phase == 10
        dump = self._expert_phase == 11
        delivery_settle = self._expert_phase == 12
        delivery_settle_elapsed = current_step - self._expert_phase_start_step
        retreat_after_dump = delivery_settle & (
            delivery_settle_elapsed
            < round(self.cfg.expert_retreat_after_dump_s / self.step_dt)
        )
        wheel = torch.where(reverse, torch.full_like(wheel, -0.85), wheel)
        wheel = torch.where(turn, torch.full_like(wheel, 1.00), wheel)
        wheel = torch.where(approach, torch.full_like(wheel, 0.75), wheel)
        wheel = torch.where(
            retreat_after_dump, torch.full_like(wheel, -0.32), wheel
        )
        steering_command = torch.clamp(1.15 * heading_error, -0.48, 0.48)
        steering = torch.where(reverse, torch.full_like(steering, 0.48), steering)
        steering = torch.where(turn | approach, steering_command, steering)

        current_steering = self.loader.data.joint_pos.torch[
            :, self.steering_joint_ids[0]
        ]
        steering = torch.where(dump | delivery_settle, current_steering, steering)
        boom = torch.where(
            dump | delivery_settle,
            torch.full_like(boom, self.cfg.expert_dump_boom_rad),
            boom,
        )
        bucket = torch.where(
            dump | delivery_settle,
            torch.full_like(bucket, self.cfg.expert_dump_bucket_rad),
            bucket,
        )

        desired = self._targets_to_actions(
            wheel, boom, bucket, steering=steering
        )
        delta_limits = torch.tensor(
            self.cfg.expert_action_delta_limits, device=self.device
        ) * self.cfg.expert_motion_scale
        action_delta = torch.clamp(
            desired - self._expert_actions, -delta_limits, delta_limits
        )
        self._expert_actions[:] = torch.clamp(
            self._expert_actions + action_delta, -1.0, 1.0
        )
        return self._expert_actions.clone()


__all__ = ["EXPERT_PHASE_NAMES", "WheelLoaderHopperEnv"]
