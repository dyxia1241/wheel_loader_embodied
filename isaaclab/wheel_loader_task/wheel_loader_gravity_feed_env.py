"""V2 gravity-fed scoop task with load checking and a bounded retry."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from .gravity_feed_layout import (
    CHANNEL_ABS_Y_MAX,
    FEED_ZONE_X_RANGE,
    PICKUP_ZONE_X_RANGE,
)
from .wheel_loader_mobile_scoop_env import WheelLoaderMobileScoopEnv

if TYPE_CHECKING:
    from .wheel_loader_gravity_feed_env_cfg import WheelLoaderGravityFeedEnvCfg


EXPERT_PHASE_NAMES = (
    "feed_settle",
    "approach",
    "curl",
    "load_check",
    "reverse_reset",
    "retry_approach",
    "retry_curl",
    "lift",
    "hold",
)


class WheelLoaderGravityFeedEnv(WheelLoaderMobileScoopEnv):
    """Acquire two gravity-fed cubes and lift them, retrying once if empty."""

    cfg: WheelLoaderGravityFeedEnvCfg

    def __init__(
        self,
        cfg: WheelLoaderGravityFeedEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, render_mode, **kwargs)
        cube_count = self.cubes.num_bodies
        self._pickup_zone = torch.zeros(
            (self.num_envs, cube_count), dtype=torch.bool, device=self.device
        )
        self._feed_zone = torch.zeros_like(self._pickup_zone)
        self._ever_reached_pickup = torch.zeros_like(self._pickup_zone)
        self._pickup_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._feed_count = torch.zeros_like(self._pickup_count)
        self._flowed_count = torch.zeros_like(self._pickup_count)
        self._spill_count = torch.zeros_like(self._pickup_count)
        self._jam_steps = torch.zeros_like(self._pickup_count)
        self._max_jam_steps = torch.zeros_like(self._pickup_count)
        self._expert_retry_count = torch.zeros_like(self._pickup_count)
        self._compute_feed_state()

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        # DirectRLEnv can call the virtual reset during the base constructor,
        # before the V2 metric buffers exist.
        if not hasattr(self, "_expert_retry_count"):
            return
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._pickup_zone[env_ids] = False
        self._feed_zone[env_ids] = False
        self._ever_reached_pickup[env_ids] = False
        self._pickup_count[env_ids] = 0
        self._feed_count[env_ids] = 0
        self._flowed_count[env_ids] = 0
        self._spill_count[env_ids] = 0
        self._jam_steps[env_ids] = 0
        self._max_jam_steps[env_ids] = 0
        self._expert_retry_count[env_ids] = 0

    def _compute_feed_state(self) -> None:
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        x_position = cube_local[..., 0]
        y_position = cube_local[..., 1]
        z_position = cube_local[..., 2]
        in_channel = torch.abs(y_position) <= CHANNEL_ABS_Y_MAX
        self._pickup_zone[:] = (
            in_channel
            & (x_position >= PICKUP_ZONE_X_RANGE[0])
            & (x_position <= PICKUP_ZONE_X_RANGE[1])
            & (z_position <= 0.85)
        )
        self._feed_zone[:] = (
            in_channel
            & (x_position > FEED_ZONE_X_RANGE[0])
            & (x_position <= FEED_ZONE_X_RANGE[1] + 0.20)
            & (z_position <= 1.45)
        )
        self._pickup_count[:] = self._pickup_zone.sum(dim=-1)
        self._feed_count[:] = self._feed_zone.sum(dim=-1)
        self._ever_reached_pickup |= self._pickup_zone
        self._flowed_count[:] = self._ever_reached_pickup.sum(dim=-1)
        spilled = (
            (torch.abs(y_position) > 1.55)
            | (x_position > FEED_ZONE_X_RANGE[1] + 0.50)
            | ((x_position < PICKUP_ZONE_X_RANGE[0] - 0.55) & (~self._contained))
        )
        self._spill_count[:] = spilled.sum(dim=-1)

        maximum_payload_speed = torch.linalg.vector_norm(
            self._cube_velocities, dim=-1
        ).max(dim=-1).values
        jam_candidate = (
            (self._feed_count > 0)
            & (self._pickup_count < self.cfg.minimum_pickup_ready_cubes)
            & (maximum_payload_speed < 0.04)
        )
        self._jam_steps[:] = torch.where(
            jam_candidate,
            self._jam_steps + 1,
            torch.zeros_like(self._jam_steps),
        )
        self._max_jam_steps[:] = torch.maximum(self._max_jam_steps, self._jam_steps)

    def _get_rewards(self) -> torch.Tensor:
        reward = super()._get_rewards()
        self._compute_feed_state()
        feed_ready = torch.clamp(
            self._pickup_count.float() / self.cfg.minimum_pickup_ready_cubes,
            0.0,
            1.0,
        )
        feed_shaping = (
            self.cfg.feed_ready_reward_scale * feed_ready
            + self.cfg.spill_penalty_scale * self._spill_count.float()
        ) * self.step_dt
        reward += feed_shaping
        self._episode_reward_sum += feed_shaping
        self.extras["task_metrics"].update(
            {
                "pickup_zone_count": self._pickup_count.clone(),
                "feed_zone_count": self._feed_count.clone(),
                "flowed_to_pickup_count": self._flowed_count.clone(),
                "spill_count": self._spill_count.clone(),
                "jam_steps": self._jam_steps.clone(),
                "max_jam_steps": self._max_jam_steps.clone(),
                "expert_retry_count": self._expert_retry_count.clone(),
            }
        )
        return reward

    def state_feedback_expert_action(self) -> torch.Tensor:
        """Return the privileged V2 expert with load check and one retry."""
        self._compute_task_state()
        self._compute_feed_state()
        current_step = self.episode_length_buf.long()
        phase_elapsed = current_step - self._expert_phase_start_step
        root_x = self.loader.data.root_pos_w.torch[:, 0] - self.scene.env_origins[:, 0]
        boom_pos = self.loader.data.joint_pos.torch[:, self.boom_joint_ids[0]]
        bucket_pos = self.loader.data.joint_pos.torch[:, self.bucket_joint_ids[0]]

        settle_steps = round(self.cfg.expert_settle_s / self.step_dt)
        feed_timeout_steps = round(self.cfg.expert_feed_timeout_s / self.step_dt)
        approach_timeout_steps = round(self.cfg.expert_approach_timeout_s / self.step_dt)
        curl_timeout_steps = round(self.cfg.expert_curl_timeout_s / self.step_dt)
        check_steps = round(self.cfg.expert_load_check_s / self.step_dt)
        reverse_timeout_steps = round(self.cfg.expert_reverse_timeout_s / self.step_dt)
        retry_approach_timeout_steps = round(
            self.cfg.expert_retry_approach_timeout_s / self.step_dt
        )
        retry_curl_timeout_steps = round(
            self.cfg.expert_retry_curl_timeout_s / self.step_dt
        )
        pile_offset_x = float(self.cfg.pile_xy_offset[0])
        approach_x = self.cfg.expert_approach_x + pile_offset_x
        reverse_x = self.cfg.expert_reverse_x + pile_offset_x
        retry_approach_x = self.cfg.expert_retry_approach_x + pile_offset_x

        feed_ready = self._pickup_count >= self.cfg.minimum_pickup_ready_cubes
        leave_settle = (self._expert_phase == 0) & (
            ((phase_elapsed >= settle_steps) & feed_ready)
            | (phase_elapsed >= feed_timeout_steps)
        )
        self._advance_expert_phase(leave_settle, 1, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        leave_approach = (self._expert_phase == 1) & (
            (root_x >= approach_x)
            | (phase_elapsed >= approach_timeout_steps)
        )
        self._advance_expert_phase(leave_approach, 2, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        captured = self._contained_count >= self.cfg.minimum_success_cubes
        closed = bucket_pos <= self.cfg.expert_bucket_closed_rad
        curl_loaded = (self._expert_phase == 2) & captured & closed
        curl_timed_out = (self._expert_phase == 2) & (
            phase_elapsed >= curl_timeout_steps
        )
        self._advance_expert_phase(curl_loaded, 7, current_step)
        self._advance_expert_phase(curl_timed_out & (~curl_loaded), 3, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        checked_loaded = (self._expert_phase == 3) & captured
        retry_requested = (
            (self._expert_phase == 3)
            & (~captured)
            & (phase_elapsed >= check_steps)
            & (self._expert_retry_count < self.cfg.expert_retry_limit)
        )
        retry_exhausted = (
            (self._expert_phase == 3)
            & (~captured)
            & (phase_elapsed >= check_steps)
            & (~retry_requested)
        )
        self._expert_retry_count[retry_requested] += 1
        self._advance_expert_phase(checked_loaded, 7, current_step)
        self._advance_expert_phase(retry_requested, 4, current_step)
        self._advance_expert_phase(retry_exhausted, 7, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        leave_reverse = (self._expert_phase == 4) & (
            (root_x <= reverse_x)
            | (phase_elapsed >= reverse_timeout_steps)
        )
        self._advance_expert_phase(leave_reverse, 5, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        leave_retry_approach = (self._expert_phase == 5) & (
            (root_x >= retry_approach_x)
            | (phase_elapsed >= retry_approach_timeout_steps)
        )
        self._advance_expert_phase(leave_retry_approach, 6, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        retry_loaded = (self._expert_phase == 6) & captured & closed
        retry_timed_out = (self._expert_phase == 6) & (
            phase_elapsed >= retry_curl_timeout_steps
        )
        self._advance_expert_phase(retry_loaded | retry_timed_out, 7, current_step)

        lifted = self._lifted_contained_count >= self.cfg.minimum_success_cubes
        leave_lift = (self._expert_phase == 7) & lifted & (
            boom_pos >= self.cfg.expert_boom_lifted_rad
        )
        self._advance_expert_phase(leave_lift, 8, current_step)

        wheel = torch.zeros(self.num_envs, device=self.device)
        boom = torch.full((self.num_envs,), -0.17, device=self.device)
        bucket = torch.full((self.num_envs,), 0.58, device=self.device)
        first_approach = self._expert_phase == 1
        first_curl = self._expert_phase == 2
        load_check = self._expert_phase == 3
        reverse = self._expert_phase == 4
        retry_approach = self._expert_phase == 5
        retry_curl = self._expert_phase == 6
        lift_or_hold = self._expert_phase >= 7

        wheel = torch.where(first_approach, 1.0, wheel)
        wheel = torch.where(first_curl, 0.42, wheel)
        wheel = torch.where(reverse, -0.50, wheel)
        wheel = torch.where(retry_approach, 0.92, wheel)
        wheel = torch.where(retry_curl, 0.38, wheel)
        wheel = torch.where(self._expert_phase == 7, 0.08, wheel)
        bucket = torch.where(first_curl | load_check | retry_curl | lift_or_hold, -0.40, bucket)
        boom = torch.where(lift_or_hold, 0.42, boom)

        desired = self._targets_to_actions(wheel, boom, bucket)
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


__all__ = ["EXPERT_PHASE_NAMES", "WheelLoaderGravityFeedEnv"]
