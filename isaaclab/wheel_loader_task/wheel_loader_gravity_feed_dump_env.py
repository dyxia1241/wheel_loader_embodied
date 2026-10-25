"""Minimal V3 task: gravity-fed scoop followed by straight-line unloading."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from .dump_zone_layout import (
    DUMP_ZONE_ABS_Y_MAX,
    DUMP_ZONE_MAX_Z,
    DUMP_ZONE_X_RANGE,
)
from .gravity_feed_layout import (
    FEED_ZONE_X_RANGE,
    PICKUP_ZONE_X_RANGE,
)
from .wheel_loader_gravity_feed_env import WheelLoaderGravityFeedEnv

if TYPE_CHECKING:
    from .wheel_loader_gravity_feed_dump_env_cfg import (
        WheelLoaderGravityFeedDumpEnvCfg,
    )


EXPERT_PHASE_NAMES = (
    "feed_settle",
    "approach",
    "curl",
    "load_check",
    "reverse_reset",
    "retry_approach",
    "retry_curl",
    "lift",
    "reverse_to_dump",
    "dump",
    "delivery_settle",
)


class WheelLoaderGravityFeedDumpEnv(WheelLoaderGravityFeedEnv):
    """Deliver scooped cubes to a fixed ground-level receiving zone."""

    cfg: WheelLoaderGravityFeedDumpEnvCfg

    def __init__(
        self,
        cfg: WheelLoaderGravityFeedDumpEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        if cfg.scene.num_envs != 1:
            raise ValueError("The resource-safe V3 unload task currently supports one environment.")
        super().__init__(cfg, render_mode, **kwargs)
        cube_count = self.cubes.num_bodies
        self._in_dump_zone = torch.zeros(
            (self.num_envs, cube_count), dtype=torch.bool, device=self.device
        )
        self._delivered = torch.zeros_like(self._in_dump_zone)
        self._ever_entered_dump_zone = torch.zeros_like(self._in_dump_zone)
        self._delivered_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._max_delivered_count = torch.zeros_like(self._delivered_count)
        self._delivery_hold_count = torch.zeros_like(self._delivered_count)
        self._delivery_hold_steps_required = max(
            1, round(self.cfg.delivery_hold_s / self.step_dt)
        )
        self._compute_delivery_state()

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        if not hasattr(self, "_delivered_count"):
            return
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._in_dump_zone[env_ids] = False
        self._delivered[env_ids] = False
        self._ever_entered_dump_zone[env_ids] = False
        self._delivered_count[env_ids] = 0
        self._max_delivered_count[env_ids] = 0
        self._delivery_hold_count[env_ids] = 0

    def _compute_delivery_state(self) -> None:
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        cube_speed = torch.linalg.vector_norm(self._cube_velocities, dim=-1)
        self._in_dump_zone[:] = (
            (cube_local[..., 0] >= DUMP_ZONE_X_RANGE[0])
            & (cube_local[..., 0] <= DUMP_ZONE_X_RANGE[1])
            & (torch.abs(cube_local[..., 1]) <= DUMP_ZONE_ABS_Y_MAX)
            & (cube_local[..., 2] >= 0.0)
            & (cube_local[..., 2] <= DUMP_ZONE_MAX_Z)
        )
        self._ever_entered_dump_zone |= self._in_dump_zone
        self._delivered[:] = (
            self._in_dump_zone
            & (~self._contained)
            & (cube_speed <= self.cfg.delivered_speed_max)
        )
        self._delivered_count[:] = self._delivered.sum(dim=-1)
        self._max_delivered_count[:] = torch.maximum(
            self._max_delivered_count, self._delivered_count
        )

    def _compute_feed_state(self) -> None:
        """Preserve V2 feed metrics while not labelling valid unloading as spill."""
        super()._compute_feed_state()
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        x_position = cube_local[..., 0]
        y_position = cube_local[..., 1]
        destination_column = (
            (x_position >= DUMP_ZONE_X_RANGE[0])
            & (x_position <= DUMP_ZONE_X_RANGE[1])
            & (torch.abs(y_position) <= DUMP_ZONE_ABS_Y_MAX)
        )
        spilled = (
            (torch.abs(y_position) > 1.55)
            | (x_position > FEED_ZONE_X_RANGE[1] + 0.50)
            | ((x_position < PICKUP_ZONE_X_RANGE[0] - 0.55) & (~self._contained))
        ) & (~destination_column)
        self._spill_count[:] = spilled.sum(dim=-1)

    def _get_rewards(self) -> torch.Tensor:
        reward = super()._get_rewards()
        self._compute_delivery_state()
        delivery_progress = torch.clamp(
            self._delivered_count.float() / self.cfg.minimum_delivered_cubes,
            0.0,
            1.0,
        )
        delivery_reward = self.cfg.delivery_reward_scale * delivery_progress * self.step_dt
        reward += delivery_reward
        self._episode_reward_sum += delivery_reward
        self.extras["task_metrics"].update(
            {
                "in_dump_zone_count": self._in_dump_zone.sum(dim=-1),
                "delivered_count": self._delivered_count.clone(),
                "max_delivered_count": self._max_delivered_count.clone(),
                "ever_entered_dump_zone_count": self._ever_entered_dump_zone.sum(dim=-1),
                "delivery_hold_steps": self._delivery_hold_count.clone(),
            }
        )
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Do not inherit V2's lift-only termination: V3 succeeds only after
        # payloads are stationary inside the explicit destination zone.
        self._compute_task_state()
        self._compute_feed_state()
        self._compute_delivery_state()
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
            (root_local[:, 0] < -3.0)
            | (root_local[:, 0] > 12.0)
            | (torch.abs(root_local[:, 1]) > 4.0)
            | (root_local[:, 2] < -0.5)
            | (root_local[:, 2] > 5.0)
        )
        cube_out = (
            (torch.abs(cube_local[..., 0]) > 14.0)
            | (torch.abs(cube_local[..., 1]) > 8.0)
            | (cube_local[..., 2] < -0.5)
            | (cube_local[..., 2] > 8.0)
        ).any(dim=-1)
        self._out_of_bounds[:] = root_out | cube_out
        terminated = (
            self._episode_succeeded | self._out_of_bounds | (~self._task_state_valid)
        )
        time_out = self.episode_length_buf >= self.max_episode_length
        return terminated, time_out

    def state_feedback_expert_action(self) -> torch.Tensor:
        """Extend the validated V2 expert with reverse, dump, and settle phases."""
        if bool((self._expert_phase < 8).any().item()):
            action = super().state_feedback_expert_action()
        else:
            # Once unloading starts, do not run V2's lift/hold smoothing first:
            # it would pull the commands back toward a closed stationary bucket.
            action = self._expert_actions.clone()
        self._compute_delivery_state()
        current_step = self.episode_length_buf.long()
        phase_elapsed = current_step - self._expert_phase_start_step
        root_x = self.loader.data.root_pos_w.torch[:, 0] - self.scene.env_origins[:, 0]

        reverse_timeout_steps = round(
            self.cfg.expert_dump_reverse_timeout_s / self.step_dt
        )
        dump_timeout_steps = round(self.cfg.expert_dump_timeout_s / self.step_dt)
        leave_reverse = (self._expert_phase == 8) & (
            (root_x <= self.cfg.expert_dump_root_x)
            | (phase_elapsed >= reverse_timeout_steps)
        )
        self._advance_expert_phase(leave_reverse, 9, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        payload_released = self._contained_count == 0
        leave_dump = (self._expert_phase == 9) & (
            (
                (self._ever_entered_dump_zone.sum(dim=-1) >= self.cfg.minimum_delivered_cubes)
                & payload_released
            )
            | (phase_elapsed >= dump_timeout_steps)
        )
        self._advance_expert_phase(leave_dump, 10, current_step)

        if not bool((self._expert_phase >= 8).any().item()):
            return action

        wheel = torch.zeros(self.num_envs, device=self.device)
        boom = torch.full(
            (self.num_envs,), self.cfg.expert_dump_boom_rad, device=self.device
        )
        bucket = torch.full(
            (self.num_envs,), self.cfg.expert_dump_bucket_rad, device=self.device
        )
        reverse = self._expert_phase == 8
        dump = self._expert_phase == 9
        bucket = torch.where(
            reverse,
            torch.full_like(bucket, -0.40),
            bucket,
        )
        wheel = torch.where(reverse, torch.full_like(wheel, -0.85), wheel)
        # A slow continued reverse while tipping gives the tightly packed row
        # of cubes a small forward inertial component relative to the bucket.
        wheel = torch.where(dump, torch.full_like(wheel, -0.20), wheel)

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


__all__ = ["EXPERT_PHASE_NAMES", "WheelLoaderGravityFeedDumpEnv"]
