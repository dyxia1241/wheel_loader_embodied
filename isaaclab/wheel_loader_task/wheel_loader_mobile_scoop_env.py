"""Direct-workflow implementation of the mobile wheel-loader scoop task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from .wheel_loader_mobile_scoop_env_cfg import WheelLoaderMobileScoopEnvCfg


class WheelLoaderMobileScoopEnv(DirectRLEnv):
    """Acquire cubes from a ground pile with base motion, then curl and lift."""

    cfg: WheelLoaderMobileScoopEnvCfg

    def __init__(
        self,
        cfg: WheelLoaderMobileScoopEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, render_mode, **kwargs)

        self.loader = self.scene["loader"]
        self.cubes = self.scene["payload_cubes"]
        self.wheel_joint_ids, _ = self.loader.find_joints([self.cfg.wheel_joint_pattern])
        self.steering_joint_ids, _ = self.loader.find_joints([self.cfg.steering_joint_name])
        self.boom_joint_ids, _ = self.loader.find_joints([self.cfg.boom_joint_name])
        self.bucket_joint_ids, _ = self.loader.find_joints([self.cfg.bucket_joint_name])
        self.bucket_body_id = self.loader.find_bodies([self.cfg.bucket_body_name])[0][0]
        self.position_joint_ids = (
            self.steering_joint_ids + self.boom_joint_ids + self.bucket_joint_ids
        )
        if len(self.wheel_joint_ids) != 4 or len(self.position_joint_ids) != 3:
            raise ValueError(
                "Mobile scoop task requires four wheel joints plus steering, boom, and bucket."
            )

        self.wheel_targets = torch.zeros(
            (self.num_envs, len(self.wheel_joint_ids)), device=self.device
        )
        self.position_targets = self.loader.data.default_joint_pos.torch[
            :, self.position_joint_ids
        ].clone()
        self.previous_actions = torch.zeros_like(self.actions)

        cube_count = self.cubes.num_bodies
        payload_levels = tuple(int(value) for value in self.cfg.payload_levels)
        if cube_count != len(payload_levels):
            raise ValueError("Payload level metadata does not match the rigid-object collection.")
        if not payload_levels or min(payload_levels) < 0:
            raise ValueError("Payload levels must be non-negative integers.")
        if max(payload_levels) >= len(self.cfg.pile_layer_xy_offsets):
            raise ValueError("Payload levels exceed the configured layer offsets.")
        self._cube_level_ids = torch.tensor(
            payload_levels, dtype=torch.long, device=self.device
        )
        self._cube_positions = torch.zeros((self.num_envs, cube_count, 3), device=self.device)
        self._cube_velocities = torch.zeros_like(self._cube_positions)
        self._cube_bucket_local = torch.zeros_like(self._cube_positions)
        self._contained = torch.zeros(
            (self.num_envs, cube_count), dtype=torch.bool, device=self.device
        )
        self._lifted = torch.zeros_like(self._contained)
        self._contained_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._lifted_contained_count = torch.zeros_like(self._contained_count)
        self._max_contained_count = torch.zeros_like(self._contained_count)
        self._max_lifted_contained_count = torch.zeros_like(self._contained_count)
        self._peak_cube_height = torch.zeros(self.num_envs, device=self.device)
        self._episode_succeeded = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._success_hold_count = torch.zeros_like(self._contained_count)
        self._episode_reward_sum = torch.zeros(self.num_envs, device=self.device)
        self._task_state_valid = torch.ones(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._out_of_bounds = torch.zeros_like(self._task_state_valid)
        self._hold_steps_required = max(1, round(self.cfg.success_hold_s / self.step_dt))

        self._expert_phase = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._expert_phase_start_step = torch.zeros_like(self._expert_phase)
        self._expert_actions = self._targets_to_actions(
            torch.zeros(self.num_envs, device=self.device),
            torch.full((self.num_envs,), -0.17, device=self.device),
            torch.full((self.num_envs,), 0.58, device=self.device),
        )
        self._compute_task_state()

    @staticmethod
    def _normalize_target(
        target: torch.Tensor, target_range: tuple[float, float]
    ) -> torch.Tensor:
        lower, upper = target_range
        return 2.0 * (target - lower) / (upper - lower) - 1.0

    def _targets_to_actions(
        self,
        wheel: torch.Tensor,
        boom: torch.Tensor,
        bucket: torch.Tensor,
    ) -> torch.Tensor:
        return torch.stack(
            (
                self._normalize_target(wheel, self.cfg.wheel_target_range),
                self._normalize_target(boom, self.cfg.boom_target_range),
                self._normalize_target(bucket, self.cfg.bucket_target_range),
            ),
            dim=-1,
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.previous_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -1.0, 1.0)

        wheel_min, wheel_max = self.cfg.wheel_target_range
        boom_min, boom_max = self.cfg.boom_target_range
        bucket_min, bucket_max = self.cfg.bucket_target_range
        wheel_target = wheel_min + 0.5 * (self.actions[:, 0] + 1.0) * (
            wheel_max - wheel_min
        )
        boom_target = boom_min + 0.5 * (self.actions[:, 1] + 1.0) * (
            boom_max - boom_min
        )
        bucket_target = bucket_min + 0.5 * (self.actions[:, 2] + 1.0) * (
            bucket_max - bucket_min
        )
        self.wheel_targets[:] = wheel_target.unsqueeze(-1)
        self.position_targets[:, 0] = 0.0
        self.position_targets[:, 1] = boom_target
        self.position_targets[:, 2] = bucket_target

    def _apply_action(self) -> None:
        self.loader.set_joint_velocity_target_index(
            target=self.wheel_targets, joint_ids=self.wheel_joint_ids
        )
        self.loader.set_joint_position_target_index(
            target=self.position_targets, joint_ids=self.position_joint_ids
        )

    def _get_state_observation(self) -> torch.Tensor:
        """Build the stable 155-D state vector shared by state and vision tasks."""
        self._compute_task_state()
        root_pos_local = self.loader.data.root_pos_w.torch - self.scene.env_origins
        root_quat = self.loader.data.root_quat_w.torch
        root_forward = quat_apply(
            root_quat,
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(self.num_envs, 1),
        )
        joint_pos = self.loader.data.joint_pos.torch[:, self.position_joint_ids]
        joint_vel = self.loader.data.joint_vel.torch[:, self.position_joint_ids]
        joint_min = torch.tensor(
            (
                -0.611,
                self.cfg.boom_target_range[0],
                self.cfg.bucket_target_range[0],
            ),
            device=self.device,
        )
        joint_max = torch.tensor(
            (
                0.611,
                self.cfg.boom_target_range[1],
                self.cfg.bucket_target_range[1],
            ),
            device=self.device,
        )
        joint_pos_normalized = 2.0 * (joint_pos - joint_min) / (joint_max - joint_min) - 1.0

        bucket_pos = self.loader.data.body_pos_w.torch[:, self.bucket_body_id]
        bucket_quat = self.loader.data.body_quat_w.torch[:, self.bucket_body_id]
        bucket_forward = quat_apply(
            bucket_quat,
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(self.num_envs, 1),
        )
        bucket_up = quat_apply(
            bucket_quat,
            torch.tensor((0.0, 0.0, 1.0), device=self.device).repeat(self.num_envs, 1),
        )
        bucket_pos_local = (bucket_pos - self.scene.env_origins) / 10.0
        episode_progress = (
            self.episode_length_buf.float() / self.max_episode_length
        ).unsqueeze(-1)

        observation = torch.cat(
            (
                root_pos_local / 10.0,
                self.loader.data.root_lin_vel_w.torch / 5.0,
                self.loader.data.root_ang_vel_w.torch / 3.0,
                root_forward,
                self.loader.data.joint_vel.torch[:, self.wheel_joint_ids] / 12.0,
                joint_pos_normalized,
                joint_vel / torch.tensor((1.0, 0.3, 0.4), device=self.device),
                self.actions,
                bucket_pos_local,
                bucket_forward,
                bucket_up,
                self._cube_bucket_local.reshape(self.num_envs, -1) / 4.0,
                self._cube_velocities.reshape(self.num_envs, -1) / 5.0,
                episode_progress,
            ),
            dim=-1,
        )
        if observation.shape[-1] != self.cfg.state_observation_dim:
            raise RuntimeError(
                f"State observation size mismatch: expected {self.cfg.state_observation_dim}, "
                f"got {observation.shape[-1]}."
            )
        return observation

    def _get_observations(self) -> dict[str, torch.Tensor]:
        return {"policy": self._get_state_observation()}

    def _get_rewards(self) -> torch.Tensor:
        root_local = self.loader.data.root_pos_w.torch - self.scene.env_origins
        approach = torch.clamp((root_local[:, 0] + 0.35) / 1.75, 0.0, 1.0)
        containment = torch.clamp(
            self._contained_count.float() / self.cfg.minimum_success_cubes, 0.0, 1.0
        )
        lift = torch.clamp(
            self._lifted_contained_count.float() / self.cfg.minimum_success_cubes,
            0.0,
            1.0,
        )
        action_rate = torch.sum(torch.square(self.actions - self.previous_actions), dim=-1)
        lateral_drift = torch.abs(root_local[:, 1])
        reward = (
            self.cfg.approach_reward_scale * approach
            + self.cfg.containment_reward_scale * containment
            + self.cfg.lift_reward_scale * lift
            + self.cfg.action_rate_penalty_scale * action_rate
            + self.cfg.lateral_drift_penalty_scale * lateral_drift
        ) * self.step_dt
        reward += self.cfg.success_reward * self._episode_succeeded.float()
        reward += self.cfg.invalid_state_penalty * (~self._task_state_valid).float()
        self._episode_reward_sum += reward

        self.extras["task_metrics"] = {
            "success": self._episode_succeeded.clone(),
            "state_valid": self._task_state_valid.clone(),
            "out_of_bounds": self._out_of_bounds.clone(),
            "contained_count": self._contained_count.clone(),
            "lifted_contained_count": self._lifted_contained_count.clone(),
            "max_contained_count": self._max_contained_count.clone(),
            "max_lifted_contained_count": self._max_lifted_contained_count.clone(),
            "peak_cube_height": self._peak_cube_height.clone(),
            "root_position_local": root_local.clone(),
            "cube_positions": self._cube_positions.clone(),
            "cube_bucket_local": self._cube_bucket_local.clone(),
            "expert_phase": self._expert_phase.clone(),
        }
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_task_state()
        candidate_success = (
            self._lifted_contained_count >= self.cfg.minimum_success_cubes
        )
        self._success_hold_count = torch.where(
            candidate_success,
            self._success_hold_count + 1,
            torch.zeros_like(self._success_hold_count),
        )
        self._episode_succeeded |= self._success_hold_count >= self._hold_steps_required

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

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        log = self.extras.setdefault("log", {})
        log["Metrics/success_rate"] = (
            self._episode_succeeded[env_ids].float().mean().item()
        )
        log["Metrics/max_lifted_contained_count"] = (
            self._max_lifted_contained_count[env_ids].float().mean().item()
        )
        log["Episode/return"] = self._episode_reward_sum[env_ids].mean().item()
        super()._reset_idx(env_ids)

        root_pose = self.loader.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self.scene.env_origins[env_ids]
        root_velocity = self.loader.data.default_root_vel.torch[env_ids].clone()
        joint_pos = self.loader.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = self.loader.data.default_joint_vel.torch[env_ids].clone()
        joint_pos[:, self.boom_joint_ids[0]] += self.cfg.initial_boom_offset_rad
        joint_pos[:, self.bucket_joint_ids[0]] += self.cfg.initial_bucket_offset_rad
        joint_pos[:, self.boom_joint_ids[0]].clamp_(*self.cfg.boom_target_range)
        joint_pos[:, self.bucket_joint_ids[0]].clamp_(*self.cfg.bucket_target_range)
        self.loader.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.loader.write_root_velocity_to_sim_index(
            root_velocity=root_velocity, env_ids=env_ids
        )
        self.loader.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.loader.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        cube_poses = self.cubes.data.default_body_pose.torch[env_ids].clone()
        cube_poses[..., :3] += self.scene.env_origins[env_ids].unsqueeze(1)
        xy_jitter = 2.0 * torch.rand((len(env_ids), 2), device=self.device) - 1.0
        xy_jitter *= torch.tensor(self.cfg.pile_xy_jitter, device=self.device)
        cube_poses[..., :2] += xy_jitter.unsqueeze(1)
        pile_offset = torch.tensor(self.cfg.pile_xy_offset, device=self.device)
        layer_offsets = torch.tensor(self.cfg.pile_layer_xy_offsets, device=self.device)
        cube_poses[..., :2] += pile_offset.view(1, 1, 2)
        cube_poses[..., :2] += layer_offsets[self._cube_level_ids].unsqueeze(0)
        cube_velocities = self.cubes.data.default_body_vel.torch[env_ids].clone()
        self.cubes.write_body_pose_to_sim_index(
            body_poses=cube_poses, env_ids=env_ids
        )
        self.cubes.write_body_com_velocity_to_sim_index(
            body_velocities=cube_velocities, env_ids=env_ids
        )

        self.wheel_targets[env_ids] = 0.0
        self.position_targets[env_ids] = joint_pos[:, self.position_joint_ids]
        self.actions[env_ids] = 0.0
        self.previous_actions[env_ids] = 0.0
        self._episode_succeeded[env_ids] = False
        self._success_hold_count[env_ids] = 0
        self._max_contained_count[env_ids] = 0
        self._max_lifted_contained_count[env_ids] = 0
        self._peak_cube_height[env_ids] = 0.0
        self._episode_reward_sum[env_ids] = 0.0
        self._task_state_valid[env_ids] = True
        self._out_of_bounds[env_ids] = False
        self._expert_phase[env_ids] = 0
        self._expert_phase_start_step[env_ids] = 0
        self._expert_actions[env_ids] = self._targets_to_actions(
            torch.zeros(len(env_ids), device=self.device),
            torch.full((len(env_ids),), -0.17, device=self.device),
            torch.full((len(env_ids),), 0.58, device=self.device),
        )

    def _compute_task_state(self) -> None:
        bucket_pos = self.loader.data.body_pos_w.torch[:, self.bucket_body_id]
        bucket_quat = self.loader.data.body_quat_w.torch[:, self.bucket_body_id]
        self._cube_positions[:] = self.cubes.data.body_pos_w.torch
        self._cube_velocities[:] = self.cubes.data.body_lin_vel_w.torch
        cube_count = self._cube_positions.shape[1]
        delta = self._cube_positions - bucket_pos.unsqueeze(1)
        self._cube_bucket_local[:] = quat_apply_inverse(
            bucket_quat.unsqueeze(1).expand(-1, cube_count, -1).reshape(-1, 4),
            delta.reshape(-1, 3),
        ).reshape(self.num_envs, cube_count, 3)

        x = self._cube_bucket_local[..., 0]
        y = self._cube_bucket_local[..., 1]
        z = self._cube_bucket_local[..., 2]
        self._contained[:] = (
            (x >= self.cfg.bucket_local_x_range[0])
            & (x <= self.cfg.bucket_local_x_range[1])
            & (torch.abs(y) <= self.cfg.bucket_local_abs_y_max)
            & (z >= self.cfg.bucket_local_z_range[0])
            & (z <= self.cfg.bucket_local_z_range[1])
        )
        self._lifted[:] = self._cube_positions[..., 2] >= self.cfg.success_height
        self._contained_count[:] = self._contained.sum(dim=-1)
        self._lifted_contained_count[:] = (self._contained & self._lifted).sum(dim=-1)
        self._max_contained_count[:] = torch.maximum(
            self._max_contained_count, self._contained_count
        )
        self._max_lifted_contained_count[:] = torch.maximum(
            self._max_lifted_contained_count, self._lifted_contained_count
        )
        self._peak_cube_height[:] = torch.maximum(
            self._peak_cube_height, self._cube_positions[..., 2].max(dim=-1).values
        )

        tensors = (
            self.loader.data.root_pose_w.torch,
            self.loader.data.joint_pos.torch,
            self._cube_positions,
            self._cube_velocities,
            self._cube_bucket_local,
        )
        self._task_state_valid[:] = torch.stack(
            [
                torch.isfinite(tensor.reshape(self.num_envs, -1)).all(dim=-1)
                for tensor in tensors
            ]
        ).all(dim=0)

    def state_feedback_expert_action(self) -> torch.Tensor:
        """Return the bounded state-machine baseline used for validation and collection."""
        self._compute_task_state()
        current_step = self.episode_length_buf.long()
        phase_elapsed = current_step - self._expert_phase_start_step
        root_x = self.loader.data.root_pos_w.torch[:, 0] - self.scene.env_origins[:, 0]
        boom_pos = self.loader.data.joint_pos.torch[:, self.boom_joint_ids[0]]
        bucket_pos = self.loader.data.joint_pos.torch[:, self.bucket_joint_ids[0]]

        settle_steps = round(self.cfg.expert_settle_s / self.step_dt)
        approach_timeout_steps = round(self.cfg.expert_approach_timeout_s / self.step_dt)
        curl_timeout_steps = round(self.cfg.expert_curl_timeout_s / self.step_dt)

        leave_settle = (self._expert_phase == 0) & (phase_elapsed >= settle_steps)
        self._advance_expert_phase(leave_settle, 1, current_step)
        phase_elapsed = current_step - self._expert_phase_start_step
        approach_x = self.cfg.expert_approach_x + self.cfg.pile_xy_offset[0]
        leave_approach = (self._expert_phase == 1) & (
            (root_x >= approach_x)
            | (phase_elapsed >= approach_timeout_steps)
        )
        self._advance_expert_phase(leave_approach, 2, current_step)
        phase_elapsed = current_step - self._expert_phase_start_step
        captured = self._contained_count >= self.cfg.minimum_success_cubes
        leave_curl = (self._expert_phase == 2) & (
            (
                captured
                & (bucket_pos <= self.cfg.expert_bucket_closed_rad)
            )
            | (phase_elapsed >= curl_timeout_steps)
        )
        self._advance_expert_phase(leave_curl, 3, current_step)
        lifted = self._lifted_contained_count >= self.cfg.minimum_success_cubes
        leave_lift = (self._expert_phase == 3) & (
            lifted & (boom_pos >= self.cfg.expert_boom_lifted_rad)
        )
        self._advance_expert_phase(leave_lift, 4, current_step)

        wheel = torch.zeros(self.num_envs, device=self.device)
        boom = torch.full((self.num_envs,), -0.17, device=self.device)
        bucket = torch.full((self.num_envs,), 0.58, device=self.device)
        approach = self._expert_phase == 1
        curl = self._expert_phase == 2
        lift_phase = self._expert_phase >= 3
        motion_scale = self.cfg.expert_motion_scale
        # Randomize how quickly the expert changes commands while preserving
        # the contact-safe steady wheel speeds of the validated controller.
        wheel = torch.where(approach, 1.0, wheel)
        wheel = torch.where(curl, 0.40, wheel)
        wheel = torch.where(self._expert_phase == 3, 0.10, wheel)
        bucket = torch.where(curl | lift_phase, -0.40, bucket)
        boom = torch.where(lift_phase, 0.42, boom)
        desired = self._targets_to_actions(wheel, boom, bucket)
        delta_limits = torch.tensor(
            self.cfg.expert_action_delta_limits, device=self.device
        ) * motion_scale
        action_delta = torch.clamp(
            desired - self._expert_actions, -delta_limits, delta_limits
        )
        self._expert_actions[:] = torch.clamp(
            self._expert_actions + action_delta, -1.0, 1.0
        )
        return self._expert_actions.clone()

    def _advance_expert_phase(
        self, mask: torch.Tensor, phase: int, current_step: torch.Tensor
    ) -> None:
        self._expert_phase[mask] = phase
        self._expert_phase_start_step[mask] = current_step[mask]

    def scripted_expert_action(self) -> torch.Tensor:
        """Compatibility alias for dataset collectors that expect this method name."""
        return self.state_feedback_expert_action()
