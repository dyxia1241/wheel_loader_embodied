"""Direct-workflow implementation of the fixed wheel-loader scoop task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from .wheel_loader_scoop_env_cfg import WheelLoaderScoopEnvCfg


class WheelLoaderScoopEnv(DirectRLEnv):
    """Scoop two rigid objects, lift both above a threshold, and retain them in the bucket."""

    cfg: WheelLoaderScoopEnvCfg

    def __init__(self, cfg: WheelLoaderScoopEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.loader = self.scene["loader"]
        self.block = self.scene["block"]
        self.sphere = self.scene["sphere"]
        self.boom_joint_ids, _ = self.loader.find_joints([self.cfg.boom_joint_name])
        self.bucket_joint_ids, _ = self.loader.find_joints([self.cfg.bucket_joint_name])
        self.bucket_body_id = self.loader.find_bodies(self.cfg.bucket_body_name)[0][0]

        self.controlled_joint_ids = self.boom_joint_ids + self.bucket_joint_ids
        if len(self.controlled_joint_ids) != self.cfg.action_space:
            raise ValueError(
                f"Expected {self.cfg.action_space} controlled joints, found {len(self.controlled_joint_ids)}."
            )

        self.joint_targets = self.loader.data.default_joint_pos.torch.clone()
        self.previous_actions = torch.zeros_like(self.actions)
        self._episode_succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._success_hold_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._peak_mean_height = torch.zeros(self.num_envs, device=self.device)
        self._episode_reward_sum = torch.zeros(self.num_envs, device=self.device)
        self._task_state_valid = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._out_of_bounds = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._object_positions = torch.zeros((self.num_envs, 2, 3), device=self.device)
        self._object_velocities = torch.zeros((self.num_envs, 2, 3), device=self.device)
        self._object_bucket_local = torch.zeros((self.num_envs, 2, 3), device=self.device)
        self._contained = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self._lifted = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)

        self._hold_steps_required = max(1, round(self.cfg.success_hold_s / self.step_dt))
        self._compute_task_state()

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.previous_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -1.0, 1.0)

        boom_min, boom_max = self.cfg.boom_target_range
        bucket_min, bucket_max = self.cfg.bucket_target_range
        boom_target = boom_min + 0.5 * (self.actions[:, 0] + 1.0) * (boom_max - boom_min)
        bucket_target = bucket_min + 0.5 * (self.actions[:, 1] + 1.0) * (bucket_max - bucket_min)
        self.joint_targets[:, self.boom_joint_ids[0]] = boom_target
        self.joint_targets[:, self.bucket_joint_ids[0]] = bucket_target

    def _apply_action(self) -> None:
        self.loader.set_joint_position_target_index(
            target=self.joint_targets[:, self.controlled_joint_ids],
            joint_ids=self.controlled_joint_ids,
        )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        self._compute_task_state()

        joint_pos = self.loader.data.joint_pos.torch[:, self.controlled_joint_ids]
        joint_vel = self.loader.data.joint_vel.torch[:, self.controlled_joint_ids]
        boom_min, boom_max = self.cfg.boom_target_range
        bucket_min, bucket_max = self.cfg.bucket_target_range
        joint_min = torch.tensor((boom_min, bucket_min), device=self.device)
        joint_max = torch.tensor((boom_max, bucket_max), device=self.device)
        joint_pos_normalized = 2.0 * (joint_pos - joint_min) / (joint_max - joint_min) - 1.0

        bucket_pos = self.loader.data.body_pos_w.torch[:, self.bucket_body_id]
        bucket_quat = self.loader.data.body_quat_w.torch[:, self.bucket_body_id]
        bucket_forward = quat_apply(
            bucket_quat,
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat((self.num_envs, 1)),
        )
        bucket_up = quat_apply(
            bucket_quat,
            torch.tensor((0.0, 0.0, 1.0), device=self.device).repeat((self.num_envs, 1)),
        )
        bucket_pos_local = (bucket_pos - self.scene.env_origins) / 8.0
        object_vel_scaled = self._object_velocities / 5.0
        episode_progress = (self.episode_length_buf.float() / self.max_episode_length).unsqueeze(-1)

        observation = torch.cat(
            (
                joint_pos_normalized,
                joint_vel / torch.tensor((0.3, 0.4), device=self.device),
                self.actions,
                bucket_pos_local,
                bucket_forward,
                bucket_up,
                self._object_bucket_local.reshape(self.num_envs, -1) / 2.0,
                object_vel_scaled.reshape(self.num_envs, -1),
                episode_progress,
            ),
            dim=-1,
        )
        if observation.shape[-1] != self.cfg.observation_space:
            raise RuntimeError(
                f"Observation size mismatch: expected {self.cfg.observation_space}, got {observation.shape[-1]}."
            )
        return {"policy": observation}

    def _get_rewards(self) -> torch.Tensor:
        distance = torch.linalg.norm(
            self._object_bucket_local
            - torch.tensor((0.80, 0.0, -0.10), device=self.device).view(1, 1, 3),
            dim=-1,
        )
        proximity = torch.exp(-1.5 * distance).mean(dim=-1)
        containment = self._contained.float().mean(dim=-1)
        object_height = self._object_positions[..., 2]
        lift_progress = torch.clamp((object_height - 0.15) / (self.cfg.success_height - 0.15), 0.0, 1.0)
        lift = (lift_progress * self._contained.float()).mean(dim=-1)
        action_rate = torch.sum(torch.square(self.actions - self.previous_actions), dim=-1)
        joint_velocity = torch.sum(
            torch.square(self.loader.data.joint_vel.torch[:, self.controlled_joint_ids]), dim=-1
        )

        reward = (
            self.cfg.proximity_reward_scale * proximity
            + self.cfg.containment_reward_scale * containment
            + self.cfg.lift_reward_scale * lift
            + self.cfg.action_rate_penalty_scale * action_rate
            + self.cfg.joint_velocity_penalty_scale * joint_velocity
        ) * self.step_dt
        reward += self.cfg.success_reward * self._episode_succeeded.float()
        reward += self.cfg.invalid_state_penalty * (~self._task_state_valid).float()
        self._episode_reward_sum += reward

        self.extras["task_metrics"] = {
            "success": self._episode_succeeded.clone(),
            "state_valid": self._task_state_valid.clone(),
            "out_of_bounds": self._out_of_bounds.clone(),
            "contained_fraction": containment.clone(),
            "mean_object_height": object_height.mean(dim=-1).clone(),
            "peak_mean_object_height": self._peak_mean_height.clone(),
            "hold_steps": self._success_hold_count.clone(),
            "object_positions": self._object_positions.clone(),
            "object_bucket_local": self._object_bucket_local.clone(),
        }
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_task_state()

        candidate_success = torch.all(self._contained & self._lifted, dim=-1)
        self._success_hold_count = torch.where(
            candidate_success,
            self._success_hold_count + 1,
            torch.zeros_like(self._success_hold_count),
        )
        self._episode_succeeded |= self._success_hold_count >= self._hold_steps_required

        object_local = self._object_positions - self.scene.env_origins.unsqueeze(1)
        self._out_of_bounds[:] = (
            (torch.abs(object_local[..., 0]) > 9.0)
            | (torch.abs(object_local[..., 1]) > 4.0)
            | (object_local[..., 2] < -0.5)
            | (object_local[..., 2] > 7.0)
        ).any(dim=-1)
        non_finite = ~self._task_state_valid
        terminated = self._episode_succeeded | self._out_of_bounds | non_finite
        time_out = self.episode_length_buf >= self.max_episode_length
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        log = self.extras.setdefault("log", {})
        log["Metrics/success_rate"] = self._episode_succeeded[env_ids].float().mean().item()
        log["Metrics/peak_mean_object_height"] = self._peak_mean_height[env_ids].mean().item()
        log["Episode/return"] = self._episode_reward_sum[env_ids].mean().item()

        super()._reset_idx(env_ids)

        root_pose = self.loader.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self.scene.env_origins[env_ids]
        root_velocity = self.loader.data.default_root_vel.torch[env_ids].clone()
        joint_pos = self.loader.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = self.loader.data.default_joint_vel.torch[env_ids].clone()
        self.loader.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.loader.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
        self.loader.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.loader.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
        self.joint_targets[env_ids] = joint_pos

        for obj in (self.block, self.sphere):
            obj_pose = obj.data.default_root_pose.torch[env_ids].clone()
            obj_pose[:, :3] += self.scene.env_origins[env_ids]
            jitter = (
                2.0 * torch.rand((len(env_ids), 2), device=self.device) - 1.0
            ) * self.cfg.object_xy_jitter
            obj_pose[:, :2] += jitter
            obj_velocity = obj.data.default_root_vel.torch[env_ids].clone()
            obj.write_root_pose_to_sim_index(root_pose=obj_pose, env_ids=env_ids)
            obj.write_root_velocity_to_sim_index(root_velocity=obj_velocity, env_ids=env_ids)

        self.actions[env_ids] = 0.0
        self.previous_actions[env_ids] = 0.0
        self._episode_succeeded[env_ids] = False
        self._success_hold_count[env_ids] = 0
        self._peak_mean_height[env_ids] = 0.0
        self._episode_reward_sum[env_ids] = 0.0
        self._task_state_valid[env_ids] = True
        self._out_of_bounds[env_ids] = False

    def _compute_task_state(self) -> None:
        bucket_pos = self.loader.data.body_pos_w.torch[:, self.bucket_body_id]
        bucket_quat = self.loader.data.body_quat_w.torch[:, self.bucket_body_id]
        self._object_positions[:, 0] = self.block.data.root_pos_w.torch
        self._object_positions[:, 1] = self.sphere.data.root_pos_w.torch
        self._object_velocities[:, 0] = self.block.data.root_lin_vel_w.torch
        self._object_velocities[:, 1] = self.sphere.data.root_lin_vel_w.torch

        bucket_pos_expanded = bucket_pos.unsqueeze(1).expand(-1, 2, -1).reshape(-1, 3)
        bucket_quat_expanded = bucket_quat.unsqueeze(1).expand(-1, 2, -1).reshape(-1, 4)
        object_delta = self._object_positions.reshape(-1, 3) - bucket_pos_expanded
        self._object_bucket_local[:] = quat_apply_inverse(bucket_quat_expanded, object_delta).reshape(
            self.num_envs, 2, 3
        )

        x = self._object_bucket_local[..., 0]
        y = self._object_bucket_local[..., 1]
        z = self._object_bucket_local[..., 2]
        self._contained[:] = (
            (x >= self.cfg.bucket_local_x_range[0])
            & (x <= self.cfg.bucket_local_x_range[1])
            & (torch.abs(y) <= self.cfg.bucket_local_abs_y_max)
            & (z >= self.cfg.bucket_local_z_range[0])
            & (z <= self.cfg.bucket_local_z_range[1])
        )
        self._lifted[:] = self._object_positions[..., 2] >= self.cfg.success_height
        mean_height = self._object_positions[..., 2].mean(dim=-1)
        self._peak_mean_height[:] = torch.maximum(self._peak_mean_height, mean_height)

        tensors = (
            self.loader.data.joint_pos.torch,
            self._object_positions,
            self._object_velocities,
            self._object_bucket_local,
        )
        self._task_state_valid[:] = torch.stack(
            [torch.isfinite(tensor.reshape(self.num_envs, -1)).all(dim=-1) for tensor in tensors]
        ).all(dim=0)

    def scripted_expert_action(self) -> torch.Tensor:
        """Return a deterministic scoop/curl/lift baseline action for each environment."""
        progress = self.episode_length_buf.float() / max(self.max_episode_length - 1, 1)
        keyframes = (
            (0.00, -0.15, 0.50),
            (0.24, -0.15, -0.72),
            (0.56, 0.58, -0.72),
            (1.00, 0.58, -0.72),
        )
        desired = torch.zeros((self.num_envs, 2), device=self.device)
        for (t0, b0, k0), (t1, b1, k1) in zip(keyframes, keyframes[1:]):
            active = (progress >= t0) & (progress <= t1)
            alpha = torch.clamp((progress - t0) / (t1 - t0), 0.0, 1.0)
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            desired[:, 0] = torch.where(active, b0 + alpha * (b1 - b0), desired[:, 0])
            desired[:, 1] = torch.where(active, k0 + alpha * (k1 - k0), desired[:, 1])

        boom_min, boom_max = self.cfg.boom_target_range
        bucket_min, bucket_max = self.cfg.bucket_target_range
        desired[:, 0] = 2.0 * (desired[:, 0] - boom_min) / (boom_max - boom_min) - 1.0
        desired[:, 1] = 2.0 * (desired[:, 1] - bucket_min) / (bucket_max - bucket_min) - 1.0
        return torch.clamp(desired, -1.0, 1.0)
