"""Standalone DirectRLEnv for V7 Wide-Yard 4-DoF Pile-Adaptive Scooping RL Teacher.

Features:
- Completely independent of frozen V6 two_scoop_v6 tasks
- One-pass GPU settled multi-mode pile bank covering all 6 wide-bay geometries
  (center_mound, left_eccentric, right_eccentric, tall_steep, flat_spread, twin_peak_residual)
- Full 4-DoF articulated control (wheel drive + differential, full +/-0.48 rad steer, boom, bucket)
- Particle-count-agnostic 275-D 2D heightmap + density privileged observation
- Monotonic high-water-mark 4-stage physical reward with zero center-line steering bias
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import gymnasium as gym
import torch

from isaaclab.envs import DirectRLEnv

from .wide_yard_v7_layout import (
    ALL_PILE_MODES,
    BAY_BACK_X_M,
    BAY_FRONT_X_M,
    BAY_INNER_HALF_WIDTH_M,
    HOPPER_CENTER_XY,
    PileMode,
    generate_pile_positions,
)
from .wide_yard_v7_smooth_control import V7_SMOOTH_HYDRAULIC_CFG
from .wide_yard_v7_obs import (
    V7_PRIVILEGED_OBS_DIM,
    build_v7_privileged_obs,
    compute_bay_wall_clearance_torch,
    compute_bucket_containment_torch,
    compute_pile_heightmap_torch,
    heightmap_cell_centers_torch,
    particle_masses_tensor,
    quat_rotate_inverse_torch,
    quat_up_z_torch,
)
from .wide_yard_v7_rl_env_cfg import WIDE_YARD_V7_RL_TASK_ID, WideYardV7RLEnvCfg


def _t(value: Any) -> torch.Tensor:
    """Convert Warp-wrapped or TorchBridge Isaac Lab 3.0 tensors safely to torch.Tensor."""
    return value.torch if hasattr(value, "torch") else value


def _shoemake_quats_xyzw(count: int, seed_offset: int, device: torch.device) -> torch.Tensor:
    """Deterministic uniform SO(3) rock orientations (N, 4) in Isaac Lab 3.0 (x, y, z, w)."""
    idx = torch.arange(count, dtype=torch.float32, device=device) + float(seed_offset)
    u1 = torch.remainder(idx * 0.61803398875 + 0.13, 1.0)
    u2 = torch.remainder(idx * 0.75487766625 + 0.37, 1.0) * (2.0 * math.pi)
    u3 = torch.remainder(idx * 0.56984029099 + 0.71, 1.0) * (2.0 * math.pi)
    s1 = torch.sqrt(torch.clamp(1.0 - u1, min=0.0))
    s2 = torch.sqrt(torch.clamp(u1, min=0.0))
    return torch.stack(
        (
            s1 * torch.sin(u2),
            s1 * torch.cos(u2),
            s2 * torch.sin(u3),
            s2 * torch.cos(u3),
        ),
        dim=-1,
    )


class WideYardV7ScoopRLEnv(DirectRLEnv):
    """4-DoF pile-adaptive wheel-loader scooping in the 8.40 m wide quarry bay."""

    cfg: WideYardV7RLEnvCfg

    def __init__(
        self,
        cfg: WideYardV7RLEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, render_mode, **kwargs)

        self.loader = self.scene["loader"]
        self.gravel = self.scene["gravel"]

        self.wheel_joint_ids, _ = self.loader.find_joints([self.cfg.wheel_joint_pattern])
        self.steering_joint_ids, _ = self.loader.find_joints([self.cfg.steering_joint_name])
        self.boom_joint_ids, _ = self.loader.find_joints([self.cfg.boom_joint_name])
        self.bucket_joint_ids, _ = self.loader.find_joints([self.cfg.bucket_joint_name])
        self.position_joint_ids = (
            self.steering_joint_ids + self.boom_joint_ids + self.bucket_joint_ids
        )
        if len(self.wheel_joint_ids) != 4 or len(self.position_joint_ids) != 3:
            raise ValueError(
                f"Expected 4 wheel joints and 3 position joints, got "
                f"{len(self.wheel_joint_ids)} and {len(self.position_joint_ids)}."
            )

        wheel_names = [self.loader.joint_names[i] for i in self.wheel_joint_ids]
        self._left_wheel_cols = tuple(i for i, n in enumerate(wheel_names) if "left" in n)
        self._right_wheel_cols = tuple(i for i, n in enumerate(wheel_names) if "right" in n)
        if len(self._left_wheel_cols) != 2 or len(self._right_wheel_cols) != 2:
            raise ValueError(f"Could not resolve left/right wheel columns from {wheel_names}.")

        self.bucket_body_id = self.loader.find_bodies([self.cfg.bucket_body_name])[0][0]
        front_ids = self.loader.find_bodies([self.cfg.front_body_name])[0]
        self.front_body_id = front_ids[0] if len(front_ids) > 0 else self.bucket_body_id

        self.num_rocks = int(self.gravel.num_bodies)
        if self.num_rocks != int(self.cfg.particle_count):
            raise ValueError(
                f"Scene rock count ({self.num_rocks}) != cfg.particle_count ({self.cfg.particle_count})."
            )

        self._particle_masses = particle_masses_tensor(self.num_rocks, self.device)
        self._env_mass_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self._env_min_success_mass_kg = torch.full(
            (self.num_envs,), float(self.cfg.min_success_mass_kg), dtype=torch.float32, device=self.device
        )
        self._prev_phys_cmd = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self._prev_phys_cmd[:, 2] = -0.10
        self._prev_phys_cmd[:, 3] = 0.45
        self._cell_centers_xy = heightmap_cell_centers_torch(self.device)
        self._mode_name_to_id = {name: i for i, name in enumerate(ALL_PILE_MODES)}
        self._hold_steps_required = max(1, round(self.cfg.success_hold_s / self.step_dt))

        # Action & actuator target buffers.
        self.actions = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        self.wheel_targets = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self.position_targets = _t(self.loader.data.default_joint_pos)[:, self.position_joint_ids].clone()

        # Per-env episode tracking buffers.
        self._env_mode_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._contained_mask = torch.zeros(
            (self.num_envs, self.num_rocks), dtype=torch.bool, device=self.device
        )
        self._contained_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._contained_mass_kg = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._prev_contained_mass_kg = torch.zeros_like(self._contained_mass_kg)
        self._max_contained_mass_kg = torch.zeros_like(self._contained_mass_kg)

        self._lip_pos_local = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self._height_norm = torch.zeros((self.num_envs, 120), dtype=torch.float32, device=self.device)
        self._density_norm = torch.zeros((self.num_envs, 120), dtype=torch.float32, device=self.device)
        self._summary_8d = torch.zeros((self.num_envs, 8), dtype=torch.float32, device=self.device)
        self._nearest_dense_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)

        self._dist_to_dense_m = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._min_dist_to_dense_m = torch.full((self.num_envs,), 15.0, dtype=torch.float32, device=self.device)
        self._max_curl_frac_loaded = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._max_lift_frac_loaded = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._peak_root_x_loaded = torch.full((self.num_envs,), -10.0, dtype=torch.float32, device=self.device)
        self._max_retract_m_loaded = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self._wall_clearance_m = torch.full((self.num_envs,), 5.0, dtype=torch.float32, device=self.device)
        self._in_bay_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._min_wall_clearance_ep = torch.full((self.num_envs,), 5.0, dtype=torch.float32, device=self.device)
        self._peak_abs_steer_ep = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._peak_abs_lip_y_in_bay_ep = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._cut_lip_y_at_fill = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self._hold_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._episode_succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._episode_unsafe = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._episode_reward_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # Rolling per-mode completion metrics for clean TensorBoard / stdout diagnostics.
        n_modes = len(ALL_PILE_MODES)
        self._mode_ema_success = torch.zeros(n_modes, dtype=torch.float32, device=self.device)
        self._mode_ema_mass = torch.zeros(n_modes, dtype=torch.float32, device=self.device)
        self._mode_ema_abs_steer = torch.zeros(n_modes, dtype=torch.float32, device=self.device)
        self._mode_ep_counts = torch.zeros(n_modes, dtype=torch.long, device=self.device)

        # Build the settled multi-mode pile bank once at startup (~0.3 s GPU settle!).
        self._pile_bank_poses: torch.Tensor
        self._pile_bank_mode_ids: torch.Tensor
        self._build_settled_pile_bank()
        if self.cfg.enable_physics_dr:
            self._apply_stratified_physics_dr()
        self._compute_task_state()

    def _apply_stratified_physics_dr(self) -> None:
        """Stratify parallel envs across light/slippery, nominal, and heavy/rough rock physics."""
        import numpy as np
        import warp as wp

        regimes = (
            (0.75, 0.50, 0.40),  # light & slippery
            (1.00, 0.82, 0.68),  # nominal quarry granite
            (1.30, 0.98, 0.84),  # heavy & rough
        )
        scales = [regimes[i % len(regimes)][0] for i in range(self.num_envs)]
        s_frics = [regimes[i % len(regimes)][1] for i in range(self.num_envs)]
        d_frics = [regimes[i % len(regimes)][2] for i in range(self.num_envs)]
        self._env_mass_scale[:] = torch.tensor(scales, dtype=torch.float32, device=self.device)

        # Scale PhysX masses (E, N) cleanly.
        cur_m = _t(self.gravel.data.body_mass).clone()
        new_m = cur_m * self._env_mass_scale.view(self.num_envs, 1)
        self.gravel.set_masses_index(masses=new_m)

        # Scale PhysX inertias & material friction via root_view (shape: (E * N, ...)).
        rv = getattr(self.gravel, "root_view", None)
        if rv is not None and hasattr(rv, "get_inertias") and hasattr(rv, "set_inertias"):
            raw_i = rv.get_inertias()
            i_np = np.asarray(raw_i.numpy() if hasattr(raw_i, "numpy") else raw_i, dtype=np.float32).copy()
            # RigidObjectCollection view order is (num_bodies, num_envs) flattened -> body_idx * E + env_idx
            # Check exact view mapping using env_body_ids_to_view_ids if available.
            if hasattr(self.gravel, "_env_body_ids_to_view_ids"):
                all_e = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
                all_b = torch.arange(self.num_rocks, dtype=torch.long, device=self.device)
                for e_i, sc in enumerate(scales):
                    vids = self.gravel._env_body_ids_to_view_ids(all_e[e_i : e_i + 1], all_b, device="cpu")
                    v_np = np.asarray(vids.numpy() if hasattr(vids, "numpy") else vids, dtype=np.int64).reshape(-1)
                    i_np[v_np] *= float(sc)
                idx_wp = wp.array(np.arange(i_np.shape[0], dtype=np.int32), device="cpu")
                rv.set_inertias(wp.array(np.ascontiguousarray(i_np), device="cpu"), indices=idx_wp)

        if rv is not None and hasattr(rv, "get_material_properties") and hasattr(rv, "set_material_properties"):
            raw_mat = rv.get_material_properties()
            mat_np = np.asarray(raw_mat.numpy() if hasattr(raw_mat, "numpy") else raw_mat, dtype=np.float32).copy()
            if hasattr(self.gravel, "_env_body_ids_to_view_ids"):
                all_e = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
                all_b = torch.arange(self.num_rocks, dtype=torch.long, device=self.device)
                for e_i in range(self.num_envs):
                    vids = self.gravel._env_body_ids_to_view_ids(all_e[e_i : e_i + 1], all_b, device="cpu")
                    v_np = np.asarray(vids.numpy() if hasattr(vids, "numpy") else vids, dtype=np.int64).reshape(-1)
                    mat_np[v_np, ..., 0] = float(s_frics[e_i])
                    mat_np[v_np, ..., 1] = float(d_frics[e_i])
                idx_wp = wp.array(np.arange(mat_np.shape[0], dtype=np.int32), device="cpu")
                rv.set_material_properties(wp.array(np.ascontiguousarray(mat_np), device="cpu"), idx_wp)
        print(
            f"[V7 W4 RL] Enabled stratified physics DR across {self.num_envs} envs: "
            f"light(0.75x,mu=0.50/0.40) / nominal(1.00x) / heavy(1.30x,mu=0.98/0.84)",
            flush=True,
        )

    def _build_settled_pile_bank(self) -> None:
        """Settle all configured pile modes in parallel on GPU once and cache poses."""
        target_modes: tuple[PileMode, ...]
        if self.cfg.fixed_pile_mode is not None:
            target_modes = (self.cfg.fixed_pile_mode,)  # type: ignore[assignment]
        else:
            target_modes = tuple(self.cfg.pile_modes)

        total_slots = max(self.num_envs, len(target_modes))
        num_batches = math.ceil(total_slots / self.num_envs)
        bank_poses_list: list[torch.Tensor] = []
        bank_mode_ids_list: list[int] = []

        all_env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        zero_rock_vel = torch.zeros(
            (self.num_envs, self.num_rocks, 6), dtype=torch.float32, device=self.device
        )
        # Park loader cleanly away from the bay while piles settle.
        park_root_pose = _t(self.loader.data.default_root_pose).clone()
        park_root_pose[:, 0] = -4.20 + self.scene.env_origins[:, 0]
        park_root_pose[:, 1] = 0.0 + self.scene.env_origins[:, 1]
        park_root_pose[:, 2] = self.cfg.loader_spawn_z + self.scene.env_origins[:, 2]
        park_root_pose[:, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        zero_root_vel = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        park_joint_pos = _t(self.loader.data.default_joint_pos).clone()
        park_joint_pos[:, self.steering_joint_ids[0]] = 0.0
        park_joint_pos[:, self.boom_joint_ids[0]] = 0.05
        park_joint_pos[:, self.bucket_joint_ids[0]] = 0.45
        zero_joint_vel = torch.zeros_like(park_joint_pos)

        slot_cursor = 0
        with torch.inference_mode():
            for batch_idx in range(num_batches):
                batch_modes: list[PileMode] = []
                batch_poses = torch.zeros(
                    (self.num_envs, self.num_rocks, 7), dtype=torch.float32, device=self.device
                )
                for env_i in range(self.num_envs):
                    mode = target_modes[(slot_cursor + env_i) % len(target_modes)]
                    batch_modes.append(mode)
                    pile_seed = int(self.cfg.seed) * 1009 + (slot_cursor + env_i) * 37
                    pts = generate_pile_positions(
                        self.num_rocks,
                        mode=mode,
                        seed=pile_seed,
                    )
                    pos_t = torch.tensor(pts, dtype=torch.float32, device=self.device)
                    quat_t = _shoemake_quats_xyzw(
                        self.num_rocks,
                        seed_offset=(slot_cursor + env_i) * 13,
                        device=self.device,
                    )
                    batch_poses[env_i, :, :3] = pos_t + self.scene.env_origins[env_i].unsqueeze(0)
                    batch_poses[env_i, :, 3:] = quat_t

                self.loader.write_root_pose_to_sim_index(root_pose=park_root_pose, env_ids=all_env_ids)
                self.loader.write_root_velocity_to_sim_index(root_velocity=zero_root_vel, env_ids=all_env_ids)
                self.loader.write_joint_position_to_sim_index(position=park_joint_pos, env_ids=all_env_ids)
                self.loader.write_joint_velocity_to_sim_index(velocity=zero_joint_vel, env_ids=all_env_ids)
                self.gravel.write_body_pose_to_sim_index(body_poses=batch_poses, env_ids=all_env_ids)
                self.gravel.write_body_com_velocity_to_sim_index(
                    body_velocities=zero_rock_vel, env_ids=all_env_ids
                )

                zero_wheels = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
                park_pos_targets = park_joint_pos[:, self.position_joint_ids].clone()
                self.loader.set_joint_velocity_target_index(
                    target=zero_wheels, joint_ids=self.wheel_joint_ids
                )
                self.loader.set_joint_position_target_index(
                    target=park_pos_targets, joint_ids=self.position_joint_ids
                )

                substeps = int(self.cfg.bank_settle_policy_steps) * int(self.cfg.decimation)
                dt = float(self.cfg.sim.dt)
                for _ in range(substeps):
                    self.scene.write_data_to_sim()
                    self.sim.step(render=False)
                    self.scene.update(dt=dt)

                settled_world = _t(self.gravel.data.body_pose_w).clone()  # (E, N, 7)
                settled_local = settled_world.clone()
                settled_local[..., :3] -= self.scene.env_origins.unsqueeze(1)
                # Guard against rare outlier rock outside bay.
                settled_local[..., 2].clamp_(min=0.04, max=2.80)

                take = min(self.num_envs, total_slots - slot_cursor)
                for env_i in range(take):
                    bank_poses_list.append(settled_local[env_i])
                    bank_mode_ids_list.append(self._mode_name_to_id[batch_modes[env_i]])
                slot_cursor += take

        self._pile_bank_poses = torch.stack(bank_poses_list, dim=0).contiguous()  # (K, N, 7)
        self._pile_bank_mode_ids = torch.tensor(
            bank_mode_ids_list, dtype=torch.long, device=self.device
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.previous_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -1.0, 1.0)

        w_min, w_max = self.cfg.wheel_target_range
        s_min, s_max = self.cfg.steering_target_range
        bm_min, bm_max = self.cfg.boom_target_range
        bk_min, bk_max = self.cfg.bucket_target_range

        wheel_cmd = w_min + 0.5 * (self.actions[:, 0] + 1.0) * (w_max - w_min)
        steer_cmd = s_min + 0.5 * (self.actions[:, 1] + 1.0) * (s_max - s_min)
        boom_cmd = bm_min + 0.5 * (self.actions[:, 2] + 1.0) * (bm_max - bm_min)
        bucket_cmd = bk_min + 0.5 * (self.actions[:, 3] + 1.0) * (bk_max - bk_min)

        if self.cfg.enable_smooth_hydraulics:
            hc = V7_SMOOTH_HYDRAULIC_CFG
            boom_pos = _t(self.loader.data.joint_pos)[:, self.boom_joint_ids[0]]
            if hc.enable_zbar_spill_guard:
                min_bk = torch.clamp(boom_pos - float(hc.max_backward_world_pitch_rad), min=float(hc.min_scoop_bucket_rad))
                bucket_cmd = torch.maximum(bucket_cmd, min_bk)

            prev = self._prev_phys_cmd
            wheel_cmd = torch.clamp(
                prev[:, 0] + torch.clamp(wheel_cmd - prev[:, 0], -hc.max_wheel_delta_rad_s, hc.max_wheel_delta_rad_s),
                w_min,
                w_max,
            )
            steer_cmd = torch.clamp(
                prev[:, 1] + torch.clamp(steer_cmd - prev[:, 1], -hc.max_steer_delta_rad, hc.max_steer_delta_rad),
                s_min,
                s_max,
            )
            boom_cmd = torch.clamp(
                prev[:, 2] + torch.clamp(boom_cmd - prev[:, 2], -hc.max_boom_down_delta_rad, hc.max_boom_up_delta_rad),
                bm_min,
                bm_max,
            )
            bucket_cmd = torch.clamp(
                prev[:, 3] + torch.clamp(bucket_cmd - prev[:, 3], -hc.max_bucket_curl_delta_rad, hc.max_bucket_open_delta_rad),
                bk_min,
                bk_max,
            )
            if hc.enable_zbar_spill_guard:
                min_bk = torch.clamp(boom_pos - float(hc.max_backward_world_pitch_rad), min=float(hc.min_scoop_bucket_rad))
                bucket_cmd = torch.where(
                    bucket_cmd < min_bk,
                    torch.minimum(min_bk, bucket_cmd + float(hc.max_bucket_open_delta_rad)),
                    bucket_cmd,
                )
            self._prev_phys_cmd[:, 0] = wheel_cmd
            self._prev_phys_cmd[:, 1] = steer_cmd
            self._prev_phys_cmd[:, 2] = boom_cmd
            self._prev_phys_cmd[:, 3] = bucket_cmd
            # Store filtered normalized action so prev_actions matches smooth execution!
            self.actions[:, 0] = torch.clamp(2.0 * (wheel_cmd - w_min) / (w_max - w_min) - 1.0, -1.0, 1.0)
            self.actions[:, 1] = torch.clamp(2.0 * (steer_cmd - s_min) / (s_max - s_min) - 1.0, -1.0, 1.0)
            self.actions[:, 2] = torch.clamp(2.0 * (boom_cmd - bm_min) / (bm_max - bm_min) - 1.0, -1.0, 1.0)
            self.actions[:, 3] = torch.clamp(2.0 * (bucket_cmd - bk_min) / (bk_max - bk_min) - 1.0, -1.0, 1.0)

        self.position_targets[:, 0] = steer_cmd
        self.position_targets[:, 1] = boom_cmd
        self.position_targets[:, 2] = bucket_cmd

        # Differential wheel drive matching the articulated steering angle (+steer turns left/+Y).
        s_limit = max(abs(s_min), abs(s_max), 1e-6)
        turn = torch.clamp(steer_cmd / s_limit, -1.0, 1.0)
        gain = float(self.cfg.wheel_differential_gain)
        self.wheel_targets[:] = wheel_cmd.unsqueeze(-1)
        self.wheel_targets[:, self._left_wheel_cols] *= (1.0 - gain * turn).unsqueeze(-1)
        self.wheel_targets[:, self._right_wheel_cols] *= (1.0 + gain * turn).unsqueeze(-1)
        self.wheel_targets.clamp_(min=w_min, max=w_max)

    def _apply_action(self) -> None:
        self.loader.set_joint_velocity_target_index(
            target=self.wheel_targets, joint_ids=self.wheel_joint_ids
        )
        self.loader.set_joint_position_target_index(
            target=self.position_targets, joint_ids=self.position_joint_ids
        )

    def _compute_task_state(self) -> None:
        """Compute bucket fill, GPU 2D heightmap, nearest-dense-cell cue, and wall clearance."""
        env_origins = self.scene.env_origins
        rock_pos_local = _t(self.gravel.data.body_pos_w) - env_origins.unsqueeze(1)
        bucket_pos_local = _t(self.loader.data.body_pos_w)[:, self.bucket_body_id] - env_origins
        bucket_quat_wxyz = _t(self.loader.data.body_quat_w)[:, self.bucket_body_id]

        self._prev_contained_mass_kg[:] = self._contained_mass_kg
        contained, count, mass_kg, lip_pos = compute_bucket_containment_torch(
            rock_pos_local=rock_pos_local,
            bucket_pos_local=bucket_pos_local,
            bucket_quat_wxyz=bucket_quat_wxyz,
            particle_masses=self._particle_masses,
        )
        self._contained_mask[:] = contained
        self._contained_count[:] = count
        if self.cfg.enable_physics_dr:
            mass_kg = mass_kg * self._env_mass_scale
        self._contained_mass_kg[:] = mass_kg
        self._lip_pos_local[:] = lip_pos

        h_norm, d_norm, summary_8d, nearest_xy = compute_pile_heightmap_torch(
            rock_pos_local=rock_pos_local,
            particle_masses=self._particle_masses,
            lip_pos_local=lip_pos,
            exclude_mask=contained,
            cell_centers_xy=self._cell_centers_xy,
        )
        self._height_norm[:] = h_norm
        self._density_norm[:] = d_norm
        self._summary_8d[:] = summary_8d
        self._nearest_dense_xy[:] = nearest_xy

        self._dist_to_dense_m[:] = torch.linalg.norm(
            nearest_xy - lip_pos[:, :2], dim=-1
        )
        wall_clr, in_bay = compute_bay_wall_clearance_torch(
            bucket_pos_local=bucket_pos_local,
            bucket_quat_wxyz=bucket_quat_wxyz,
        )
        self._wall_clearance_m[:] = wall_clr
        self._in_bay_mask[:] = in_bay
        self._min_wall_clearance_ep[:] = torch.minimum(self._min_wall_clearance_ep, wall_clr)

        steer_pos = _t(self.loader.data.joint_pos)[:, self.steering_joint_ids[0]]
        self._peak_abs_steer_ep[:] = torch.maximum(self._peak_abs_steer_ep, steer_pos.abs())
        lip_y_in_bay = torch.where(in_bay, lip_pos[:, 1].abs(), torch.zeros_like(lip_pos[:, 1]))
        self._peak_abs_lip_y_in_bay_ep[:] = torch.maximum(
            self._peak_abs_lip_y_in_bay_ep, lip_y_in_bay
        )
        improved_fill = mass_kg > self._max_contained_mass_kg
        self._cut_lip_y_at_fill = torch.where(
            improved_fill, lip_pos[:, 1], self._cut_lip_y_at_fill
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_task_state()

        root_pos_local = _t(self.loader.data.root_pos_w) - self.scene.env_origins
        root_quat_wxyz = _t(self.loader.data.root_quat_w)
        joint_pos = _t(self.loader.data.joint_pos)
        boom_pos = joint_pos[:, self.boom_joint_ids[0]]
        bucket_pos = joint_pos[:, self.bucket_joint_ids[0]]

        # Pre-locked V7 W2 clean scoop-and-lift hold gate (with residual-pile mass target when enabled).
        hold_ready = (
            (self._contained_mass_kg >= self._env_min_success_mass_kg)
            & (boom_pos >= self.cfg.success_min_boom_rad)
            & (bucket_pos <= self.cfg.success_max_bucket_rad)
            & (root_pos_local[:, 0] <= self.cfg.success_max_root_x)
            & (self._wall_clearance_m > self.cfg.wall_hard_clearance_m)
        )
        self._hold_steps = torch.where(
            hold_ready,
            self._hold_steps + 1,
            torch.zeros_like(self._hold_steps),
        )
        self._episode_succeeded |= self._hold_steps >= self._hold_steps_required

        # Safety / numerical validity checks.
        upright_z = quat_up_z_torch(root_quat_wxyz)
        flipped = upright_z < self.cfg.min_upright_z
        x_lo, x_hi = self.cfg.yard_x_bounds
        oob = (
            (root_pos_local[:, 0] < x_lo)
            | (root_pos_local[:, 0] > x_hi)
            | (root_pos_local[:, 1].abs() > self.cfg.yard_abs_y_max)
            | (root_pos_local[:, 2] < -0.5)
            | (root_pos_local[:, 2] > 4.5)
        )
        non_finite = (
            (~torch.isfinite(root_pos_local).all(dim=-1))
            | (~torch.isfinite(self._contained_mass_kg))
        )
        self._episode_unsafe[:] = flipped | oob | non_finite

        terminated = self._episode_succeeded | self._episode_unsafe
        time_out = self.episode_length_buf >= self.max_episode_length
        return terminated, time_out

    def _get_rewards(self) -> torch.Tensor:
        root_pos_local = _t(self.loader.data.root_pos_w) - self.scene.env_origins
        joint_pos = _t(self.loader.data.joint_pos)
        boom_pos = joint_pos[:, self.boom_joint_ids[0]]
        bucket_pos = joint_pos[:, self.bucket_joint_ids[0]]

        # Stage 1: High-water-mark approach toward nearest dense pile cell (zero center-line bias!).
        not_yet_loaded = self._max_contained_mass_kg < self._env_min_success_mass_kg
        new_min_dist = torch.minimum(self._min_dist_to_dense_m, self._dist_to_dense_m)
        dist_gain = torch.clamp(self._min_dist_to_dense_m - new_min_dist, min=0.0, max=0.50)
        self._min_dist_to_dense_m = torch.where(not_yet_loaded, new_min_dist, self._min_dist_to_dense_m)
        rew_approach = torch.where(
            not_yet_loaded,
            self.cfg.rew_approach_progress * dist_gain,
            torch.zeros_like(dist_gain),
        )

        # Gentle floor-skimming blade posture bonus while approaching the pile toe.
        blade_ready = (
            (self._contained_mass_kg < 180.0)
            & (self._lip_pos_local[:, 0] >= 3.0)
            & (boom_pos <= -0.02)
            & (bucket_pos >= 0.25)
        )
        rew_blade = self.cfg.rew_blade_ready_bonus * blade_ready.to(torch.float32)

        # Stage 2: High-water-mark mass fill reward up to target_fill_mass_kg (780 kg).
        capped_mass = torch.clamp(self._contained_mass_kg, max=self.cfg.target_fill_mass_kg)
        new_hwm_mass = torch.maximum(self._max_contained_mass_kg, capped_mass)
        delta_hwm_kg = torch.clamp(new_hwm_mass - self._max_contained_mass_kg, min=0.0)
        self._max_contained_mass_kg[:] = new_hwm_mass
        rew_fill = self.cfg.rew_fill_hwm_per_100kg * (delta_hwm_kg / 100.0)

        # Stage 3: Strict physical sequence: FILL -> SEAL CURL (<= -0.45 rad) -> LIFT & REVERSE.
        loaded_now = self._contained_mass_kg >= self._env_min_success_mass_kg
        curl_frac = torch.clamp((0.62 - bucket_pos) / (0.62 - (-0.78)), 0.0, 1.0)
        new_curl_hwm = torch.where(
            loaded_now,
            torch.maximum(self._max_curl_frac_loaded, curl_frac),
            self._max_curl_frac_loaded,
        )
        rew_curl = self.cfg.rew_curl_progress * (new_curl_hwm - self._max_curl_frac_loaded)
        self._max_curl_frac_loaded[:] = new_curl_hwm

        # Physically lock rocks inside the bucket BEFORE lifting or reversing at speed:
        # unlocking retract while bucket_pos > -0.45 dumps the whole load out the front lip!
        sealed_load = loaded_now & (bucket_pos <= -0.45)
        lift_frac = torch.clamp((boom_pos - (-0.17)) / (0.34 - (-0.17)), 0.0, 1.0)
        new_lift_hwm = torch.where(
            sealed_load,
            torch.maximum(self._max_lift_frac_loaded, lift_frac),
            self._max_lift_frac_loaded,
        )
        rew_lift = self.cfg.rew_lift_progress * (new_lift_hwm - self._max_lift_frac_loaded)
        self._max_lift_frac_loaded[:] = new_lift_hwm

        self._peak_root_x_loaded = torch.where(
            sealed_load,
            torch.maximum(self._peak_root_x_loaded, root_pos_local[:, 0]),
            self._peak_root_x_loaded,
        )
        retract_m = torch.clamp(self._peak_root_x_loaded - root_pos_local[:, 0], 0.0, 4.5)
        retract_frac = torch.clamp((4.80 - root_pos_local[:, 0]) / (4.80 - 2.60), 0.0, 1.0)
        new_retract_hwm = torch.where(
            sealed_load,
            torch.maximum(self._max_retract_m_loaded, retract_m),
            self._max_retract_m_loaded,
        )
        rew_retract = self.cfg.rew_retract_progress * (new_retract_hwm - self._max_retract_m_loaded)
        self._max_retract_m_loaded[:] = new_retract_hwm

        # Step shaping: before sealed -> curl only; once sealed -> curl + lift + retract!
        post_fill_progress = torch.where(
            sealed_load,
            0.30 * curl_frac + 0.35 * lift_frac + 0.35 * retract_frac,
            0.40 * curl_frac,
        )
        rew_carry = self.cfg.rew_post_fill_pose_step * torch.where(
            loaded_now, post_fill_progress, torch.zeros_like(post_fill_progress)
        )

        # Two-phase post-fill operator discipline (mirrors V6's proven sequence):
        # Phase A (ready_to_curl, bucket not yet sealed <= -0.45): curl hard, pause wheels (no
        #   forward ramming AND no premature high-speed reverse that dumps rocks out an open lip).
        # Phase B (sealed_load): keep bucket curled, lift boom >= 0.26, and back out to root_x <= 3.0.
        ready_to_exit = (self._contained_mass_kg >= 460.0) | (
            loaded_now & (self._lip_pos_local[:, 0] >= 5.25)
        )
        flat_bkt = torch.where(
            bucket_pos > (self.cfg.success_max_bucket_rad - 0.04),
            torch.clamp(self.actions[:, 3] + 0.45, min=0.0),
            torch.zeros_like(self.actions[:, 3]),
        )
        premature_drive = torch.where(
            ~sealed_load,
            torch.clamp(self.actions[:, 0].abs() - 0.15, min=0.0),
            torch.zeros_like(self.actions[:, 0]),
        )
        ram_wheel = torch.where(
            sealed_load & (root_pos_local[:, 0] > (self.cfg.success_max_root_x - 0.25)),
            torch.clamp(self.actions[:, 0] + 0.20, min=0.0),
            torch.zeros_like(self.actions[:, 0]),
        )
        low_boom = torch.where(
            sealed_load & (boom_pos < (self.cfg.success_min_boom_rad + 0.06)),
            torch.clamp(-self.actions[:, 2] + 0.25, min=0.0),
            torch.zeros_like(self.actions[:, 2]),
        )
        rew_ram = torch.where(
            ready_to_exit | sealed_load,
            self.cfg.rew_post_fill_ram_penalty
            * (1.1 * flat_bkt + 0.7 * premature_drive + ram_wheel + 0.8 * low_boom),
            torch.zeros_like(flat_bkt),
        )
        rew_carry = rew_carry + rew_ram

        # Only penalize spilling useful retained load (<550 kg) once curled; shedding excess
        # overburden heaped above the rim (>550 kg) while curling out of a 1000 kg pile is normal.
        prev_useful = torch.clamp(self._prev_contained_mass_kg, max=550.0)
        curr_useful = torch.clamp(self._contained_mass_kg, max=550.0)
        spilled_kg = torch.clamp(prev_useful - curr_useful, min=0.0)
        rew_spill = torch.where(
            sealed_load,
            self.cfg.rew_spill_per_100kg * (spilled_kg / 100.0),
            torch.zeros_like(spilled_kg),
        )

        rew_hold = self.cfg.rew_hold_step_bonus * (self._hold_steps > 0).to(torch.float32)

        # Stage 4: Terminal clean scoop-and-lift success bonus (scales strongly with lifted mass!).
        rem_time_frac = torch.clamp(
            1.0 - self.episode_length_buf.to(torch.float32) / float(self.max_episode_length),
            0.0,
            1.0,
        )
        success_bonus = (
            self.cfg.rew_success_base
            + self.cfg.rew_success_per_100kg
            * (torch.clamp(self._contained_mass_kg, max=800.0) / 100.0)
            + self.cfg.rew_success_time_bonus * rem_time_frac
        )
        rew_success = torch.where(
            self._episode_succeeded, success_bonus, torch.zeros_like(success_bonus)
        )

        # Safety & smooth motion penalties (ZERO steering penalty!).
        wall_pen_depth = torch.clamp(
            self.cfg.wall_warn_clearance_m - self._wall_clearance_m, min=0.0, max=0.50
        )
        rew_wall = self.cfg.rew_wall_proximity_penalty * (wall_pen_depth / self.cfg.wall_warn_clearance_m)
        action_rate_sq = torch.sum(torch.square(self.actions - self.previous_actions), dim=-1)
        rew_smooth = self.cfg.rew_action_rate_penalty * action_rate_sq
        rew_step = torch.full_like(rew_fill, self.cfg.rew_step_cost)
        rew_unsafe = self.cfg.rew_unsafe_termination * self._episode_unsafe.to(torch.float32)

        reward = (
            rew_approach
            + rew_blade
            + rew_fill
            + rew_carry
            + rew_spill
            + rew_curl
            + rew_lift
            + rew_retract
            + rew_hold
            + rew_success
            + rew_wall
            + rew_smooth
            + rew_step
            + rew_unsafe
        )
        reward = torch.nan_to_num(reward, nan=-10.0, posinf=500.0, neginf=-100.0)
        self._episode_reward_sum += reward

        self.extras["v7_metrics"] = {
            "mode_id": self._env_mode_id.clone(),
            "contained_count": self._contained_count.clone(),
            "contained_mass_kg": self._contained_mass_kg.clone(),
            "max_contained_mass_kg": self._max_contained_mass_kg.clone(),
            "wall_clearance_m": self._wall_clearance_m.clone(),
            "min_wall_clearance_ep": self._min_wall_clearance_ep.clone(),
            "peak_abs_steer_ep": self._peak_abs_steer_ep.clone(),
            "peak_abs_lip_y_in_bay_ep": self._peak_abs_lip_y_in_bay_ep.clone(),
            "cut_lip_y_at_fill": self._cut_lip_y_at_fill.clone(),
            "succeeded": self._episode_succeeded.clone(),
            "unsafe": self._episode_unsafe.clone(),
            "lip_pos_local": self._lip_pos_local.clone(),
        }
        return reward

    def _get_observations(self) -> dict[str, torch.Tensor]:
        env_origins = self.scene.env_origins
        root_pos_local = _t(self.loader.data.root_pos_w) - env_origins
        root_quat_wxyz = _t(self.loader.data.root_quat_w)
        root_lin_vel_w = _t(self.loader.data.root_lin_vel_w)
        root_ang_vel_w = _t(self.loader.data.root_ang_vel_w)
        root_lin_vel_b = quat_rotate_inverse_torch(root_quat_wxyz, root_lin_vel_w)
        root_ang_vel_b = quat_rotate_inverse_torch(root_quat_wxyz, root_ang_vel_w)
        front_quat_wxyz = _t(self.loader.data.body_quat_w)[:, self.front_body_id]

        joint_pos = _t(self.loader.data.joint_pos)
        joint_vel = _t(self.loader.data.joint_vel)
        steer_pos = joint_pos[:, self.steering_joint_ids[0]]
        boom_pos = joint_pos[:, self.boom_joint_ids[0]]
        bucket_pos = joint_pos[:, self.bucket_joint_ids[0]]
        steer_vel = joint_vel[:, self.steering_joint_ids[0]]
        boom_vel = joint_vel[:, self.boom_joint_ids[0]]
        bucket_vel = joint_vel[:, self.bucket_joint_ids[0]]

        wheel_vels = joint_vel[:, self.wheel_joint_ids]
        left_vel = wheel_vels[:, self._left_wheel_cols].mean(dim=-1)
        right_vel = wheel_vels[:, self._right_wheel_cols].mean(dim=-1)
        wheel_vel_mean = 0.5 * (left_vel + right_vel)
        wheel_vel_diff = right_vel - left_vel

        hold_frac = self._hold_steps.to(torch.float32) / float(self._hold_steps_required)
        rem_time_frac = torch.clamp(
            1.0 - self.episode_length_buf.to(torch.float32) / float(self.max_episode_length),
            0.0,
            1.0,
        )

        obs = build_v7_privileged_obs(
            root_pos_local=root_pos_local,
            root_quat_wxyz=root_quat_wxyz,
            root_lin_vel_b=root_lin_vel_b,
            root_ang_vel_b=root_ang_vel_b,
            front_quat_wxyz=front_quat_wxyz,
            lip_pos_local=self._lip_pos_local,
            steer_pos=steer_pos,
            boom_pos=boom_pos,
            bucket_pos=bucket_pos,
            steer_vel=steer_vel,
            boom_vel=boom_vel,
            bucket_vel=bucket_vel,
            wheel_vel_mean=wheel_vel_mean,
            wheel_vel_diff=wheel_vel_diff,
            contained_mass_kg=self._contained_mass_kg,
            hold_frac=hold_frac,
            rem_time_frac=rem_time_frac,
            prev_actions=self.actions,
            height_norm=self._height_norm,
            density_norm=self._density_norm,
            summary_8d=self._summary_8d,
        )
        return {"policy": obs}

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids_t = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        elif isinstance(env_ids, torch.Tensor):
            env_ids_t = env_ids.to(dtype=torch.long, device=self.device)
        else:
            env_ids_t = torch.tensor(list(env_ids), dtype=torch.long, device=self.device)
        n_reset = int(env_ids_t.numel())
        if n_reset == 0:
            return

        # Log completed episode metrics before wiping buffers (skip initial step-0 reset).
        completed = self.episode_length_buf[env_ids_t] > 0
        if completed.any():
            done_ids = env_ids_t[completed]
            log = self.extras.setdefault("log", {})
            log["Metrics/success_rate"] = self._episode_succeeded[done_ids].float().mean().item()
            log["Metrics/lifted_mass_kg"] = self._contained_mass_kg[done_ids].mean().item()
            log["Metrics/max_mass_kg"] = self._max_contained_mass_kg[done_ids].mean().item()
            log["Metrics/peak_abs_steer_rad"] = self._peak_abs_steer_ep[done_ids].mean().item()
            log["Metrics/peak_abs_lip_y_m"] = self._peak_abs_lip_y_in_bay_ep[done_ids].mean().item()
            log["Metrics/min_wall_clearance_m"] = self._min_wall_clearance_ep[done_ids].mean().item()
            log["Metrics/unsafe_rate"] = self._episode_unsafe[done_ids].float().mean().item()
            log["Episode/return"] = self._episode_reward_sum[done_ids].mean().item()

            # Update per-mode exponential moving averages.
            alpha = 0.15
            for m_idx, m_name in enumerate(ALL_PILE_MODES):
                m_mask = self._env_mode_id[done_ids] == m_idx
                if m_mask.any():
                    m_ids = done_ids[m_mask]
                    s_val = self._episode_succeeded[m_ids].float().mean()
                    mass_val = self._max_contained_mass_kg[m_ids].mean()
                    st_val = self._peak_abs_steer_ep[m_ids].mean()
                    if int(self._mode_ep_counts[m_idx].item()) == 0:
                        self._mode_ema_success[m_idx] = s_val
                        self._mode_ema_mass[m_idx] = mass_val
                        self._mode_ema_abs_steer[m_idx] = st_val
                    else:
                        self._mode_ema_success[m_idx] = (1.0 - alpha) * self._mode_ema_success[m_idx] + alpha * s_val
                        self._mode_ema_mass[m_idx] = (1.0 - alpha) * self._mode_ema_mass[m_idx] + alpha * mass_val
                        self._mode_ema_abs_steer[m_idx] = (1.0 - alpha) * self._mode_ema_abs_steer[m_idx] + alpha * st_val
                    self._mode_ep_counts[m_idx] += int(m_ids.numel())
                    log[f"ModeSuccess/{m_name}"] = float(self._mode_ema_success[m_idx].item())
                    log[f"ModeMassKg/{m_name}"] = float(self._mode_ema_mass[m_idx].item())

        super()._reset_idx(env_ids_t)

        # Sample settled pile slots from the multi-mode GPU bank.
        bank_size = self._pile_bank_poses.shape[0]
        if self.cfg.eval_deterministic_reset:
            slot_ids = torch.remainder(env_ids_t, bank_size)
        else:
            slot_ids = torch.randint(0, bank_size, (n_reset,), device=self.device)

        rock_poses = self._pile_bank_poses[slot_ids].clone()  # (n_reset, N, 7)
        mode_ids = self._pile_bank_mode_ids[slot_ids].clone()

        if not self.cfg.eval_deterministic_reset:
            # Optional random Y-axis mirror augmentation (left <-> right symmetry!).
            if self.cfg.enable_y_flip_augmentation:
                flip_y = torch.rand(n_reset, device=self.device) < 0.5
                rock_poses[flip_y, :, 1] = -rock_poses[flip_y, :, 1]
                # Swap left_eccentric <-> right_eccentric mode label when flipped.
                left_id = self._mode_name_to_id["left_eccentric"]
                right_id = self._mode_name_to_id["right_eccentric"]
                was_left = flip_y & (mode_ids == left_id)
                was_right = flip_y & (mode_ids == right_id)
                mode_ids = torch.where(was_left, torch.full_like(mode_ids, right_id), mode_ids)
                mode_ids = torch.where(was_right, torch.full_like(mode_ids, left_id), mode_ids)

            # Small safe XY shift strictly clamped inside concrete bay walls.
            jx, jy = self.cfg.pile_reset_xy_jitter
            if jx > 0.0 or jy > 0.0:
                dx = (2.0 * torch.rand(n_reset, device=self.device) - 1.0) * jx
                dy = (2.0 * torch.rand(n_reset, device=self.device) - 1.0) * jy
                # Clamp shift per env so no rock penetrates bay walls.
                min_x = rock_poses[..., 0].min(dim=-1).values
                max_x = rock_poses[..., 0].max(dim=-1).values
                min_y = rock_poses[..., 1].min(dim=-1).values
                max_y = rock_poses[..., 1].max(dim=-1).values
                dx = torch.clamp(dx, min=(BAY_FRONT_X_M + 0.15) - min_x, max=(BAY_BACK_X_M - 0.18) - max_x)
                dy = torch.clamp(
                    dy,
                    min=(-BAY_INNER_HALF_WIDTH_M + 0.18) - min_y,
                    max=(BAY_INNER_HALF_WIDTH_M - 0.18) - max_y,
                )
                rock_poses[..., 0] += dx.unsqueeze(-1)
                rock_poses[..., 1] += dy.unsqueeze(-1)

            # Optional V7 W4 multi-scoop residual pile depletion DR: carve realistic post-Cycle-1/2
            # trenches by moving carved rocks cleanly into the side receiving hopper!
            min_mass_reset = torch.full(
                (n_reset,), float(self.cfg.min_success_mass_kg), dtype=torch.float32, device=self.device
            )
            if self.cfg.enable_residual_depletion_dr:
                hx, hy = HOPPER_CENTER_XY
                deplete_flags = torch.rand(n_reset, device=self.device) < float(self.cfg.residual_depletion_prob)
                for i_local in range(n_reset):
                    if not bool(deplete_flags[i_local].item()):
                        continue
                    rx_i = rock_poses[i_local, :, 0]
                    ry_i = rock_poses[i_local, :, 1]
                    tmpl = int(torch.randint(0, 3, (1,), device=self.device).item())
                    if tmpl == 0:
                        # Post-Cycle-1 carved center trench -> twin side banks + back wall!
                        y_c = float((2.0 * torch.rand(1, device=self.device).item() - 1.0) * 0.65)
                        carve = ((ry_i - y_c).abs() < 1.35) & (rx_i < 9.75)
                    elif tmpl == 1:
                        # Post-Cycle-2 single corner/side residual bank (left or right)!
                        y_cut = float(0.45 + torch.rand(1, device=self.device).item() * 0.85)
                        if bool(torch.rand(1, device=self.device).item() < 0.5):
                            carve = ry_i < y_cut
                        else:
                            carve = ry_i > -y_cut
                    else:
                        # Post-Cycle-2 deep back-wall residual strip!
                        x_cut = float(8.35 + torch.rand(1, device=self.device).item() * 0.85)
                        carve = rx_i < x_cut
                    # Always keep at least 480 rocks (~720 kg) in bay so scoop is physically achievable!
                    n_carve = int(carve.sum().item())
                    max_carve = max(0, self.num_rocks - 480)
                    if n_carve > max_carve and max_carve > 0:
                        carve_idx = torch.nonzero(carve, as_tuple=False).squeeze(-1)
                        perm = torch.randperm(carve_idx.numel(), device=self.device)[:max_carve]
                        carve = torch.zeros_like(carve)
                        carve[carve_idx[perm]] = True
                        n_carve = max_carve
                    if n_carve > 0:
                        k = n_carve
                        rock_poses[i_local, carve, 0] = hx + (torch.rand(k, device=self.device) - 0.5) * 2.6
                        rock_poses[i_local, carve, 1] = hy + (torch.rand(k, device=self.device) - 0.5) * 2.2
                        rock_poses[i_local, carve, 2] = 0.20 + torch.rand(k, device=self.device) * 0.80
                        n_rem = self.num_rocks - n_carve
                        if n_rem < 1050:
                            min_mass_reset[i_local] = float(self.cfg.residual_min_success_mass_kg)
            self._env_min_success_mass_kg[env_ids_t] = min_mass_reset
        else:
            self._env_min_success_mass_kg[env_ids_t] = float(self.cfg.min_success_mass_kg)

        self._env_mode_id[env_ids_t] = mode_ids
        rock_poses[..., :3] += self.scene.env_origins[env_ids_t].unsqueeze(1)
        zero_rock_vel = torch.zeros(
            (n_reset, self.num_rocks, 6), dtype=torch.float32, device=self.device
        )
        self.gravel.write_body_pose_to_sim_index(body_poses=rock_poses, env_ids=env_ids_t)
        self.gravel.write_body_com_velocity_to_sim_index(
            body_velocities=zero_rock_vel, env_ids=env_ids_t
        )

        # Reset loader pose on the open workpad apron.
        root_pose = _t(self.loader.data.default_root_pose)[env_ids_t].clone()
        if self.cfg.eval_deterministic_reset:
            sx = torch.full((n_reset,), -3.10, dtype=torch.float32, device=self.device)
            sy = torch.zeros((n_reset,), dtype=torch.float32, device=self.device)
            syaw = torch.zeros((n_reset,), dtype=torch.float32, device=self.device)
        else:
            x0, x1 = self.cfg.loader_spawn_x_range
            y0, y1 = self.cfg.loader_spawn_y_range
            yaw0, yaw1 = self.cfg.loader_spawn_yaw_range
            sx = x0 + (x1 - x0) * torch.rand(n_reset, device=self.device)
            sy = y0 + (y1 - y0) * torch.rand(n_reset, device=self.device)
            syaw = yaw0 + (yaw1 - yaw0) * torch.rand(n_reset, device=self.device)

        root_pose[:, 0] = sx + self.scene.env_origins[env_ids_t, 0]
        root_pose[:, 1] = sy + self.scene.env_origins[env_ids_t, 1]
        root_pose[:, 2] = self.cfg.loader_spawn_z + self.scene.env_origins[env_ids_t, 2]
        half_yaw = 0.5 * syaw
        root_pose[:, 3] = 0.0
        root_pose[:, 4] = 0.0
        root_pose[:, 5] = torch.sin(half_yaw)
        root_pose[:, 6] = torch.cos(half_yaw)

        root_vel = torch.zeros((n_reset, 6), dtype=torch.float32, device=self.device)
        joint_pos = _t(self.loader.data.default_joint_pos)[env_ids_t].clone()
        joint_vel = torch.zeros_like(joint_pos)
        joint_pos[:, self.steering_joint_ids[0]] = 0.0
        joint_pos[:, self.boom_joint_ids[0]] = -0.10
        joint_pos[:, self.bucket_joint_ids[0]] = 0.45

        self.loader.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids_t)
        self.loader.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids_t)
        self.loader.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids_t)
        self.loader.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids_t)

        # Reset per-env episode state & high-water marks.
        self.wheel_targets[env_ids_t] = 0.0
        self.position_targets[env_ids_t] = joint_pos[:, self.position_joint_ids]
        self._prev_phys_cmd[env_ids_t, 0] = 0.0
        self._prev_phys_cmd[env_ids_t, 1] = 0.0
        self._prev_phys_cmd[env_ids_t, 2] = -0.10
        self._prev_phys_cmd[env_ids_t, 3] = 0.45
        self.actions[env_ids_t] = 0.0
        self.previous_actions[env_ids_t] = 0.0

        self._contained_count[env_ids_t] = 0
        self._contained_mass_kg[env_ids_t] = 0.0
        self._prev_contained_mass_kg[env_ids_t] = 0.0
        self._max_contained_mass_kg[env_ids_t] = 0.0
        self._max_curl_frac_loaded[env_ids_t] = 0.0
        self._max_lift_frac_loaded[env_ids_t] = 0.0
        self._peak_root_x_loaded[env_ids_t] = -10.0
        self._max_retract_m_loaded[env_ids_t] = 0.0
        self._min_wall_clearance_ep[env_ids_t] = 5.0
        self._peak_abs_steer_ep[env_ids_t] = 0.0
        self._peak_abs_lip_y_in_bay_ep[env_ids_t] = 0.0
        self._cut_lip_y_at_fill[env_ids_t] = 0.0
        self._hold_steps[env_ids_t] = 0
        self._episode_succeeded[env_ids_t] = False
        self._episode_unsafe[env_ids_t] = False
        self._episode_reward_sum[env_ids_t] = 0.0

        # Refresh scene state for reset envs so initial dist_to_dense & obs match new pile!
        self.scene.write_data_to_sim()
        self.scene.update(dt=0.0)
        self._compute_task_state()
        self._min_dist_to_dense_m[env_ids_t] = self._dist_to_dense_m[env_ids_t]
        self._prev_contained_mass_kg[env_ids_t] = self._contained_mass_kg[env_ids_t]


def register_wide_yard_v7_rl_task() -> str:
    """Register the standalone V7 RL task ID cleanly with Gymnasium (idempotent)."""
    if WIDE_YARD_V7_RL_TASK_ID not in gym.registry:
        gym.register(
            id=WIDE_YARD_V7_RL_TASK_ID,
            entry_point=f"{__name__}:WideYardV7ScoopRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": WideYardV7RLEnvCfg},
        )
    return WIDE_YARD_V7_RL_TASK_ID


__all__ = [
    "WIDE_YARD_V7_RL_TASK_ID",
    "WideYardV7ScoopRLEnv",
    "register_wide_yard_v7_rl_task",
]
