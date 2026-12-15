"""Stage-1 Privileged-State RL Local Scoop environment.

Inherits the exact frozen V6 wheel loader, 4/14/24 deg side-cheeked apron,
actuator velocity/effort limits, differential wheel drive, and 160 convex-hull
granules from ``WheelLoaderGranularMultiCycleEnv``, while isolating ONLY the
local scoop skill (``EXECUTE_SCOOP_SKILL``) across multi-env GPU PhysX.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import math

import numpy as np
import torch
from isaaclab.utils.math import quat_from_euler_xyz

from .two_scoop_local_rl_env_cfg import TwoScoopLocalRLEnvCfg
from .two_scoop_local_rl_obs import (
    VectorizedEntryOdometry,
    apron_support_height_torch,
    compute_active_pile_stats,
    compute_bucket_blade_clearance_m,
    compute_bucket_lip_local,
    extract_privileged_obs_from_task,
    front_heading_yaw_from_quat,
)
from .wheel_loader_granular_multicycle_env import WheelLoaderGranularMultiCycleEnv


def build_stratified_physics_dr_table(
    num_envs: int,
    cfg: TwoScoopLocalRLEnvCfg,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic stratified per-env (regime, mass_kg, sf, df) arrays.

    Regime IDs: 0 = light/slippery, 1 = nominal, 2 = heavy/rough.
    """
    n = int(num_envs)
    n_light = max(1, int(round(n * float(cfg.physics_dr_light_frac)))) if n >= 3 else 0
    n_nom = max(1, int(round(n * float(cfg.physics_dr_nominal_frac)))) if n >= 2 else n
    if n_light + n_nom >= n and n >= 3:
        n_nom = max(1, n - n_light - 1)
    n_heavy = max(0, n - n_light - n_nom)

    regimes = np.empty((n,), dtype=np.int64)
    masses = np.empty((n,), dtype=np.float32)
    sfs = np.empty((n,), dtype=np.float32)

    def _fill(start: int, count: int, regime_id: int, m_rng: tuple[float, float], sf_rng: tuple[float, float]) -> int:
        if count <= 0:
            return start
        end = start + count
        regimes[start:end] = regime_id
        masses[start:end] = np.linspace(float(m_rng[0]), float(m_rng[1]), count, dtype=np.float32)
        sfs[start:end] = np.linspace(float(sf_rng[0]), float(sf_rng[1]), count, dtype=np.float32)
        return end

    cursor = 0
    cursor = _fill(cursor, n_light, 0, cfg.physics_dr_light_mass_range_kg, cfg.physics_dr_light_sf_range)
    cursor = _fill(cursor, n_nom, 1, cfg.physics_dr_nominal_mass_range_kg, cfg.physics_dr_nominal_sf_range)
    _fill(cursor, n_heavy, 2, cfg.physics_dr_heavy_mass_range_kg, cfg.physics_dr_heavy_sf_range)
    dfs = np.minimum(sfs, sfs * float(cfg.physics_dr_df_ratio)).astype(np.float32)
    return regimes, masses, sfs, dfs


def apply_per_env_granule_physics(
    cubes,
    env_masses_kg: np.ndarray,
    env_static_friction: np.ndarray,
    env_dynamic_friction: np.ndarray,
) -> dict[str, float]:
    """Apply per-env granule mass, scaled inertia, and PhysX friction with live read-back."""
    import warp as wp

    num_envs = int(cubes.num_instances)
    num_bodies = int(cubes.num_bodies)
    masses_np = np.asarray(env_masses_kg, dtype=np.float32).reshape(num_envs)
    sf_np = np.asarray(env_static_friction, dtype=np.float32).reshape(num_envs)
    df_np = np.asarray(env_dynamic_friction, dtype=np.float32).reshape(num_envs)

    device = cubes.device
    all_env_ids = torch.arange(num_envs, dtype=torch.long, device=device)
    all_body_ids = torch.arange(num_bodies, dtype=torch.long, device=device)

    default_masses = cubes.data.body_mass.torch.clone()  # (num_envs, num_bodies)
    target_masses = torch.as_tensor(masses_np, dtype=torch.float32, device=device).unsqueeze(1).expand(num_envs, num_bodies).contiguous()
    mass_scale_np = (masses_np / default_masses[:, 0].detach().cpu().numpy().clip(min=1e-6)).astype(np.float32)

    cubes.set_masses_index(masses=target_masses, env_ids=all_env_ids)

    inertias_raw = cubes.root_view.get_inertias()
    inertias_np = np.asarray(
        inertias_raw.numpy() if hasattr(inertias_raw, "numpy") else inertias_raw, dtype=np.float32
    ).copy()
    mats_raw = cubes.root_view.get_material_properties()
    mats_np = np.asarray(mats_raw.numpy() if hasattr(mats_raw, "numpy") else mats_raw, dtype=np.float32).copy()
    for env_i in range(num_envs):
        e_t = torch.tensor([env_i], dtype=torch.long, device=device)
        vids = cubes._env_body_ids_to_view_ids(e_t, all_body_ids, device="cpu").numpy().astype(np.int32)
        inertias_np[vids] *= float(mass_scale_np[env_i])
        mats_np[vids, :, 0] = float(sf_np[env_i])
        mats_np[vids, :, 1] = float(df_np[env_i])
    all_vids = np.arange(mats_np.shape[0], dtype=np.int32)
    all_vids_wp = wp.array(all_vids, dtype=wp.int32, device="cpu")
    cubes.root_view.set_inertias(
        wp.array(inertias_np, dtype=wp.float32, device="cpu"),
        all_vids_wp,
    )
    cubes.root_view.set_material_properties(
        wp.array(mats_np, dtype=wp.float32, device="cpu"),
        all_vids_wp,
    )

    # Hard read-back verification so per-env DR can never silently no-op.
    rb_mass = cubes.data.body_mass.torch.detach().cpu().numpy()
    rb_mats_raw = cubes.root_view.get_material_properties()
    rb_mats = np.asarray(rb_mats_raw.numpy() if hasattr(rb_mats_raw, "numpy") else rb_mats_raw, dtype=np.float32)
    max_mass_err = float(np.max(np.abs(rb_mass - masses_np[:, None])))
    max_sf_err = 0.0
    max_df_err = 0.0
    for env_i in range(num_envs):
        e_t = torch.tensor([env_i], dtype=torch.long, device=device)
        vids = cubes._env_body_ids_to_view_ids(e_t, all_body_ids, device="cpu").numpy().astype(np.int32)
        max_sf_err = max(max_sf_err, float(np.max(np.abs(rb_mats[vids, :, 0] - float(sf_np[env_i])))))
        max_df_err = max(max_df_err, float(np.max(np.abs(rb_mats[vids, :, 1] - float(df_np[env_i])))))
    if max_mass_err > 1e-3 or max_sf_err > 1e-3 or max_df_err > 1e-3:
        raise RuntimeError(
            "Per-env granule physics DR read-back mismatch: "
            f"mass_err={max_mass_err:.5f}, sf_err={max_sf_err:.5f}, df_err={max_df_err:.5f}."
        )
    return {
        "mass_min_kg": float(rb_mass.min()),
        "mass_max_kg": float(rb_mass.max()),
        "sf_min": float(rb_mats[..., 0].min()),
        "sf_max": float(rb_mats[..., 0].max()),
        "df_min": float(rb_mats[..., 1].min()),
        "df_max": float(rb_mats[..., 1].max()),
    }


class TwoScoopLocalRLEnv(WheelLoaderGranularMultiCycleEnv):
    """Multi-env privileged RL trainer for the local scoop skill."""

    cfg: TwoScoopLocalRLEnvCfg

    def __init__(
        self,
        cfg: TwoScoopLocalRLEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ) -> None:
        self._rl_initialized = False
        self._settled_pile_poses: torch.Tensor | None = None
        self._lip_offset_x_entry: float = 5.10
        super().__init__(cfg, render_mode, **kwargs)

        self._required_hold_steps = max(
            1, int(round(float(self.cfg.handoff_hold_s) / float(self.step_dt)))
        )
        self._entry_odom = VectorizedEntryOdometry(self.num_envs, self.device)
        self._rl_prev_action = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self._rl_raw_action = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self._rl_required_loaded = torch.full((self.num_envs,), 6, dtype=torch.long, device=self.device)
        self._rl_lift_gate = torch.full((self.num_envs,), 18, dtype=torch.long, device=self.device)
        self._rl_start_pile_count = torch.full((self.num_envs,), 160, dtype=torch.long, device=self.device)
        self._rl_scenario_tier = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self._rl_hold_steps = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self._rl_max_contained = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self._rl_prev_contained = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self._rl_prev_lip_dist = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_prev_curl_prog = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_prev_boom_prog = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_prev_retract_prog = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_succeeded = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._rl_unsafe_handoff = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._rl_safety_failed = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._rl_last_x_gap = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_last_root_x = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_last_boom_rad = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_last_bucket_rad = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_last_act_wheel = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_last_act_steer = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_last_act_boom = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_last_act_bucket = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_min_lip_clear = torch.ones((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_scrape_steps = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self._rl_ep_steps = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self._rl_ep_return = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._rl_start_front_x = torch.full((self.num_envs,), 6.25, dtype=torch.float32, device=self.device)
        self._rl_last_rem_front_x = torch.full((self.num_envs,), 6.25, dtype=torch.float32, device=self.device)
        self._rl_last_aux: dict[str, torch.Tensor] = {}
        self._win_succ: deque[float] = deque(maxlen=64)
        self._win_unsafe: deque[float] = deque(maxlen=64)
        self._win_sfail: deque[float] = deque(maxlen=64)
        self._win_ret: deque[float] = deque(maxlen=64)
        self._win_maxc: deque[float] = deque(maxlen=64)
        self._win_finalc: deque[float] = deque(maxlen=64)
        self._win_overheap: deque[float] = deque(maxlen=64)
        self._win_xgap: deque[float] = deque(maxlen=64)
        self._win_root_x: deque[float] = deque(maxlen=64)
        self._win_boom: deque[float] = deque(maxlen=64)
        self._win_bkt: deque[float] = deque(maxlen=64)
        self._win_act_whl: deque[float] = deque(maxlen=64)
        self._win_act_bm: deque[float] = deque(maxlen=64)
        self._win_act_bkt: deque[float] = deque(maxlen=64)
        self._win_min_lip_clr: deque[float] = deque(maxlen=64)
        self._win_scrape_frac: deque[float] = deque(maxlen=64)
        self._win_full_succ: deque[float] = deque(maxlen=64)
        self._win_dep_succ: deque[float] = deque(maxlen=64)
        self._win_heavy_succ: deque[float] = deque(maxlen=64)
        self._win_phys_light_succ: deque[float] = deque(maxlen=64)
        self._win_phys_nom_succ: deque[float] = deque(maxlen=64)
        self._win_phys_heavy_succ: deque[float] = deque(maxlen=64)
        self._win_phys_light_finalc: deque[float] = deque(maxlen=64)
        self._win_phys_heavy_finalc: deque[float] = deque(maxlen=64)
        self._win_trip1_rem_front_heavy: deque[float] = deque(maxlen=64)
        self._win_trip1_rem_front_nom: deque[float] = deque(maxlen=64)
        self._env_physics_regime = np.ones((self.num_envs,), dtype=np.int64)
        self.physics_dr_summary: dict[str, float] | None = None

        # Precompute neat non-overlapping parking grid inside the receiver hopper
        # for already-delivered stones during Trip-2/Trip-3 depleted resets.
        self._hopper_park_offsets = self._build_hopper_park_offsets(self.cubes.num_bodies)

        # Run ONE brief startup settle to capture physically settled 160-stone piles
        # and measure exact entry bucket-lip forward reach from loader root_x.
        self._build_settled_pile_bank()
        if bool(self.cfg.enable_physics_dr):
            regimes, masses, sfs, dfs = build_stratified_physics_dr_table(self.num_envs, self.cfg)
            self._env_physics_regime = regimes
            self.physics_dr_summary = apply_per_env_granule_physics(self.cubes, masses, sfs, dfs)
            print(
                "[TwoScoopLocalRLEnv] Physics DR enabled & verified: "
                f"light={(regimes == 0).sum()} nom={(regimes == 1).sum()} heavy={(regimes == 2).sum()} "
                f"mass=[{self.physics_dr_summary['mass_min_kg']:.2f}, {self.physics_dr_summary['mass_max_kg']:.2f}] kg "
                f"sf=[{self.physics_dr_summary['sf_min']:.2f}, {self.physics_dr_summary['sf_max']:.2f}] "
                f"df=[{self.physics_dr_summary['df_min']:.2f}, {self.physics_dr_summary['df_max']:.2f}]",
                flush=True,
            )
        self._rl_initialized = True

    def _build_hopper_park_offsets(self, num_particles: int) -> torch.Tensor:
        """Create deterministic non-overlapping parking spots inside the receiver hopper."""
        hx0, hx1 = self._hopper_interior_x_range
        hy0, hy1 = self._hopper_interior_y_range
        hz0 = float(self._hopper_interior_z_range[0]) + 0.18
        xs = torch.linspace(hx0 + 0.35, hx1 - 0.35, 8, device=self.device)
        ys = torch.linspace(hy0 + 0.35, hy1 - 0.35, 5, device=self.device)
        zs = torch.linspace(hz0, hz0 + 0.90, 5, device=self.device)
        grid = torch.cartesian_prod(zs, ys, xs)  # [200, 3] as (z, y, x)
        coords = torch.stack((grid[:, 2], grid[:, 1], grid[:, 0]), dim=-1)
        return coords[:num_particles].clone()

    def _build_settled_pile_bank(self) -> None:
        """Settle all 160 stones onto the cheeked apron once at startup."""
        all_ids = torch.arange(self.num_envs, device=self.device)
        # Park loader safely back and raised while stones settle, and measure lip reach.
        root_pose = self.loader.data.default_root_pose.torch.clone()
        root_pose[:, :3] += self.scene.env_origins
        root_pose[:, 0] = self.scene.env_origins[:, 0] - 1.50
        root_vel = torch.zeros_like(self.loader.data.default_root_vel.torch)
        joint_pos = self.loader.data.default_joint_pos.torch.clone()
        joint_vel = torch.zeros_like(self.loader.data.default_joint_vel.torch)
        joint_pos[:, self.steering_joint_ids[0]] = 0.0
        joint_pos[:, self.boom_joint_ids[0]] = float(self.cfg.entry_boom_nominal_rad)
        joint_pos[:, self.bucket_joint_ids[0]] = float(self.cfg.entry_bucket_nominal_rad)

        self.loader.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=all_ids)
        self.loader.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=all_ids)
        self.loader.write_joint_position_to_sim_index(position=joint_pos, env_ids=all_ids)
        self.loader.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=all_ids)

        # Spawn stones with small diverse XY jitter across envs.
        cube_poses = self.cubes.data.default_body_pose.torch.clone()
        cube_poses[..., :3] += self.scene.env_origins.unsqueeze(1)
        xy_jitter = (2.0 * torch.rand((self.num_envs, 2), device=self.device) - 1.0)
        xy_jitter[:, 0] *= 0.08
        xy_jitter[:, 1] *= 0.05
        cube_poses[..., :2] += xy_jitter.unsqueeze(1)
        cube_vel = torch.zeros_like(self.cubes.data.default_body_vel.torch)
        self.cubes.write_body_pose_to_sim_index(body_poses=cube_poses, env_ids=all_ids)
        self.cubes.write_body_com_velocity_to_sim_index(body_velocities=cube_vel, env_ids=all_ids)
        self.scene.write_data_to_sim()

        # Hold loader still at entry posture while stones settle naturally down the apron.
        hold_action = self._targets_to_actions(
            torch.zeros(self.num_envs, device=self.device),
            torch.full((self.num_envs,), float(self.cfg.entry_boom_nominal_rad), device=self.device),
            torch.full((self.num_envs,), float(self.cfg.entry_bucket_nominal_rad), device=self.device),
            steering=torch.zeros(self.num_envs, device=self.device),
        )
        self._expert_phase.fill_(2)
        for _ in range(int(self.cfg.startup_settle_steps)):
            self._pre_physics_step(hold_action)
            for _sub in range(self.cfg.decimation):
                self._apply_action()
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(dt=self.physics_dt)

        # Measure exact lip forward offset relative to root_x in the settled entry posture.
        lip_local = compute_bucket_lip_local(self)
        root_x_local = self.loader.data.root_pos_w.torch[:, 0] - self.scene.env_origins[:, 0]
        self._lip_offset_x_entry = float((lip_local[:, 0] - root_x_local).mean().item())

        # Save env-local settled poses [num_envs, 160, 7] (pos_local + quat).
        settled = self.cubes.data.body_pose_w.torch.clone()
        settled[..., :3] -= self.scene.env_origins.unsqueeze(1)
        self._settled_pile_poses = settled

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # Enforce the clean physical local-scoop action envelope (unified across all trips):
        #   boom in [policy_min_boom_action, policy_max_boom_action] -> [-0.121, +0.420] rad
        #   bucket in [policy_min_bucket_action, policy_max_bucket_action] -> [-0.820, +0.481] rad
        # eliminating mechanical floor-slam (-0.170 rad) and full-dump nose-stabbing (+1.300 rad).
        raw = actions.clone().clamp(-1.0, 1.0)
        self._rl_raw_action[:] = raw
        aligned = raw.clone()
        max_steer = float(self.cfg.policy_max_abs_steer_action)
        aligned[:, 1] = aligned[:, 1].clamp(min=-max_steer, max=max_steer)
        aligned[:, 2] = aligned[:, 2].clamp(
            min=float(self.cfg.policy_min_boom_action),
            max=float(self.cfg.policy_max_boom_action),
        )
        later_trip = self._rl_required_loaded < 6
        min_bkt_act = torch.where(
            later_trip,
            torch.full_like(aligned[:, 3], float(self.cfg.policy_min_bucket_action_later)),
            torch.full_like(aligned[:, 3], float(self.cfg.policy_min_bucket_action)),
        )
        aligned[:, 3] = torch.maximum(aligned[:, 3], min_bkt_act).clamp(
            max=float(self.cfg.policy_max_bucket_action)
        )
        # Lock actuator limits to the exact EXECUTE_SCOOP_SKILL hydraulic mode (phase 2).
        self._expert_phase.fill_(2)
        super()._pre_physics_step(aligned)

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(list(env_ids), dtype=torch.long, device=self.device)

        if self._rl_initialized and len(env_ids) > 0:
            for idx in env_ids.tolist():
                s = float(self._rl_succeeded[idx].item())
                uh = float(self._rl_unsafe_handoff[idx].item())
                sf = float(self._rl_safety_failed[idx].item())
                self._win_succ.append(s)
                self._win_unsafe.append(uh)
                self._win_sfail.append(sf)
                self._win_ret.append(float(self._rl_ep_return[idx].item()))
                self._win_maxc.append(float(self._rl_max_contained[idx].item()))
                fc_val = float(self._rl_prev_contained[idx].item())
                self._win_finalc.append(fc_val)
                if s > 0.5:
                    self._win_overheap.append(1.0 if fc_val > float(self.cfg.overheap_start_stones) else 0.0)
                self._win_xgap.append(float(self._rl_last_x_gap[idx].item()))
                self._win_root_x.append(float(self._rl_last_root_x[idx].item()))
                self._win_boom.append(float(self._rl_last_boom_rad[idx].item()))
                self._win_bkt.append(float(self._rl_last_bucket_rad[idx].item()))
                self._win_act_whl.append(float(self._rl_last_act_wheel[idx].item()))
                self._win_act_bm.append(float(self._rl_last_act_boom[idx].item()))
                self._win_act_bkt.append(float(self._rl_last_act_bucket[idx].item()))
                self._win_min_lip_clr.append(float(self._rl_min_lip_clear[idx].item()))
                ep_n = max(1, int(self._rl_ep_steps[idx].item()))
                self._win_scrape_frac.append(float(self._rl_scrape_steps[idx].item()) / float(ep_n))
                tier_i = int(self._rl_scenario_tier[idx].item())
                if tier_i == 0:
                    self._win_full_succ.append(s)
                else:
                    self._win_dep_succ.append(s)
                    if tier_i == 2:
                        self._win_heavy_succ.append(s)
                if bool(self.cfg.enable_physics_dr):
                    reg_i = int(self._env_physics_regime[idx])
                    fc_i = float(self._rl_prev_contained[idx].item())
                    rf_i = float(self._rl_last_rem_front_x[idx].item())
                    if reg_i == 0:
                        self._win_phys_light_succ.append(s)
                        self._win_phys_light_finalc.append(fc_i)
                    elif reg_i == 1:
                        self._win_phys_nom_succ.append(s)
                        if tier_i == 0 and s > 0.5:
                            self._win_trip1_rem_front_nom.append(rf_i)
                    else:
                        self._win_phys_heavy_succ.append(s)
                        self._win_phys_heavy_finalc.append(fc_i)
                        if tier_i == 0 and s > 0.5:
                            self._win_trip1_rem_front_heavy.append(rf_i)
            log = self.extras.setdefault("log", {})
            log["LocalRL/success_rate"] = sum(self._win_succ) / max(1, len(self._win_succ))
            log["LocalRL/unsafe_handoff_rate"] = sum(self._win_unsafe) / max(1, len(self._win_unsafe))
            log["LocalRL/safety_fail_rate"] = sum(self._win_sfail) / max(1, len(self._win_sfail))
            log["LocalRL/ep_return"] = sum(self._win_ret) / max(1, len(self._win_ret))
            log["LocalRL/max_contained"] = sum(self._win_maxc) / max(1, len(self._win_maxc))
            log["LocalRL/final_contained"] = sum(self._win_finalc) / max(1, len(self._win_finalc))
            if self._win_overheap:
                log["LocalRL/overheap_rate"] = sum(self._win_overheap) / len(self._win_overheap)
            log["LocalRL/final_x_gap_m"] = sum(self._win_xgap) / max(1, len(self._win_xgap))
            log["LocalRL/final_root_x_m"] = sum(self._win_root_x) / max(1, len(self._win_root_x))
            log["LocalRL/final_boom_rad"] = sum(self._win_boom) / max(1, len(self._win_boom))
            log["LocalRL/final_bucket_rad"] = sum(self._win_bkt) / max(1, len(self._win_bkt))
            log["LocalRL/final_act_wheel"] = sum(self._win_act_whl) / max(1, len(self._win_act_whl))
            log["LocalRL/final_act_boom"] = sum(self._win_act_bm) / max(1, len(self._win_act_bm))
            log["LocalRL/final_act_bucket"] = sum(self._win_act_bkt) / max(1, len(self._win_act_bkt))
            log["LocalRL/min_lip_clear_m"] = sum(self._win_min_lip_clr) / max(1, len(self._win_min_lip_clr))
            log["LocalRL/lip_scrape_rate"] = sum(self._win_scrape_frac) / max(1, len(self._win_scrape_frac))
            if self._win_full_succ:
                log["LocalRL/success_full_pile"] = sum(self._win_full_succ) / len(self._win_full_succ)
            if self._win_dep_succ:
                log["LocalRL/success_depleted_pile"] = sum(self._win_dep_succ) / len(self._win_dep_succ)
            if self._win_heavy_succ:
                log["LocalRL/success_heavy_depleted"] = sum(self._win_heavy_succ) / len(self._win_heavy_succ)
            if self._win_phys_light_succ:
                log["LocalRL/success_phys_light"] = sum(self._win_phys_light_succ) / len(self._win_phys_light_succ)
                log["LocalRL/finalc_phys_light"] = sum(self._win_phys_light_finalc) / len(self._win_phys_light_finalc)
            if self._win_phys_nom_succ:
                log["LocalRL/success_phys_nominal"] = sum(self._win_phys_nom_succ) / len(self._win_phys_nom_succ)
            if self._win_phys_heavy_succ:
                log["LocalRL/success_phys_heavy"] = sum(self._win_phys_heavy_succ) / len(self._win_phys_heavy_succ)
                log["LocalRL/finalc_phys_heavy"] = sum(self._win_phys_heavy_finalc) / len(self._win_phys_heavy_finalc)
            if self._win_trip1_rem_front_nom:
                log["LocalRL/trip1_rem_front_x_nom"] = sum(self._win_trip1_rem_front_nom) / len(self._win_trip1_rem_front_nom)
            if self._win_trip1_rem_front_heavy:
                log["LocalRL/trip1_rem_front_x_heavy"] = sum(self._win_trip1_rem_front_heavy) / len(self._win_trip1_rem_front_heavy)

        super()._reset_idx(env_ids)
        if not self._rl_initialized or self._settled_pile_poses is None or len(env_ids) == 0:
            return

        n = len(env_ids)
        bank_size = self._settled_pile_poses.shape[0]
        bank_idx = torch.randint(0, bank_size, (n,), device=self.device)
        cube_poses_local = self._settled_pile_poses[bank_idx].clone()

        # Randomize pile XY slightly within the cheeked corridor.
        jx = (2.0 * torch.rand((n,), device=self.device) - 1.0) * float(self.cfg.pile_reset_xy_jitter_m[0])
        jy = (2.0 * torch.rand((n,), device=self.device) - 1.0) * float(self.cfg.pile_reset_xy_jitter_m[1])
        cube_poses_local[..., 0] = torch.clamp(cube_poses_local[..., 0] + jx.unsqueeze(1), min=5.65, max=10.35)
        cube_poses_local[..., 1] = torch.clamp(cube_poses_local[..., 1] + jy.unsqueeze(1), min=-1.45, max=1.45)

        # Sample scenario tier per env: 0=full Trip-1, 1=medium Trip-2, 2=heavy Trip-3/residual.
        u = torch.rand((n,), device=self.device)
        p_full = float(self.cfg.prob_full_pile)
        p_med = p_full + float(self.cfg.prob_medium_depleted)
        tier = torch.where(u < p_full, 0, torch.where(u < p_med, 1, 2))
        self._rl_scenario_tier[env_ids] = tier

        credited = torch.zeros((n, self.cubes.num_bodies), dtype=torch.bool, device=self.device)
        req_loaded = torch.full((n,), 6, dtype=torch.long, device=self.device)

        med_lo, med_hi = self.cfg.medium_remove_range
        hvy_lo, hvy_hi = self.cfg.heavy_remove_range
        for i in range(n):
            t_i = int(tier[i].item())
            if t_i == 0:
                req_loaded[i] = 6
                continue
            if t_i == 1:
                k_remove = int(torch.randint(med_lo, med_hi + 1, (1,), device=self.device).item())
                lane_y = float((2.0 * torch.rand((), device=self.device) - 1.0).item() * 0.35)
                req_loaded[i] = 4 if float(torch.rand((), device=self.device).item()) < 0.7 else 6
            else:
                k_remove = int(torch.randint(hvy_lo, hvy_hi + 1, (1,), device=self.device).item())
                lane_y = float((2.0 * torch.rand((), device=self.device) - 1.0).item() * 0.55)
                req_loaded[i] = 4
            # Carve out front-most particles around ``lane_y`` to mimic realistic prior scoop depletion.
            px = cube_poses_local[i, :, 0]
            py = cube_poses_local[i, :, 1]
            noise = 0.25 * torch.randn_like(px)
            carve_score = px + 0.45 * torch.abs(py - lane_y) + noise
            remove_idx = torch.topk(carve_score, k=k_remove, largest=False).indices
            credited[i, remove_idx] = True
            cube_poses_local[i, remove_idx, :3] = self._hopper_park_offsets[remove_idx]
            cube_poses_local[i, remove_idx, 3:7] = torch.tensor(
                (0.0, 0.0, 0.0, 1.0), device=self.device
            )

        self._credited_delivery[env_ids] = credited
        self._rl_required_loaded[env_ids] = req_loaded

        # Measure actual active pile front to place loader right at PREPARE_SOURCE_ENTRY handoff.
        empty_contained = torch.zeros_like(credited)
        pstats = compute_active_pile_stats(cube_poses_local[..., :3], empty_contained, credited)
        start_count = pstats["count"].long().clamp_min(1)
        self._rl_start_pile_count[env_ids] = start_count
        self._rl_lift_gate[env_ids] = torch.maximum(
            req_loaded,
            torch.minimum(
                torch.full_like(req_loaded, 18),
                torch.clamp((start_count.float() * 0.30).long(), min=4),
            ),
        )

        gap_lo, gap_hi = self.cfg.entry_lip_gap_range_m
        lip_gap = gap_lo + torch.rand((n,), device=self.device) * (gap_hi - gap_lo)
        target_root_x = torch.clamp(
            pstats["front_x"] - self._lip_offset_x_entry - lip_gap,
            min=float(self.cfg.entry_root_x_bounds_m[0]),
            max=float(self.cfg.entry_root_x_bounds_m[1]),
        )
        y_jit = (2.0 * torch.rand((n,), device=self.device) - 1.0) * float(self.cfg.entry_y_jitter_m)
        target_root_y = torch.clamp(
            pstats["front_y"] + y_jit,
            min=float(self.cfg.entry_y_bounds_m[0]),
            max=float(self.cfg.entry_y_bounds_m[1]),
        )
        yaw = (2.0 * torch.rand((n,), device=self.device) - 1.0) * float(self.cfg.entry_yaw_jitter_rad)
        steer = (2.0 * torch.rand((n,), device=self.device) - 1.0) * float(self.cfg.entry_steering_jitter_rad)
        boom = float(self.cfg.entry_boom_nominal_rad) + (
            (2.0 * torch.rand((n,), device=self.device) - 1.0) * float(self.cfg.entry_boom_jitter_rad)
        )
        bucket = float(self.cfg.entry_bucket_nominal_rad) + (
            (2.0 * torch.rand((n,), device=self.device) - 1.0) * float(self.cfg.entry_bucket_jitter_rad)
        )

        # Enforce ClearSourceEntryController geometric clearance when spawning near/over the
        # cheeked apron mouth (x >= 5.35 m): keep bucket outer edge inside the 3.10 m channel
        # and lift the cutting edge cleanly above the rising 4/14/24 deg apron slab.
        est_lip_x = target_root_x + self._lip_offset_x_entry
        est_lip_y = target_root_y + self._lip_offset_x_entry * torch.sin(yaw) + 2.8 * torch.sin(steer)
        near_mouth = est_lip_x >= 5.35
        if torch.any(near_mouth):
            max_abs_lip_y = 0.24
            scale = torch.clamp(max_abs_lip_y / torch.clamp(torch.abs(est_lip_y), min=1e-4), max=1.0)
            target_root_y = torch.where(near_mouth, target_root_y * scale, target_root_y)
            yaw = torch.where(near_mouth, yaw * scale, yaw)
            steer = torch.where(near_mouth, steer * scale, steer)
            est_lip_y = target_root_y + self._lip_offset_x_entry * torch.sin(yaw) + 2.8 * torch.sin(steer)

        over_apron = est_lip_x >= 5.65
        if torch.any(over_apron):
            az_center = apron_support_height_torch(est_lip_x, est_lip_y)
            az_left = apron_support_height_torch(est_lip_x, est_lip_y - 1.35)
            az_right = apron_support_height_torch(est_lip_x, est_lip_y + 1.35)
            az = torch.maximum(az_center, torch.maximum(az_left, az_right))
            # Measured kinematics at (boom=-0.112, bucket=+0.415): lipZ=+0.142 m, dlipZ/dboom=+4.5 m/rad.
            # Spawn with ~+6..+11 cm clearance above the rising 4/14/24 deg apron slab.
            min_boom_req = float(self.cfg.entry_boom_nominal_rad) + torch.clamp(
                (az + 0.06 - 0.142) / 4.5, min=0.0
            )
            boom = torch.where(over_apron, torch.maximum(boom, min_boom_req), boom)

        root_pose = self.loader.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, 0] = self.scene.env_origins[env_ids, 0] + target_root_x
        root_pose[:, 1] = self.scene.env_origins[env_ids, 1] + target_root_y
        root_pose[:, 2] = self.scene.env_origins[env_ids, 2] + self.loader.data.default_root_pose.torch[env_ids, 2]
        zeros = torch.zeros_like(yaw)
        root_pose[:, 3:7] = quat_from_euler_xyz(zeros, zeros, yaw)
        root_vel = torch.zeros_like(self.loader.data.default_root_vel.torch[env_ids])

        joint_pos = self.loader.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = torch.zeros_like(self.loader.data.default_joint_vel.torch[env_ids])
        joint_pos[:, self.steering_joint_ids[0]] = torch.clamp(steer, *self.cfg.steering_target_range)
        joint_pos[:, self.boom_joint_ids[0]] = torch.clamp(boom, *self.cfg.boom_target_range)
        joint_pos[:, self.bucket_joint_ids[0]] = torch.clamp(bucket, *self.cfg.bucket_target_range)

        self.loader.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.loader.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        self.loader.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.loader.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        cube_poses_w = cube_poses_local.clone()
        cube_poses_w[..., :3] += self.scene.env_origins[env_ids].unsqueeze(1)
        cube_vel = torch.zeros_like(self.cubes.data.default_body_vel.torch[env_ids])
        self.cubes.write_body_pose_to_sim_index(body_poses=cube_poses_w, env_ids=env_ids)
        self.cubes.write_body_com_velocity_to_sim_index(body_velocities=cube_vel, env_ids=env_ids)

        # Match initial action targets to the entry joint posture so step 0 has zero jerk.
        init_action = self._targets_to_actions(
            torch.zeros(n, device=self.device),
            joint_pos[:, self.boom_joint_ids[0]],
            joint_pos[:, self.bucket_joint_ids[0]],
            steering=joint_pos[:, self.steering_joint_ids[0]],
        )
        self.actions[env_ids] = init_action
        self.previous_actions[env_ids] = init_action
        self._rl_prev_action[env_ids] = init_action
        self._rl_raw_action[env_ids] = init_action
        self.wheel_targets[env_ids] = 0.0
        self.position_targets[env_ids] = joint_pos[:, self.position_joint_ids]
        self._expert_phase[env_ids] = 2

        # Reset per-episode RL trackers.
        self._rl_hold_steps[env_ids] = 0
        self._rl_max_contained[env_ids] = 0
        self._rl_prev_contained[env_ids] = 0
        self._rl_succeeded[env_ids] = False
        self._rl_unsafe_handoff[env_ids] = False
        self._rl_safety_failed[env_ids] = False
        self._rl_last_x_gap[env_ids] = 3.0
        self._rl_min_lip_clear[env_ids] = 1.0
        self._rl_scrape_steps[env_ids] = 0
        self._rl_ep_steps[env_ids] = 0
        self._rl_ep_return[env_ids] = 0.0
        self._wheel_material_contact_violation[env_ids] = False
        self._hopper_safety_violation[env_ids] = False
        self._out_of_bounds[env_ids] = False
        self._minimum_wheel_material_clearance_m[env_ids] = float("inf")

        # Refresh entry odometry and initial potential baselines from the written pose.
        root_local_all = self.loader.data.root_pos_w.torch[:, :2] - self.scene.env_origins[:, :2]
        # Note: loader.data updates on next sim step; use the exact written pose for reset envs.
        root_local_all = root_local_all.clone()
        root_local_all[env_ids, 0] = target_root_x
        root_local_all[env_ids, 1] = target_root_y
        yaw_all = front_heading_yaw_from_quat(
            self.loader.data.body_quat_w.torch[:, self.front_chassis_body_id]
        ).clone()
        yaw_all[env_ids] = yaw
        self._entry_odom.reset(env_ids, root_local_all, yaw_all)

        # Estimate initial lip position for potential baseline.
        self._rl_start_front_x[env_ids] = pstats["front_x"]
        self._rl_last_rem_front_x[env_ids] = pstats["front_x"]
        est_lip_x = target_root_x + self._lip_offset_x_entry
        est_lip_y = target_root_y
        if bool(self.cfg.enable_pile_face_preserve):
            approach_off = float(self.cfg.pile_face_approach_offset_m)
            target_x = torch.maximum(
                pstats["front_x"] + approach_off,
                torch.full_like(pstats["front_x"], 1.75 + self._lip_offset_x_entry),
            )
        else:
            target_x = torch.maximum(
                pstats["front_x"] + 2.40,
                torch.full_like(pstats["front_x"], 1.90 + self._lip_offset_x_entry),
            )
        target_y = pstats["front_y"]
        self._rl_prev_lip_dist[env_ids] = torch.hypot(target_x - est_lip_x, target_y - est_lip_y)
        curl_span_first = max(0.40, 0.40 - (float(self.cfg.handoff_clean_bucket_rad) - 0.08))
        curl_span_later = max(0.40, 0.40 - (float(self.cfg.handoff_clean_bucket_rad_later) - 0.08))
        curl_span_init = torch.where(
            self._rl_required_loaded[env_ids] < 6,
            torch.full_like(target_root_x, curl_span_later),
            torch.full_like(target_root_x, curl_span_first),
        )
        self._rl_prev_curl_prog[env_ids] = torch.clamp(
            (0.40 - joint_pos[:, self.bucket_joint_ids[0]]) / curl_span_init, 0.0, 1.0
        )
        self._rl_prev_boom_prog[env_ids] = torch.clamp(
            (joint_pos[:, self.boom_joint_ids[0]] - float(self.cfg.entry_boom_nominal_rad))
            / (0.34 - float(self.cfg.entry_boom_nominal_rad)),
            0.0,
            1.0,
        )
        # Initial retract/staging progress baseline matching _get_rewards().
        min_stage_x = float(self.cfg.handoff_min_root_x_m) + 0.30
        max_stage_x = float(self.cfg.handoff_max_root_x_m) - 0.30
        init_low = torch.clamp((target_root_x + 1.50) / (min_stage_x + 1.50), 0.0, 1.0)
        init_high = torch.clamp(1.0 - (target_root_x - max_stage_x) / 2.0, 0.0, 1.0)
        init_stage = torch.where(
            target_root_x < min_stage_x,
            init_low,
            torch.where(target_root_x > max_stage_x, init_high, torch.ones_like(target_root_x)),
        )
        self._rl_prev_retract_prog[env_ids] = 0.25 + 0.50 * init_stage
        self._rl_last_root_x[env_ids] = target_root_x

    def _compute_post_physics_step_state(self) -> dict[str, torch.Tensor]:
        """Refresh physics sensors, handoff hold counter, and safety flags after sim step."""
        self._compute_task_state()
        self._compute_wheel_material_state()
        remaining_frac = torch.clamp(
            1.0 - (self.episode_length_buf.float() / float(max(1, self.max_episode_length))),
            0.0,
            1.0,
        )
        _, aux = extract_privileged_obs_from_task(
            self,
            entry_odom=self._entry_odom,
            prev_action=self._rl_prev_action,
            max_contained=self._rl_max_contained,
            required_loaded=self._rl_required_loaded,
            stable_hold_steps=self._rl_hold_steps,
            required_hold_steps=self._required_hold_steps,
            remaining_time_frac=remaining_frac,
        )

        # Update exact LearnedScoopSkillAdapter verified-handoff hold counter BEFORE _get_dones().
        meets_handoff = (aux["boom_rad"] >= float(self.cfg.handoff_boom_rad)) & (
            aux["contained_count"] >= self._rl_required_loaded
        )
        self._rl_hold_steps[:] = torch.where(meets_handoff, self._rl_hold_steps + 1, 0)
        aux["meets_handoff"] = meets_handoff

        retract_m = aux["max_dx_local"] - aux["dx_local"]
        x_gap = aux["front_wheel_x_gap_m"]
        root_x = aux["root_local"][:, 0]
        root_vx_local = self.loader.data.root_lin_vel_w.torch[:, 0]
        lip_clearance_m = compute_bucket_blade_clearance_m(self)
        aux["lip_clearance_m"] = lip_clearance_m
        aux["root_vx_local"] = root_vx_local
        low_boom_mask = aux["boom_rad"] < 0.15
        self._rl_min_lip_clear[:] = torch.where(
            low_boom_mask,
            torch.minimum(self._rl_min_lip_clear, lip_clearance_m),
            self._rl_min_lip_clear,
        )
        self._rl_scrape_steps += (low_boom_mask & (lip_clearance_m < 0.005)).long()
        self._rl_ep_steps += 1
        self._rl_last_x_gap[:] = x_gap
        self._rl_last_root_x[:] = root_x
        self._rl_last_boom_rad[:] = aux["boom_rad"]
        self._rl_last_bucket_rad[:] = aux["bucket_rad"]
        self._rl_last_act_wheel[:] = self.actions[:, 0]
        self._rl_last_act_steer[:] = self.actions[:, 1]
        self._rl_last_act_boom[:] = self.actions[:, 2]
        self._rl_last_act_bucket[:] = self.actions[:, 3]
        # Track remaining pile front face outside bucket (exact SourceRecoverySetup._material_front_x()).
        pos_local = self.cubes.data.body_pos_w.torch - self.scene.env_origins.unsqueeze(1)
        px = pos_local[:, :, 0]
        py = pos_local[:, :, 1]
        rem_active = (
            (~self._credited_delivery)
            & (~self._in_hopper)
            & (~self._contained)
            & (px >= 5.6)
            & (px <= 11.3)
            & (py.abs() <= 1.9)
        )
        has_rem = rem_active.any(dim=-1)
        rem_min_x = torch.where(rem_active, px, torch.full_like(px, 11.3)).amin(dim=-1)
        circum_r = math.sqrt(3.0) * float(self.cfg.particle_collision_half_extent_m)
        rem_front_x = torch.where(has_rem, rem_min_x - circum_r, torch.full_like(rem_min_x, 7.5))
        aux["rem_front_x"] = rem_front_x
        self._rl_last_rem_front_x[:] = rem_front_x
        later_trip = self._rl_required_loaded < 6
        clean_bkt_rad = torch.where(
            later_trip,
            torch.full_like(aux["bucket_rad"], float(self.cfg.handoff_clean_bucket_rad_later)),
            torch.full_like(aux["bucket_rad"], float(self.cfg.handoff_clean_bucket_rad)),
        )
        max_bkt_cmd = torch.where(
            later_trip,
            torch.full_like(self.actions[:, 3], float(self.cfg.handoff_max_bucket_cmd_later)),
            torch.full_like(self.actions[:, 3], float(self.cfg.handoff_max_bucket_cmd)),
        )
        safe_handoff_ready = (
            (root_x >= float(self.cfg.handoff_min_root_x_m))
            & (root_x <= float(self.cfg.handoff_max_root_x_m))
            & (x_gap >= float(self.cfg.handoff_min_x_gap_m))
            & (retract_m >= float(self.cfg.handoff_min_retract_m))
            & (aux["wheel_clearance_m"] >= float(self.cfg.handoff_min_wheel_clearance_m))
            & (torch.abs(aux["steering_rad"]) <= float(self.cfg.handoff_max_steer_rad))
            & (torch.abs(aux["root_local"][:, 1]) <= float(self.cfg.handoff_max_abs_y_m))
            & (aux["bucket_rad"] <= clean_bkt_rad)
            & (aux["boom_rad"] <= float(self.cfg.handoff_max_boom_rad))
            & (self.actions[:, 0] <= float(self.cfg.handoff_max_wheel_cmd))
            & (torch.abs(self.actions[:, 1]) <= float(self.cfg.handoff_max_steer_cmd))
            & (self.actions[:, 2] >= float(self.cfg.handoff_min_boom_cmd))
            & (self.actions[:, 2] <= float(self.cfg.handoff_max_boom_cmd))
            & (self.actions[:, 3] <= max_bkt_cmd)
            & (root_vx_local <= float(self.cfg.handoff_max_forward_vx_m_s))
        )
        aux["safe_handoff_ready"] = safe_handoff_ready

        safety_bad = (
            self._wheel_material_contact_violation
            | self._hopper_safety_violation
            | self._out_of_bounds
        )
        handoff_triggered = (self._rl_hold_steps >= self._required_hold_steps) & (~safety_bad)
        self._rl_succeeded[:] = handoff_triggered & safe_handoff_ready
        self._rl_unsafe_handoff[:] = handoff_triggered & (~safe_handoff_ready)
        self._rl_safety_failed[:] = safety_bad
        self._rl_last_aux = aux
        return aux

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_post_physics_step_state()
        terminated = self._rl_succeeded | self._rl_unsafe_handoff | self._rl_safety_failed
        time_out = self.episode_length_buf >= self.max_episode_length
        return terminated, time_out

    def _get_observations(self) -> dict[str, torch.Tensor]:
        # Called both after initial reset() and after _reset_idx() at end of step().
        # Pure read-only extraction (does NOT double-count hold steps or rewards).
        self._compute_task_state()
        remaining_frac = torch.clamp(
            1.0 - (self.episode_length_buf.float() / float(max(1, self.max_episode_length))),
            0.0,
            1.0,
        )
        obs, _ = extract_privileged_obs_from_task(
            self,
            entry_odom=self._entry_odom,
            prev_action=self._rl_prev_action,
            max_contained=self._rl_max_contained,
            required_loaded=self._rl_required_loaded,
            stable_hold_steps=self._rl_hold_steps,
            required_hold_steps=self._required_hold_steps,
            remaining_time_frac=remaining_frac,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        if not self._rl_last_aux:
            self._compute_post_physics_step_state()
        aux = self._rl_last_aux
        pstats = aux["pile_stats"]

        contained = aux["contained_count"]
        max_contained_new = aux["max_contained_count"]
        boom_rad = aux["boom_rad"]
        bucket_rad = aux["bucket_rad"]
        steering_rad = aux["steering_rad"]
        wheel_clearance = aux["wheel_clearance_m"]
        lip_local = aux["lip_local"]
        dx_local = aux["dx_local"]
        max_dx_local = aux["max_dx_local"]
        root_local = aux["root_local"]
        meets_handoff = aux["meets_handoff"]
        succeeded_now = self._rl_succeeded
        safety_bad = self._rl_safety_failed

        later_trip = self._rl_required_loaded < 6
        clean_bkt_rad = torch.where(
            later_trip,
            torch.full_like(bucket_rad, float(self.cfg.handoff_clean_bucket_rad_later)),
            torch.full_like(bucket_rad, float(self.cfg.handoff_clean_bucket_rad)),
        )
        max_bkt_cmd = torch.where(
            later_trip,
            torch.full_like(self.actions[:, 3], float(self.cfg.handoff_max_bucket_cmd_later)),
            torch.full_like(self.actions[:, 3], float(self.cfg.handoff_max_bucket_cmd)),
        )

        # 1. Purely potential-based approach reward into V-cycle scoop depth + anti-empty-retreat.
        root_x = root_local[:, 0]
        if bool(self.cfg.enable_pile_face_preserve):
            anchor_front = torch.where(self._rl_scenario_tier == 0, self._rl_start_front_x, pstats["front_x"])
            target_x = torch.maximum(
                anchor_front + float(self.cfg.pile_face_approach_offset_m),
                torch.full_like(anchor_front, 1.75 + self._lip_offset_x_entry),
            )
        else:
            target_x = torch.maximum(
                pstats["front_x"] + 2.40,
                torch.full_like(pstats["front_x"], 1.90 + self._lip_offset_x_entry),
            )
        target_y = pstats["front_y"]
        lip_dist = torch.hypot(target_x - lip_local[:, 0], target_y - lip_local[:, 1])
        approach_curl_thresh = clean_bkt_rad + 0.27
        if bool(self.cfg.enable_rim_safe_payload):
            approach_active = (
                (self._rl_max_contained < self._rl_lift_gate)
                | (
                    (self._rl_max_contained < int(self.cfg.fill_highwater_cap))
                    & (bucket_rad > approach_curl_thresh)
                    & (root_x < float(self.cfg.handoff_min_root_x_m) + 0.65)
                )
            ).float()
        else:
            approach_active = (
                (self._rl_max_contained < self._rl_lift_gate)
                | ((bucket_rad > approach_curl_thresh) & (root_x < float(self.cfg.handoff_min_root_x_m) + 0.65))
            ).float()
        delta_dist = torch.clamp(self._rl_prev_lip_dist - lip_dist, -0.35, 0.35)
        r_approach = float(self.cfg.rew_approach_scale) * delta_dist * approach_active
        empty_retreat = (self._rl_max_contained == 0) & (dx_local < -0.10)
        r_empty_retreat = float(self.cfg.rew_empty_retreat_step) * empty_retreat.float()
        empty_bad_bkt = (self._rl_max_contained == 0) & (bucket_rad > 0.50)
        r_empty_bad_bkt = float(self.cfg.rew_empty_bad_bucket_step) * empty_bad_bkt.float()
        self._rl_prev_lip_dist[:] = lip_dist

        # High-margin apron-skimming shaping: keep cutting edge >= +2.5 cm above floor/apron/cheeks
        # during approach & insertion and immediately penalize wedge-stalling into the ramp lip.
        lip_clearance_m = aux["lip_clearance_m"]
        root_vx_local = aux["root_vx_local"]
        low_boom = boom_rad < 0.15
        scrape_excess = torch.clamp(
            (float(self.cfg.lip_clearance_warn_m) - lip_clearance_m) / 0.050,
            0.0,
            2.0,
        )
        r_lip_scrape = float(self.cfg.rew_lip_scrape_scale) * scrape_excess * low_boom.float()
        wedge_stall = (
            low_boom
            & (self.actions[:, 0] > 0.30)
            & (lip_clearance_m < 0.030)
            & (root_vx_local < 0.12)
            & (contained < 12)
        )
        r_wedge_stall = float(self.cfg.rew_wedge_stall_step) * wedge_stall.float()
        env_overshoot = ((self._rl_raw_action - self.actions) ** 2).sum(dim=-1)
        r_envelope = float(self.cfg.rew_envelope_overshoot) * env_overshoot

        # 2. Clean sweet-spot bucket fill shaping + anti-overheap + zero-spill carry penalty.
        cap = int(self.cfg.fill_highwater_cap)
        knee = int(self.cfg.fill_highwater_knee)
        capped_now = torch.clamp(contained, max=cap)
        capped_prev = torch.clamp(self._rl_prev_contained, max=cap)
        delta_fill = torch.clamp((capped_now - capped_prev).float(), -12.0, 12.0)
        r_fill_delta = float(self.cfg.rew_fill_delta) * delta_fill

        old_hw = self._rl_max_contained
        new_hw = max_contained_new
        low_gain = (torch.clamp(new_hw, max=knee) - torch.clamp(old_hw, max=knee)).clamp_min(0).float()
        high_gain = (
            torch.clamp(new_hw - knee, min=0, max=cap - knee)
            - torch.clamp(old_hw - knee, min=0, max=cap - knee)
        ).clamp_min(0).float()
        r_fill_hw = (
            float(self.cfg.rew_fill_highwater_low) * low_gain
            + float(self.cfg.rew_fill_highwater_high) * high_gain
        )

        # Penalize spilling stones outside the pile during retract/carry (preventing transit-path debris).
        # Shedding excess top stones back onto the pile before retracting is harmless and allowed.
        retract_m = max_dx_local - dx_local
        in_carry_or_retract = (retract_m >= 0.35) | (boom_rad >= 0.05)
        spill_drop = (self._rl_prev_contained - contained).clamp_min(0).float()
        r_spill = float(self.cfg.rew_spill_during_carry) * spill_drop * in_carry_or_retract.float()

        # Gently discourage wildly over-heaped loads (>54 stones) that spill in REVERSE_CLEAR
        # or overflow the receiving hopper on Trip 2.
        overheap_excess = (contained.float() - float(self.cfg.overheap_start_stones)).clamp_min(0.0)
        r_overheap_step = float(self.cfg.rew_overheap_step) * overheap_excess

        self._rl_prev_contained[:] = contained
        self._rl_max_contained[:] = new_hw

        # 3. Ordered 4-stage progression: deep curl -> straight retract out of stone zone -> boom lift.
        # All potentials update every step to prevent gate-crossing reward spikes.
        has_load = contained >= self._rl_required_loaded
        lift_unlocked = has_load.float()
        fill_scale = torch.clamp(contained.float() / 24.0, 0.45, float(self.cfg.fill_scale_max))

        # Saturate curl_prog at the configured carry target (-0.80 rad unified across trips).
        curl_span = torch.clamp(0.40 - (clean_bkt_rad - 0.08), min=0.40)
        curl_prog = torch.clamp((0.40 - bucket_rad) / curl_span, 0.0, 1.0)
        x_gap = aux["front_wheel_x_gap_m"]
        min_stage_x = float(self.cfg.handoff_min_root_x_m) + 0.30
        max_stage_x = float(self.cfg.handoff_max_root_x_m) - 0.30
        low_stage = torch.clamp((root_x + 1.50) / (min_stage_x + 1.50), 0.0, 1.0)
        high_stage = torch.clamp(1.0 - (root_x - max_stage_x) / 2.0, 0.0, 1.0)
        stage_x_prog = torch.where(
            root_x < min_stage_x,
            low_stage,
            torch.where(root_x > max_stage_x, high_stage, torch.ones_like(root_x)),
        )
        gap_prog = torch.clamp((x_gap + 1.0) / (float(self.cfg.handoff_min_x_gap_m) + 1.20), 0.0, 1.0)
        dist_prog = torch.clamp(retract_m / (float(self.cfg.handoff_min_retract_m) + 0.15), 0.0, 1.0)
        retract_prog = 0.25 * gap_prog + 0.25 * dist_prog + 0.50 * stage_x_prog
        boom_prog = torch.clamp(
            (boom_rad - float(self.cfg.entry_boom_nominal_rad))
            / (0.34 - float(self.cfg.entry_boom_nominal_rad)),
            0.0,
            1.0,
        )

        r_curl = (
            float(self.cfg.rew_curl_progress)
            * (curl_prog - self._rl_prev_curl_prog)
            * lift_unlocked
            * fill_scale
        )
        curled_thresh = clean_bkt_rad + 0.27
        curled_enough = (bucket_rad <= curled_thresh) & has_load & (max_dx_local >= 1.00)
        r_retract = (
            float(self.cfg.rew_retract_progress)
            * (retract_prog - self._rl_prev_retract_prog)
            * curled_enough.float()
            * fill_scale
        )
        over_retract = (
            has_load
            & (root_x < float(self.cfg.handoff_min_root_x_m) + 0.25)
            & (self.actions[:, 0] < -0.05)
        )
        r_over_retract = float(self.cfg.rew_over_retract_step) * over_retract.float()
        retract_ready = (
            has_load
            & (root_x >= float(self.cfg.handoff_min_root_x_m))
            & (root_x <= float(self.cfg.handoff_max_root_x_m))
            & (x_gap >= float(self.cfg.handoff_min_x_gap_m) - 0.10)
            & (retract_m >= float(self.cfg.handoff_min_retract_m) - 0.05)
            & (torch.abs(steering_rad) <= float(self.cfg.handoff_max_steer_rad) + 0.04)
            & (bucket_rad <= clean_bkt_rad + 0.10)
        )
        r_boom = (
            float(self.cfg.rew_boom_lift_progress)
            * (boom_prog - self._rl_prev_boom_prog)
            * retract_ready.float()
            * fill_scale
        )
        r_ready_idle = (
            float(self.cfg.rew_ready_idle_step)
            * (retract_ready & (boom_rad < 0.25)).float()
        )
        self._rl_prev_curl_prog[:] = curl_prog
        self._rl_prev_retract_prog[:] = retract_prog
        self._rl_prev_boom_prog[:] = boom_prog

        # 4. Per-step reward during SAFE verified hold, carry/lift action discipline, and premature-lift penalty.
        safe_handoff_ready = aux["safe_handoff_ready"]
        r_hold = (
            float(self.cfg.rew_hold_step)
            * (meets_handoff & safe_handoff_ready).float()
        )
        # During carry/lift/hold, keep bucket curled closed, avoid forward lunge, and keep steering straight.
        # Partial shallow bites (<18 stones with boom still low) stay unconstrained so depleted piles can re-bite.
        carrying_or_holding = has_load & (
            (boom_rad >= 0.10)
            | meets_handoff
            | ((contained >= 18) & (retract_m >= 0.40))
        )
        bad_bkt_cmd = (self.actions[:, 3] - max_bkt_cmd).clamp_min(0.0)
        bad_whl_cmd = (self.actions[:, 0] - float(self.cfg.handoff_max_wheel_cmd)).clamp_min(0.0)
        bad_str_cmd = (torch.abs(self.actions[:, 1]) - float(self.cfg.handoff_max_steer_cmd)).clamp_min(0.0)
        # Prevent both boom overshoot above transport_boom_rad (+0.42 rad) AND downward boom-dip
        # commands (< handoff_min_boom_cmd) near handoff so REVERSE_CLEAR never dips the boom.
        min_carry_boom_cmd = float(self.cfg.handoff_min_boom_cmd) + 0.02
        bad_boom_cmd = (
            (self.actions[:, 2] - 0.48).clamp_min(0.0)
            + (min_carry_boom_cmd - self.actions[:, 2]).clamp_min(0.0)
        ) * (boom_rad >= 0.20).float()
        # Brake smoothly to zero wheel speed during boom lift once already inside the staging zone.
        lift_drift_pen = (torch.abs(self.actions[:, 0]) - 0.15).clamp_min(0.0) * (
            retract_ready & (boom_rad >= 0.08)
        ).float()
        r_carry_cmd = carrying_or_holding.float() * (
            float(self.cfg.rew_carry_bad_bucket_cmd) * bad_bkt_cmd
            + float(self.cfg.rew_carry_bad_wheel_cmd) * bad_whl_cmd
            + float(self.cfg.rew_carry_bad_steer_cmd) * bad_str_cmd
            + float(self.cfg.rew_carry_bad_boom_cmd) * bad_boom_cmd
            - 0.60 * lift_drift_pen
        )
        # Penalize lifting before bucket is deep-curled OR lifting to handoff height before retract/clean posture
        # OR abort-lifting with a tiny poke load (adapts smoothly down for deeply depleted Trip 5/6 piles).
        premature_bkt_thresh = clean_bkt_rad + 0.12
        min_lift_stones = torch.minimum(
            torch.full_like(contained, 10),
            torch.clamp(self._rl_start_pile_count // 4, min=4),
        )
        premature_boom = (has_load & (
            ((boom_rad >= 0.02) & (bucket_rad > premature_bkt_thresh))
            | ((boom_rad >= 0.22) & (~safe_handoff_ready))
            | ((boom_rad >= 0.16) & (contained < min_lift_stones))
        ))
        r_premature_boom = float(self.cfg.rew_premature_boom_step) * premature_boom.float()

        # 5. Safety shaping, straight steering alignment, smoothness, and step cost.
        warn_m = float(self.cfg.wheel_clearance_warn_m)
        warn_pen = torch.clamp((warn_m - wheel_clearance) / warn_m, 0.0, 1.0)
        r_warn = float(self.cfg.rew_wheel_clearance_warn) * warn_pen
        r_steer = float(self.cfg.rew_steer_penalty) * (steering_rad ** 2)

        action_delta_sq = ((self.actions - self._rl_prev_action) ** 2).sum(dim=-1)
        r_smooth = float(self.cfg.rew_action_rate) * action_delta_sq
        self._rl_prev_action[:] = self.actions

        r_step = torch.full((self.num_envs,), float(self.cfg.rew_step_cost), device=self.device)

        # 6. Terminal rewards: safe verified handoff vs unsafe premature handoff vs safety violation vs timeout.
        remaining_frac = torch.clamp(
            1.0 - (self.episode_length_buf.float() / float(max(1, self.max_episode_length))),
            0.0,
            1.0,
        )
        clean_bkt_posture_rad = clean_bkt_rad - 0.02
        clean_bkt_posture_cmd = max_bkt_cmd - 0.03
        clean_posture = (
            (bucket_rad <= clean_bkt_posture_rad)
            & (self.actions[:, 3] <= clean_bkt_posture_cmd)
            & (self.actions[:, 0] <= 0.0)
            & (self.actions[:, 2] >= min_carry_boom_cmd)
            & (self.actions[:, 2] <= float(self.cfg.handoff_max_boom_cmd))
            & (torch.abs(self.actions[:, 1]) <= 0.12)
            & (torch.abs(root_local[:, 1]) <= 0.45)
            & (torch.abs(steering_rad) <= 0.10)
        ).float()
        r_success = succeeded_now.float() * (
            float(self.cfg.rew_success_base)
            + float(self.cfg.rew_success_per_stone)
            * torch.clamp(contained.float(), max=float(self.cfg.rew_success_stone_cap))
            + float(self.cfg.rew_overheap_handoff_per_stone) * overheap_excess
            + float(self.cfg.rew_success_clean_posture) * clean_posture
            + float(self.cfg.rew_success_time_bonus) * remaining_frac
        )
        if bool(self.cfg.enable_pile_face_preserve):
            full_pile_f = (self._rl_scenario_tier == 0).float()
            rem_front_x = aux["rem_front_x"]
            front_excess_step = (rem_front_x - float(self.cfg.pile_face_max_front_x_m)).clamp_min(0.0)
            r_pile_face_step = float(self.cfg.rew_pile_face_excess_step) * front_excess_step * full_pile_f
            handoff_thr = float(self.cfg.pile_face_handoff_front_x_m)
            face_ok = (rem_front_x <= handoff_thr).float()
            face_over = (rem_front_x - handoff_thr).clamp(0.0, 0.75)
            r_pile_face_term = (succeeded_now.float() * full_pile_f) * (
                float(self.cfg.rew_pile_face_preserve_bonus) * face_ok
                + float(self.cfg.rew_pile_face_bulldoze_penalty) * face_over
            )
        else:
            r_pile_face_step = torch.zeros_like(r_success)
            r_pile_face_term = torch.zeros_like(r_success)
        r_unsafe_term = self._rl_unsafe_handoff.float() * float(self.cfg.rew_unsafe_handoff)
        r_safety_term = safety_bad.float() * float(self.cfg.rew_safety_violation)

        timed_out = (
            (self.episode_length_buf >= self.max_episode_length)
            & (~succeeded_now)
            & (~self._rl_unsafe_handoff)
            & (~safety_bad)
        )
        r_timeout = timed_out.float() * float(self.cfg.rew_timeout_failure)

        total = (
            r_approach
            + r_empty_retreat
            + r_empty_bad_bkt
            + r_lip_scrape
            + r_wedge_stall
            + r_envelope
            + r_over_retract
            + r_fill_delta
            + r_fill_hw
            + r_spill
            + r_overheap_step
            + r_curl
            + r_retract
            + r_boom
            + r_ready_idle
            + r_hold
            + r_carry_cmd
            + r_premature_boom
            + r_warn
            + r_steer
            + r_smooth
            + r_step
            + r_pile_face_step
            + r_pile_face_term
            + r_success
            + r_unsafe_term
            + r_safety_term
            + r_timeout
        )
        total = torch.nan_to_num(total, nan=0.0, posinf=250.0, neginf=-100.0)
        self._rl_ep_return += total
        return total


__all__ = ["TwoScoopLocalRLEnv"]
