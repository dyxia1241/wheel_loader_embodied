"""Configuration for Stage-1 Privileged-State RL Local Scoop training."""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.utils import configclass

from .two_scoop_transfer_contract import LOCAL_SCOOP_BUDGET_S
from .two_scoop_transfer_env_cfg import TwoScoopTransferEnvCfg, TwoScoopTransferSceneCfg
from .two_scoop_local_rl_obs import PRIVILEGED_OBS_DIM


@configclass
class TwoScoopLocalRLSceneCfg(TwoScoopTransferSceneCfg):
    """Multi-env GPU PhysX scene using the exact frozen V6 loader, apron, and 160 stones."""

    num_envs: int = 32
    env_spacing: float = 26.0
    replicate_physics: bool = True
    clone_in_fabric: bool = True


@configclass
class TwoScoopLocalRLEnvCfg(TwoScoopTransferEnvCfg):
    """Stage-1 privileged RL training config aligned 1:1 with frozen V6 scoop physics."""

    allow_multi_env: bool = True
    scene: TwoScoopLocalRLSceneCfg = TwoScoopLocalRLSceneCfg()

    # Exact frozen EXECUTE_SCOOP_SKILL duration (28.0 s) at 10 Hz policy rate
    # (physics_dt=1/120 s unchanged, decimation=12 -> 280 policy steps; matches
    # 3-tick action hold in 30 Hz closed-loop eval for smooth hydraulics & 3x cleaner credit).
    decimation: int = 12
    episode_length_s: float = LOCAL_SCOOP_BUDGET_S
    observation_space: int = PRIVILEGED_OBS_DIM
    state_space: int = 0
    action_space: int = 4

    # Initial startup physics settle (runs ONCE in __init__ to build the settled pile bank).
    # 20 steps at 10 Hz = 2.0 s physical settle (identical to 60 steps at 30 Hz).
    startup_settle_steps: int = 20

    # Physical local-scoop policy action envelope (unified across all trips with a positive
    # concrete apron-seam clearance cushion + straight-channel steering corridor):
    #   steer in [-0.18, +0.18] -> |steer| <= 0.11 rad (straight entry without cheek-wall drift)
    #   boom in [-0.840, +0.440] (clears the 4/14 deg apron seam while biting the rising 14 deg pile)
    #   bucket in [-0.812, +0.210] (deep carry curl to safe high-clearance skim)
    policy_max_abs_steer_action: float = 0.180
    policy_min_boom_action: float = -0.840
    policy_max_boom_action: float = 0.440
    policy_min_bucket_action: float = -0.812
    policy_min_bucket_action_later: float = -0.812
    policy_max_bucket_action: float = 0.210

    # Handoff verification matches LearnedScoopSkillAdapter (boom >= 0.28 rad held 0.50 s),
    # gated during RL training on V-cycle root_x staging [+0.95, +2.05 m] (matching Rule Expert
    # +1.34..+1.54 m so FixedTransferPlanner.REVERSE_CLEAR has its full 3.5-4.6 m reverse-turn
    # arc to -2.60 m), safe straight-retract clearance, unified deep carry curl, AND clean
    # transport-ready final action commands (including boom_cmd >= +0.14 so FixedTransferPlanner's
    # slew limiter never dips the boom during REVERSE_CLEAR).
    handoff_boom_rad: float = 0.28
    handoff_hold_s: float = 0.50
    handoff_clean_bucket_rad: float = -0.72
    handoff_clean_bucket_rad_later: float = -0.72
    handoff_min_root_x_m: float = 0.95
    handoff_max_root_x_m: float = 2.05
    handoff_min_x_gap_m: float = 1.65
    handoff_min_retract_m: float = 0.55
    handoff_min_wheel_clearance_m: float = 0.42
    handoff_max_steer_rad: float = 0.14
    handoff_max_abs_y_m: float = 0.55
    handoff_max_wheel_cmd: float = 0.05
    handoff_max_steer_cmd: float = 0.18
    handoff_min_boom_cmd: float = 0.14
    handoff_max_boom_cmd: float = 0.48
    handoff_max_boom_rad: float = 0.43
    handoff_max_bucket_cmd: float = -0.72
    handoff_max_bucket_cmd_later: float = -0.72
    handoff_min_bucket_rad: float = -0.86
    handoff_max_forward_vx_m_s: float = 0.20

    # Scenario mixture at reset covering full multi-cycle quarry depletion (Trips 1 through 6):
    # 30% Trip-1 full pile, 35% Trip-2 medium depleted, 35% Trips-3..6 deeply depleted upper apron.
    prob_full_pile: float = 0.30
    prob_medium_depleted: float = 0.35
    # Remainder (0.35) is heavily/deeply depleted residual pile higher on the 14/24 deg apron.
    medium_remove_range: tuple[int, int] = (32, 72)
    heavy_remove_range: tuple[int, int] = (72, 128)

    # Entry pose randomization around PREPARE_SOURCE_ENTRY -> EXECUTE_SCOOP_SKILL handoff
    # (covers both Trip 1 entry_x ~ -1.16 m and Trip 2 depleted entry_x ~ -0.43 m while
    # respecting ClearSourceEntryController's lateral curb/cheek corridor and rising apron floor).
    entry_lip_gap_range_m: tuple[float, float] = (0.25, 1.45)
    entry_root_x_bounds_m: tuple[float, float] = (-2.10, 3.60)
    entry_y_jitter_m: float = 0.18
    entry_y_bounds_m: tuple[float, float] = (-0.30, 0.30)
    entry_yaw_jitter_rad: float = 0.045
    entry_steering_jitter_rad: float = 0.06
    entry_boom_nominal_rad: float = -0.112
    entry_boom_jitter_rad: float = 0.015
    entry_bucket_nominal_rad: float = 0.415
    entry_bucket_jitter_rad: float = 0.045
    pile_reset_xy_jitter_m: tuple[float, float] = (0.10, 0.06)

    # Purely progress- & outcome-based 4-stage reward weights (insert -> deep curl -> V-cycle retract -> lift).
    # Rim-safe sweet-spot payload targets 34-40 clean stones/trip (68-80 total across 2 trips:
    # zero rim-overflow transit spills while beating rule expert 55.4 and ACT V2 60.4 cleanly).
    rew_approach_scale: float = 8.5
    rew_empty_retreat_step: float = -0.25
    rew_empty_bad_bucket_step: float = -0.25
    rew_over_retract_step: float = -0.85
    rew_fill_delta: float = 0.30
    rew_fill_highwater_low: float = 1.90
    rew_fill_highwater_high: float = 0.85
    fill_highwater_knee: int = 24
    fill_highwater_cap: int = 36
    fill_scale_max: float = 1.35
    overheap_start_stones: int = 38
    rew_overheap_step: float = -0.25
    rew_overheap_handoff_per_stone: float = -3.50
    rew_spill_during_carry: float = -0.90
    rew_carry_bad_bucket_cmd: float = -1.60
    rew_carry_bad_wheel_cmd: float = -2.20
    rew_carry_bad_steer_cmd: float = -0.60
    rew_carry_bad_boom_cmd: float = -2.00
    rew_carry_overcurl_rad: float = -3.00
    rew_curl_progress: float = 22.0
    rew_retract_progress: float = 28.0
    rew_boom_lift_progress: float = 34.0
    rew_ready_idle_step: float = -0.22
    rew_hold_step: float = 4.50
    rew_success_base: float = 85.0
    rew_success_per_stone: float = 2.40
    rew_success_stone_cap: int = 37
    rew_success_clean_posture: float = 22.0
    rew_success_time_bonus: float = 28.0

    # Stage 3B opt-in per-env stratified granule physics domain randomization
    # (default False preserves Stage 2D RL-v17 behavior identically).
    enable_physics_dr: bool = False
    physics_dr_light_frac: float = 0.25
    physics_dr_nominal_frac: float = 0.42
    physics_dr_light_mass_range_kg: tuple[float, float] = (2.0, 2.9)
    physics_dr_light_sf_range: tuple[float, float] = (0.18, 0.30)
    physics_dr_nominal_mass_range_kg: tuple[float, float] = (3.0, 4.1)
    physics_dr_nominal_sf_range: tuple[float, float] = (0.32, 0.50)
    physics_dr_heavy_mass_range_kg: tuple[float, float] = (4.2, 5.6)
    physics_dr_heavy_sf_range: tuple[float, float] = (0.52, 0.80)
    physics_dr_df_ratio: float = 0.76

    # Safety, high-margin apron-skimming, premature-lift, smoothness, and time costs (10 Hz / 280 steps).
    lip_clearance_warn_m: float = 0.025
    rew_lip_scrape_scale: float = -2.00
    rew_wedge_stall_step: float = -2.20
    rew_envelope_overshoot: float = -0.45
    wheel_clearance_warn_m: float = 0.42
    rew_wheel_clearance_warn: float = -3.00
    rew_premature_boom_step: float = -1.20
    rew_steer_penalty: float = -1.20
    rew_unsafe_handoff: float = -65.0
    rew_safety_violation: float = -45.0
    rew_timeout_failure: float = -55.0
    rew_action_rate: float = -0.12
    rew_step_cost: float = -0.045

    # Stage 3B opt-in multi-cycle pile-face preservation on full (Trip-1) piles:
    # prevents over-penetration bulldozing of non-slumping rough/heavy rock faces
    # past the frozen ClearSourceEntryController's reach for Trip 2.
    enable_pile_face_preserve: bool = False
    pile_face_approach_offset_m: float = 2.05
    pile_face_max_front_x_m: float = 6.80
    pile_face_handoff_front_x_m: float = 6.85
    rew_pile_face_excess_step: float = -2.50
    rew_pile_face_preserve_bonus: float = 20.0
    rew_pile_face_bulldoze_penalty: float = -55.0

    # Stage 3B-v2 opt-in rim-safe payload ceiling & deep carry-curl discipline
    # (default False preserves RL-v17 / RL-v18 / RL-v18b identically).
    enable_rim_safe_payload: bool = False


def apply_rim_safe_payload_cfg(cfg: TwoScoopLocalRLEnvCfg) -> TwoScoopLocalRLEnvCfg:
    """Apply locked Stage 3B-v2 rim-safe payload sweet spot (peak 24-27, penalize >29) & deep curl."""
    cfg.enable_rim_safe_payload = True
    cfg.fill_highwater_knee = 22
    cfg.fill_highwater_cap = 27
    cfg.fill_scale_max = 1.15
    cfg.rew_success_per_stone = 2.60
    cfg.rew_success_stone_cap = 28
    cfg.overheap_start_stones = 29
    cfg.rew_overheap_step = -0.15
    cfg.rew_overheap_handoff_per_stone = -3.50
    cfg.handoff_clean_bucket_rad = -0.76
    cfg.handoff_clean_bucket_rad_later = -0.76
    cfg.handoff_max_bucket_cmd = -0.76
    cfg.handoff_max_bucket_cmd_later = -0.76
    return cfg


__all__ = ["TwoScoopLocalRLEnvCfg", "TwoScoopLocalRLSceneCfg", "apply_rim_safe_payload_cfg"]
