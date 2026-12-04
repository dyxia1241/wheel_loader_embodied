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

    # Policy action envelope aligned 1:1 with FixedTransferPlanner transport carry posture
    # (transport_boom_rad=+0.42 -> a[2]=+0.440, transport_first_bucket_rad=-0.82 -> a[3]=-0.812,
    # transport_later_bucket_rad=-0.45 -> a[3]=-0.496) so handoff to REVERSE_CLEAR has zero
    # mechanical hard-stop slam and zero un-curl whip on BOTH Trip 1 and Trip 2+.
    policy_max_boom_action: float = 0.440
    policy_min_bucket_action: float = -0.812
    policy_min_bucket_action_later: float = -0.496

    # Handoff verification matches LearnedScoopSkillAdapter (boom >= 0.28 rad held 0.50 s),
    # gated during RL training on V-cycle root_x staging [+0.95, +2.05 m] (matching Rule Expert
    # +1.34..+1.54 m so FixedTransferPlanner.REVERSE_CLEAR has its full 3.5-4.6 m reverse-turn
    # arc to -2.60 m), safe straight-retract clearance, deep carry curl, AND clean transport-ready
    # final action commands (zero bucket opening transient, zero boom overshoot, zero forward surge).
    handoff_boom_rad: float = 0.28
    handoff_hold_s: float = 0.50
    handoff_clean_bucket_rad: float = -0.72
    handoff_clean_bucket_rad_later: float = -0.35
    handoff_min_root_x_m: float = 0.95
    handoff_max_root_x_m: float = 2.05
    handoff_min_x_gap_m: float = 1.65
    handoff_min_retract_m: float = 0.55
    handoff_min_wheel_clearance_m: float = 0.40
    handoff_max_steer_rad: float = 0.14
    handoff_max_abs_y_m: float = 0.55
    handoff_max_wheel_cmd: float = 0.05
    handoff_max_steer_cmd: float = 0.18
    handoff_max_boom_cmd: float = 0.48
    handoff_max_boom_rad: float = 0.43
    handoff_max_bucket_cmd: float = -0.72
    handoff_max_bucket_cmd_later: float = -0.42
    handoff_min_bucket_rad: float = -0.86
    handoff_max_forward_vx_m_s: float = 0.20

    # Scenario mixture at reset (Trip 1 full + Trip 2 realistic post-Trip-1 + Trip 3 cleanup).
    prob_full_pile: float = 0.40
    prob_medium_depleted: float = 0.45
    # Remainder (0.15) is heavily depleted / off-center residual pile.
    medium_remove_range: tuple[int, int] = (32, 62)
    heavy_remove_range: tuple[int, int] = (62, 95)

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

    # Safety, premature-lift, straight-tracking, smoothness, and time costs (10 Hz / 280 steps).
    wheel_clearance_warn_m: float = 0.35
    rew_wheel_clearance_warn: float = -2.20
    rew_premature_boom_step: float = -1.20
    rew_steer_penalty: float = -0.18
    rew_unsafe_handoff: float = -65.0
    rew_safety_violation: float = -45.0
    rew_timeout_failure: float = -55.0
    rew_action_rate: float = -0.015
    rew_step_cost: float = -0.045


__all__ = ["TwoScoopLocalRLEnvCfg", "TwoScoopLocalRLSceneCfg"]
