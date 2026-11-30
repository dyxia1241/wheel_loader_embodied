"""Configuration for the V5 progress-conditioned granular multi-cycle task."""

from __future__ import annotations

from isaaclab.utils import configclass

from .granular_multicycle_layout import (
    COMPACT_HOPPER_CENTER_XY,
    GRANULAR_PARTICLE_LEVELS,
    PARTICLE_COUNT,
    PARTICLE_MASS_KG,
)
from .wheel_loader_granular_multicycle_scene_cfg import (
    GranularCanary80SceneCfg,
    GranularMultiCycleSceneCfg,
)
from .wheel_loader_hopper_env_cfg import WheelLoaderHopperEnvCfg


@configclass
class WheelLoaderGranularMultiCycleEnvCfg(WheelLoaderHopperEnvCfg):
    """Three scoops from one evolving 160-particle pile."""

    episode_length_s = 480.0
    observation_space = 996
    state_observation_dim = 996
    scene: GranularMultiCycleSceneCfg = GranularMultiCycleSceneCfg(
        num_envs=1,
        env_spacing=24.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    payload_levels = GRANULAR_PARTICLE_LEVELS
    pile_layer_xy_offsets = (
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    )
    pile_xy_jitter = (0.008, 0.004)
    particle_count = PARTICLE_COUNT
    particle_mass_kg = PARTICLE_MASS_KG
    bucket_target_range = (-1.04, 1.30)
    bucket_extension_start_rad = 0.70
    bucket_extended_upper_rad = 1.30
    # Use the physically supported interior for every load metric.  The former
    # broad proximity box extended below the floor plate and outside the side
    # walls, so material under the bucket could be reported as contained.
    bucket_local_x_range = (0.20, 2.15)
    bucket_local_abs_y_max = 1.25
    bucket_local_z_range = (-0.30, 0.62)
    capture_core_local_x_range = (0.20, 2.15)
    # The 2.80 m research bucket leaves a physically supported center band of
    # about +/-1.25 m after particle half-extent and side-wall margin.
    capture_core_abs_y_max = 1.25
    # Retained particles rest on the bucket plate near local z=-0.265 m after
    # curl.  The old -0.12 m floor excluded physically supported material.
    capture_core_local_z_range = (-0.30, 0.62)
    # Do not begin the first seal while material is only balanced on the lip.
    # The retention canary verifies the inner pocket through x=1.25 m; allow a
    # small transition margin while requiring the trigger load to lie well
    # behind the 2.15 m cutting edge.
    expert_capture_trigger_local_x_range = (0.35, 1.55)
    target_cycles = 3
    minimum_success_cubes = 8
    cycle_minimum_success_cubes = (8, 4, 4)
    expert_capture_trigger_cubes = 8
    minimum_pickup_ready_cubes = 16
    minimum_delivered_cubes = 5
    cycle_minimum_delivered_cubes = (5, 2, 2)
    maximum_residual_particles = 4
    cycle_maximum_residual_particles = (4, 2, 2)
    maximum_out_of_bounds_particles = 16
    delivery_hold_s = 0.45
    delivered_speed_max = 0.45
    delivered_center_height_max = 1.60
    success_height = 1.42

    hopper_center_xy = COMPACT_HOPPER_CENTER_XY
    expert_settle_s = 2.50
    expert_feed_timeout_s = 4.00
    # Pitch the first cutting plate down far enough to enter below the settled
    # particle centers.  The previous 0.58-rad pose let ground material pass
    # underneath the sloped plate before the curl began.
    expert_first_open_bucket_rad = 0.72
    expert_source_open_bucket_rad = 0.48
    expert_source_lowered_boom_rad = -0.08
    expert_source_travel_bucket_rad = 0.58
    expert_source_open_boom_rad = 0.18
    expert_source_crossing_boom_rad = 0.10
    expert_approach_timeout_s = 18.00
    expert_depleted_approach_timeout_s = 7.00
    expert_source_clearance_curl_s = 3.00
    expert_curl_timeout_s = 12.00
    expert_first_penetration_m = 0.55
    expert_first_penetration_speed = 0.82
    # After the first cut, the pile is lower and no longer packs material into
    # the bucket.  Drive through the loose face with an open bucket, then curl
    # in place before lifting.
    expert_depleted_penetration_m = 0.55
    expert_third_penetration_m = 0.65
    expert_depleted_penetration_timeout_s = 8.00
    expert_depleted_open_insert_s = 3.00
    expert_depleted_open_insert_speed = 0.65
    expert_depleted_curl_min_s = 6.50
    expert_capture_confirm_s = 0.40
    expert_depleted_capture_confirm_s = 1.20
    expert_first_secure_load_s = 0.80
    expert_secure_load_s = 1.00
    # Later cuts are no longer pressure-packed by a full pile.  Hold the base
    # still during the initial closing interval; even a small reverse motion
    # drains the shallow third-cut payload over the cutting plate.
    expert_secure_retreat_speed = 0.0
    expert_secure_boom_offset_rad = 0.0
    # Keep the cutting edge low for the short secure interval, then lift in
    # place before beginning the transfer route.
    expert_secure_boom_range = (-0.10, -0.10)
    expert_granular_closed_bucket_rad = -0.82
    expert_first_capture_bucket_rad = 0.35
    expert_first_capture_bucket_target_rad = 0.30
    expert_first_capture_bucket_velocity_limit_rad_s = 0.16
    # Once the lip first meets material, crowd slowly while pre-curling so the
    # load moves into the verified inner pocket before the full seal begins.
    expert_first_capture_crowd_speed = 0.22
    expert_first_capture_crowd_boom_rad = -0.08
    # Phase 3 raises the plate only after the inner-pocket trigger is stable.
    expert_first_capture_lift_command = 0.08
    expert_first_secure_boom_command = 0.45
    expert_first_breakout_retreat_speed = -0.12
    # A depleted pile initially rests on the cutting plate rather than being
    # pressure-packed into the bucket.  Preserve a guarded angle while a
    # short low breakout separates the payload from the pile face.
    expert_depleted_closed_bucket_rad = -0.45
    expert_depleted_lift_bucket_rad = -0.45
    expert_depleted_preload_boom_rad = -0.05
    expert_depleted_preload_speed = 0.28
    expert_depleted_preload_tolerance_rad = 0.08
    expert_capture_closed_tolerance_rad = 0.12
    expert_retry_limit = 3
    expert_depleted_retry_retreat_m = 0.50
    expert_later_retry_entry_offset_m = 0.0
    expert_stage_later_load = False
    expert_later_secure_load_s = 2.25
    expert_later_preload_boom_rad = -0.025
    expert_later_secure_boom_rad = 0.015
    expert_lift_before_curl = False
    expert_later_breakout_boom_rad = 0.12
    expert_later_breakout_s = 1.20
    expert_later_pitch_compensation = 0.70
    expert_later_cleanup_scoops = False
    expert_later_crowd_s = 0.0
    expert_later_crowd_speed = 0.18
    expert_later_cleanup_minimum_lifted = 2
    expert_later_cleanup_max_root_x = 2.55
    expert_lift_retreat_speed = -0.18
    expert_depleted_lift_retreat_speed = 0.0
    expert_load_check_s = 0.30
    expert_reverse_timeout_s = 2.50
    expert_retry_approach_timeout_s = 5.00
    expert_retry_curl_timeout_s = 5.50
    expert_third_open_bucket_rad = 0.85
    expert_third_toe_insert_s = 1.50
    expert_third_toe_insert_speed = 0.20
    expert_third_toe_insert_boom_rad = 0.10
    expert_third_capture_drive_speed = 0.65
    expert_third_breakout_capture_s = 1.50
    expert_third_breakout_fallback_s = 4.00
    # A sparse third cut first closes slowly around the measured core while
    # holding the cutting plate at the capture height.  Only after that load
    # has settled does the expert command the full breakout lift.
    expert_third_capture_settle_s = 2.75
    expert_third_capture_bucket_rad = 0.25
    expert_third_capture_boom_rad = 0.08
    expert_third_capture_bucket_velocity_limit_rad_s = 0.16
    expert_third_secure_load_s = 5.50
    expert_third_breakout_boom_rad = 0.42
    expert_third_bucket_velocity_limit_rad_s = 0.30
    expert_third_breakout_boom_action_delta_limit = 1.00
    expert_third_breakout_bucket_action_delta_limit = 1.00
    expert_reverse_clear_timeout_s = 5.50
    # Back diagonally into the clean lane before turning toward the receiver.
    # The wider first bite can shed edge particles near the source apron, so a
    # shallow -0.45 m clearance leaves the front tire envelope too close.
    expert_reverse_clear_y = -1.20
    expert_turn_timeout_s = 10.0
    expert_receiver_approach_timeout_s = 18.0
    expert_dump_timeout_s = 4.0
    expert_dump_retry_limit = 2
    expert_redump_settle_s = 1.0
    expert_dump_shake_s = 4.0
    expert_dump_shake_bucket_rad = 0.35
    expert_dump_shake_half_period_s = 0.65
    expert_dump_action_delta_limit = 0.050
    bucket_scoop_velocity_limit_rad_s = 0.40
    bucket_dump_velocity_limit_rad_s = 1.20
    bucket_scoop_effort_limit_nm = 40000.0
    expert_third_bucket_effort_limit_nm = 80000.0
    # Aim through the nearby low receiver at a virtual point behind it.  The
    # short entry leg keeps unloading auxiliary to the scoop study.
    expert_receiver_navigation_target_xy = (7.80, -10.10)
    expert_receiver_entry_waypoint_xy = (5.50, -3.40)
    # Leave the entry waypoint while there is still enough room to rotate onto
    # the receiver centerline.  Waiting until -2.40 m can cross the 0.30 m
    # chassis hard gate before the compact receiver alignment is complete.
    expert_receiver_first_entry_switch_y = -1.60
    # Switch to the deep receiver target before the bucket can touch the
    # upstream wall.  Later-cycle approaches otherwise arrive too shallow.
    expert_receiver_entry_switch_y = -1.00
    # The compact receiver needs the loader to finish a tighter turn than V4.
    # V5's isolated 40 kN m wheel drive can sustain the full articulation
    # command while carrying the granular load.
    expert_receiver_steering_limit_rad = 0.48
    expert_receiver_alignment_rad = 0.25
    # The receiver is 4.24 m wide internally.  Permit unloading from a guarded
    # oblique pose once the payload is centered in front of it; continuing to
    # chase a 20-degree heading error can consume the chassis stop margin.
    expert_receiver_dump_alignment_rad = 0.50
    expert_receiver_turn_speed = 0.65
    expert_receiver_approach_speed = 0.48
    expert_receiver_unstick_reverse_s = 1.60
    expert_receiver_unstick_total_s = 4.00
    expert_receiver_unstick_reverse_speed = -0.65
    expert_receiver_unstick_forward_speed = 0.90
    wheel_differential_gain = 0.35
    expert_transport_boom_rad = 0.42
    expert_payload_inset_m = 0.35
    expert_receiver_clearance_dump_m = 0.90
    expert_receiver_later_clearance_dump_m = 0.45
    expert_receiver_release_clearance_m = 2.50
    expert_receiver_completion_clearance_m = 2.45
    expert_receiver_separation_speed = -0.65
    expert_receiver_separation_boom_rad = 0.42
    expert_receiver_separation_bucket_rad = 0.35
    expert_retreat_after_dump_s = 2.4
    expert_return_straighten_s = 1.50
    expert_return_steering_limit_rad = 0.28
    expert_return_timeout_s = 30.0
    expert_source_return_target_xy = (-3.00, 0.00)
    expert_source_return_tolerance_m = 0.55
    expert_source_return_gate_x = -2.45
    expert_source_return_lateral_max_m = 0.55
    expert_source_alignment_waypoint_xy = (0.20, 0.00)
    expert_source_lane_max_abs_y = 0.35
    expert_source_alignment_lateral_m = 0.35
    expert_source_alignment_gate_x = -0.75
    expert_source_alignment_rad = 0.20
    expert_source_align_speed = 0.75
    expert_source_align_reverse_speed = -0.55
    expert_source_align_steering_gain = 1.60
    expert_source_align_rear_gain = 0.50
    expert_source_align_steering_limit_rad = 0.35
    expert_source_lane_steering_enabled = False
    expert_source_lane_lookahead_m = 5.00
    expert_source_lane_steering_gain = 1.20
    expert_source_lane_steering_limit_rad = 0.30
    expert_hold_captured_preload = False
    expert_second_capture_staged = False
    # The accelerated low-pile controller is deliberately opt-in.  The
    # three-cycle research contract keeps the validated generic controller;
    # only the fixed two-cycle feasibility profile may latch a measured
    # second load early and perform one bounded re-localization.
    expert_second_one_pass_enabled = False
    expert_repeat_source_alignment = False
    expert_repeated_source_reverse_gate_x = -3.50
    expert_second_capture_confirm_s = 0.20
    expert_second_max_relocalizations = 1
    expert_second_straighten_speed = -0.35
    expert_second_entry_straighten_speed = -0.35
    expert_second_entry_forward_speed = 0.35
    expert_second_approach_x = -0.50
    expert_second_penetration_m = 0.90
    expert_second_curl_drive_speed = 0.0
    # Aim the second cut at the measured retained-pile centroid.  A root-lane
    # offset combined with a loose heading gate put the bucket roughly 1.26 m
    # off centre after the first delivery, leaving material beside the bucket
    # even though the root pose itself passed the old gate.  The tighter
    # front/rear alignment keeps the long loader nose inside the source lane;
    # wheel/material contact remains a hard run-time gate.
    expert_second_root_lane_offset_y = 0.00
    # Keep the bucket center within less than one 0.25 m particle width of the
    # measured pile centroid.  The closed-loop fixed-seed pose settles at
    # 0.191 m with zero wheel/material contact, so 0.20 m captures the physical
    # resolution without weakening any load or delivery requirement.
    expert_second_lateral_alignment_m = 0.20
    expert_second_heading_alignment_rad = 0.10
    expert_second_rear_alignment_rad = 0.15
    expert_second_rear_alignment_hysteresis_rad = 0.05
    expert_second_articulation_alignment_rad = 0.28
    expert_second_source_align_steering_gain = 2.40
    expert_second_source_align_steering_limit_rad = 0.45
    expert_second_capture_boom_rad = 0.20
    expert_second_capture_bucket_rad = 0.35
    expert_second_capture_boom_tolerance_rad = 0.05
    expert_second_preload_boom_rad = -0.05
    # The fixed two-cycle controller first closes the shallow retry payload at
    # cutting height, then raises it.  In v36, lifting immediately at the
    # latched 0.53 rad angle reduced a verified 7-particle load to 3.
    expert_second_secure_load_s = 1.50
    expert_second_secure_bucket_rad = 0.20
    expert_second_secure_bucket_tolerance_rad = 0.05
    expert_source_rear_alignment_rad = 0.08
    expert_source_reverse_align_min_s = 1.50
    expert_source_reverse_align_gate_x = -4.50
    expert_source_align_timeout_s = 30.0
    expert_cycle_reset_s = 15.0
    expert_third_cycle_reset_s = 30.0
    expert_dump_boom_rad = 0.30
    expert_later_dump_boom_rad = 0.30
    expert_later_separation_bucket_rad = 1.28
    expert_dump_bucket_rad = 1.28
    expert_action_delta_limits = (0.16, 0.060, 0.024, 0.024)

    # Conservative cylinder-versus-particle geometry used as a hard research
    # gate.  A successful scoop may touch material with the bucket only.
    wheel_radius_m = 0.80
    wheel_collision_half_width_m = 0.15
    particle_collision_half_extent_m = 0.115
    wheel_material_guard_m = 0.03
    terminate_on_wheel_material_contact = True


@configclass
class WheelLoaderGranularCanary80EnvCfg(WheelLoaderGranularMultiCycleEnvCfg):
    """One-cycle 80-particle resource and mechanics canary.

    The half-inventory profile checks the sparse-pile path with a three-particle
    load.  Formal 160-particle runs retain independent eight-particle scoop and
    five-particle delivery gates.
    """

    episode_length_s = 120.0
    observation_space = 516
    state_observation_dim = 516
    scene: GranularCanary80SceneCfg = GranularCanary80SceneCfg(
        num_envs=1,
        env_spacing=24.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    payload_levels = GRANULAR_PARTICLE_LEVELS[:80]
    particle_count = 80
    target_cycles = 1
    minimum_success_cubes = 3
    cycle_minimum_success_cubes = (3,)
    expert_capture_trigger_cubes = 4
    minimum_pickup_ready_cubes = 12
    minimum_delivered_cubes = 3
    cycle_minimum_delivered_cubes = (3,)
    maximum_residual_particles = 3
    cycle_maximum_residual_particles = (3,)
    maximum_out_of_bounds_particles = 4


@configclass
class WheelLoaderGranularFeasibility160EnvCfg(WheelLoaderGranularMultiCycleEnvCfg):
    """Minimal two-cycle profile derived from the 160-particle contract."""

    # The fixed-seed route reaches its second dump at roughly 356 s.  Keep a
    # bounded margin for physical settling and the delivery hold check.
    episode_length_s = 390.0
    target_cycles = 2
    # Start the three-point correction with the bucket still clear of the
    # retained pile.  At -1.00 m the steering loop reduced the front-heading
    # error, but the cutting edge was already material-constrained and the
    # rear frame could no longer converge.
    expert_source_alignment_gate_x = -1.50
    # Enter the bounded three-point correction before the bucket reaches the
    # retained pile.  This is only the coarse hand-off window; the second cut
    # still has to satisfy the tighter 0.20 m / 0.10 rad acceptance gate.
    expert_source_alignment_lateral_m = 0.30
    # The guarded second entry spends the first three seconds reopening the
    # bucket above the trough sill.  The remaining four seconds were not
    # enough to traverse the last 0.27 m under particle contact, so keep the
    # original motion and safety gates but give the approach a bounded margin.
    expert_depleted_approach_timeout_s = 11.00
    expert_cycle_reset_s = 40.0
    expert_source_lane_steering_enabled = True
    expert_hold_captured_preload = True
    expert_second_capture_staged = True
    expert_second_one_pass_enabled = True
    expert_second_max_relocalizations = 1
    cycle_minimum_success_cubes = (6, 4)
    cycle_minimum_delivered_cubes = (5, 2)
    cycle_maximum_residual_particles = (4, 2)


__all__ = [
    "WheelLoaderGranularCanary80EnvCfg",
    "WheelLoaderGranularFeasibility160EnvCfg",
    "WheelLoaderGranularMultiCycleEnvCfg",
]
