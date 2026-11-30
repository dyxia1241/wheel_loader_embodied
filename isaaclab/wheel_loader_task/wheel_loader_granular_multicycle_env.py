"""V5 progress-conditioned granular multi-cycle wheel-loader task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply

from .granular_multicycle_layout import (
    compact_hopper_layout,
)
from .gravity_feed_layout import FEED_ZONE_X_RANGE, PICKUP_ZONE_X_RANGE
from .wheel_loader_hopper_env import WheelLoaderHopperEnv

if TYPE_CHECKING:
    from .wheel_loader_granular_multicycle_env_cfg import (
        WheelLoaderGranularMultiCycleEnvCfg,
    )


EXPERT_PHASE_NAMES = (
    "feed_settle",
    "approach_source",
    "penetrate_and_curl",
    "seal_and_capture_check",
    "reverse_retry",
    "retry_approach",
    "retry_curl",
    "lift_and_load_recheck",
    "reverse_clear",
    "turn_to_receiver",
    "approach_receiver",
    "empty_bucket",
    "delivery_settle",
    "reverse_from_receiver",
    "return_to_source",
    "align_with_source",
    "cycle_reset",
    "complete",
)


class WheelLoaderGranularMultiCycleEnv(WheelLoaderHopperEnv):
    """Perform three measured scoops without resetting the evolving pile."""

    cfg: WheelLoaderGranularMultiCycleEnvCfg
    supported_particle_counts = (80, 160)
    supported_cycle_slots = (1, 2, 3)

    @staticmethod
    def _resolve_hopper_layout(
        cfg: WheelLoaderGranularMultiCycleEnvCfg,
    ) -> dict[str, tuple[float, ...] | float]:
        del cfg
        return compact_hopper_layout()

    def _compute_hopper_state(self) -> None:
        """Prioritize stable receiver contact over overlapping bucket proxies."""

        super()._compute_hopper_state()
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        cube_speed = torch.linalg.vector_norm(self._cube_velocities, dim=-1)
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

    def __init__(
        self,
        cfg: WheelLoaderGranularMultiCycleEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        if int(cfg.particle_count) not in self.supported_particle_counts:
            raise ValueError(f"Unsupported particle count: {cfg.particle_count}.")
        if int(cfg.target_cycles) not in self.supported_cycle_slots:
            raise ValueError(f"Unsupported cycle capacity: {cfg.target_cycles}.")
        super().__init__(cfg, render_mode, **kwargs)
        if self.cubes.num_bodies != int(cfg.particle_count):
            raise ValueError("V5 particle inventory differs from its configuration.")
        wheel_names = [self.loader.joint_names[index] for index in self.wheel_joint_ids]
        self._left_wheel_columns = tuple(
            index for index, name in enumerate(wheel_names) if "left" in name
        )
        self._right_wheel_columns = tuple(
            index for index, name in enumerate(wheel_names) if "right" in name
        )
        if len(self._left_wheel_columns) != 2 or len(self._right_wheel_columns) != 2:
            raise ValueError("V5 differential drive requires two left and two right wheels.")

        cycles = int(cfg.target_cycles)
        particles = int(cfg.particle_count)
        self._cycle_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._cycle_armed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._cycle_started = torch.zeros_like(self._cycle_armed)
        self._cycle_delivery_hold = torch.zeros_like(self._cycle_count)
        self._dump_retry_count = torch.zeros_like(self._cycle_count)
        self._cycle_start_step = torch.zeros_like(self._cycle_count)
        self._cycle_peak_contained = torch.zeros_like(self._cycle_count)
        self._cycle_peak_lifted = torch.zeros_like(self._cycle_count)
        self._cycle_energy_j = torch.zeros(self.num_envs, device=self.device)
        self._cycle_action_abs = torch.zeros(
            (self.num_envs, self.cfg.action_space), device=self.device
        )
        self._cycle_action_variation = torch.zeros_like(self._cycle_action_abs)
        self._cycle_source_start = torch.zeros_like(self._cycle_count)
        self._cycle_pile_height_start = torch.zeros(self.num_envs, device=self.device)
        self._cycle_source_lane_y = torch.zeros(self.num_envs, device=self.device)
        self._cycle_spill_start = torch.zeros_like(self._cycle_count)
        self._cycle_carried_in = torch.zeros_like(self._cycle_count)
        self._credited_delivery = torch.zeros(
            (self.num_envs, particles), dtype=torch.bool, device=self.device
        )

        shape = (self.num_envs, cycles)
        self._cycle_loaded_particles = torch.zeros(shape, dtype=torch.long, device=self.device)
        self._cycle_delivered_particles = torch.zeros_like(self._cycle_loaded_particles)
        self._cycle_spilled_particles = torch.zeros_like(self._cycle_loaded_particles)
        self._cycle_carried_in_particles = torch.zeros_like(
            self._cycle_loaded_particles
        )
        self._cycle_source_particles_start = torch.zeros_like(self._cycle_loaded_particles)
        self._cycle_source_particles_end = torch.zeros_like(self._cycle_loaded_particles)
        self._cycle_duration_s = torch.zeros(shape, device=self.device)
        self._cycle_energy_j_log = torch.zeros(shape, device=self.device)
        self._cycle_pile_height_start_log = torch.zeros(shape, device=self.device)
        self._cycle_pile_height_end_log = torch.zeros(shape, device=self.device)
        self._cycle_action_abs_log = torch.zeros(
            (*shape, self.cfg.action_space), device=self.device
        )
        self._cycle_action_variation_log = torch.zeros_like(self._cycle_action_abs_log)
        self._cycle_approach_x_log = torch.zeros(shape, device=self.device)
        self._cycle_approach_speed_log = torch.zeros(shape, device=self.device)
        self._cycle_penetration_x_log = torch.zeros(shape, device=self.device)
        self._cycle_curl_speed_log = torch.zeros(shape, device=self.device)
        self._cycle_curl_boom_log = torch.zeros(shape, device=self.device)
        self._cycle_source_lane_y_log = torch.zeros(shape, device=self.device)
        self._cycle_dump_retries_log = torch.zeros_like(
            self._cycle_loaded_particles
        )
        self._expert_profile_recorded = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self._expert_cycle_seen = torch.zeros_like(self._cycle_count)
        # Once the first cut has physically trapped enough material, keep the
        # breakout command active while the bucket closes.  Re-evaluating the
        # trigger every frame makes a wide bucket surge forward again whenever
        # one particle briefly leaves the strict capture core.
        self._first_breakout_latched = torch.zeros_like(self._cycle_armed)
        self._second_capture_latched = torch.zeros_like(self._cycle_armed)
        self._second_source_straightened = torch.zeros_like(self._cycle_armed)
        self._second_entry_straightening = torch.zeros_like(self._cycle_armed)
        self._second_entry_rear_aligned = torch.zeros_like(self._cycle_armed)
        self._second_one_pass_failed = torch.zeros_like(self._cycle_armed)
        self._second_capture_bucket_target = torch.full(
            (self.num_envs,),
            float(cfg.expert_second_capture_bucket_rad),
            device=self.device,
        )
        self._capture_stable_count = torch.zeros_like(self._cycle_count)
        self._lift_stable_count = torch.zeros_like(self._cycle_count)
        self._later_lift_start_boom = torch.zeros_like(self._cycle_source_lane_y)
        self._later_capture_start_step = torch.full_like(self._cycle_count, -1)
        self._receiver_unstick_start_step = torch.full_like(self._cycle_count, -1)
        self._wheel_material_contact_violation = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._wheel_material_contact_particle_count = torch.zeros_like(
            self._cycle_count
        )
        self._max_wheel_material_contact_particle_count = torch.zeros_like(
            self._cycle_count
        )
        self._minimum_wheel_material_clearance_m = torch.full(
            (self.num_envs,), float("inf"), device=self.device
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Map the 4-D action to a bounded four-wheel differential target."""

        super()._pre_physics_step(actions)
        # Keep the validated 0.4 rad/s scoop dynamics intact, then unlock the
        # V5-only 1.2 rad/s range solely while physically shaking out a load.
        # Updating the solver limit here avoids changing pile interaction and
        # breakout timing during the scoop portion of the same episode.
        dump_phase = (self._expert_phase == 11) | (self._expert_phase == 12)
        third_breakout_phase = (
            (self._cycle_count >= 2)
            & ((self._expert_phase == 6) | (self._expert_phase == 7))
        )
        third_capture_settle_phase = (
            (self._cycle_count >= 2)
            & (self._expert_phase == 7)
            & (
                self.episode_length_buf.long() - self._expert_phase_start_step
                < round(self.cfg.expert_third_capture_settle_s / self.step_dt)
            )
        )
        first_capture_close_phase = (
            (self._cycle_count == 0)
            & (
                (
                    (self._expert_phase == 2)
                    & self._first_breakout_latched
                )
                | (self._expert_phase == 3)
            )
        )
        bucket_velocity_limit = torch.where(
            dump_phase,
            torch.full_like(
                self._expert_phase,
                self.cfg.bucket_dump_velocity_limit_rad_s,
                dtype=torch.float32,
            ),
            torch.full_like(
                self._expert_phase,
                self.cfg.bucket_scoop_velocity_limit_rad_s,
                dtype=torch.float32,
            ),
        )
        bucket_velocity_limit = torch.where(
            third_breakout_phase,
            torch.full_like(
                self._expert_phase,
                self.cfg.expert_third_bucket_velocity_limit_rad_s,
                dtype=torch.float32,
            ),
            bucket_velocity_limit,
        ).unsqueeze(-1)
        bucket_velocity_limit = torch.where(
            third_capture_settle_phase.unsqueeze(-1),
            torch.full_like(
                bucket_velocity_limit,
                self.cfg.expert_third_capture_bucket_velocity_limit_rad_s,
            ),
            bucket_velocity_limit,
        )
        bucket_velocity_limit = torch.where(
            first_capture_close_phase.unsqueeze(-1),
            torch.full_like(
                bucket_velocity_limit,
                self.cfg.expert_first_capture_bucket_velocity_limit_rad_s,
            ),
            bucket_velocity_limit,
        )
        self.loader.write_joint_velocity_limit_to_sim_index(
            limits=bucket_velocity_limit,
            joint_ids=self.bucket_joint_ids,
        )
        bucket_effort_limit = torch.where(
            third_breakout_phase,
            torch.full_like(
                self._expert_phase,
                self.cfg.expert_third_bucket_effort_limit_nm,
                dtype=torch.float32,
            ),
            torch.full_like(
                self._expert_phase,
                self.cfg.bucket_scoop_effort_limit_nm,
                dtype=torch.float32,
            ),
        ).unsqueeze(-1)
        self.loader.write_joint_effort_limit_to_sim_index(
            limits=bucket_effort_limit,
            joint_ids=self.bucket_joint_ids,
        )
        steering_limit = max(abs(value) for value in self.cfg.steering_target_range)
        turn = torch.clamp(
            self.position_targets[:, 0] / steering_limit,
            min=-1.0,
            max=1.0,
        )
        gain = float(self.cfg.wheel_differential_gain)
        left_scale = (1.0 - gain * turn).unsqueeze(-1)
        right_scale = (1.0 + gain * turn).unsqueeze(-1)
        self.wheel_targets[:, self._left_wheel_columns] *= left_scale
        self.wheel_targets[:, self._right_wheel_columns] *= right_scale
        wheel_min, wheel_max = self.cfg.wheel_target_range
        self.wheel_targets.clamp_(min=wheel_min, max=wheel_max)

        # Preserve the validated linear map through 0.70 rad.  The final
        # action sliver controls the V5-only 60-degree dump extension, so the
        # scoop, curl, and transport commands retain their original values.
        bucket_min, bucket_max = self.cfg.bucket_target_range
        extension_start_action = 2.0 * (
            self.cfg.bucket_extension_start_rad - bucket_min
        ) / (bucket_max - bucket_min) - 1.0
        extension_fraction = torch.clamp(
            (self.actions[:, 3] - extension_start_action)
            / (1.0 - extension_start_action),
            min=0.0,
            max=1.0,
        )
        extended_target = self.cfg.bucket_extension_start_rad + (
            extension_fraction
            * (
                self.cfg.bucket_extended_upper_rad
                - self.cfg.bucket_extension_start_rad
            )
        )
        self.position_targets[:, 2] = torch.where(
            self.actions[:, 3] > extension_start_action,
            extended_target,
            self.position_targets[:, 2],
        )

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        if not hasattr(self, "_cycle_count"):
            return
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        for tensor in (
            self._cycle_count,
            self._cycle_delivery_hold,
            self._dump_retry_count,
            self._cycle_start_step,
            self._cycle_peak_contained,
            self._cycle_peak_lifted,
            self._cycle_source_start,
            self._cycle_spill_start,
            self._cycle_carried_in,
            self._expert_cycle_seen,
            self._capture_stable_count,
            self._lift_stable_count,
            self._wheel_material_contact_particle_count,
            self._max_wheel_material_contact_particle_count,
        ):
            tensor[env_ids] = 0
        self._receiver_unstick_start_step[env_ids] = -1
        for tensor in (
            self._cycle_armed,
            self._cycle_started,
            self._first_breakout_latched,
            self._second_capture_latched,
            self._second_source_straightened,
            self._second_entry_straightening,
            self._second_entry_rear_aligned,
            self._second_one_pass_failed,
            self._wheel_material_contact_violation,
        ):
            tensor[env_ids] = False
        self._minimum_wheel_material_clearance_m[env_ids] = float("inf")
        for tensor in (
            self._cycle_energy_j,
            self._cycle_pile_height_start,
            self._cycle_source_lane_y,
            self._second_capture_bucket_target,
            self._cycle_action_abs,
            self._cycle_action_variation,
            self._credited_delivery,
            self._cycle_loaded_particles,
            self._cycle_delivered_particles,
            self._cycle_spilled_particles,
            self._cycle_carried_in_particles,
            self._cycle_source_particles_start,
            self._cycle_source_particles_end,
            self._cycle_duration_s,
            self._cycle_energy_j_log,
            self._cycle_pile_height_start_log,
            self._cycle_pile_height_end_log,
            self._cycle_action_abs_log,
            self._cycle_action_variation_log,
            self._cycle_approach_x_log,
            self._cycle_approach_speed_log,
            self._cycle_penetration_x_log,
            self._cycle_curl_speed_log,
            self._cycle_curl_boom_log,
            self._cycle_source_lane_y_log,
            self._cycle_dump_retries_log,
        ):
            tensor[env_ids] = 0
        self._second_capture_bucket_target[env_ids] = float(
            self.cfg.expert_second_capture_bucket_rad
        )
        self._expert_profile_recorded[env_ids] = False

    def _source_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        source_mask = (
            (cube_local[..., 0] >= PICKUP_ZONE_X_RANGE[0] - 0.30)
            & (cube_local[..., 0] <= FEED_ZONE_X_RANGE[1] + 0.35)
            & (torch.abs(cube_local[..., 1]) <= 1.55)
            & (cube_local[..., 2] >= 0.0)
            & (cube_local[..., 2] <= 2.8)
            & (~self._contained)
            & (~self._credited_delivery)
        )
        source_count = source_mask.sum(dim=-1)
        heights = torch.where(
            source_mask, cube_local[..., 2], torch.full_like(cube_local[..., 2], -1.0)
        )
        pile_height = torch.clamp(heights.max(dim=-1).values, min=0.0)
        return source_count, pile_height

    def _compute_wheel_material_state(self) -> None:
        """Conservatively reject particles entering any tire collision envelope."""

        wheel_centers = self.loader.data.body_pos_w.torch[:, self.wheel_body_ids]
        delta = self._cube_positions.unsqueeze(2) - wheel_centers.unsqueeze(1)
        radial_xz = torch.linalg.vector_norm(delta[..., (0, 2)], dim=-1)
        particle_half = float(self.cfg.particle_collision_half_extent_m)
        radial_clearance = radial_xz - (
            float(self.cfg.wheel_radius_m) + (2.0**0.5) * particle_half
        )
        lateral_clearance = torch.abs(delta[..., 1]) - (
            float(self.cfg.wheel_collision_half_width_m) + particle_half
        )
        # A cylinder and particle are separated when either the radial or the
        # axial interval is clear.  max() is therefore a conservative signed
        # pair clearance for the finite wheel cylinder.
        pair_clearance = torch.maximum(radial_clearance, lateral_clearance)
        current_minimum = pair_clearance.amin(dim=(1, 2))
        self._minimum_wheel_material_clearance_m[:] = torch.minimum(
            self._minimum_wheel_material_clearance_m, current_minimum
        )
        contact_pairs = pair_clearance <= float(self.cfg.wheel_material_guard_m)
        contact_particles = contact_pairs.any(dim=-1)
        contact_count = contact_particles.sum(dim=-1)
        self._wheel_material_contact_particle_count[:] = contact_count
        self._max_wheel_material_contact_particle_count[:] = torch.maximum(
            self._max_wheel_material_contact_particle_count, contact_count
        )
        self._wheel_material_contact_violation[:] |= contact_count > 0

    def _pickup_lane_target_y(self) -> torch.Tensor:
        """Return the lateral center of material currently reachable by the bucket.

        Later scoops must not reuse a fixed centerline after the pile has flowed
        sideways.  The privileged expert therefore latches the centroid of the
        low, front pickup bank at the start of each cycle.  The target remains
        bounded well inside the 2.5 m channel and is used only for vehicle
        alignment; no particle state is modified.
        """

        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        pickup_mask = (
            (cube_local[..., 0] >= PICKUP_ZONE_X_RANGE[0] - 0.30)
            & (cube_local[..., 0] <= PICKUP_ZONE_X_RANGE[1] + 0.30)
            & (torch.abs(cube_local[..., 1]) <= 1.25)
            & (cube_local[..., 2] >= 0.0)
            & (cube_local[..., 2] <= 1.45)
            & (~self._contained)
            & (~self._credited_delivery)
        )
        weights = pickup_mask.float()
        count = weights.sum(dim=-1)
        centroid_y = (cube_local[..., 1] * weights).sum(dim=-1) / torch.clamp(
            count, min=1.0
        )
        centroid_y = torch.where(count > 0, centroid_y, torch.zeros_like(centroid_y))
        return torch.clamp(
            centroid_y,
            min=-self.cfg.expert_source_lane_max_abs_y,
            max=self.cfg.expert_source_lane_max_abs_y,
        )

    def _capture_core_mask(self) -> torch.Tensor:
        """Return particles genuinely above the cutting plate inside the bucket."""

        local = self._cube_bucket_local
        return (
            self._contained
            & (local[..., 0] >= self.cfg.capture_core_local_x_range[0])
            & (local[..., 0] <= self.cfg.capture_core_local_x_range[1])
            & (torch.abs(local[..., 1]) <= self.cfg.capture_core_abs_y_max)
            & (local[..., 2] >= self.cfg.capture_core_local_z_range[0])
            & (local[..., 2] <= self.cfg.capture_core_local_z_range[1])
        )

    def _capture_trigger_mask(self) -> torch.Tensor:
        """Return the supported inner-pocket load that may start bucket sealing."""

        local = self._cube_bucket_local
        return (
            self._capture_core_mask()
            & (local[..., 0] >= self.cfg.expert_capture_trigger_local_x_range[0])
            & (local[..., 0] <= self.cfg.expert_capture_trigger_local_x_range[1])
        )

    def _cycle_contract_value(self, values: tuple[int, ...]) -> torch.Tensor:
        """Return the progress-conditioned integer contract for each env."""

        contract = torch.tensor(values, dtype=torch.long, device=self.device)
        cycle_index = torch.clamp(self._cycle_count, max=len(values) - 1)
        return contract[cycle_index]

    def _ensure_cycle_started(self) -> None:
        source_count, pile_height = self._source_state()
        source_lane_y = self._pickup_lane_target_y()
        active_contained_count = (
            self._contained & (~self._credited_delivery)
        ).sum(dim=-1)
        start = (~self._cycle_started) & (
            self._cycle_count < int(self.cfg.target_cycles)
        )
        self._cycle_started |= start
        self._cycle_start_step[:] = torch.where(
            start, self.episode_length_buf.long(), self._cycle_start_step
        )
        self._cycle_source_start[:] = torch.where(
            start, source_count, self._cycle_source_start
        )
        self._cycle_pile_height_start[:] = torch.where(
            start, pile_height, self._cycle_pile_height_start
        )
        self._cycle_source_lane_y[:] = torch.where(
            start, source_lane_y, self._cycle_source_lane_y
        )
        self._cycle_spill_start[:] = torch.where(
            start, self._spill_count, self._cycle_spill_start
        )
        self._cycle_carried_in[:] = torch.where(
            start, active_contained_count, self._cycle_carried_in
        )

    def _accumulate_cycle_metrics(self) -> None:
        self._ensure_cycle_started()
        active = self._cycle_started & (
            self._cycle_count < int(self.cfg.target_cycles)
        )
        active_contained = self._contained & (~self._credited_delivery)
        active_contained_count = active_contained.sum(dim=-1)
        active_lifted_count = (active_contained & self._lifted).sum(dim=-1)
        self._cycle_peak_contained[:] = torch.where(
            active,
            torch.maximum(self._cycle_peak_contained, active_contained_count),
            self._cycle_peak_contained,
        )
        self._cycle_peak_lifted[:] = torch.where(
            active,
            torch.maximum(self._cycle_peak_lifted, active_lifted_count),
            self._cycle_peak_lifted,
        )
        applied = self.loader.data.applied_torque.torch
        velocity = self.loader.data.joint_vel.torch
        step_energy = torch.sum(torch.abs(applied * velocity), dim=-1) * self.step_dt
        self._cycle_energy_j += torch.where(active, step_energy, torch.zeros_like(step_energy))
        self._cycle_action_abs += (
            active.unsqueeze(-1) * torch.abs(self.actions) * self.step_dt
        )
        self._cycle_action_variation += active.unsqueeze(-1) * torch.abs(
            self.actions - self.previous_actions
        )

    def _finalize_cycles(self, completed: torch.Tensor) -> None:
        if not bool(completed.any().item()):
            return
        source_count, pile_height = self._source_state()
        new_delivered = self._delivered & (~self._credited_delivery)
        for env_id in torch.nonzero(completed, as_tuple=False).flatten().tolist():
            cycle_index = int(self._cycle_count[env_id].item())
            if cycle_index >= int(self.cfg.target_cycles):
                continue
            delivered = int(new_delivered[env_id].sum().item())
            self._cycle_loaded_particles[env_id, cycle_index] = self._cycle_peak_lifted[env_id]
            self._cycle_delivered_particles[env_id, cycle_index] = delivered
            self._cycle_spilled_particles[env_id, cycle_index] = torch.clamp(
                self._spill_count[env_id] - self._cycle_spill_start[env_id], min=0
            )
            self._cycle_carried_in_particles[env_id, cycle_index] = (
                self._cycle_carried_in[env_id]
            )
            self._cycle_source_particles_start[env_id, cycle_index] = self._cycle_source_start[env_id]
            self._cycle_source_particles_end[env_id, cycle_index] = source_count[env_id]
            self._cycle_duration_s[env_id, cycle_index] = (
                self.episode_length_buf[env_id] - self._cycle_start_step[env_id]
            ) * self.step_dt
            self._cycle_energy_j_log[env_id, cycle_index] = self._cycle_energy_j[env_id]
            self._cycle_pile_height_start_log[env_id, cycle_index] = self._cycle_pile_height_start[env_id]
            self._cycle_pile_height_end_log[env_id, cycle_index] = pile_height[env_id]
            self._cycle_dump_retries_log[env_id, cycle_index] = self._dump_retry_count[env_id]
            self._cycle_action_abs_log[env_id, cycle_index] = self._cycle_action_abs[env_id]
            self._cycle_action_variation_log[env_id, cycle_index] = self._cycle_action_variation[env_id]
            # Credit only material physically inside the receiver.  Any load
            # left in the bucket remains active carry-in for the next cycle;
            # this preserves continuity without counting undelivered material
            # as a successful deposit.
            self._credited_delivery[env_id] |= self._in_hopper[env_id]
            self._cycle_count[env_id] += 1
            self._cycle_armed[env_id] = False
            self._cycle_started[env_id] = False
            self._cycle_delivery_hold[env_id] = 0
            self._cycle_peak_contained[env_id] = 0
            self._cycle_peak_lifted[env_id] = 0
            self._cycle_energy_j[env_id] = 0.0
            self._cycle_action_abs[env_id] = 0.0
            self._cycle_action_variation[env_id] = 0.0
            self._dump_retry_count[env_id] = 0
            self._second_capture_latched[env_id] = False
            self._second_source_straightened[env_id] = False
            self._second_entry_straightening[env_id] = False
            self._second_entry_rear_aligned[env_id] = False
            self._second_capture_bucket_target[env_id] = float(
                self.cfg.expert_second_capture_bucket_rad
            )

    def _update_cycle_completion(self) -> None:
        minimum_success = self._cycle_contract_value(
            self.cfg.cycle_minimum_success_cubes
        )
        minimum_delivered = self._cycle_contract_value(
            self.cfg.cycle_minimum_delivered_cubes
        )
        maximum_residual = self._cycle_contract_value(
            self.cfg.cycle_maximum_residual_particles
        )
        active_lifted_count = (
            self._contained & self._lifted & (~self._credited_delivery)
        ).sum(dim=-1)
        self._cycle_armed |= active_lifted_count >= self._minimum_lifted_for_trip(minimum_success)
        new_delivered_count = (
            self._delivered & (~self._credited_delivery)
        ).sum(dim=-1)
        active_contained_count = (
            self._contained
            & (~self._delivered)
            & (~self._credited_delivery)
        ).sum(dim=-1)
        candidate = (
            self._cycle_armed
            & (new_delivered_count >= minimum_delivered)
            & (
                self._hopper_clearance
                >= self.cfg.expert_receiver_completion_clearance_m
            )
            & (
                active_contained_count <= maximum_residual
            )
        )
        self._cycle_delivery_hold[:] = torch.where(
            candidate,
            self._cycle_delivery_hold + 1,
            torch.zeros_like(self._cycle_delivery_hold),
        )
        completed = self._cycle_delivery_hold >= self._delivery_hold_steps_required
        self._finalize_cycles(completed)
        self._update_episode_success()

    def _update_episode_success(self) -> None:
        self._episode_succeeded |= self._cycle_count >= int(self.cfg.target_cycles)

    def _minimum_lifted_for_trip(self, nominal: torch.Tensor) -> torch.Tensor:
        if not self.cfg.expert_later_cleanup_scoops:
            return nominal
        return torch.where(
            self._cycle_count >= 2,
            torch.minimum(nominal, torch.full_like(nominal, self.cfg.expert_later_cleanup_minimum_lifted)),
            nominal,
        )

    def _later_receiver_dump_clearance(self) -> float:
        return float(self.cfg.expert_receiver_later_clearance_dump_m)

    def _metrics(self) -> dict[str, torch.Tensor]:
        source_count, pile_height = self._source_state()
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        x_position = cube_local[..., 0]
        y_position = cube_local[..., 1]
        z_position = cube_local[..., 2]
        front_spill = (
            (x_position < PICKUP_ZONE_X_RANGE[0] - 0.55) & (~self._contained)
        )
        front_margin = (
            (x_position >= PICKUP_ZONE_X_RANGE[0] - 0.55)
            & (x_position < PICKUP_ZONE_X_RANGE[0] - 0.30)
            & (~self._contained)
        )
        lateral_spill = torch.abs(y_position) > 1.55
        rear_spill = x_position > FEED_ZONE_X_RANGE[1] + 0.50
        invalid_height = (z_position < 0.0) | (z_position > 2.8)
        particle_mass = float(self.cfg.particle_mass_kg)
        initial = float(self.cfg.particle_count)
        return {
            "completed_cycles": self._cycle_count.clone(),
            "target_cycles": torch.full_like(self._cycle_count, int(self.cfg.target_cycles)),
            "cycle_armed": self._cycle_armed.clone(),
            "cycle_delivery_hold_steps": self._cycle_delivery_hold.clone(),
            "new_delivered_count": (
                self._delivered & (~self._credited_delivery)
            ).sum(dim=-1),
            "active_residual_count": (
                self._contained
                & (~self._delivered)
                & (~self._credited_delivery)
            ).sum(dim=-1),
            "capture_core_count": (
                self._capture_core_mask() & (~self._credited_delivery)
            ).sum(dim=-1),
            "receiver_clearance_m": self._hopper_clearance.clone(),
            "source_particle_count": source_count.clone(),
            "spill_particle_count": self._spill_count.clone(),
            "front_spill_particle_count": front_spill.sum(dim=-1),
            "front_margin_particle_count": front_margin.sum(dim=-1),
            "lateral_spill_particle_count": lateral_spill.sum(dim=-1),
            "rear_spill_particle_count": rear_spill.sum(dim=-1),
            "invalid_height_particle_count": invalid_height.sum(dim=-1),
            "particle_xyz_min": cube_local.min(dim=1).values,
            "particle_xyz_max": cube_local.max(dim=1).values,
            "source_mass_kg": source_count.float() * particle_mass,
            "material_removed_fraction": 1.0 - source_count.float() / initial,
            "pile_height_m": pile_height.clone(),
            "undelivered_contained_count": (
                self._contained & (~self._delivered)
            ).sum(dim=-1),
            "cycle_loaded_particles": self._cycle_loaded_particles.clone(),
            "cycle_loaded_mass_kg": self._cycle_loaded_particles.float() * particle_mass,
            "cycle_delivered_particles": self._cycle_delivered_particles.clone(),
            "cycle_delivered_mass_kg": self._cycle_delivered_particles.float() * particle_mass,
            "cycle_spilled_particles": self._cycle_spilled_particles.clone(),
            "cycle_spilled_mass_kg": self._cycle_spilled_particles.float() * particle_mass,
            "cycle_carried_in_particles": self._cycle_carried_in_particles.clone(),
            "cycle_carried_in_mass_kg": self._cycle_carried_in_particles.float()
            * particle_mass,
            "cycle_source_particles_start": self._cycle_source_particles_start.clone(),
            "cycle_source_particles_end": self._cycle_source_particles_end.clone(),
            "cycle_duration_s": self._cycle_duration_s.clone(),
            "cycle_energy_j": self._cycle_energy_j_log.clone(),
            "cycle_pile_height_start_m": self._cycle_pile_height_start_log.clone(),
            "cycle_pile_height_end_m": self._cycle_pile_height_end_log.clone(),
            "cycle_action_abs_integral": self._cycle_action_abs_log.clone(),
            "cycle_action_variation": self._cycle_action_variation_log.clone(),
            "cycle_expert_approach_x": self._cycle_approach_x_log.clone(),
            "cycle_expert_approach_speed": self._cycle_approach_speed_log.clone(),
            "cycle_expert_penetration_x": self._cycle_penetration_x_log.clone(),
            "cycle_expert_curl_speed": self._cycle_curl_speed_log.clone(),
            "cycle_expert_curl_boom": self._cycle_curl_boom_log.clone(),
            "cycle_expert_source_lane_y": self._cycle_source_lane_y_log.clone(),
            "cycle_dump_retries": self._cycle_dump_retries_log.clone(),
            "wheel_material_contact_violation": (
                self._wheel_material_contact_violation.clone()
            ),
            "wheel_material_contact_particle_count": (
                self._wheel_material_contact_particle_count.clone()
            ),
            "max_wheel_material_contact_particle_count": (
                self._max_wheel_material_contact_particle_count.clone()
            ),
            "minimum_wheel_material_clearance_m": (
                self._minimum_wheel_material_clearance_m.clone()
            ),
            "second_capture_latched": self._second_capture_latched.clone(),
            "second_source_straightened": (
                self._second_source_straightened.clone()
            ),
            "second_entry_straightening": (
                self._second_entry_straightening.clone()
            ),
            "second_entry_rear_aligned": (
                self._second_entry_rear_aligned.clone()
            ),
            "second_one_pass_failed": self._second_one_pass_failed.clone(),
        }

    def _get_rewards(self) -> torch.Tensor:
        reward = super()._get_rewards()
        self._accumulate_cycle_metrics()
        self.extras["task_metrics"].update(self._metrics())
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_task_state()
        self._compute_feed_state()
        self._compute_hopper_state()
        self._compute_hopper_clearance()
        self._compute_wheel_material_state()
        self._update_cycle_completion()
        if bool(self.cfg.terminate_on_wheel_material_contact):
            self._episode_succeeded[:] &= ~self._wheel_material_contact_violation

        root_local = self.loader.data.root_pos_w.torch - self.scene.env_origins
        cube_local = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        root_out = (
            (root_local[:, 0] < -6.0)
            | (root_local[:, 0] > 13.0)
            | (root_local[:, 1] < -11.0)
            | (root_local[:, 1] > 6.0)
            | (root_local[:, 2] < -0.5)
            | (root_local[:, 2] > 5.0)
        )
        cube_out_mask = (
            (cube_local[..., 0] < -4.0)
            | (cube_local[..., 0] > 14.0)
            | (cube_local[..., 1] < -11.0)
            | (cube_local[..., 1] > 5.0)
            | (cube_local[..., 2] < -0.5)
            | (cube_local[..., 2] > 8.0)
        )
        out_of_bounds_particle_count = cube_out_mask.sum(dim=-1)
        cube_out = (
            out_of_bounds_particle_count
            > int(self.cfg.maximum_out_of_bounds_particles)
        )
        self._out_of_bounds[:] = root_out | cube_out
        terminated = (
            self._episode_succeeded
            | self._hopper_safety_violation
            | self._out_of_bounds
            | (~self._task_state_valid)
            | self._second_one_pass_failed
        )
        if bool(self.cfg.terminate_on_wheel_material_contact):
            terminated |= self._wheel_material_contact_violation
        time_out = self.episode_length_buf >= self.max_episode_length
        self.extras.setdefault("task_metrics", {}).update(self._metrics())
        self.extras["task_metrics"].update(
            {
                "success": self._episode_succeeded.clone(),
                "state_valid": self._task_state_valid.clone(),
                "out_of_bounds": self._out_of_bounds.clone(),
                "out_of_bounds_particle_count": out_of_bounds_particle_count,
                "hopper_safety_violation": self._hopper_safety_violation.clone(),
                "wheel_material_contact_violation": (
                    self._wheel_material_contact_violation.clone()
                ),
            }
        )
        return terminated, time_out

    def _material_progress(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        source_count, pile_height = self._source_state()
        progress = torch.clamp(
            1.0 - source_count.float() / float(self.cfg.particle_count), 0.0, 1.0
        )
        height_factor = torch.clamp((pile_height - 0.35) / 1.10, 0.0, 1.0)
        return progress, height_factor, pile_height

    def _adaptive_profile(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        progress, height_factor, _ = self._material_progress()
        # Preserve the validated high-bank pose for the first cut.  Once the
        # face is depleted, stop farther back and let gravity feed material to
        # the cutting plate before curling.  Advancing the stop point with
        # depletion pushed the loose face ahead of the bucket.
        first_cut_approach_x = (
            -0.48 + 0.10 * progress + 0.03 * (1.0 - height_factor)
        )
        depleted_approach_x = (
            -0.32 + 0.12 * progress + 0.04 * (1.0 - height_factor)
        )
        approach_x = torch.where(
            self._cycle_count == 0,
            first_cut_approach_x,
            depleted_approach_x,
        )
        approach_speed = 0.40 + 0.20 * progress + 0.06 * (1.0 - height_factor)
        # A depleted, low pile needs time to roll into the bucket while it
        # closes.  Driving faster during curl merely pushes the loose front
        # away; preserve the first-cut speed and slow progressively later.
        curl_speed = torch.clamp(
            0.10 - 0.12 * progress + 0.03 * height_factor,
            min=0.015,
            max=0.11,
        )
        # Later cuts need an upward slicing motion because the depleted pile
        # no longer presses material into the bucket.  Increase lift with
        # material progress while preserving the validated first-cut target.
        curl_boom = torch.clamp(
            -0.12 + 0.20 * progress,
            min=-0.11,
            max=0.04,
        )
        return approach_x, approach_speed, curl_speed, curl_boom

    def _record_expert_profile(
        self,
        approach_x: torch.Tensor,
        approach_speed: torch.Tensor,
        curl_speed: torch.Tensor,
        curl_boom: torch.Tensor,
    ) -> None:
        for env_id in range(self.num_envs):
            cycle = int(self._cycle_count[env_id].item())
            if cycle >= int(self.cfg.target_cycles):
                continue
            if not bool(self._expert_profile_recorded[env_id, cycle].item()):
                self._cycle_approach_x_log[env_id, cycle] = approach_x[env_id]
                self._cycle_approach_speed_log[env_id, cycle] = approach_speed[env_id]
                self._cycle_penetration_x_log[env_id, cycle] = (
                    approach_x[env_id]
                    + (
                        self.cfg.expert_first_penetration_m
                        if cycle == 0
                        else (
                            self.cfg.expert_third_penetration_m
                            if cycle >= 2
                            else self.cfg.expert_depleted_penetration_m
                        )
                    )
                )
                self._cycle_curl_speed_log[env_id, cycle] = curl_speed[env_id]
                self._cycle_curl_boom_log[env_id, cycle] = curl_boom[env_id]
                self._cycle_source_lane_y_log[env_id, cycle] = (
                    self._cycle_source_lane_y[env_id]
                )
                self._expert_profile_recorded[env_id, cycle] = True

    def _heading_error_to(self, target_xy: tuple[float, float]) -> torch.Tensor:
        root_local = self.loader.data.root_pos_w.torch - self.scene.env_origins
        forward = quat_apply(
            self.loader.data.body_quat_w.torch[:, self.front_chassis_body_id],
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(self.num_envs, 1),
        )
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        desired = torch.atan2(
            torch.full_like(root_local[:, 1], target_xy[1]) - root_local[:, 1],
            torch.full_like(root_local[:, 0], target_xy[0]) - root_local[:, 0],
        )
        return self._wrap_angle(desired - heading)

    def _reverse_heading_error_to(
        self, target_xy: tuple[float, float]
    ) -> torch.Tensor:
        """Return rear-frame heading error for backing toward a target."""

        root_local = self.loader.data.root_pos_w.torch - self.scene.env_origins
        rear_forward = quat_apply(
            self.loader.data.root_quat_w.torch,
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(
                self.num_envs, 1
            ),
        )
        rear_heading = torch.atan2(rear_forward[:, 1], rear_forward[:, 0])
        target_direction = torch.atan2(
            torch.full_like(root_local[:, 1], target_xy[1]) - root_local[:, 1],
            torch.full_like(root_local[:, 0], target_xy[0]) - root_local[:, 0],
        )
        desired_rear_heading = self._wrap_angle(target_direction - torch.pi)
        return self._wrap_angle(desired_rear_heading - rear_heading)

    def state_feedback_expert_action(self) -> torch.Tensor:
        """Return a pile-progress-conditioned 18-phase privileged expert."""

        self._compute_task_state()
        self._compute_feed_state()
        self._compute_hopper_state()
        self._compute_hopper_clearance()
        self._ensure_cycle_started()
        current_step = self.episode_length_buf.long()
        second_one_pass_profile = (
            self.cfg.expert_second_one_pass_enabled
            & (self._cycle_count == 1)
        )
        source_alignment_profile = second_one_pass_profile | (
            self.cfg.expert_repeat_source_alignment & (self._cycle_count >= 2)
        )
        staged_later_profile = self.cfg.expert_stage_later_load & (self._cycle_count >= 2)
        latch_capture_profile = second_one_pass_profile | staged_later_profile
        phase_elapsed = current_step - self._expert_phase_start_step
        root_local = self.loader.data.root_pos_w.torch - self.scene.env_origins
        root_x = root_local[:, 0]
        forward = quat_apply(
            self.loader.data.body_quat_w.torch[:, self.front_chassis_body_id],
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(
                self.num_envs, 1
            ),
        )
        rear_forward = quat_apply(
            self.loader.data.root_quat_w.torch,
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(
                self.num_envs, 1
            ),
        )
        front_heading = torch.atan2(forward[:, 1], forward[:, 0])
        rear_heading = torch.atan2(rear_forward[:, 1], rear_forward[:, 0])
        rear_alignment_error = self._wrap_angle(-rear_heading)
        bucket_center_local = (
            self.loader.data.body_pos_w.torch[:, self.bucket_body_id]
            - self.scene.env_origins
        )
        source_control_lane_y = torch.where(
            second_one_pass_profile,
            self._cycle_source_lane_y
            + self.cfg.expert_second_root_lane_offset_y,
            self._cycle_source_lane_y,
        )
        root_lane_heading_target = torch.atan2(
            source_control_lane_y - root_local[:, 1],
            torch.full_like(
                root_local[:, 0], self.cfg.expert_source_lane_lookahead_m
            ),
        )
        bucket_lane_heading_target = torch.atan2(
            source_control_lane_y - bucket_center_local[:, 1],
            torch.clamp(
                PICKUP_ZONE_X_RANGE[0] - bucket_center_local[:, 0],
                min=1.0,
            ),
        )
        source_lane_heading_target = torch.where(
            source_alignment_profile,
            bucket_lane_heading_target,
            root_lane_heading_target,
        )
        source_lane_heading_error = self._wrap_angle(
            source_lane_heading_target - front_heading
        )
        current_steering = self.loader.data.joint_pos.torch[
            :, self.steering_joint_ids[0]
        ]
        self._second_source_straightened |= (
            (self._expert_phase == 16)
            & source_alignment_profile
            & (
                torch.abs(current_steering)
                <= self.cfg.expert_source_rear_alignment_rad + 0.01
            )
        )
        second_source_aligned = (
            (
                torch.abs(
                    bucket_center_local[:, 1] - source_control_lane_y
                )
                <= self.cfg.expert_second_lateral_alignment_m
            )
            & (
                torch.abs(source_lane_heading_error)
                <= self.cfg.expert_second_heading_alignment_rad
            )
            & (
                torch.abs(rear_alignment_error)
                <= self.cfg.expert_second_rear_alignment_rad
            )
            & (
                torch.abs(current_steering)
                <= self.cfg.expert_second_articulation_alignment_rad
            )
        )
        # Once the front frame has reached the guarded source entry, driving
        # farther only presses the loader against the trough while the rear
        # frame is still slightly angled.  Hold position and return the
        # articulation joint to neutral before accepting the full alignment
        # gate below.
        second_source_entry_pose = (
            (root_x >= self.cfg.expert_source_alignment_gate_x)
            & (
                torch.abs(
                    bucket_center_local[:, 1] - source_control_lane_y
                )
                <= self.cfg.expert_source_alignment_lateral_m
            )
            & (
                torch.abs(source_lane_heading_error)
                <= self.cfg.expert_source_alignment_rad
            )
        )
        second_entry_straightening_start = (
            (self._expert_phase == 16)
            & source_alignment_profile
            & second_source_entry_pose
            & (~second_source_aligned)
        )
        self._second_entry_straightening |= (
            second_entry_straightening_start
        )
        self._second_entry_rear_aligned |= (
            (self._expert_phase == 16)
            & source_alignment_profile
            & self._second_entry_straightening
            & (
                torch.abs(rear_alignment_error)
                <= self.cfg.expert_second_rear_alignment_rad
            )
        )
        # The forward leg can straighten the bucket-side frame while rotating
        # the rear frame away from the source lane.  Treat rear alignment as a
        # hysteretic state, not a permanent latch, so the controller can make
        # another bounded reverse correction before reaching the material.
        second_entry_rear_alignment_lost = (
            (self._expert_phase == 16)
            & source_alignment_profile
            & self._second_entry_straightening
            & self._second_entry_rear_aligned
            & (
                torch.abs(rear_alignment_error)
                > self.cfg.expert_second_rear_alignment_rad
                + self.cfg.expert_second_rear_alignment_hysteresis_rad
            )
        )
        self._second_entry_rear_aligned &= (
            ~second_entry_rear_alignment_lost
        )
        self._second_entry_straightening &= ~(
            (self._expert_phase == 16)
            & source_alignment_profile
            & second_source_aligned
        )
        boom_pos = self.loader.data.joint_pos.torch[:, self.boom_joint_ids[0]]
        bucket_pos = self.loader.data.joint_pos.torch[:, self.bucket_joint_ids[0]]
        approach_x, approach_speed, curl_speed, curl_boom = self._adaptive_profile()
        approach_x = torch.where(
            second_one_pass_profile,
            torch.full_like(approach_x, self.cfg.expert_second_approach_x),
            approach_x,
        )
        self._record_expert_profile(approach_x, approach_speed, curl_speed, curl_boom)
        minimum_success = self._cycle_contract_value(
            self.cfg.cycle_minimum_success_cubes
        )
        depleted_penetration_m = torch.where(
            self._cycle_count >= 2,
            torch.full_like(
                approach_x, self.cfg.expert_third_penetration_m
            ),
            torch.full_like(
                approach_x, self.cfg.expert_depleted_penetration_m
            ),
        )
        depleted_penetration_m = torch.where(
            second_one_pass_profile,
            torch.full_like(
                approach_x, self.cfg.expert_second_penetration_m
            ),
            depleted_penetration_m,
        )
        minimum_delivered = self._cycle_contract_value(
            self.cfg.cycle_minimum_delivered_cubes
        )
        maximum_residual = self._cycle_contract_value(
            self.cfg.cycle_maximum_residual_particles
        )

        def steps(seconds: float) -> int:
            return round(seconds / self.step_dt)

        feed_ready = self._pickup_count >= int(self.cfg.minimum_pickup_ready_cubes)
        source_pose_ready = (
            (self._cycle_count == 0)
            | (
                (bucket_pos >= self.cfg.expert_source_open_bucket_rad)
                & (boom_pos <= self.cfg.expert_source_lowered_boom_rad)
            )
        )
        later_cycle_pose_timeout = (
            (self._cycle_count > 0)
            & (phase_elapsed >= steps(self.cfg.expert_feed_timeout_s))
        )
        leave = (self._expert_phase == 0) & (
            (source_pose_ready | later_cycle_pose_timeout)
            & (phase_elapsed >= steps(self.cfg.expert_settle_s))
            & (
                feed_ready
                | (phase_elapsed >= steps(self.cfg.expert_feed_timeout_s))
            )
        )
        self._advance_expert_phase(leave, 1, current_step)
        phase_elapsed = current_step - self._expert_phase_start_step
        approach_timeout_steps = torch.where(
            self._cycle_count == 0,
            torch.full_like(
                self._cycle_count,
                steps(self.cfg.expert_approach_timeout_s),
            ),
            torch.full_like(
                self._cycle_count,
                steps(self.cfg.expert_depleted_approach_timeout_s),
            ),
        )
        first_approach_ready = (
            (root_x >= approach_x)
            & (boom_pos <= self.cfg.expert_source_lowered_boom_rad)
        )
        approach_ready = torch.where(
            self._cycle_count == 0,
            first_approach_ready,
            root_x >= approach_x,
        )
        approach_ready &= (~second_one_pass_profile) | second_source_aligned
        second_approach_alignment_failed = (
            (self._expert_phase == 1)
            & second_one_pass_profile
            & (~second_source_aligned)
            & (phase_elapsed >= approach_timeout_steps)
        )
        self._second_one_pass_failed |= second_approach_alignment_failed
        leave = (self._expert_phase == 1) & (
            approach_ready
            | (
                (phase_elapsed >= approach_timeout_steps)
                & (~second_one_pass_profile)
            )
        )
        self._advance_expert_phase(leave, 2, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        active_contained = self._contained & (~self._credited_delivery)
        active_contained_count = active_contained.sum(dim=-1)
        captured = active_contained_count >= minimum_success
        capture_core_count = (
            self._capture_core_mask() & (~self._credited_delivery)
        ).sum(dim=-1)
        capture_core_ready = (
            capture_core_count >= minimum_success
        )
        capture_trigger_count = (
            self._capture_trigger_mask() & (~self._credited_delivery)
        ).sum(dim=-1)
        capture_trigger_ready = (
            capture_trigger_count >= int(self.cfg.expert_capture_trigger_cubes)
        )
        first_contact_candidate = (
            (self._expert_phase == 2)
            & (self._cycle_count == 0)
            & (~self._first_breakout_latched)
            & (capture_core_count >= int(self.cfg.expert_capture_trigger_cubes))
        )
        self._capture_stable_count[:] = torch.where(
            first_contact_candidate,
            self._capture_stable_count + 1,
            torch.where(
                (self._expert_phase != 2)
                | self._first_breakout_latched
                | (self._cycle_count != 0),
                self._capture_stable_count,
                torch.zeros_like(self._capture_stable_count),
            ),
        )
        first_contact_event = (
            first_contact_candidate
            & (
                self._capture_stable_count
                >= steps(self.cfg.expert_capture_confirm_s)
            )
        )
        self._first_breakout_latched |= first_contact_event
        self._capture_stable_count[:] = torch.where(
            first_contact_event,
            torch.zeros_like(self._capture_stable_count),
            self._capture_stable_count,
        )
        first_capture_candidate = (
            (self._expert_phase == 2)
            & (self._cycle_count == 0)
            & self._first_breakout_latched
            & capture_trigger_ready
        )
        self._capture_stable_count[:] = torch.where(
            (self._expert_phase == 2) & self._first_breakout_latched,
            torch.where(
                first_capture_candidate,
                self._capture_stable_count + 1,
                torch.zeros_like(self._capture_stable_count),
            ),
            self._capture_stable_count,
        )
        first_capture_event = (
            first_capture_candidate
            & (
                self._capture_stable_count
                >= steps(self.cfg.expert_capture_confirm_s)
            )
        )
        # A shallow second cut often reaches the physical four-particle
        # contract well before the old fixed 6.5 s curl completes.  Detect the
        # measured load while it is still supported, latch the current bucket
        # angle, and enter the guarded preload check immediately.  Closing the
        # shallow load before it is lifted sweeps an edge-biased payload over
        # the side plate, so the first secure action must hold this measured
        # angle exactly.
        second_capture_candidate = (
            (self._expert_phase == 2)
            & latch_capture_profile
            & captured
        )
        self._capture_stable_count[:] = torch.where(
            (self._expert_phase == 2) & latch_capture_profile,
            torch.where(
                second_capture_candidate,
                self._capture_stable_count + 1,
                torch.zeros_like(self._capture_stable_count),
            ),
            self._capture_stable_count,
        )
        second_capture_event = (
            second_capture_candidate
            & (
                self._capture_stable_count
                >= steps(self.cfg.expert_second_capture_confirm_s)
            )
        )
        self._second_capture_latched |= second_capture_event
        self._second_capture_bucket_target[:] = torch.where(
            second_capture_event,
            bucket_pos,
            self._second_capture_bucket_target,
        )
        capture_confirm_steps = torch.where(
            self._cycle_count == 0,
            torch.full_like(
                self._cycle_count,
                steps(self.cfg.expert_capture_confirm_s),
            ),
            torch.full_like(
                self._cycle_count,
                steps(self.cfg.expert_depleted_capture_confirm_s),
            ),
        )
        first_cut = self._cycle_count == 0
        timed_out = (self._expert_phase == 2) & (
            first_cut
            & (
            phase_elapsed >= steps(self.cfg.expert_curl_timeout_s)
            )
        )
        depleted_penetrated = (
            (self._expert_phase == 2)
            & (~first_cut)
            & (
                phase_elapsed
                >= steps(self.cfg.expert_depleted_curl_min_s)
            )
            & (
                (
                    root_x
                    >= approach_x + depleted_penetration_m
                )
                | (
                    phase_elapsed
                    >= steps(self.cfg.expert_depleted_penetration_timeout_s)
                )
            )
        )
        # Stable contact only latches the first load.  Phase 3 must still
        # fully close the bucket and re-confirm the physical load before lift.
        phase2_exit = (
            first_capture_event
            | second_capture_event
            | timed_out
            | depleted_penetrated
        )
        self._capture_stable_count[phase2_exit] = 0
        self._advance_expert_phase(
            first_capture_event | second_capture_event | timed_out,
            3,
            current_step,
        )
        self._advance_expert_phase(depleted_penetrated, 3, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        first_bucket_sealed = bucket_pos <= (
            self.cfg.expert_granular_closed_bucket_rad
            + self.cfg.expert_capture_closed_tolerance_rad
        )
        depleted_preload_valid = (
            captured
            & (
                bucket_pos
                <= self.cfg.expert_depleted_lift_bucket_rad
                + self.cfg.expert_depleted_preload_tolerance_rad
            )
        )
        staged_second_profile = (
            self.cfg.expert_second_capture_staged
            & (self._cycle_count == 1)
        )
        staged_capture_profile = staged_second_profile | staged_later_profile
        later_phase3_capture = (
            (self._expert_phase == 3)
            & staged_later_profile
            & captured
            & (~self._second_capture_latched)
        )
        self._second_capture_latched |= later_phase3_capture
        self._second_capture_bucket_target[:] = torch.where(
            later_phase3_capture, bucket_pos, self._second_capture_bucket_target
        )
        staged_second_load_valid = (
            captured
            & torch.where(
                latch_capture_profile,
                torch.abs(
                    bucket_pos - self._second_capture_bucket_target
                )
                <= self.cfg.expert_second_secure_bucket_tolerance_rad,
                boom_pos
                >= self.cfg.expert_second_capture_boom_rad
                - self.cfg.expert_second_capture_boom_tolerance_rad,
            )
        )
        phase3_load_valid = torch.where(
            first_cut,
            capture_core_ready & first_bucket_sealed,
            torch.where(
                staged_capture_profile,
                staged_second_load_valid,
                depleted_preload_valid,
            ),
        )
        phase3_candidate = (
            (self._expert_phase == 3)
            & (~phase2_exit)
            & phase3_load_valid
        )
        self._capture_stable_count[:] = torch.where(
            self._expert_phase == 3,
            torch.where(
                phase3_candidate,
                self._capture_stable_count + 1,
                torch.zeros_like(self._capture_stable_count),
            ),
            self._capture_stable_count,
        )
        phase3_hold_steps = torch.where(
            first_cut,
            torch.full_like(
                self._cycle_count, steps(self.cfg.expert_load_check_s)
            ),
            torch.full_like(
                self._cycle_count,
                steps(self.cfg.expert_depleted_capture_confirm_s),
            ),
        )
        phase3_confirmed = (
            phase3_candidate
            & (self._capture_stable_count >= phase3_hold_steps)
        )
        phase3_timeout_steps = torch.where(
            first_cut,
            torch.full_like(
                self._cycle_count, steps(self.cfg.expert_curl_timeout_s)
            ),
            torch.full_like(
                self._cycle_count, steps(self.cfg.expert_retry_curl_timeout_s)
            ),
        )
        phase3_failed = (
            (self._expert_phase == 3)
            & (~phase3_confirmed)
            & (phase_elapsed >= phase3_timeout_steps)
        )
        retry_limit = torch.where(
            second_one_pass_profile,
            torch.full_like(
                self._expert_retry_count,
                int(self.cfg.expert_second_max_relocalizations),
            ),
            torch.full_like(
                self._expert_retry_count, int(self.cfg.expert_retry_limit)
            ),
        )
        retry = (
            phase3_failed
            & (self._expert_retry_count < retry_limit)
        )
        restart_scoop = (
            phase3_failed
            & (~retry)
            & (~second_one_pass_profile)
        )
        second_phase3_exhausted = (
            phase3_failed & second_one_pass_profile & (~retry)
        )
        self._second_one_pass_failed |= second_phase3_exhausted
        self._expert_retry_count[retry] += 1
        self._expert_retry_count[restart_scoop] = 0
        self._first_breakout_latched[restart_scoop] = False
        self._second_capture_latched[retry | restart_scoop] = False
        self._second_capture_bucket_target[retry | restart_scoop] = float(
            self.cfg.expert_second_capture_bucket_rad
        )
        self._capture_stable_count[
            phase3_confirmed | phase3_failed
        ] = 0
        self._advance_expert_phase(retry, 4, current_step)
        self._advance_expert_phase(restart_scoop, 1, current_step)
        self._advance_expert_phase(phase3_confirmed, 7, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        retry_open_target = torch.where(
            self._cycle_count >= 2,
            torch.full_like(bucket_pos, self.cfg.expert_third_open_bucket_rad),
            torch.full_like(bucket_pos, self.cfg.expert_source_travel_bucket_rad),
        )
        retry_open_ready = bucket_pos >= torch.where(
            self._cycle_count >= 2,
            retry_open_target - 0.05,
            torch.full_like(bucket_pos, self.cfg.expert_source_open_bucket_rad),
        )
        retry_retreat_x = (
            approach_x - self.cfg.expert_depleted_retry_retreat_m
        )
        retry_retreat_ready = (self._expert_phase == 4) & (
            retry_open_ready
            & (root_x <= retry_retreat_x)
        )
        retry_retreat_failed = (
            (self._expert_phase == 4)
            & (~retry_retreat_ready)
            & (
                phase_elapsed
                >= steps(
                    self.cfg.expert_reverse_timeout_s
                    + self.cfg.expert_retry_approach_timeout_s
                )
            )
        )
        second_retry_retreat_failed = (
            retry_retreat_failed & second_one_pass_profile
        )
        generic_retry_retreat_failed = (
            retry_retreat_failed & (~second_one_pass_profile)
        )
        self._second_one_pass_failed |= second_retry_retreat_failed
        self._first_breakout_latched[generic_retry_retreat_failed] = False
        self._capture_stable_count[retry_retreat_failed] = 0
        self._advance_expert_phase(
            generic_retry_retreat_failed, 1, current_step
        )
        self._advance_expert_phase(retry_retreat_ready, 5, current_step)
        phase_elapsed = current_step - self._expert_phase_start_step
        retry_penetration_x = approach_x + torch.where(
            self._cycle_count == 0,
            torch.full_like(approach_x, 0.10),
            depleted_penetration_m,
        )
        if self.cfg.expert_later_retry_entry_offset_m:
            retry_penetration_x += (
                (self._cycle_count >= 2) * self.cfg.expert_later_retry_entry_offset_m
            )
        retry_approach_ready = (
            (self._expert_phase == 5)
            & (~retry_retreat_ready)
            & retry_open_ready
            & (root_x >= retry_penetration_x)
        )
        retry_approach_failed = (
            (self._expert_phase == 5)
            & (~retry_approach_ready)
            & (phase_elapsed >= steps(self.cfg.expert_retry_approach_timeout_s))
        )
        retry_approach_again = retry_approach_failed & (
            self._expert_retry_count < retry_limit
        )
        retry_approach_restart = (
            retry_approach_failed
            & (~retry_approach_again)
            & (~second_one_pass_profile)
        )
        second_retry_approach_exhausted = (
            retry_approach_failed
            & second_one_pass_profile
            & (~retry_approach_again)
        )
        self._second_one_pass_failed |= second_retry_approach_exhausted
        self._expert_retry_count[retry_approach_again] += 1
        self._expert_retry_count[retry_approach_restart] = 0
        self._first_breakout_latched[retry_approach_restart] = False
        self._advance_expert_phase(retry_approach_restart, 1, current_step)
        self._advance_expert_phase(retry_approach_again, 4, current_step)
        self._advance_expert_phase(retry_approach_ready, 6, current_step)
        phase_elapsed = current_step - self._expert_phase_start_step
        second_retry_capture_event = (
            (self._expert_phase == 6)
            & latch_capture_profile
            & captured
            & (~self._second_capture_latched)
        )
        self._second_capture_latched |= second_retry_capture_event
        self._second_capture_bucket_target[:] = torch.where(
            second_retry_capture_event,
            bucket_pos,
            self._second_capture_bucket_target,
        )
        if self.cfg.expert_later_cleanup_scoops and self.cfg.expert_later_crowd_s > 0:
            later_capture_entry = staged_later_profile & (
                second_capture_event | later_phase3_capture | second_retry_capture_event
            )
            self._later_capture_start_step[:] = torch.where(
                later_capture_entry, current_step, self._later_capture_start_step
            )
        later_retry_load_valid = torch.where(
            staged_capture_profile,
            staged_second_load_valid,
            depleted_preload_valid,
        ) & torch.where(
            self._cycle_count >= 2,
            capture_core_ready,
            torch.ones_like(capture_core_ready),
        )
        retry_load_valid = torch.where(
            first_cut,
            capture_core_ready & first_bucket_sealed,
            later_retry_load_valid,
        )
        retry_candidate = (self._expert_phase == 6) & retry_load_valid
        self._capture_stable_count[:] = torch.where(
            self._expert_phase == 6,
            torch.where(
                retry_candidate,
                self._capture_stable_count + 1,
                torch.zeros_like(self._capture_stable_count),
            ),
            self._capture_stable_count,
        )
        retry_loaded = (
            retry_candidate
            & (self._capture_stable_count >= capture_confirm_steps)
        )
        retry_timeout = (self._expert_phase == 6) & (
            phase_elapsed >= steps(self.cfg.expert_retry_curl_timeout_s)
        )
        retry_failed = retry_timeout & (~retry_loaded)
        retry_again = retry_failed & (
            self._expert_retry_count < retry_limit
        )
        retry_restart = (
            retry_failed & (~retry_again) & (~second_one_pass_profile)
        )
        second_retry_exhausted = (
            retry_failed & second_one_pass_profile & (~retry_again)
        )
        self._second_one_pass_failed |= second_retry_exhausted
        self._expert_retry_count[retry_again] += 1
        self._expert_retry_count[retry_restart] = 0
        self._first_breakout_latched[retry_restart] = False
        self._second_capture_latched[retry_again | retry_restart] = False
        self._second_capture_bucket_target[retry_again | retry_restart] = float(
            self.cfg.expert_second_capture_bucket_rad
        )
        self._capture_stable_count[retry_loaded | retry_failed] = 0
        self._advance_expert_phase(retry_restart, 1, current_step)
        self._advance_expert_phase(retry_again, 4, current_step)
        self._advance_expert_phase(retry_loaded, 7, current_step)
        if self.cfg.expert_lift_before_curl:
            later_lift_entry = staged_later_profile & (phase3_confirmed | retry_loaded)
            self._later_lift_start_boom[:] = torch.where(
                later_lift_entry, boom_pos, self._later_lift_start_boom
            )

        phase_elapsed = current_step - self._expert_phase_start_step
        active_lifted_count = (active_contained & self._lifted).sum(dim=-1)
        minimum_lifted = self._minimum_lifted_for_trip(minimum_success)
        lifted = active_lifted_count >= minimum_lifted
        retained_for_lift = active_contained_count >= minimum_lifted
        secure_load_steps = torch.where(
            self._cycle_count == 0,
            torch.full_like(
                self._cycle_count,
                steps(self.cfg.expert_first_secure_load_s),
            ),
            torch.where(
                self._cycle_count >= 2,
                torch.full_like(
                    self._cycle_count,
                    steps(self.cfg.expert_third_secure_load_s),
                ),
                torch.where(
                    second_one_pass_profile,
                    torch.full_like(
                        self._cycle_count,
                        steps(self.cfg.expert_second_secure_load_s),
                    ),
                    torch.full_like(
                        self._cycle_count,
                        steps(self.cfg.expert_secure_load_s),
                    ),
                ),
            ),
        )
        secure_load_steps = torch.where(
            staged_later_profile,
            steps(self.cfg.expert_later_secure_load_s),
            secure_load_steps,
        )
        lift_timeout_steps = torch.maximum(
            secure_load_steps,
            torch.full_like(self._cycle_count, steps(5.0)),
        )
        third_bucket_secured = (self._cycle_count < 2) | (
            bucket_pos
            <= self.cfg.expert_depleted_closed_bucket_rad
            + self.cfg.expert_capture_closed_tolerance_rad
        )
        third_bucket_secured = torch.where(
            staged_later_profile,
            bucket_pos <= self.cfg.expert_second_secure_bucket_rad
            + self.cfg.expert_second_secure_bucket_tolerance_rad,
            third_bucket_secured,
        )
        lift_candidate = (
            (self._expert_phase == 7)
            & lifted
            & retained_for_lift
            & third_bucket_secured
        )
        self._lift_stable_count[:] = torch.where(
            lift_candidate,
            self._lift_stable_count + 1,
            torch.zeros_like(self._lift_stable_count),
        )
        lift_confirmed = (
            lift_candidate
            & (
                self._lift_stable_count
                >= steps(self.cfg.expert_load_check_s)
            )
        )
        leave = (
            (self._expert_phase == 7)
            & lift_confirmed
            & (phase_elapsed >= secure_load_steps)
            & (
                (boom_pos >= self.cfg.expert_boom_lifted_rad)
                | (phase_elapsed >= lift_timeout_steps)
            )
        )
        # A later scoop can be shallower because the pile surface has evolved.
        # If its load drains during lift, retry locally instead of driving an
        # empty bucket through the whole transfer route.
        lost_load_during_lift = (
            (self._expert_phase == 7)
            & (phase_elapsed >= secure_load_steps)
            & (~retained_for_lift)
        )
        lift_recheck_timeout = (
            (self._expert_phase == 7)
            & (phase_elapsed >= lift_timeout_steps)
            & (~lift_confirmed)
        )
        lift_failed = lost_load_during_lift | lift_recheck_timeout
        lift_retry = lift_failed & (
            self._expert_retry_count < retry_limit
        )
        lift_restart = (
            lift_failed & (~lift_retry) & (~second_one_pass_profile)
        )
        second_lift_exhausted = (
            lift_failed & second_one_pass_profile & (~lift_retry)
        )
        self._second_one_pass_failed |= second_lift_exhausted
        self._expert_retry_count[lift_retry] += 1
        self._expert_retry_count[lift_restart] = 0
        self._first_breakout_latched[lift_restart] = False
        self._second_capture_latched[lift_retry | lift_restart] = False
        self._second_capture_bucket_target[lift_retry | lift_restart] = float(
            self.cfg.expert_second_capture_bucket_rad
        )
        self._lift_stable_count[lift_failed | leave] = 0
        self._advance_expert_phase(lift_restart, 1, current_step)
        self._advance_expert_phase(lift_retry, 4, current_step)
        self._advance_expert_phase(leave, 8, current_step)
        phase_elapsed = current_step - self._expert_phase_start_step
        leave = (self._expert_phase == 8) & (
            (
                (root_x <= self.cfg.expert_reverse_clear_x)
                & (root_local[:, 1] <= self.cfg.expert_reverse_clear_y)
            )
            | (phase_elapsed >= steps(self.cfg.expert_reverse_clear_timeout_s))
        )
        self._advance_expert_phase(leave, 9, current_step)

        receiver_direct_heading_error = self._heading_error_to(
            self.cfg.expert_receiver_navigation_target_xy
        )
        receiver_entry_heading_error = self._heading_error_to(
            self.cfg.expert_receiver_entry_waypoint_xy
        )
        receiver_entry_switch_y = torch.where(
            self._cycle_count == 0,
            torch.full_like(
                root_local[:, 1],
                self.cfg.expert_receiver_first_entry_switch_y,
            ),
            torch.full_like(
                root_local[:, 1],
                self.cfg.expert_receiver_entry_switch_y,
            ),
        )
        use_receiver_entry = root_local[:, 1] > receiver_entry_switch_y
        receiver_heading_error = torch.where(
            use_receiver_entry,
            receiver_entry_heading_error,
            receiver_direct_heading_error,
        )
        phase_elapsed = current_step - self._expert_phase_start_step
        leave = (self._expert_phase == 9) & (
            (
                torch.abs(receiver_heading_error)
                <= self.cfg.expert_receiver_alignment_rad
            )
            | (self._hopper_clearance <= 1.00)
            | (phase_elapsed >= steps(self.cfg.expert_turn_timeout_s))
        )
        self._advance_expert_phase(leave, 10, current_step)
        inset = float(self.cfg.expert_payload_inset_m)
        payload_over_receiver = (
            self._contained
            & (~self._credited_delivery)
            & (
                (self._cube_positions[..., 0] - self.scene.env_origins[:, None, 0]
                 >= self._hopper_interior_x_range[0] + inset)
                & (self._cube_positions[..., 0] - self.scene.env_origins[:, None, 0]
                   <= self._hopper_interior_x_range[1] - inset)
                & (self._cube_positions[..., 1] - self.scene.env_origins[:, None, 1]
                   >= self._hopper_interior_y_range[0] + inset)
                & (self._cube_positions[..., 1] - self.scene.env_origins[:, None, 1]
                   <= self._hopper_interior_y_range[1] - inset)
            )
        )
        phase_elapsed = current_step - self._expert_phase_start_step
        receiver_clearance_dump_m = torch.where(
            self._cycle_count == 0,
            torch.full_like(
                self._hopper_clearance,
                self.cfg.expert_receiver_clearance_dump_m,
            ),
            torch.full_like(
                self._hopper_clearance,
                self._later_receiver_dump_clearance(),
            ),
        )
        receiver_dump_aligned = (
            torch.abs(receiver_direct_heading_error)
            <= self.cfg.expert_receiver_dump_alignment_rad
        )
        payload_ready_to_dump = (
            payload_over_receiver.sum(dim=-1) >= minimum_delivered
        )
        aligned_clearance_ready = (
            (
                self._hopper_clearance
                <= receiver_clearance_dump_m
            )
            & receiver_dump_aligned
            & (~use_receiver_entry)
        )
        first_cycle_dump_ready = (
            payload_ready_to_dump | aligned_clearance_ready
        )
        later_cycle_dump_ready = (
            (
                self._hopper_clearance
                <= receiver_clearance_dump_m
            )
            & (payload_ready_to_dump | aligned_clearance_ready)
        )
        dump_ready = torch.where(
            self._cycle_count == 0,
            first_cycle_dump_ready,
            later_cycle_dump_ready,
        )
        leave = (self._expert_phase == 10) & dump_ready
        self._advance_expert_phase(leave, 11, current_step)
        realign_receiver = (
            (self._expert_phase == 10)
            & (
                phase_elapsed
                >= steps(self.cfg.expert_receiver_approach_timeout_s)
            )
            & (
                self._hopper_clearance
                > receiver_clearance_dump_m
            )
        )
        self._advance_expert_phase(realign_receiver, 9, current_step)
        phase_elapsed = current_step - self._expert_phase_start_step
        minimum_dump_executed = (
            phase_elapsed >= steps(self.cfg.expert_dump_shake_s)
        )
        leave = (self._expert_phase == 11) & (
            (
                (
                    self._contained
                    & (~self._delivered)
                    & (~self._credited_delivery)
                ).sum(dim=-1)
                <= maximum_residual
            )
            & minimum_dump_executed
            | (
                phase_elapsed >= steps(self.cfg.expert_dump_timeout_s)
            )
        )
        self._advance_expert_phase(leave, 12, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        delivery_registered = self._cycle_count > self._expert_cycle_seen
        leave = (self._expert_phase == 12) & delivery_registered
        self._expert_cycle_seen[:] = torch.where(
            leave, self._cycle_count, self._expert_cycle_seen
        )
        final_cycle = leave & (self._cycle_count >= int(self.cfg.target_cycles))
        next_cycle = leave & (~final_cycle)
        self._advance_expert_phase(final_cycle, 17, current_step)
        self._advance_expert_phase(next_cycle, 13, current_step)

        # If a densely packed load remains, or the receiver is still one or
        # more particles short, perform a bounded physical redump: retreat
        # clear, close the bucket to reorganize the residual, approach the
        # receiver again, and tip normally.  No particle state is reset or
        # teleported.
        phase_elapsed = current_step - self._expert_phase_start_step
        active_residual_count = (
            self._contained
            & (~self._delivered)
            & (~self._credited_delivery)
        ).sum(dim=-1)
        new_delivered_count = (
            self._delivered & (~self._credited_delivery)
        ).sum(dim=-1)
        delivery_shortfall = (
            new_delivered_count < minimum_delivered
        )
        redump = (
            (self._expert_phase == 12)
            & (~delivery_registered)
            & (active_residual_count > 0)
            & (
                (
                    active_residual_count > maximum_residual
                )
                | delivery_shortfall
            )
            & (
                self._hopper_clearance
                >= self.cfg.expert_receiver_release_clearance_m
            )
            & (phase_elapsed >= steps(self.cfg.expert_redump_settle_s))
            & (
                self._dump_retry_count
                < int(self.cfg.expert_dump_retry_limit)
            )
        )
        self._dump_retry_count[redump] += 1
        self._advance_expert_phase(redump, 10, current_step)

        phase_elapsed = current_step - self._expert_phase_start_step
        leave = (self._expert_phase == 13) & (
            phase_elapsed >= steps(self.cfg.expert_retreat_after_dump_s)
        )
        self._advance_expert_phase(leave, 14, current_step)
        source_target = self.cfg.expert_source_return_target_xy
        reverse_source_heading_error = self._reverse_heading_error_to(
            source_target
        )
        source_distance = torch.linalg.vector_norm(
            root_local[:, :2]
            - torch.tensor(source_target, device=self.device).unsqueeze(0),
            dim=-1,
        )
        phase_elapsed = current_step - self._expert_phase_start_step
        source_return_gate_reached = (
            (root_x <= self.cfg.expert_source_return_gate_x)
            & (
                torch.abs(root_local[:, 1] - source_target[1])
                <= self.cfg.expert_source_return_lateral_max_m
            )
        )
        leave = (self._expert_phase == 14) & (
            (source_distance <= self.cfg.expert_source_return_tolerance_m)
            | source_return_gate_reached
            | (phase_elapsed >= steps(self.cfg.expert_return_timeout_s))
        )
        self._advance_expert_phase(leave, 15, current_step)

        forward = quat_apply(
            self.loader.data.body_quat_w.torch[:, self.front_chassis_body_id],
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(self.num_envs, 1),
        )
        source_alignment_error = self._wrap_angle(-torch.atan2(forward[:, 1], forward[:, 0]))
        source_waypoint_heading_error = self._heading_error_to(
            self.cfg.expert_source_alignment_waypoint_xy
        )
        rear_forward = quat_apply(
            self.loader.data.root_quat_w.torch,
            torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(
                self.num_envs, 1
            ),
        )
        rear_alignment_error = self._wrap_angle(
            -torch.atan2(rear_forward[:, 1], rear_forward[:, 0])
        )
        root_lane_heading_target = torch.atan2(
            source_control_lane_y - root_local[:, 1],
            torch.full_like(
                root_local[:, 0], self.cfg.expert_source_lane_lookahead_m
            ),
        )
        bucket_lane_heading_target = torch.atan2(
            source_control_lane_y - bucket_center_local[:, 1],
            torch.clamp(
                PICKUP_ZONE_X_RANGE[0] - bucket_center_local[:, 0],
                min=1.0,
            ),
        )
        source_lane_heading_target = torch.where(
            source_alignment_profile,
            bucket_lane_heading_target,
            root_lane_heading_target,
        )
        source_lane_heading_error = self._wrap_angle(
            source_lane_heading_target
            - torch.atan2(forward[:, 1], forward[:, 0])
        )
        phase_elapsed = current_step - self._expert_phase_start_step
        # Align the rear frame before driving forward.  The steering action is
        # rate limited, so a lateral-only gate can advance this phase while the
        # previous return command is still active and send the next cut beside
        # the pile.
        leave = (self._expert_phase == 15) & (
            (
                phase_elapsed
                >= steps(self.cfg.expert_source_reverse_align_min_s)
            )
            & (
                (
                    torch.abs(rear_alignment_error)
                    <= self.cfg.expert_source_rear_alignment_rad
                )
                | (root_x <= self.cfg.expert_source_reverse_align_gate_x)
            )
            | (phase_elapsed >= steps(self.cfg.expert_source_align_timeout_s))
        )
        repeated_reverse = self.cfg.expert_repeat_source_alignment & (self._cycle_count >= 2) & (self._expert_phase == 15)
        repeated_reverse_space_ready = root_x <= self.cfg.expert_repeated_source_reverse_gate_x
        # Heading alone can look aligned beside the material while there is
        # no distance left to correct lateral error. Establish an open-yard
        # forward alignment leg before accepting later return poses.
        self._second_one_pass_failed |= (repeated_reverse & ~repeated_reverse_space_ready
            & (phase_elapsed >= steps(self.cfg.expert_source_align_timeout_s)))
        leave &= ~repeated_reverse | repeated_reverse_space_ready
        self._advance_expert_phase(leave, 16, current_step)
        phase_elapsed = current_step - self._expert_phase_start_step
        cycle_reset_steps = torch.where(
            self._cycle_count >= 2,
            torch.full_like(
                self._cycle_count,
                steps(self.cfg.expert_third_cycle_reset_s),
            ),
            torch.full_like(
                self._cycle_count,
                steps(self.cfg.expert_cycle_reset_s),
            ),
        )
        generic_cycle_reset_ready = (
            (root_x >= self.cfg.expert_source_alignment_gate_x)
            & (torch.abs(root_local[:, 1]) <= 1.00)
            & (
                torch.abs(source_alignment_error)
                <= self.cfg.expert_source_alignment_rad
            )
        )
        second_cycle_reset_ready = (
            (root_x >= self.cfg.expert_source_alignment_gate_x)
            & second_source_aligned
        )
        cycle_reset_ready = torch.where(
            source_alignment_profile,
            second_cycle_reset_ready,
            generic_cycle_reset_ready,
        )
        cycle_reset_timeout = (
            (self._expert_phase == 16)
            & (phase_elapsed >= cycle_reset_steps)
        )
        self._second_one_pass_failed |= (
            cycle_reset_timeout & source_alignment_profile
        )
        leave = (self._expert_phase == 16) & (
            cycle_reset_ready
            | (cycle_reset_timeout & (~source_alignment_profile))
        )
        self._expert_retry_count[leave] = 0
        self._dump_retry_count[leave] = 0
        self._second_capture_latched[leave] = False
        self._second_source_straightened[leave] = False
        self._second_entry_straightening[leave] = False
        self._second_entry_rear_aligned[leave] = False
        self._second_capture_bucket_target[leave] = float(
            self.cfg.expert_second_capture_bucket_rad
        )
        self._advance_expert_phase(leave, 0, current_step)

        wheel = torch.zeros(self.num_envs, device=self.device)
        steering = torch.zeros_like(wheel)
        boom = torch.full_like(wheel, -0.17)
        bucket = torch.where(
            self._cycle_count == 0,
            torch.full_like(wheel, self.cfg.expert_first_open_bucket_rad),
            torch.full_like(wheel, self.cfg.expert_source_travel_bucket_rad),
        )
        phase = self._expert_phase
        second_source_approach_steering = torch.clamp(
            self.cfg.expert_second_source_align_steering_gain
            * source_lane_heading_error,
            -self.cfg.expert_second_source_align_steering_limit_rad,
            self.cfg.expert_second_source_align_steering_limit_rad,
        )
        if self.cfg.expert_source_lane_steering_enabled:
            source_lane_steering = torch.clamp(
                self.cfg.expert_source_lane_steering_gain
                * source_lane_heading_error,
                -self.cfg.expert_source_lane_steering_limit_rad,
                self.cfg.expert_source_lane_steering_limit_rad,
            )
            source_lane_control = (
                (self._cycle_count > 0)
                & ((phase == 0) | (phase == 1))
            )
            steering = torch.where(
                source_lane_control, source_lane_steering, steering
            )
        closed_bucket_target = torch.where(
            self._cycle_count == 0,
            torch.full_like(bucket, self.cfg.expert_granular_closed_bucket_rad),
            torch.full_like(bucket, self.cfg.expert_depleted_closed_bucket_rad),
        )
        wheel = torch.where(phase == 1, approach_speed, wheel)
        phase_elapsed_now = current_step - self._expert_phase_start_step
        first_source_approach = (phase == 1) & (self._cycle_count == 0)
        first_source_positioned = first_source_approach & (root_x >= approach_x)
        first_source_crossing = first_source_approach & (~first_source_positioned)
        # Start outside the retained pocket.  Carry the cutting plate above
        # the front sill, stop at a shallow first-cut X, then lower before
        # curling.  This prevents the whole 160-particle face from packing
        # under the boom during the initial settle.
        boom = torch.where(
            (phase == 0) & (self._cycle_count == 0),
            torch.full_like(boom, self.cfg.expert_source_crossing_boom_rad),
            boom,
        )
        boom = torch.where(
            first_source_crossing,
            torch.full_like(boom, self.cfg.expert_source_crossing_boom_rad),
            boom,
        )
        wheel = torch.where(first_source_positioned, torch.zeros_like(wheel), wheel)
        depleted_source_approach = (phase == 1) & (self._cycle_count > 0)
        depleted_clearance_ready = (
            phase_elapsed_now
            >= steps(self.cfg.expert_source_clearance_curl_s)
        ) & (bucket_pos >= self.cfg.expert_source_open_bucket_rad)
        wheel = torch.where(
            depleted_source_approach,
            torch.where(
                depleted_clearance_ready,
                torch.full_like(wheel, 0.82),
                torch.zeros_like(wheel),
            ),
            wheel,
        )
        steering = torch.where(
            depleted_source_approach,
            torch.where(
                depleted_clearance_ready,
                second_source_approach_steering,
                torch.zeros_like(steering),
            ),
            steering,
        )
        second_approach_hold = (
            depleted_source_approach
            & second_one_pass_profile
            & (root_x >= approach_x)
            & (~second_source_aligned)
        )
        wheel = torch.where(
            second_approach_hold,
            torch.full_like(
                wheel, self.cfg.expert_second_entry_forward_speed
            ),
            wheel,
        )
        bucket = torch.where(
            (phase == 1) & (self._cycle_count > 0),
            torch.full_like(bucket, self.cfg.expert_source_travel_bucket_rad),
            bucket,
        )
        boom = torch.where(
            depleted_source_approach & (~depleted_clearance_ready),
            torch.full_like(boom, self.cfg.expert_source_open_boom_rad),
            boom,
        )
        depleted_penetration = (phase == 2) & (self._cycle_count > 0)
        first_penetration = (phase == 2) & (self._cycle_count == 0)
        first_at_depth = first_penetration & (
            root_x >= approach_x + self.cfg.expert_first_penetration_m
        )
        # Lip contact ends the fully open insertion.  The following low crowd
        # and pre-curl moves the load into the inner pocket before sealing.
        first_open_insert = (
            first_penetration
            & (~first_at_depth)
            & (~self._first_breakout_latched)
        )
        wheel = torch.where(
            phase == 2,
            torch.where(depleted_penetration, approach_speed, curl_speed),
            wheel,
        )
        wheel = torch.where(
            first_open_insert,
            torch.full_like(wheel, self.cfg.expert_first_penetration_speed),
            wheel,
        )
        wheel = torch.where(first_at_depth, torch.zeros_like(wheel), wheel)
        first_capture_crowd = (
            (phase == 2)
            & (self._cycle_count == 0)
            & self._first_breakout_latched
        )
        wheel = torch.where(
            first_capture_crowd,
            torch.where(
                first_at_depth,
                torch.zeros_like(wheel),
                torch.full_like(wheel, self.cfg.expert_first_capture_crowd_speed),
            ),
            wheel,
        )
        depleted_open_insert = (
            depleted_penetration
            & (
                phase_elapsed_now
                < steps(self.cfg.expert_depleted_open_insert_s)
            )
        )
        wheel = torch.where(
            depleted_open_insert,
            torch.full_like(
                wheel, self.cfg.expert_depleted_open_insert_speed
            ),
            wheel,
        )
        depleted_at_depth = depleted_penetration & (
            root_x
            >= approach_x + depleted_penetration_m
        )
        wheel = torch.where(depleted_at_depth, torch.zeros_like(wheel), wheel)
        depleted_drive_and_curl = depleted_penetration & (~depleted_open_insert)
        wheel = torch.where(
            depleted_drive_and_curl,
            torch.where(
                second_one_pass_profile,
                torch.full_like(
                    wheel, self.cfg.expert_second_curl_drive_speed
                ),
                torch.full_like(
                    wheel, self.cfg.expert_depleted_preload_speed
                ),
            ),
            wheel,
        )
        boom = torch.where(
            (phase == 2) & (~depleted_open_insert), curl_boom, boom
        )
        boom = torch.where(
            first_open_insert,
            torch.full_like(boom, self.cfg.expert_source_lowered_boom_rad),
            boom,
        )
        boom = torch.where(
            first_capture_crowd,
            torch.full_like(boom, self.cfg.expert_first_capture_crowd_boom_rad),
            boom,
        )
        boom = torch.where(
            (phase == 3) & (self._cycle_count == 0),
            torch.full_like(boom, self.cfg.expert_first_capture_lift_command),
            boom,
        )
        boom = torch.where(
            (phase == 6) & (self._cycle_count == 0), curl_boom, boom
        )
        bucket = torch.where(
            (phase == 2) & (~depleted_open_insert),
            closed_bucket_target,
            bucket,
        )
        bucket = torch.where(
            first_open_insert,
            torch.full_like(bucket, self.cfg.expert_first_open_bucket_rad),
            bucket,
        )
        bucket = torch.where(
            first_capture_crowd,
            torch.full_like(
                bucket, self.cfg.expert_first_capture_bucket_target_rad
            ),
            bucket,
        )
        bucket = torch.where(
            (phase == 3) & (self._cycle_count == 0),
            closed_bucket_target,
            bucket,
        )
        # Later, low piles use a staged topology: shallow penetration, low
        # preload curl, then breakout lift.  The preload is accepted only once
        # the measured bucket joint reaches its target with material still in
        # the bucket region; phase 7 then verifies a genuinely lifted load.
        depleted_preload = ((phase == 3) | (phase == 6)) & (
            self._cycle_count > 0
        )
        wheel = torch.where(
            depleted_preload,
            torch.full_like(wheel, self.cfg.expert_depleted_preload_speed),
            wheel,
        )
        if self.cfg.expert_hold_captured_preload:
            wheel = torch.where(
                depleted_preload & captured, torch.zeros_like(wheel), wheel
            )
        boom = torch.where(
            depleted_preload,
            torch.full_like(boom, self.cfg.expert_depleted_preload_boom_rad),
            boom,
        )
        bucket = torch.where(
            depleted_preload,
            torch.full_like(bucket, self.cfg.expert_depleted_lift_bucket_rad),
            bucket,
        )
        # The feasibility profile deliberately lifts a measured second load
        # before closing it further.  Apply this specialization after the
        # generic depleted-pile preload so it has final command priority.
        staged_second_capture = (
            staged_second_profile
            & (
                captured
                | (second_one_pass_profile & self._second_capture_latched)
            )
            & ((phase == 2) | (phase == 3) | (phase == 6))
        )
        wheel = torch.where(
            staged_second_capture, torch.zeros_like(wheel), wheel
        )
        boom = torch.where(
            staged_second_capture,
            torch.where(
                second_one_pass_profile & self._second_capture_latched,
                torch.full_like(
                    boom, self.cfg.expert_second_preload_boom_rad
                ),
                torch.full_like(
                    boom, self.cfg.expert_second_capture_boom_rad
                ),
            ),
            boom,
        )
        bucket = torch.where(
            staged_second_capture,
            torch.where(
                second_one_pass_profile & self._second_capture_latched,
                self._second_capture_bucket_target,
                torch.full_like(
                    bucket, self.cfg.expert_second_capture_bucket_rad
                ),
            ),
            bucket,
        )
        # On the third cut the low face lies below the nearly level cutting
        # plate used by the earlier pressure-packed scoops.  Pitch the toe
        # down and advance slowly so the existing plate acts as a ramp before
        # the combined lift-and-curl breakout.
        third_toe_insert = (
            (phase == 6)
            & (self._cycle_count >= 2)
            & (
                phase_elapsed_now
                < steps(self.cfg.expert_third_toe_insert_s)
            )
        )
        wheel = torch.where(
            third_toe_insert,
            torch.full_like(wheel, self.cfg.expert_third_toe_insert_speed),
            wheel,
        )
        boom = torch.where(
            third_toe_insert,
            torch.full_like(boom, self.cfg.expert_third_toe_insert_boom_rad),
            boom,
        )
        bucket = torch.where(
            third_toe_insert,
            torch.full_like(bucket, self.cfg.expert_third_open_bucket_rad),
            bucket,
        )
        third_capture_drive = (
            (phase == 6)
            & (self._cycle_count >= 2)
            & (~third_toe_insert)
        )
        wheel = torch.where(
            third_capture_drive,
            torch.full_like(
                wheel, self.cfg.expert_third_capture_drive_speed
            ),
            wheel,
        )
        # The generic retry advances even with a measured lip load. Latch it
        # before overriding the low-insertion drive so a brief loss of contact
        # cannot restart the forward push during this attempt.
        later_load_hold = (
            staged_later_profile
            & self._second_capture_latched
            & ((phase == 3) | (phase == 6))
        )
        wheel = torch.where(later_load_hold, torch.zeros_like(wheel), wheel)
        boom = torch.where(later_load_hold, self.cfg.expert_later_preload_boom_rad, boom)
        bucket = torch.where(later_load_hold, self._second_capture_bucket_target, bucket)
        if self.cfg.expert_later_cleanup_scoops and self.cfg.expert_later_crowd_s > 0:
            # Feed the lip load farther in at low speed. Once it has entered
            # the inner pocket, keep the chassis stopped for breakout.
            later_crowd = (
                later_load_hold
                & (self._later_capture_start_step >= 0)
                & (current_step - self._later_capture_start_step < steps(self.cfg.expert_later_crowd_s))
                & (~capture_trigger_ready)
            )
            wheel = torch.where(later_crowd, self.cfg.expert_later_crowd_speed, wheel)
        retry_reverse_speed = torch.where(
            root_x > retry_retreat_x,
            torch.full_like(wheel, -0.55),
            torch.zeros_like(wheel),
        )
        wheel = torch.where(phase == 4, retry_reverse_speed, wheel)
        retry_opening = (phase == 4) | (
            (phase == 5) & (~retry_open_ready)
        )
        boom = torch.where(
            retry_opening,
            torch.full_like(boom, self.cfg.expert_source_open_boom_rad),
            boom,
        )
        bucket = torch.where(
            retry_opening,
            retry_open_target,
            bucket,
        )
        retry_approach_speed = torch.where(
            ~retry_open_ready,
            torch.zeros_like(wheel),
            torch.full_like(wheel, 0.82),
        )
        wheel = torch.where(phase == 5, retry_approach_speed, wheel)
        # Close in place after a retry; the preceding approach has already
        # placed the cutting edge under the material face.
        wheel = torch.where(
            (phase == 6) & (self._cycle_count == 0),
            torch.zeros_like(wheel),
            wheel,
        )
        bucket = torch.where(
            (phase == 6) & (self._cycle_count == 0),
            closed_bucket_target,
            bucket,
        )
        phase_elapsed_now = current_step - self._expert_phase_start_step
        secure_load = (phase == 7) & (phase_elapsed_now < secure_load_steps)
        later_secure_load = secure_load & (self._cycle_count > 0)
        first_secure_load = secure_load & (self._cycle_count == 0)
        boom = torch.where(
            (phase >= 7) & (phase <= 10),
            torch.full_like(boom, self.cfg.expert_transport_boom_rad),
            boom,
        )
        # The first pressure-packed cut uses a short reverse breakout.  Later
        # cuts hold the chassis still while lifting because their shallow
        # payload otherwise drains over the cutting plate.
        boom = torch.where(
            secure_load,
            torch.full_like(boom, self.cfg.expert_first_secure_boom_command),
            boom,
        )
        later_secure_boom = torch.clamp(
            curl_boom + self.cfg.expert_secure_boom_offset_rad,
            min=self.cfg.expert_secure_boom_range[0],
            max=self.cfg.expert_secure_boom_range[1],
        )
        boom = torch.where(later_secure_load, later_secure_boom, boom)
        wheel = torch.where(
            later_secure_load,
            torch.full_like(wheel, self.cfg.expert_secure_retreat_speed),
            wheel,
        )
        wheel = torch.where(
            first_secure_load,
            torch.full_like(wheel, self.cfg.expert_first_breakout_retreat_speed),
            wheel,
        )
        wheel = torch.where(
            (phase == 7) & (~secure_load),
            torch.full_like(wheel, self.cfg.expert_lift_retreat_speed),
            wheel,
        )
        wheel = torch.where(
            (phase == 7) & (self._cycle_count > 0),
            torch.full_like(
                wheel, self.cfg.expert_depleted_lift_retreat_speed
            ),
            wheel,
        )
        third_breakout = (phase == 7) & (self._cycle_count >= 2) & (~staged_later_profile)
        third_capture_settle = third_breakout & (
            phase_elapsed_now
            < steps(self.cfg.expert_third_capture_settle_s)
        )
        # Release crowd drive at capture.  Close slowly around the measured
        # core while the cutting plate stays at its capture height; after the
        # particles have settled behind the lip, perform the combined lift
        # and final curl.  This avoids sweeping the sparse load out with an
        # instantaneous full-range hydraulic command.
        wheel = torch.where(third_breakout, torch.zeros_like(wheel), wheel)
        boom = torch.where(
            third_breakout,
            torch.where(
                third_capture_settle,
                torch.full_like(
                    boom, self.cfg.expert_third_capture_boom_rad
                ),
                torch.full_like(
                    boom, self.cfg.expert_third_breakout_boom_rad
                ),
            ),
            boom,
        )
        bucket = torch.where(
            (phase >= 7) & (phase <= 10),
            closed_bucket_target,
            bucket,
        )
        staged_second_lift = staged_second_profile & (phase == 7)
        wheel = torch.where(
            staged_second_lift, torch.zeros_like(wheel), wheel
        )
        boom = torch.where(
            staged_second_lift,
            torch.where(
                phase_elapsed_now < secure_load_steps,
                torch.where(
                    second_one_pass_profile,
                    torch.full_like(
                        boom, self.cfg.expert_second_preload_boom_rad
                    ),
                    torch.full_like(
                        boom, self.cfg.expert_second_capture_boom_rad
                    ),
                ),
                torch.full_like(boom, self.cfg.expert_transport_boom_rad),
            ),
            boom,
        )
        bucket = torch.where(
            staged_second_lift,
            torch.where(
                second_one_pass_profile & self._second_capture_latched,
                torch.full_like(
                    bucket, self.cfg.expert_second_secure_bucket_rad
                ),
                torch.full_like(
                    bucket, self.cfg.expert_second_capture_bucket_rad
                ),
            ),
            bucket,
        )
        bucket = torch.where(
            third_capture_settle,
            torch.full_like(
                bucket, self.cfg.expert_third_capture_bucket_rad
            ),
            bucket,
        )
        later_staged_lift = staged_later_profile & (phase == 7)
        wheel = torch.where(later_staged_lift, torch.zeros_like(wheel), wheel)
        later_still_securing = (phase_elapsed_now < secure_load_steps) | (~third_bucket_secured)
        boom = torch.where(
            later_staged_lift,
            torch.where(
                later_still_securing,
                torch.full_like(boom, self.cfg.expert_later_secure_boom_rad),
                torch.full_like(boom, self.cfg.expert_transport_boom_rad),
            ),
            boom,
        )
        bucket = torch.where(later_staged_lift, self.cfg.expert_second_secure_bucket_rad, bucket)
        if self.cfg.expert_lift_before_curl:
            # Boom and bucket axes have opposite signs. Compensate most of the
            # initial boom rotation to lift the lip without sweeping it forward.
            breakout = later_staged_lift & (
                phase_elapsed_now < steps(self.cfg.expert_later_breakout_s)
            )
            compensated_bucket = self._second_capture_bucket_target + (
                torch.clamp_min(boom_pos - self._later_lift_start_boom, 0.0)
                * self.cfg.expert_later_pitch_compensation
            )
            boom = torch.where(
                later_staged_lift,
                torch.where(
                    breakout,
                    torch.full_like(boom, self.cfg.expert_later_breakout_boom_rad),
                    torch.full_like(boom, self.cfg.expert_transport_boom_rad),
                ),
                boom,
            )
            bucket = torch.where(breakout, compensated_bucket, bucket)
        wheel = torch.where(phase == 8, torch.full_like(wheel, -0.85), wheel)
        steering = torch.where(phase == 8, torch.full_like(steering, 0.48), steering)
        receiver_steering = torch.clamp(
            1.15 * receiver_heading_error,
            -self.cfg.expert_receiver_steering_limit_rad,
            self.cfg.expert_receiver_steering_limit_rad,
        )
        receiver_speed = torch.linalg.vector_norm(
            self.loader.data.root_lin_vel_w.torch[:, :2], dim=-1
        )
        receiver_stalled = (
            (phase == 10)
            & (phase_elapsed_now >= steps(0.75))
            & (receiver_speed < 0.08)
        )
        unstick_idle = self._receiver_unstick_start_step < 0
        start_unstick = receiver_stalled & unstick_idle
        self._receiver_unstick_start_step[:] = torch.where(
            start_unstick,
            current_step,
            self._receiver_unstick_start_step,
        )
        unstick_elapsed = current_step - self._receiver_unstick_start_step
        unstick_active = (
            (phase == 10)
            & (self._receiver_unstick_start_step >= 0)
            & (
                unstick_elapsed
                < steps(self.cfg.expert_receiver_unstick_total_s)
            )
        )
        unstick_reverse = unstick_active & (
            unstick_elapsed
            < steps(self.cfg.expert_receiver_unstick_reverse_s)
        )
        unstick_complete = (
            (self._receiver_unstick_start_step >= 0)
            & (
                (phase != 10)
                | (
                    unstick_elapsed
                    >= steps(self.cfg.expert_receiver_unstick_total_s)
                )
            )
        )
        self._receiver_unstick_start_step[unstick_complete] = -1
        # A latched reverse/forward pulse unloads tire lateral force.  Keep the
        # receiver heading command active on the forward leg.  The reverse leg
        # uses the opposite articulation, forming a physical three-point turn
        # that continues rotating the chassis toward the compact receiver.
        receiver_steering = torch.where(
            unstick_reverse,
            -receiver_steering,
            receiver_steering,
        )
        wheel = torch.where(
            phase == 9,
            torch.full_like(wheel, self.cfg.expert_receiver_turn_speed),
            wheel,
        )
        wheel = torch.where(
            phase == 10,
            torch.full_like(wheel, self.cfg.expert_receiver_approach_speed),
            wheel,
        )
        wheel = torch.where(
            unstick_active,
            torch.where(
                unstick_reverse,
                torch.full_like(wheel, self.cfg.expert_receiver_unstick_reverse_speed),
                torch.full_like(wheel, self.cfg.expert_receiver_unstick_forward_speed),
            ),
            wheel,
        )
        steering = torch.where((phase == 9) | (phase == 10), receiver_steering, steering)

        current_steering = self.loader.data.joint_pos.torch[:, self.steering_joint_ids[0]]
        dump_or_settle = (phase == 11) | (phase == 12)
        dump_boom_target = torch.where(
            self._cycle_count == 0,
            torch.full_like(boom, self.cfg.expert_dump_boom_rad),
            torch.full_like(boom, self.cfg.expert_later_dump_boom_rad),
        )
        delivery_settle_elapsed = current_step - self._expert_phase_start_step
        shaking_payload = dump_or_settle & (
            delivery_settle_elapsed < steps(self.cfg.expert_dump_shake_s)
        )
        separate_bucket = (phase == 12) & (~shaking_payload) & (
            self._hopper_clearance
            < self.cfg.expert_receiver_release_clearance_m
        )
        separation_bucket_target = torch.where(
            self._cycle_count == 0,
            torch.full_like(
                bucket, self.cfg.expert_receiver_separation_bucket_rad
            ),
            torch.full_like(
                bucket, self.cfg.expert_later_separation_bucket_rad
            ),
        )
        wheel = torch.where(
            separate_bucket,
            torch.full_like(wheel, self.cfg.expert_receiver_separation_speed),
            wheel,
        )
        steering = torch.where(dump_or_settle, current_steering, steering)
        boom = torch.where(
            dump_or_settle, dump_boom_target, boom
        )
        bucket = torch.where(
            dump_or_settle, torch.full_like(bucket, self.cfg.expert_dump_bucket_rad), bucket
        )
        shake_half_period_steps = max(
            1, steps(self.cfg.expert_dump_shake_half_period_s)
        )
        shake_inward = (
            torch.div(
                delivery_settle_elapsed,
                shake_half_period_steps,
                rounding_mode="floor",
            )
            % 2
            == 0
        )
        shake_bucket_target = torch.where(
            shake_inward,
            torch.full_like(bucket, self.cfg.expert_dump_shake_bucket_rad),
            torch.full_like(bucket, self.cfg.expert_dump_bucket_rad),
        )
        bucket = torch.where(shaking_payload, shake_bucket_target, bucket)
        boom = torch.where(
            separate_bucket,
            torch.full_like(
                boom, self.cfg.expert_receiver_separation_boom_rad
            ),
            boom,
        )
        bucket = torch.where(
            separate_bucket,
            separation_bucket_target,
            bucket,
        )
        # Cycle completion already requires a conservative receiver clearance.
        # Use phase 13 to unload articulation before backing toward the source.
        wheel = torch.where(phase == 13, torch.zeros_like(wheel), wheel)
        boom = torch.where(
            phase == 13,
            torch.full_like(boom, self.cfg.expert_dump_boom_rad),
            boom,
        )
        bucket = torch.where(
            phase == 13,
            torch.full_like(bucket, self.cfg.expert_dump_bucket_rad),
            bucket,
        )
        phase14_clear_of_receiver = (phase == 14) & (
            self._hopper_clearance >= 2.50
        )
        phase14_near_receiver = (phase == 14) & (~phase14_clear_of_receiver)
        boom = torch.where(
            phase14_near_receiver,
            torch.full_like(boom, self.cfg.expert_dump_boom_rad),
            boom,
        )
        bucket = torch.where(
            phase14_near_receiver,
            torch.full_like(bucket, self.cfg.expert_dump_bucket_rad),
            bucket,
        )
        boom = torch.where(
            phase14_clear_of_receiver, torch.full_like(boom, 0.42), boom
        )
        bucket = torch.where(
            phase14_clear_of_receiver,
            torch.full_like(bucket, 0.58),
            bucket,
        )

        reverse_return_steering = torch.clamp(
            -1.80 * reverse_source_heading_error,
            -self.cfg.expert_return_steering_limit_rad,
            self.cfg.expert_return_steering_limit_rad,
        )
        reverse_return_speed = torch.where(
            (torch.abs(reverse_source_heading_error) > 0.25)
            | (source_distance < 2.0),
            torch.full_like(wheel, -0.24),
            torch.full_like(wheel, -0.42),
        )
        return_straightening = (phase == 14) & (
            phase_elapsed_now < steps(self.cfg.expert_return_straighten_s)
        )
        wheel = torch.where(
            phase == 14,
            torch.where(return_straightening, torch.zeros_like(wheel), reverse_return_speed),
            wheel,
        )
        steering = torch.where(
            phase == 13, torch.zeros_like(steering), steering
        )
        steering = torch.where(
            phase == 14,
            torch.where(
                return_straightening,
                torch.zeros_like(steering),
                reverse_return_steering,
            ),
            steering,
        )
        source_reverse_align_steering = torch.clamp(
            -self.cfg.expert_source_align_steering_gain
            * source_waypoint_heading_error
            + self.cfg.expert_source_align_rear_gain
            * rear_alignment_error,
            -self.cfg.expert_source_align_steering_limit_rad,
            self.cfg.expert_source_align_steering_limit_rad,
        )
        # Aim the bucket-side frame at the source waypoint and hand off as
        # soon as the loader enters the guarded source window.
        forward_alignment_heading_error = source_waypoint_heading_error
        source_forward_align_steering = torch.clamp(
            self.cfg.expert_source_align_steering_gain
            * forward_alignment_heading_error
            + self.cfg.expert_source_align_rear_gain
            * rear_alignment_error,
            -self.cfg.expert_source_align_steering_limit_rad,
            self.cfg.expert_source_align_steering_limit_rad,
        )
        # The generic return controller aims at the source waypoint at y=0.
        # For the accelerated second cut, aim at the guarded vehicle lane used
        # by the acceptance gate; otherwise the controller drives away from
        # the lane while the gate waits for it to return.
        second_source_forward_align_steering = torch.clamp(
            self.cfg.expert_second_source_align_steering_gain
            * source_lane_heading_error,
            -self.cfg.expert_second_source_align_steering_limit_rad,
            self.cfg.expert_second_source_align_steering_limit_rad,
        )
        active_source_forward_align_steering = torch.where(
            source_alignment_profile,
            second_source_forward_align_steering,
            source_forward_align_steering,
        )
        second_forward_straightening = (
            (phase == 16)
            & source_alignment_profile
            & (~self._second_source_straightened)
        )
        source_reverse_steering_ready = current_steering <= 0.02
        wheel = torch.where(
            phase == 15,
            torch.where(
                source_reverse_steering_ready,
                torch.full_like(
                    wheel, self.cfg.expert_source_align_reverse_speed
                ),
                torch.zeros_like(wheel),
            ),
            wheel,
        )
        steering = torch.where(
            phase == 15,
            source_reverse_align_steering,
            steering,
        )
        wheel = torch.where(
            phase == 16,
            torch.where(
                second_forward_straightening,
                torch.full_like(
                    wheel, self.cfg.expert_second_straighten_speed
                ),
                torch.full_like(wheel, self.cfg.expert_source_align_speed),
            ),
            wheel,
        )
        steering = torch.where(
            phase == 16,
            torch.where(
                second_forward_straightening,
                torch.zeros_like(steering),
                active_source_forward_align_steering,
            ),
            steering,
        )
        second_pre_entry_align = (
            (phase == 16)
            & source_alignment_profile
            & self._second_entry_straightening
            & (~second_source_aligned)
        )
        second_pre_entry_reverse = (
            second_pre_entry_align & (~self._second_entry_rear_aligned)
        )
        wheel = torch.where(
            second_pre_entry_align,
            torch.where(
                second_pre_entry_reverse,
                torch.full_like(
                    wheel, self.cfg.expert_second_entry_straighten_speed
                ),
                torch.full_like(
                    wheel, self.cfg.expert_second_entry_forward_speed
                ),
            ),
            wheel,
        )
        # An articulated loader cannot change the rear-frame heading by
        # reversing with a neutral joint.  Reuse the already validated source
        # reverse-alignment steering law so this short back-up is a genuine
        # three-point correction.  On the forward leg, keep closing the
        # measured source-lane heading error; a neutral command preserves the
        # roughly 0.17 rad front-frame error and drives the long bucket nose
        # back toward the edge of the retained pile.
        steering = torch.where(
            second_pre_entry_align,
            torch.where(
                second_pre_entry_reverse,
                source_reverse_align_steering,
                active_source_forward_align_steering,
            ),
            steering,
        )

        if self.cfg.expert_later_cleanup_scoops and not self.cfg.expert_later_crowd_s:
            source_driving = staged_later_profile & (
                (phase == 1) | (phase == 2) | (phase == 3) | (phase == 5) | (phase == 6)
            )
            at_source_limit = source_driving & (root_x >= self.cfg.expert_later_cleanup_max_root_x)
            wheel = torch.where(at_source_limit, torch.clamp_max(wheel, 0.0), wheel)

        desired = self._targets_to_actions(wheel, boom, bucket, steering=steering)
        delta_limits = torch.tensor(
            self.cfg.expert_action_delta_limits, device=self.device
        ).unsqueeze(0).repeat(self.num_envs, 1)
        delta_limits[:, 3] = torch.where(
            dump_or_settle,
            torch.full_like(
                delta_limits[:, 3], self.cfg.expert_dump_action_delta_limit
            ),
            delta_limits[:, 3],
        )
        delta_limits[:, 2] = torch.where(
            third_breakout,
            torch.full_like(
                delta_limits[:, 2],
                self.cfg.expert_third_breakout_boom_action_delta_limit,
            ),
            delta_limits[:, 2],
        )
        delta_limits[:, 3] = torch.where(
            third_breakout,
            torch.full_like(
                delta_limits[:, 3],
                self.cfg.expert_third_breakout_bucket_action_delta_limit,
            ),
            delta_limits[:, 3],
        )
        delta_limits *= self.cfg.expert_motion_scale
        action_delta = torch.clamp(
            desired - self._expert_actions, -delta_limits, delta_limits
        )
        self._expert_actions[:] = torch.clamp(
            self._expert_actions + action_delta, -1.0, 1.0
        )
        return self._expert_actions.clone()


__all__ = ["EXPERT_PHASE_NAMES", "WheelLoaderGranularMultiCycleEnv"]
