"""Short V5 scoop driven by the measured cutting edge and local apron grade."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from .pile_cut_selection import entry_pose_ready, raised_pickup_support_height
from .transfer_apron_layout import support_for as transfer_support_for

from .granular_multicycle_layout import (
    FEED_RAMP_CENTER,
    FEED_RAMP_PITCH_RAD,
    FEED_RAMP_SIZE,
    PICKUP_APRON_CENTER,
    PICKUP_APRON_PITCH_RAD,
    PICKUP_APRON_SIZE,
)


# Front lower corner of the V5 cutting-plate collider, in bucket coordinates.
# The plate is 0.80 x 2.80 x 0.08 m, centered at (1.86, 0, -0.23) and
# rotated -0.55 rad about Y. Control the blade itself, not the bucket origin.
_PLATE_ANGLE = 0.55
_COS_PLATE = math.cos(_PLATE_ANGLE)
_SIN_PLATE = math.sin(_PLATE_ANGLE)
_LIP_X = 1.86 + 0.40 * _COS_PLATE + 0.04 * _SIN_PLATE
_LIP_Z = -0.23 + 0.40 * _SIN_PLATE - 0.04 * _COS_PLATE


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(value, low))


def _smoothstep(value: float) -> float:
    value = _clamp(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _apron_height(x: float) -> float:
    """Top of the active rigid support surface at env-local x in the bay."""
    if x < 6.18:
        return 0.0  # The painted wear strip has no collider.
    angle = PICKUP_APRON_PITCH_RAD
    center = PICKUP_APRON_CENTER
    size = PICKUP_APRON_SIZE
    top_x = center[0] - 0.5 * size[2] * math.sin(angle)
    half_span = 0.5 * size[0] * math.cos(angle)
    if x < top_x - half_span:
        return 0.015
    if x > top_x + half_span:
        angle, center, size = FEED_RAMP_PITCH_RAD, FEED_RAMP_CENTER, FEED_RAMP_SIZE
    return center[2] + math.tan(angle) * (x - center[0]) + 0.5 * size[2] / math.cos(angle)


@dataclass(frozen=True)
class _ScoopProfile:
    insert_distance_m: float
    insert_wheel_rad_s: float
    gather_wheel_rad_s: float
    final_lip_x_m: float


_PROFILES = {
    "nominal": _ScoopProfile(0.70, 0.52, 0.24, 7.62),
    "deeper": _ScoopProfile(0.97, 0.60, 0.26, 7.88),
    "floor_roll": _ScoopProfile(1.22, 0.64, 0.0, 7.56),
    "clearance_roll": _ScoopProfile(1.22, 0.64, 0.0, 7.56),
    "seam_roll": _ScoopProfile(1.22, 0.64, 0.0, 7.56),
}


class LipScoopController:
    """One bounded approach, scoop, breakout and reverse on the original V5 bay.

    The controller uses privileged simulation state for an isolated diagnostic.
    It returns ordinary normalized V5 actions and writes no simulator state.
    """

    def __init__(self, task, variant: str = "nominal", *, cut_target_x_m: float | None = None,
                 lane_target_y_m: float | None = None, adaptive_loading: bool = False,
                 minimum_inboard_particles: int = 2, distance_aware_insertion: bool = False,
                 crowd_during_curl: bool = False, maximum_cut_x_m: float = 8.10,
                 supervised_full_cut: bool = False, geometry_limited_forward: bool = False,
                 low_apron_entry: bool = False, match_apron_pitch: bool = False) -> None:
        if task.num_envs != 1:
            raise ValueError("LipScoopController requires exactly one environment.")
        if variant not in _PROFILES:
            raise ValueError(f"Unknown lip scoop variant {variant!r}; choose from {tuple(_PROFILES)}.")
        self.task = task
        self.follow_apron_grade = getattr(task.cfg, "steeper_transfer_apron", False)
        self.gravity_funnel = getattr(task.cfg, "gravity_funnel_apron", False)
        self.surface_pitch_rad = None
        if getattr(task.cfg, "transfer_apron_v1", False):
            self._support_height = transfer_support_for(task.cfg)
        elif getattr(task.cfg, "raised_pickup_apron", False):
            self._support_height = lambda x, y: raised_pickup_support_height(x)
        else:
            self._support_height = lambda x, y: _apron_height(x)
        if lane_target_y_m is not None and not -0.28 <= lane_target_y_m <= 0.28:
            raise ValueError("Local lane targets must remain inside the protected central corridor.")
        self._lane_override = lane_target_y_m
        self.adaptive_loading = adaptive_loading
        if type(minimum_inboard_particles) is not int or not 1 <= minimum_inboard_particles <= task.cfg.particle_count:
            raise ValueError("The insertion load target must fit the current particle inventory.")
        self.minimum_inboard_particles = minimum_inboard_particles
        self.distance_aware_insertion = distance_aware_insertion
        self.crowd_during_curl = crowd_during_curl
        from .greedy_scoop_planner import rear_wall_cut_boundary
        minimum_cut = 7.30 if self.gravity_funnel else 8.10
        if not minimum_cut <= maximum_cut_x_m <= (rear_wall_cut_boundary() if geometry_limited_forward else 9.30):
            raise ValueError("Invalid maximum cut depth.")
        self.geometry_limited_forward = geometry_limited_forward
        self.low_apron_entry = low_apron_entry
        self.match_apron_pitch = match_apron_pitch
        if match_apron_pitch and not low_apron_entry:
            raise ValueError("Slope matching requires the low apron entry profile.")
        if low_apron_entry and variant != "seam_roll":
            raise ValueError("Low apron insertion uses the seam-roll clearance controller.")
        self.maximum_cut_x_m = maximum_cut_x_m
        self.supervised_full_cut = supervised_full_cut
        self.maximum_lip_x_m = 0.0
        self.maximum_insert_lip_x_m = 0.0
        self.cut_stop_reason = None
        self._progress_reference_x = None
        self._progress_reference_time = None
        self._curl_start_root_x = None
        self.curl_forward_distance_m = 0.0
        self._inboard_hold_steps = 0
        self.extended_cut = False
        self.profile = _PROFILES[variant]
        if cut_target_x_m is not None:
            if variant != "seam_roll" or not 7.30 <= cut_target_x_m <= maximum_cut_x_m:
                raise ValueError("Cut targets must lie inside the configured seam-roll depth limit.")
            self.profile = replace(
                self.profile,
                final_lip_x_m=cut_target_x_m,
                insert_distance_m=cut_target_x_m - 6.18,
            )
        self._seam_roll = variant == "seam_roll"
        self._clearance_roll = variant in ("clearance_roll", "seam_roll")
        self._floor_roll = self._clearance_roll or variant == "floor_roll"
        self.insert_time_budget_s = 4.45 if self._floor_roll else 4.2
        self.operation_time_budget_s = 13.0
        self._edge_height_bias = 0.0
        self._edge_setup_timeout_s = 3.25
        self.stage = "set_edge"
        self._stage_start = 0.0
        self._origin = task.scene.env_origins[0]
        self._device = task.device
        self._boom_body_id = task.loader.body_names.index("boom_link")
        self._front_id = task.front_chassis_body_id
        self._bucket_id = task.bucket_body_id
        self._joint_ids = (
            task.steering_joint_ids[0], task.boom_joint_ids[0], task.bucket_joint_ids[0]
        )
        # Both corners and the center expose chassis roll, which otherwise
        # hides the lower side of the blade beneath the apron.
        self._blade_local = torch.tensor(
            [(_LIP_X, y, _LIP_Z) for y in (-1.40, 0.0, 1.40)]
            + [(_COS_PLATE, 0.0, _SIN_PLATE), (0.0, 1.0, 0.0)],
            device=self._device,
        )
        self._front_local_y = torch.tensor([[0.0, 1.0, 0.0]], device=self._device)
        if self._floor_roll:
            # Floor collider is a box centered at (0.75, 0, -0.44).
            self._floor_local = torch.tensor(
                [(x, y, -0.50) for x in (0.0, 1.50) for y in (-1.40, 1.40)],
                device=self._device,
            )
        self._rollback_start_pitch = 0.0
        self._start_steer = 0.0
        self._insert_start_x = 0.0
        self._retreat_start_x = 0.0
        self._retreat_steer = 0.0
        self._carry_boom = 0.0
        self._carry_bucket = 0.0
        self._lane_y = 0.0

        # Public diagnostics for traces. Values are populated by action(0).
        self.lip_x = 0.0
        self.lip_y = 0.0
        self.lip_height_m = 0.0
        self.lip_clearance_m = 0.0
        self.floor_clearance_m = 0.0
        self.floor_nose_x = 0.0
        self.plate_pitch_rad = 0.0
        self.inboard_count = 0
        self.wheel_clearance_ahead_m = 0.0

    def _transition(self, stage: str, elapsed: float) -> None:
        self.stage = stage
        self._stage_start = elapsed

    def _select_lane(self, particle_local_w: torch.Tensor) -> float:
        x, y, z = particle_local_w.unbind(dim=-1)
        front_bank = (x >= 6.20) & (x <= 8.03) & (y.abs() <= 1.60) & (z <= 1.20)
        # Favor the nearest material that can enter the present cutting swath.
        weights = front_bank * torch.clamp(1.0 - (x - 6.20) / 2.10, min=0.0)
        weighted_y = (weights * y).sum() / weights.sum().clamp_min(1.0e-6)
        return _clamp(float(weighted_y.item()), -0.28, 0.28)

    def _lookahead_clearance(self, particle_world: torch.Tensor) -> float:
        """Conservative estimate using the same centered wheel envelope as V5."""
        task = self.task
        cfg = task.cfg
        wheels = task.loader.data.body_pos_w.torch[0, task.wheel_body_ids]
        delta = particle_world[:, None, :] - wheels[None, :, :]
        # Sweep the tire interval 16 cm forward. Reserve additional lateral
        # space for the short steering correction during insertion.
        dx = delta[..., 0] - delta[..., 0].clamp(0.0, 0.16)
        radial = torch.sqrt(dx.square() + delta[..., 2].square()) - (
            cfg.wheel_radius_m + math.sqrt(2.0) * cfg.particle_collision_half_extent_m
        )
        lateral = delta[..., 1].abs() - (
            cfg.wheel_collision_half_width_m + cfg.particle_collision_half_extent_m + 0.05
        )
        return float(torch.maximum(radial, lateral).min().item())

    def _blade_targets(
        self,
        boom: float,
        bucket: float,
        boom_height_gain: float,
        bucket_height_gain: float,
        target_clearance: float,
        target_pitch: float,
        *,
        reference_clearance: float | None = None,
    ) -> tuple[float, float]:
        # The boom and bucket joints rotate around opposite Y directions.
        # Solve locally for (blade height, plate pitch) together, since curling
        # alone raises the edge and lowering the boom alone changes its pitch.
        if reference_clearance is None:
            reference_clearance = self.lip_clearance_m
        height_error = _clamp(target_clearance - reference_clearance, -0.12, 0.16)
        pitch_error = _clamp(target_pitch - self.plate_pitch_rad, -0.14, 0.14)
        leverage = max(1.50, boom_height_gain + bucket_height_gain)
        boom_delta = (height_error + bucket_height_gain * pitch_error) / leverage
        boom_target = _clamp(boom + boom_delta, *self.task.cfg.boom_target_range)
        bucket_target = bucket + boom_target - boom - pitch_error
        # A boom limit can leave the requested blade height incompatible with
        # the pitch. Increase edge clearance through the bucket if necessary.
        predicted_height_change = (
            boom_height_gain * (boom_target - boom)
            + bucket_height_gain * (bucket_target - bucket)
        )
        if predicted_height_change < height_error and bucket_height_gain < -0.7:
            bucket_target += (height_error - predicted_height_change) / bucket_height_gain
        elif (
            self.stage == "insert"
            and self.follow_apron_grade
            and reference_clearance is None
            and boom_target <= self.task.cfg.boom_target_range[0] + 1.0e-4
            and predicted_height_change > height_error
            and bucket_height_gain < -0.7
            and self.floor_clearance_m >= 0.022
        ):
            # When boom hits its lower limit on the steeper apron knee, keep
            # the cutting lip on the ramp instead of curling 20+ cm into
            # mid-air over a thin remaining layer while floor clearance holds.
            bucket_target += (height_error - predicted_height_change) / bucket_height_gain
        return boom_target, _clamp(bucket_target, *self.task.cfg.bucket_target_range)

    def action(self, step: int) -> torch.Tensor:
        """Compute the next normalized action; call with step zero at handoff."""
        task = self.task
        elapsed = step * float(task.step_dt)
        loader = task.loader.data
        joints = loader.joint_pos.torch[0, list(self._joint_ids)]
        steering, boom, bucket = (float(v) for v in joints.tolist())
        bodies = loader.body_pos_w.torch[0]
        quats = loader.body_quat_w.torch[0]
        rotated = quat_apply(quats[self._bucket_id].expand(5, -1), self._blade_local)
        blade = bodies[self._bucket_id] - self._origin + rotated[:3]
        corner_left, center, corner_right = blade.tolist()
        self.lip_x, self.lip_y, self.lip_height_m = center
        self.maximum_lip_x_m = max(self.maximum_lip_x_m, self.lip_x)
        if self.stage == "insert":
            self.maximum_insert_lip_x_m = max(self.maximum_insert_lip_x_m, self.lip_x)
        self.lip_clearance_m = min(
            point[2] - self._support_height(point[0], point[1]) for point in (corner_left, center, corner_right)
        )
        plate_axis = rotated[3].tolist()
        self.plate_pitch_rad = math.atan2(plate_axis[2], math.hypot(*plate_axis[:2]))
        if self.follow_apron_grade:
            length_xy = math.hypot(*plate_axis[:2])
            direction_x, direction_y = (component / max(length_xy, 1.0e-6) for component in plate_axis[:2])
            ahead = self._support_height(self.lip_x + .12 * direction_x, self.lip_y + .12 * direction_y)
            behind = self._support_height(self.lip_x - .50 * direction_x, self.lip_y - .50 * direction_y)
            self.surface_pitch_rad = math.atan2(ahead - behind, .62)
        bucket_axis = rotated[4]
        boom_axis = -quat_apply(quats[self._front_id].unsqueeze(0), self._front_local_y)[0]
        boom_gain = float(torch.linalg.cross(
            boom_axis, bodies[self._bucket_id] - bodies[self._boom_body_id] + rotated[1]
        )[2].item())
        bucket_gain = float(torch.linalg.cross(bucket_axis, rotated[1])[2].item())

        if self._floor_roll:
            floor_offsets = quat_apply(quats[self._bucket_id].expand(4, -1), self._floor_local)
            floor = (bodies[self._bucket_id] - self._origin + floor_offsets).tolist()
            floor_clearances = [point[2] - self._support_height(point[0], point[1]) for point in floor]
            limiting_corner = min(range(len(floor)), key=floor_clearances.__getitem__)
            self.floor_clearance_m = floor_clearances[limiting_corner]
            self.floor_nose_x = 0.5 * (floor[2][0] + floor[3][0])
            floor_offset = floor_offsets[limiting_corner]
            floor_boom_gain = float(torch.linalg.cross(
                boom_axis, bodies[self._bucket_id] - bodies[self._boom_body_id] + floor_offset
            )[2].item())
            floor_bucket_gain = float(torch.linalg.cross(bucket_axis, floor_offset)[2].item())

        particles = task.cubes.data.body_pos_w.torch[0]
        if step == 0:
            if self.distance_aware_insertion:
                # The cleared entry site can be farther from the pile than
                # historical after-two-trip fixtures. Bound that extra travel
                # from actual geometry instead of timing out mid-insertion.
                budget_target_x = (
                    self.maximum_cut_x_m
                    if (self.geometry_limited_forward and self.adaptive_loading)
                    else (self.profile.final_lip_x_m if self.supervised_full_cut else 8.10)
                )
                distance = max(0.0, budget_target_x - self.lip_x)
                nominal_speed = max(.1, self.profile.insert_wheel_rad_s * task.cfg.wheel_radius_m)
                self.insert_time_budget_s = min(18.0 if self.geometry_limited_forward else 10.0 if self.supervised_full_cut else 6.2,
                    max(self.insert_time_budget_s, 1.30 * distance / nominal_speed))
                self.operation_time_budget_s = 27.0 if self.geometry_limited_forward else 19.0 if self.supervised_full_cut else 15.0
            if self._seam_roll and self.lip_clearance_m > 0.25:
                self._edge_setup_timeout_s = 8.0
            self._start_steer = steering
            self._insert_start_x = self.lip_x
            self._retreat_steer = steering
            self._carry_boom, self._carry_bucket = boom, bucket
            self._lane_y = self._select_lane(particles - self._origin)
            if self._lane_override is not None:
                self._lane_y = self._lane_override

        # This is a geometric cue for motion progression only. Successful
        # retention must be measured after separation by the calling probe.
        relative = quat_apply_inverse(
            quats[self._bucket_id].expand(particles.shape[0], -1),
            particles - bodies[self._bucket_id],
        )
        self.inboard_count = int((
            (relative[:, 0] >= 0.20) & (relative[:, 0] <= 1.53)
            & (relative[:, 1].abs() <= 1.15)
            & (relative[:, 2] >= -0.30) & (relative[:, 2] <= 0.40)
        ).sum().item())

        if self.stage == "insert" and self.inboard_count >= self.minimum_inboard_particles:
            self._inboard_hold_steps += 1
        else:
            self._inboard_hold_steps = 0
        loaded_inboard = self._inboard_hold_steps >= max(1, round(.15 / task.step_dt))
        active_contained = int(
            (task._contained[0] & ~task._credited_delivery[0] & ~task._in_hopper[0]).sum().item()
        )
        loaded_enough = loaded_inboard or (active_contained >= self.minimum_inboard_particles)
        cut_endpoint = self.profile.final_lip_x_m
        if self.adaptive_loading and not loaded_enough and (
            not self.supervised_full_cut or self.geometry_limited_forward
        ):
            cut_endpoint = self.maximum_cut_x_m
            self.extended_cut |= self.stage == "insert" and self.lip_x >= self.profile.final_lip_x_m

        age = elapsed - self._stage_start
        supervised_stop = False
        if self.supervised_full_cut and self.stage == "insert":
            root_x = float(task.loader.data.root_pos_w.torch[0, 0] - self._origin[0])
            if self._progress_reference_x is None:
                self._progress_reference_x, self._progress_reference_time = root_x, elapsed
            if not self.geometry_limited_forward and root_x >= task.cfg.expert_later_cleanup_max_root_x - .02:
                self.cut_stop_reason, supervised_stop = "chassis_forward_limit", True
            elif elapsed - self._progress_reference_time >= .8:
                if age >= 1.0 and root_x - self._progress_reference_x < .025:
                    self.cut_stop_reason, supervised_stop = "forward_progress_stalled", True
                self._progress_reference_x, self._progress_reference_time = root_x, elapsed
        if elapsed >= self.operation_time_budget_s:
            self._transition("hold", elapsed)
        elif self.stage == "set_edge" and self._clearance_roll:
            # Enter through the flat-to-ramp seam only once both the blade
            # and rear floor have clearance under the actual joint load.
            edge_clear = entry_pose_ready(self.lip_clearance_m, self.floor_clearance_m, self.plate_pitch_rad)
            if age >= 0.35 and edge_clear:
                self._insert_start_x = self.lip_x
                self._transition("insert", elapsed)
            elif age >= (self._edge_setup_timeout_s if self._seam_roll else 2.25):
                self._carry_boom, self._carry_bucket = boom, bucket
                self._transition("hold", elapsed)
        elif self.stage == "set_edge" and (
            (age >= 0.30 and 0.014 <= self.lip_clearance_m <= 0.11 and abs(self.plate_pitch_rad - 0.035) < 0.11)
            or age >= 2.0
        ):
            self._insert_start_x = self.lip_x
            self._transition("insert", elapsed)
        elif self.stage == "insert" and (
            self.lip_x >= (cut_endpoint if self.adaptive_loading else min(self.profile.final_lip_x_m, self._insert_start_x + self.profile.insert_distance_m))
            or age >= self.insert_time_budget_s
            or supervised_stop
            or (not self._floor_roll and age >= 1.20 and self.inboard_count >= 4)
        ):
            self.cut_stop_reason = self.cut_stop_reason or ("planned_depth_reached" if self.lip_x >= cut_endpoint else "insertion_time_limit")
            if self._floor_roll:
                self._rollback_start_pitch = self.plate_pitch_rad
                self._retreat_steer = steering
                self._transition("floor_rollback", elapsed)
            else:
                self._transition("gather", elapsed)
        elif self.stage == "gather" and age >= 1.70:
            self._retreat_steer = steering
            self._transition("breakout", elapsed)
        elif self.stage == "floor_rollback" and (age >= 3.15 or (age >= 2.50 and self.plate_pitch_rad >= 0.59)):
            self._transition("breakout", elapsed)
        elif self.stage == "breakout" and (
            (self._floor_roll and (age >= 1.65 or (age >= 0.95 and self.plate_pitch_rad >= 0.86)))
            or (not self._floor_roll and (age >= 1.80 or (age >= 1.05 and self.lip_clearance_m > 0.38)))
        ):
            self._retreat_start_x = self.lip_x
            self._carry_boom, self._carry_bucket = boom, bucket
            self._transition("retreat", elapsed)
        elif self.stage == "retreat" and (age >= 2.40 or self.lip_x <= self._retreat_start_x - 0.75):
            self._transition("hold", elapsed)

        age = elapsed - self._stage_start
        edge_stage = self.stage in ("set_edge", "insert", "gather")
        if edge_stage:
            blend = _smoothstep(age / 1.70) if self.stage == "gather" else 0.0
            apron_lowering = 0.0
            if self.low_apron_entry and self.stage == "insert":
                # The flat entry needs room beneath the nose of the flat
                # floor. Lower only once the edge is over the rising apron.
                apron_lowering = _smoothstep((self.lip_x - 6.62) / 0.28)
            clearance_target = 0.040 + 0.205 * blend
            pitch_target = 0.035 + 0.215 * blend
            track_grade = self.follow_apron_grade and self.stage == "insert"
            measured_target = .070 if self.gravity_funnel else .033
            if self.match_apron_pitch:
                # The loaded pitch settled about 0.035 rad below its command
                # in the low-apron probe. Aim for ~0.12 rad actual on the
                # 0.148 rad apron; leave the rear floor room to clear it.
                pitch_target += 0.120 * apron_lowering
            if self._clearance_roll:
                seam_blend = _smoothstep((self.lip_x - 6.70) / 0.50)
                clearance_target = 0.108 - 0.037 * seam_blend
                clearance_target -= 0.032 * apron_lowering
                clearance_target += _clamp(0.030 - self.floor_clearance_m, 0.0, 0.055)
            elif self._floor_roll:
                clearance_target = 0.017 + _clamp(0.022 - self.floor_clearance_m, 0.0, 0.045)
            if track_grade:
                # Fit the plate to the support beneath its approach, with
                # feedback for actuator sag under load and a separate floor
                # margin for the rear of the bucket.
                grade = self.surface_pitch_rad
                pitch_target = grade + .035 + .55 * (grade - self.plate_pitch_rad)
                base_clearance = .112 if self.gravity_funnel else .073
                lower_bound, upper_bound = (.080, .145) if self.gravity_funnel else (.046, .107)
                clearance_target = _clamp(base_clearance + .65 * (measured_target - self.lip_clearance_m),
                    lower_bound, upper_bound) + _clamp(.024 - self.floor_clearance_m, 0.0, .05)
            boom_target, bucket_target = self._blade_targets(
                boom, bucket, boom_gain, bucket_gain, clearance_target, pitch_target
            )
            if self._seam_roll:
                # The relative joint command can settle several centimeters
                # short under static load. Bias the two axes together until
                # the measured blade clears the seam, preserving plate pitch.
                if not track_grade:
                    measured_target = 0.066 - 0.025 * seam_blend
                    measured_target = (1.0 - apron_lowering) * measured_target + 0.015 * apron_lowering
                height_error = measured_target - self.lip_clearance_m
                self._edge_height_bias = _clamp(
                    self._edge_height_bias + 0.55 * height_error * task.step_dt, 0.0, 0.10
                )
                boom_target = _clamp(boom_target + self._edge_height_bias, *task.cfg.boom_target_range)
                bucket_target = _clamp(bucket_target + self._edge_height_bias, *task.cfg.bucket_target_range)
            wheel = 0.0 if self.stage == "set_edge" else self.profile.insert_wheel_rad_s
            if self.stage == "gather":
                wheel = self.profile.gather_wheel_rad_s * (1.0 - blend)
            if self.lip_x >= cut_endpoint:
                wheel = 0.0
            self.wheel_clearance_ahead_m = self._lookahead_clearance(particles)
            wheel *= _clamp((self.wheel_clearance_ahead_m - 0.095) / 0.15, 0.0, 1.0)
            wheel *= _clamp((self.lip_clearance_m + 0.004) / 0.025, 0.0, 1.0)
            if self._floor_roll:
                wheel *= _clamp((self.floor_clearance_m + 0.007) / 0.020, 0.0, 1.0)
            blade_yaw = math.atan2(plate_axis[1], plate_axis[0])
            target_yaw = math.atan2(self._lane_y - self.lip_y, 1.65)
            steering_span = 0.24 if self._lane_override is not None else 0.12
            steering_bound = 0.45 if self._lane_override is not None else 0.38
            steering_target = self._start_steer if self.stage == "set_edge" else _clamp(
                steering + 0.30 * (target_yaw - blade_yaw),
                max(-steering_bound, self._start_steer - steering_span),
                min(steering_bound, self._start_steer + steering_span),
            )
        elif self._floor_roll and self.stage in ("floor_rollback", "breakout"):
            steering_target = self._retreat_steer
            wheel = 0.0
            if self.stage == "floor_rollback":
                root_x = float(task.loader.data.root_pos_w.torch[0, 0])
                if self._curl_start_root_x is None:
                    self._curl_start_root_x = root_x
                self.curl_forward_distance_m = max(self.curl_forward_distance_m, root_x - self._curl_start_root_x)
                blend = _smoothstep(age / 2.55)
                pitch_target = self._rollback_start_pitch + (0.64 - self._rollback_start_pitch) * blend
                clearance_target = 0.040
                if (self._lane_override is not None or self.crowd_during_curl) and age < 1.80:
                    # A rejected loose face has no pressure-packed inner load.
                    # Crowd gently during early curl, keeping the existing tire
                    # and floor clearance guards active throughout the motion.
                    self.wheel_clearance_ahead_m = self._lookahead_clearance(particles)
                    wheel = 0.28 * _clamp((self.wheel_clearance_ahead_m - 0.095) / 0.15, 0.0, 1.0)
                    wheel *= _clamp((self.floor_clearance_m + 0.007) / 0.020, 0.0, 1.0)
                    if self.crowd_during_curl and (self.curl_forward_distance_m >= .35
                        or (not self.geometry_limited_forward and root_x - float(self._origin[0]) >= task.cfg.expert_later_cleanup_max_root_x)):
                        wheel = 0.0
            else:
                blend = _smoothstep(age / 1.40)
                pitch_target = 0.64 + 0.28 * blend
                clearance_target = 0.040 + 0.22 * blend
            boom_target, bucket_target = self._blade_targets(
                boom, bucket, floor_boom_gain, floor_bucket_gain, clearance_target, pitch_target,
                reference_clearance=self.floor_clearance_m,
            )
        else:
            steering_target = self._retreat_steer
            boom_target = 0.35
            bucket_target = 0.15 if self.stage == "breakout" else -0.34
            wheel = -0.45 if self.stage == "retreat" else 0.0
            if self._clearance_roll:
                boom_target, bucket_target = self._carry_boom, self._carry_bucket

        values = joints.new_tensor((wheel, boom_target, bucket_target, steering_target))
        return task._targets_to_actions(
            values[0:1], values[1:2], values[2:3], steering=values[3:4]
        ).clamp(-1.0, 1.0)
