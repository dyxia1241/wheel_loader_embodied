"""Particle-ID measurements for one cut, lift, and short withdrawal."""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from . import transfer_apron_layout as transfer_apron

from .granular_multicycle_layout import (
    FEED_RAMP_CENTER,
    FEED_RAMP_PITCH_RAD,
    FEED_RAMP_SIZE,
    PICKUP_APRON_CENTER,
    PICKUP_APRON_FRONT_LIP_CENTER,
    PICKUP_APRON_FRONT_LIP_SIZE,
    PICKUP_APRON_PITCH_RAD,
    PICKUP_APRON_SIZE,
    PICKUP_RECOVERY_FLOOR_CENTER,
    PICKUP_RECOVERY_FLOOR_SIZE,
    RAISED_PICKUP_FRONT_X, RAISED_PICKUP_DECK_START_X,
    RAISED_PICKUP_DECK_END_X, RAISED_PICKUP_DECK_Z,
)


SOURCE_FRONT_X = PICKUP_APRON_FRONT_LIP_CENTER[0] - PICKUP_APRON_FRONT_LIP_SIZE[0] / 2
APRON_FRONT_X = PICKUP_APRON_CENTER[0] - PICKUP_APRON_SIZE[0] / 2
APRON_REAR_X = PICKUP_APRON_CENTER[0] + PICKUP_APRON_SIZE[0] / 2
SOURCE_REAR_X = FEED_RAMP_CENTER[0] + FEED_RAMP_SIZE[0] / 2
SOURCE_HALF_WIDTH = PICKUP_APRON_SIZE[1] / 2
POCKET_TOP_Z = PICKUP_RECOVERY_FLOOR_CENTER[2] + PICKUP_RECOVERY_FLOOR_SIZE[2] / 2

MIN_PARTICLE_RISE_M = 0.18
MIN_PARTICLE_FLOOR_GAP_M = 0.08
CO_MOTION_SECONDS = 0.30
MAX_CO_MOTION_DRIFT_M = 0.09
MIN_CHASSIS_RETREAT_M = 0.30
MIN_PARTICLE_RETREAT_M = 0.18
SCATTER_MARGIN_M = 0.25
DEEP_POCKET_X_RANGE_M = (0.27, 1.35)
WITHDRAWAL_STAGES = frozenset({"reverse", "withdraw", "withdrawal", "reverse_clear", "phase_8"})


def _source_footprint(local: torch.Tensor, margin: float = 0.0, *, transfer: bool = False,
                      funnel: bool = False, side_cheeks: bool = False) -> torch.Tensor:
    x, y = local[..., 0], local[..., 1]
    if transfer:
        return ((x >= transfer_apron.SURFACE_POINTS[0][0] - margin)
            & (x <= transfer_apron.BACK_FACE_M + margin)
            & (y.abs() <= transfer_apron.working_width(funnel=funnel, side_cheeks=side_cheeks) / 2 + margin))
    return (
        (x >= SOURCE_FRONT_X - margin)
        & (x <= SOURCE_REAR_X + margin)
        & (y.abs() <= SOURCE_HALF_WIDTH + margin)
    )


def _source_surface_z(local: torch.Tensor, *, raised_pickup_apron: bool = False,
                      transfer: bool = False, steeper: bool = False,
                      funnel: bool = False, side_cheeks: bool = False) -> torch.Tensor:
    """Height of the collision top at an XY point, using the V5 layout."""
    x = local[..., 0]
    if transfer:
        eff_steeper = steeper or side_cheeks
        result = torch.zeros_like(x)
        inside_width = (
            local[..., 1].abs()
            <= transfer_apron.working_width(funnel=funnel, side_cheeks=side_cheeks) / 2
        )
        for (x0, z0), (x1, z1) in transfer_apron.surface_segments(eff_steeper, funnel):
            height = z0 + (z1 - z0) * (x - x0) / (x1 - x0)
            if funnel:
                lateral = (local[..., 1].abs() - transfer_apron.FUNNEL_CHANNEL_WIDTH_M / 2).clamp_min(0)
                height = height + math.tan(math.radians(transfer_apron.FUNNEL_SIDE_PITCH_DEG)) * lateral
            elif side_cheeks:
                lateral = (local[..., 1].abs() - transfer_apron.CHEEK_CHANNEL_WIDTH_M / 2).clamp_min(0)
                cheek_lift = math.tan(math.radians(transfer_apron.CHEEK_SIDE_PITCH_DEG)) * lateral
                height = torch.where(x >= transfer_apron.CHEEK_START_X_M, height + cheek_lift, height)
            result = torch.where(inside_width & (x >= x0) & (x <= x1), height, result)
        return result
    apron = (
        PICKUP_APRON_CENTER[2]
        + (x - PICKUP_APRON_CENTER[0]) * math.tan(PICKUP_APRON_PITCH_RAD)
        + PICKUP_APRON_SIZE[2] / (2 * math.cos(PICKUP_APRON_PITCH_RAD))
    )
    feed = (
        FEED_RAMP_CENTER[2]
        + (x - FEED_RAMP_CENTER[0]) * math.tan(FEED_RAMP_PITCH_RAD)
        + FEED_RAMP_SIZE[2] / (2 * math.cos(FEED_RAMP_PITCH_RAD))
    )
    surface = torch.where(
        x < APRON_FRONT_X, POCKET_TOP_Z, torch.where(x <= APRON_REAR_X, apron, feed)
    )
    surface = torch.where(_source_footprint(local), surface, 0.0)
    if raised_pickup_apron:
        deck = (x >= RAISED_PICKUP_FRONT_X) & (x <= RAISED_PICKUP_DECK_END_X) & (
            local[..., 1].abs() <= SOURCE_HALF_WIDTH)
        rise = (x - RAISED_PICKUP_FRONT_X) / (RAISED_PICKUP_DECK_START_X - RAISED_PICKUP_FRONT_X)
        surface = torch.where(deck, RAISED_PICKUP_DECK_Z * rise.clamp(0.0, 1.0), surface)
    return surface


def _ids(mask: torch.Tensor) -> list[int]:
    return mask.nonzero(as_tuple=False).flatten().tolist()


class ScoopMetrics:
    """Measure physically plausible carried load from the scene without writing state.

    Call ``update`` on every control tick. Label the short loaded reverse
    using one of ``WITHDRAWAL_STAGES`` at its start, before moving. A static
    qualified load and a withdrawal-verified load are reported separately.
    This is a kinematic support test, not a contact-force measurement.
    """

    def __init__(self, task):
        if task.num_envs != 1:
            raise ValueError("ScoopMetrics expects one environment.")
        self.task = task
        self.raised_pickup_apron = getattr(task.cfg, "raised_pickup_apron", False)
        self.transfer_apron = getattr(task.cfg, "transfer_apron_v1", False)
        self.steeper_apron = getattr(task.cfg, "steeper_transfer_apron", False)
        self.funnel_apron = getattr(task.cfg, "gravity_funnel_apron", False)
        self.side_cheek_apron = getattr(task.cfg, "side_cheek_apron", False)
        self._initial_step = int(task.episode_length_buf[0].item())
        self._last_step = self._initial_step - 1
        self._last_stage: str | None = None
        self._hold_steps = max(1, math.ceil(CO_MOTION_SECONDS / task.step_dt - 1.0e-6))
        self._telemetry_stride = max(1, round(0.20 / task.step_dt))
        self._half_extent = float(task.cfg.particle_collision_half_extent_m)

        initial_world = task.cubes.data.body_pos_w.torch[0]
        self._initial_position = (initial_world - task.scene.env_origins[0]).clone()
        self._initial_source = (
            _source_footprint(self._initial_position, self._half_extent, transfer=self.transfer_apron,
                funnel=self.funnel_apron, side_cheeks=self.side_cheek_apron)
            & ~task._credited_delivery[0]
            & ~task._in_hopper[0]
        )
        self._forward_local = initial_world.new_tensor([1.0, 0.0, 0.0])
        self._up_world = initial_world.new_tensor([0.0, 0.0, 1.0])
        # Leading underside of the original V5 cutting plate collision box.
        sine, cosine = math.sin(0.55), math.cos(0.55)
        self._lip_local = initial_world.new_tensor(
            [1.86 + 0.40 * cosine + 0.04 * sine, 0.0, -0.23 + 0.40 * sine - 0.04 * cosine]
        )
        self._ramp_tangent_local = initial_world.new_tensor([cosine, 0.0, sine])
        self._ramp_normal_local = initial_world.new_tensor([-sine, 0.0, cosine])
        self._ramp_center_local = initial_world.new_tensor([1.86, 0.0, -0.23])

        empty = torch.zeros_like(self._initial_source)
        self._ever_nominal = empty.clone()
        self._ever_deep = empty.clone()
        self._ever_lifted = empty.clone()
        self._ever_scattered = empty.clone()
        self._stable = empty.clone()
        self._retained = empty.clone()
        self._pre_reverse = empty.clone()
        self._pre_reverse_co_moving = empty.clone()
        self._reverse_survivors = empty.clone()
        self._last_lift_like = empty.clone()
        self._final_scattered = empty.clone()
        self._bucket_anchor = torch.zeros_like(self._initial_position)
        self._holding = torch.zeros_like(empty, dtype=torch.int32)
        self._reverse_root: torch.Tensor | None = None
        self._reverse_particle_xy: torch.Tensor | None = None
        self._reverse_axis: torch.Tensor | None = None
        self._withdrawal_distance_m = 0.0
        self._peak = {"nominal": 0, "deep": 0, "lifted": 0, "stable": 0, "retained": 0}
        self.telemetry: list[dict] = []

    @property
    def stable_retained_count(self) -> int:
        return int(self._retained.count_nonzero().item())

    @property
    def stable_retention_certified(self) -> bool:
        return self.stable_retained_count > 0

    @property
    def withdrawal_distance_m(self) -> float:
        return self._withdrawal_distance_m

    def _plausibly_above_bucket_floor(
        self, local: torch.Tensor, bucket_quat: torch.Tensor, particle_quats: torch.Tensor
    ) -> torch.Tensor:
        """Reject box overlaps beneath the flat floor or tilted cutting plate."""
        flat_world_normal = quat_apply(bucket_quat, self._up_world)
        ramp_world_normal = quat_apply(bucket_quat, self._ramp_normal_local)
        flat_half_extent = self._half_extent * quat_apply_inverse(
            particle_quats, flat_world_normal.expand_as(local)
        ).abs().sum(dim=-1)
        ramp_half_extent = self._half_extent * quat_apply_inverse(
            particle_quats, ramp_world_normal.expand_as(local)
        ).abs().sum(dim=-1)
        # The allowance tolerates contact penetration and resting on an edge.
        # A high layer is allowed if the subsequent co-motion test confirms it.
        flat = (local[:, 0] <= 1.55) & (local[:, 2] - flat_half_extent >= -0.38 - 0.05)
        from_ramp_center = local - self._ramp_center_local
        ramp = (
            ((from_ramp_center * self._ramp_tangent_local).sum(dim=-1).abs() <= 0.48)
            & ((from_ramp_center * self._ramp_normal_local).sum(dim=-1) - ramp_half_extent >= 0.04 - 0.05)
        )
        return flat | ramp

    def update(self, stage: str) -> None:
        """Sample the current state. Repeated calls at the same tick do not add dwell."""
        task = self.task
        step = int(task.episode_length_buf[0].item())
        if step < self._last_step:
            raise ValueError("The episode reset during the single-scoop diagnostic.")
        stage_changed = stage != self._last_stage
        if step == self._last_step and not stage_changed:
            return

        origin = task.scene.env_origins[0]
        position = task.cubes.data.body_pos_w.torch[0] - origin
        particle_quats = task.cubes.data.body_quat_w.torch[0]
        bucket_position = task.loader.data.body_pos_w.torch[0, task.bucket_body_id] - origin
        bucket_quat = task.loader.data.body_quat_w.torch[0, task.bucket_body_id]
        local = quat_apply_inverse(bucket_quat.expand(position.shape[0], -1), position - bucket_position)
        route_root = task.loader.data.root_pos_w.torch[0] - origin
        x, y, z = local.unbind(dim=-1)
        valid_source = self._initial_source & ~task._credited_delivery[0] & ~task._in_hopper[0]
        x_min, x_max = task.cfg.bucket_local_x_range
        z_min, z_max = task.cfg.bucket_local_z_range
        nominal = (
            valid_source & (x >= x_min) & (x <= x_max)
            & (y.abs() <= task.cfg.bucket_local_abs_y_max) & (z >= z_min) & (z <= z_max)
        )
        deep_min, deep_max = DEEP_POCKET_X_RANGE_M
        deep = nominal & (x >= deep_min) & (x <= deep_max)
        vertical_half_extent = self._half_extent * quat_apply_inverse(
            particle_quats, self._up_world.expand_as(position)
        ).abs().sum(dim=-1)
        floor_gap = position[:, 2] - vertical_half_extent - _source_surface_z(
            position, raised_pickup_apron=self.raised_pickup_apron,
            transfer=self.transfer_apron, steeper=self.steeper_apron,
            funnel=self.funnel_apron, side_cheeks=self.side_cheek_apron)
        lift_like = (
            nominal
            & self._plausibly_above_bucket_floor(local, bucket_quat, particle_quats)
            & (position[:, 2] - self._initial_position[:, 2] >= MIN_PARTICLE_RISE_M)
            & (floor_gap >= MIN_PARTICLE_FLOOR_GAP_M)
        )
        drift = torch.linalg.vector_norm(local - self._bucket_anchor, dim=-1)
        continue_hold = lift_like & (self._holding > 0) & (drift <= MAX_CO_MOTION_DRIFT_M)
        self._bucket_anchor = torch.where(continue_hold[:, None], self._bucket_anchor, local)
        increment = int(step > self._last_step and step > self._initial_step)
        self._holding = torch.where(
            continue_hold, self._holding + increment, lift_like.to(self._holding.dtype) * increment
        )
        self._stable = lift_like & (self._holding >= self._hold_steps)

        reversing = stage in WITHDRAWAL_STAGES
        if reversing and self._last_stage not in WITHDRAWAL_STAGES:
            # Preserve the exact qualified ID set at the transition. It may
            # shrink during withdrawal, but never pick up fresh IDs there.
            self._pre_reverse = lift_like.clone()
            self._pre_reverse_co_moving = self._stable.clone()
            self._reverse_survivors = self._pre_reverse.clone()
            self._reverse_root = route_root[:2].clone()
            self._reverse_particle_xy = position[:, :2].clone()
            root_quat = task.loader.data.root_quat_w.torch[0]
            heading = quat_apply(root_quat, self._forward_local)[:2]
            self._reverse_axis = heading / torch.linalg.vector_norm(heading).clamp_min(1.0e-6)
        if self._reverse_root is not None:
            assert self._reverse_root is not None and self._reverse_particle_xy is not None
            assert self._reverse_axis is not None
            # Continue certifying after the reverse stops. Bucket-local slip
            # resets co-motion dwell, which can rebuild while the same IDs
            # remain supported. Losing physical support removes an ID forever.
            self._reverse_survivors &= lift_like
            retreat = ((self._reverse_root - route_root[:2]) * self._reverse_axis).sum()
            particle_retreat = ((self._reverse_particle_xy - position[:, :2]) * self._reverse_axis).sum(dim=-1)
            self._retained = (
                self._stable & self._reverse_survivors
                & (retreat >= MIN_CHASSIS_RETREAT_M) & (particle_retreat >= MIN_PARTICLE_RETREAT_M)
            )
        else:
            retreat = position.new_tensor(0.0)

        self._last_lift_like = lift_like
        self._ever_nominal |= nominal
        self._ever_deep |= deep
        self._ever_lifted |= lift_like
        self._final_scattered = (
            valid_source & ~_source_footprint(position, SCATTER_MARGIN_M, transfer=self.transfer_apron,
                funnel=self.funnel_apron, side_cheeks=self.side_cheek_apron) & ~lift_like
        )
        self._ever_scattered |= self._final_scattered
        counts = torch.stack(
            tuple(mask.count_nonzero() for mask in (nominal, deep, lift_like, self._stable, self._retained))
        ).tolist()
        for key, count in zip(self._peak, counts, strict=True):
            self._peak[key] = max(self._peak[key], count)
        self._withdrawal_distance_m = max(0.0, float(retreat.item()))
        elapsed = step - self._initial_step
        if stage_changed or elapsed % self._telemetry_stride == 0:
            lip = bucket_position + quat_apply(bucket_quat, self._lip_local)
            candidate_x = x[nominal]
            self.telemetry.append({
                "step": step,
                "elapsed_s": round(elapsed * task.step_dt, 3),
                "stage": stage,
                "root_xyz_m": [round(value, 4) for value in route_root.tolist()],
                "lip_xyz_m": [round(value, 4) for value in lip.tolist()],
                "lip_clearance_m": round(float((lip[2] - _source_surface_z(
                    lip, raised_pickup_apron=self.raised_pickup_apron, transfer=self.transfer_apron,
                    steeper=self.steeper_apron, funnel=self.funnel_apron,
                    side_cheeks=self.side_cheek_apron)).item()), 4),
                "nominal": counts[0],
                "deep": counts[1],
                "qualified_lift": counts[2],
                "co_moving": counts[3],
                "retained": counts[4],
                "nominal_median_bucket_x_m": round(float(candidate_x.median().item()), 4)
                if candidate_x.numel() else None,
                "withdrawal_distance_m": round(self._withdrawal_distance_m, 4),
            })
        self._last_stage = stage
        self._last_step = step

    def summary(self) -> dict:
        return {
            "definition": "continuous_supported_ids_after_withdrawal_v2",
            "initial_source_ids": _ids(self._initial_source),
            "ever_nominal_ids": _ids(self._ever_nominal),
            "ever_deep_ids": _ids(self._ever_deep),
            "nominal_peak_count": self._peak["nominal"],
            "deep_peak_count": self._peak["deep"],
            "qualified_lift_ids": _ids(self._ever_lifted),
            "qualified_lift_peak_count": self._peak["lifted"],
            "final_qualified_lift_ids": _ids(self._last_lift_like),
            "co_moving_peak_count": self._peak["stable"],
            "pre_reverse_retained_ids": _ids(self._pre_reverse),
            "pre_reverse_co_moving_ids": _ids(self._pre_reverse_co_moving),
            "stable_retained_ids": _ids(self._retained),
            "stable_retained_count": self.stable_retained_count,
            "stable_retained_peak_count": self._peak["retained"],
            "stable_retention_certified": self.stable_retention_certified,
            "withdrawal_distance_m": round(self._withdrawal_distance_m, 4),
            "scattered_ids": _ids(self._final_scattered),
            "scattered_count": int(self._final_scattered.count_nonzero().item()),
            "ever_scattered_ids": _ids(self._ever_scattered),
            "ever_scattered_count": int(self._ever_scattered.count_nonzero().item()),
            "thresholds": {
                "minimum_particle_rise_m": MIN_PARTICLE_RISE_M,
                "minimum_particle_floor_gap_m": MIN_PARTICLE_FLOOR_GAP_M,
                "co_motion_duration_s": CO_MOTION_SECONDS,
                "max_drift_in_bucket_m": MAX_CO_MOTION_DRIFT_M,
                "minimum_chassis_retreat_m": MIN_CHASSIS_RETREAT_M,
                "minimum_particle_retreat_m": MIN_PARTICLE_RETREAT_M,
                "deep_pocket_x_range_m": DEEP_POCKET_X_RANGE_M,
                "scatter_margin_m": SCATTER_MARGIN_M,
            },
            "telemetry": self.telemetry.copy(),
        }
