"""Hierarchical fixed transfer planner for the frozen two-scoop task.

Strict responsibility split
===========================
- `FixedTransferPlanner` owns ALL non-scoop phases via explicit, deterministic rules:
    1. SETTLE_INITIAL_PILE
         Hold pose for 2.5 s while the 160-granule bank settles on the apron.
    2. PREPARE_SOURCE_ENTRY
         Run `SourceRecoverySetup` to align the cutting lip cleanly in front of the
         active material face before handing off to the local scoop skill.
    3. EXECUTE_SCOOP_SKILL  <-- ONLY stage delegated to a pluggable `ScoopSkillPolicy`
         Runs the local scoop skill (expert today; RL / IL in Step 3) within the
         frozen time budget (`local_scoop_budget_s = 25 s`).
    4. REVERSE_CLEAR  (Rule 1: V-cycle reverse-turn + in-place steer unwind)
         Lift boom to carry height (`0.42 rad`), curl bucket (`-0.82` / `-0.45 rad`),
         reverse with left articulation (`steering = +0.48`, `wheel = -0.85`) until
         the rear chassis reaches the west staging line (`root_x <= -2.60 m`), which
         rotates the loader nose toward the receiver (`rear_heading ~= -0.65 rad`).
         Then stop and unwind steering (`steering = 0.0`, `wheel = 0.0`) until
         `|steering| <= 0.10 rad` so forward transit launches straight down the open
         corridor without lurching north.
    5. TRANSIT_TO_RECEIVER  (Rule 2: two-leg geometric waypoint navigation)
         - Leg 1 (`root_y > switch_y`): steer toward open-corridor waypoint
           `(5.20, -4.10)` to keep the 2.80 m bucket well south of the 4.30 m
           flared source apron curb (`y = -2.29 m`).
         - Leg 2 (`root_y <= switch_y`): switch to receiver aim point `(7.80, -10.10)`
           to square up on the compact receiver mouth (`x in [5.68, 9.92], y = -5.70 m`).
         - Trigger dump once the payload is centered over the receiver interior
           or the loader reaches dump clearance while aligned.
    6. DUMP_AND_VERIFY  (Rule 3: fast tip/shake, safe separation, same-ID check)
         Tip and shake the bucket (`1.28 <-> 0.35 rad`, fast `1.20 rad/s` circuit),
         back out to `hopper_clearance >= 2.50 m`, and verify same-ID stable delivery
         plus zero lost earlier deposits (with bounded physical redump if needed).
    7. RETURN_TO_SOURCE  (Rule 4: three-step deterministic return to start pose)
         - `unload_articulation`: relax steering to `0.0` at safe carry height.
         - `backout_to_yard`: reverse with full `0.48 rad` steering authority toward
           the open west staging zone `(-3.80, -0.35)` until `root_x <= -3.00 m`
           and `|root_y| <= 1.60 m`.
         - `fixed_source_line`: hand off to `FixedSourceReturn` to straighten in the
           clear yard, track the `y = 0.0` centerline forward, and stop at a verified
           `source_entry_ready` pose for the next scoop.

The planner depends only on a lightweight state accessor so it runs identically
against `TwoScoopTransferEnv` in Isaac Lab and against CPU fake tasks in unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Callable

from .scoop_skill_interface import (
    ScoopSkillContext,
    ScoopSkillPolicy,
    ScoopSkillResult,
)
from .two_scoop_transfer_contract import (
    EPISODE_LENGTH_S,
    LOCAL_SCOOP_BUDGET_S,
    MAX_SCOOP_ATTEMPTS_PER_TRIP,
    TARGET_CYCLES,
    evaluate_two_scoop_episode,
    trip_contract,
)


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


class PlannerStage(str, Enum):
    SETTLE_INITIAL_PILE = "settle_initial_pile"
    PREPARE_SOURCE_ENTRY = "prepare_source_entry"
    EXECUTE_SCOOP_SKILL = "execute_scoop_skill"
    REVERSE_CLEAR = "reverse_clear"
    TRANSIT_TO_RECEIVER = "transit_to_receiver"
    DUMP_AND_VERIFY = "dump_and_verify"
    RETURN_TO_SOURCE = "return_to_source"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass(frozen=True)
class FixedPlannerConfig:
    """Explicit, frozen parameters for all non-scoop fixed-planner stages.

    All kinematics, clearances, speeds, and action slew limits are matched
    to the validated 4/14/24 deg steeper-apron two-trip baseline.
    """

    target_cycles: int = TARGET_CYCLES
    episode_budget_s: float = EPISODE_LENGTH_S
    initial_settle_s: float = 2.50
    settle_boom_rad: float = 0.10
    settle_bucket_rad: float = 0.72

    # Source entry preparation (must cover retreating from a deep apron retry cut back to clear yard)
    source_entry_cut_target_x_m: float = 7.56
    source_entry_max_retreat_m: float = 5.50
    prepare_entry_timeout_s: float = 32.0

    # Local scoop delegation bounds
    local_scoop_budget_s: float = LOCAL_SCOOP_BUDGET_S
    max_scoop_attempts_per_trip: int = MAX_SCOOP_ATTEMPTS_PER_TRIP

    # Rule 1 — Reverse clear: V-cycle reverse-turn to west staging line, then unwind steer
    reverse_clear_x_m: float = -2.60
    reverse_clear_y_m: float = 1.50
    reverse_clear_max_steering_rad: float = 0.10
    reverse_clear_wheel_speed: float = -0.85
    reverse_clear_steering_rad: float = 0.48
    transport_boom_rad: float = 0.42
    transport_first_bucket_rad: float = -0.82
    transport_later_bucket_rad: float = -0.45
    reverse_clear_timeout_s: float = 9.00

    # Rule 2 — Transit to compact receiver: two-leg west-yard corridor + centered high approach
    receiver_entry_waypoint_xy: tuple[float, float] = (4.10, -3.70)
    receiver_navigation_target_xy: tuple[float, float] = (8.60, -8.80)
    receiver_first_entry_switch_y: float = -2.20
    receiver_later_entry_switch_y: float = -2.20
    receiver_alignment_rad: float = 0.25
    receiver_dump_alignment_rad: float = 0.30
    receiver_first_dump_clearance_m: float = 0.85
    receiver_later_dump_clearance_m: float = 0.85
    receiver_payload_over_max_clearance_m: float = 1.05
    receiver_prelift_clearance_m: float = 3.20
    receiver_turn_speed: float = 0.65
    receiver_approach_speed: float = 0.62
    receiver_steering_gain: float = 1.15
    receiver_steering_limit_rad: float = 0.48
    unstick_stall_s: float = 0.75
    unstick_speed_threshold_m_s: float = 0.08
    unstick_reverse_s: float = 1.60
    unstick_total_s: float = 4.00
    unstick_reverse_speed: float = -0.65
    unstick_forward_speed: float = 0.90
    transit_timeout_s: float = 30.0

    # Rule 3 — Dump, shake, release and same-ID verification
    dump_first_boom_rad: float = 0.46
    dump_later_boom_rad: float = 0.46
    dump_bucket_rad: float = 1.28
    dump_shake_bucket_rad: float = 0.82
    dump_shake_s: float = 2.00
    dump_shake_half_period_s: float = 0.55
    dump_timeout_s: float = 6.50
    release_clearance_m: float = 2.50
    separation_speed: float = -0.65
    separation_boom_rad: float = 0.55
    separation_first_bucket_rad: float = 1.28
    separation_later_bucket_rad: float = 1.28
    verify_settle_timeout_s: float = 14.0
    redump_settle_s: float = 1.00
    max_redump_attempts: int = 2

    # Rule 4 — Return to source start line (relax steering -> reverse to west yard -> FixedSourceReturn)
    return_unload_s: float = 1.20
    return_unload_max_steering_rad: float = 0.08
    return_straighten_s: float = 0.50
    return_clear_hopper_clearance_m: float = 2.50
    return_yard_target_xy: tuple[float, float] = (-3.80, -0.35)
    return_yard_tolerance_m: float = 0.75
    return_yard_gate_x_m: float = -3.00
    return_yard_lateral_max_m: float = 1.60
    return_reverse_fast_speed: float = -0.75
    return_reverse_slow_speed: float = -0.55
    return_steering_gain: float = 2.20
    return_steering_limit_rad: float = 0.48
    return_cruise_boom_rad: float = 0.42
    return_cruise_bucket_rad: float = 0.58
    return_backout_timeout_s: float = 24.0
    return_fixed_line_timeout_s: float = 32.0

    # Action rate limits (matched to validated V5/V6 actuator slew protection)
    action_delta_limits: tuple[float, float, float, float] = (0.16, 0.060, 0.024, 0.024)
    dump_bucket_delta_limit: float = 0.050


@dataclass(frozen=True)
class LoaderObservationSnapshot:
    """Minimal geometric and delivery state needed by the fixed planner."""

    root_x_m: float
    root_y_m: float
    root_speed_m_s: float
    front_heading_rad: float
    rear_heading_rad: float
    steering_rad: float
    boom_rad: float
    bucket_rad: float
    hopper_clearance_m: float
    contained_ids: frozenset[int]
    stable_delivered_ids: frozenset[int]
    active_residual_ids: frozenset[int]
    payload_over_receiver_count: int
    safety_flags: dict[str, bool]


class TaskStateAccessor:
    """Reads state and encodes actions for an Isaac Lab TwoScoopTransferEnv."""

    def __init__(self, task) -> None:
        self.task = task

    @property
    def step_dt(self) -> float:
        return float(self.task.step_dt)

    def read_snapshot(self) -> LoaderObservationSnapshot:
        import torch
        from isaaclab.utils.math import quat_apply

        task = self.task
        loader = task.loader.data
        origin = task.scene.env_origins[0]
        root_local = loader.root_pos_w.torch[0] - origin
        speed = float(torch.linalg.vector_norm(loader.root_lin_vel_w.torch[0, :2]))
        axis = task.actions.new_tensor([[1.0, 0.0, 0.0]])
        rear_axis = quat_apply(loader.root_quat_w.torch[:1], axis)[0]
        front_axis = quat_apply(
            loader.body_quat_w.torch[:1, task.front_chassis_body_id], axis
        )[0]
        joints = loader.joint_pos.torch[0]

        two_scoop = task.extras.get("two_scoop") or task.extras.get("whole_pile") or {}
        if "stable_in_receiver" in two_scoop:
            stable_mask = two_scoop["stable_in_receiver"][0]
        else:
            stable_mask = task._delivered[0]
        contained_mask = two_scoop.get("in_bucket", task._contained)[0]
        if "active_residual" in two_scoop:
            active_residual_mask = two_scoop["active_residual"][0]
        else:
            active_residual_mask = (
                contained_mask & (~task._delivered[0]) & (~task._credited_delivery[0])
            )
        if "hopper_clearance_m" in two_scoop:
            hopper_clearance_m = float(two_scoop["hopper_clearance_m"][0])
        else:
            hopper_clearance_m = float(task._hopper_clearance[0])
        if "payload_over_receiver_count" in two_scoop:
            over_receiver_count = int(two_scoop["payload_over_receiver_count"][0])
        else:
            inset = float(getattr(task.cfg, "expert_payload_inset_m", 0.35))
            pos = task._cube_positions[0] - origin.unsqueeze(0)
            over_receiver = (
                contained_mask
                & (~task._credited_delivery[0])
                & (pos[:, 0] >= task._hopper_interior_x_range[0] + inset)
                & (pos[:, 0] <= task._hopper_interior_x_range[1] - inset)
                & (pos[:, 1] >= task._hopper_interior_y_range[0] + inset)
                & (pos[:, 1] <= task._hopper_interior_y_range[1] - inset)
            )
            over_receiver_count = int(over_receiver.sum().item())

        metrics = task.extras.get("task_metrics", {})
        safety = {
            key: bool(metrics[key][0]) if key in metrics else False
            for key in (
                "wheel_material_contact_violation",
                "hopper_safety_violation",
                "out_of_bounds",
            )
        }
        if not metrics:
            safety = {
                "wheel_material_contact_violation": bool(
                    getattr(task, "_wheel_material_contact_violation", [False])[0]
                ),
                "hopper_safety_violation": bool(
                    getattr(task, "_hopper_safety_violation", [False])[0]
                ),
                "out_of_bounds": bool(
                    getattr(task, "_out_of_bounds_violation", [False])[0]
                ),
            }

        return LoaderObservationSnapshot(
            root_x_m=float(root_local[0]),
            root_y_m=float(root_local[1]),
            root_speed_m_s=speed,
            front_heading_rad=math.atan2(float(front_axis[1]), float(front_axis[0])),
            rear_heading_rad=math.atan2(float(rear_axis[1]), float(rear_axis[0])),
            steering_rad=float(joints[task.steering_joint_ids[0]]),
            boom_rad=float(joints[task.boom_joint_ids[0]]),
            bucket_rad=float(joints[task.bucket_joint_ids[0]]),
            hopper_clearance_m=hopper_clearance_m,
            contained_ids=frozenset(int(i) for i in contained_mask.nonzero().flatten().tolist()),
            stable_delivered_ids=frozenset(
                int(i) for i in stable_mask.nonzero().flatten().tolist()
            ),
            active_residual_ids=frozenset(
                int(i) for i in active_residual_mask.nonzero().flatten().tolist()
            ),
            payload_over_receiver_count=over_receiver_count,
            safety_flags=safety,
        )

    def sync_env_phase_hint(self, stage: PlannerStage, *, substage: str = "") -> None:
        """Keep the env's actuator mode (e.g. fast dump circuit) synced with planner stage."""
        if not hasattr(self.task, "_expert_phase"):
            return
        mapping = {
            PlannerStage.SETTLE_INITIAL_PILE: 0,
            PlannerStage.PREPARE_SOURCE_ENTRY: 2,
            PlannerStage.EXECUTE_SCOOP_SKILL: 2,
            PlannerStage.REVERSE_CLEAR: 8,
            PlannerStage.TRANSIT_TO_RECEIVER: 10,
            PlannerStage.DUMP_AND_VERIFY: 11 if substage == "tip_and_shake" else 12,
            PlannerStage.RETURN_TO_SOURCE: (
                13 if substage == "unload_articulation"
                else 14 if substage == "backout_to_yard"
                else 16
            ),
            PlannerStage.COMPLETE: 17,
            PlannerStage.FAILED: 17,
        }
        phase = mapping.get(stage, 0)
        self.task._expert_phase.fill_(phase)

    def targets_to_action(
        self,
        wheel: float,
        boom: float,
        bucket: float,
        steering: float,
    ) -> Any:
        scalar = self.task.actions.new_tensor
        return self.task._targets_to_actions(
            scalar([wheel]),
            scalar([boom]),
            scalar([bucket]),
            steering=scalar([steering]),
        )

    def rate_limit_action(
        self,
        desired: Any,
        previous: Any | None,
        limits: tuple[float, float, float, float],
    ) -> Any:
        import torch

        if previous is None:
            return torch.clamp(desired, -1.0, 1.0)
        delta_lim = desired.new_tensor([limits])
        delta = torch.clamp(desired - previous, -delta_lim, delta_lim)
        out = torch.clamp(previous + delta, -1.0, 1.0)
        if hasattr(self.task, "_expert_actions"):
            self.task._expert_actions.copy_(out)
        return out


class FixedTransferPlanner:
    """Explicit hierarchical finite-state machine for two-scoop transfer."""

    def __init__(
        self,
        task: Any,
        scoop_skill: ScoopSkillPolicy,
        *,
        config: FixedPlannerConfig | None = None,
        accessor: Any | None = None,
        setup_factory: Callable | None = None,
        return_factory: Callable | None = None,
        bucket_collisions: list[dict] | None = None,
        bucket_radius_m: float | None = None,
        bucket_corners: Any | None = None,
    ) -> None:
        self.task = task
        self.scoop_skill = scoop_skill
        self.cfg = config or FixedPlannerConfig()
        self.accessor = accessor or TaskStateAccessor(task)
        self._setup_factory = setup_factory
        self._return_factory = return_factory
        self._bucket_collisions = bucket_collisions
        self._bucket_radius_m = bucket_radius_m
        self._bucket_corners = bucket_corners

        self.stage = PlannerStage.SETTLE_INITIAL_PILE
        self.trip_index = 1
        self.scoop_attempt = 0
        self.redump_attempt = 0
        self.total_steps = 0
        self.stage_step = 0
        self.failure_reason: str | None = None
        self.stage_history: list[dict[str, Any]] = []
        self.trip_records: list[dict[str, Any]] = []
        self.safety_flags: dict[str, bool] = {
            "wheel_material_contact_violation": False,
            "hopper_safety_violation": False,
            "out_of_bounds": False,
        }

        self._last_action: Any | None = None
        self._active_setup: Any | None = None
        self._active_return: Any | None = None
        self._return_substage: str = "unload_articulation"
        self._return_substage_start_step: int = 0
        self._return_fixed_start_step: int = 0
        self._dump_substage: str = "tip_and_shake"
        self._dump_substage_step: int = 0
        self._transit_aligned: bool = False
        self._unstick_start_step: int | None = None
        self._trip_start_step: int = 0
        self._trip_baseline_delivered_ids: frozenset[int] = frozenset()
        self._trip_loaded_ids: tuple[int, ...] = ()
        self._trip_scoop_result: ScoopSkillResult | None = None
        self._entry_lip_x_m: float | None = None

    @property
    def is_done(self) -> bool:
        return self.stage in (PlannerStage.COMPLETE, PlannerStage.FAILED)

    @property
    def elapsed_s(self) -> float:
        return self.total_steps * float(self.accessor.step_dt)

    def _enter_stage(self, next_stage: PlannerStage, *, note: str = "") -> None:
        self.stage_history.append(
            {
                "from": self.stage.value,
                "to": next_stage.value,
                "trip": self.trip_index,
                "step": self.total_steps,
                "elapsed_s": round(self.elapsed_s, 3),
                "stage_steps": self.stage_step,
                "note": note,
            }
        )
        self.stage = next_stage
        self.stage_step = 0
        if next_stage == PlannerStage.TRANSIT_TO_RECEIVER:
            self._transit_aligned = False
            self._unstick_start_step = None
        elif next_stage == PlannerStage.DUMP_AND_VERIFY:
            self._dump_substage = "tip_and_shake"
            self._dump_substage_step = 0
        elif next_stage == PlannerStage.RETURN_TO_SOURCE:
            self._return_substage = "unload_articulation"
            self._return_substage_start_step = 0
            self._active_return = None
        self._sync_phase_hint()

    def _sync_phase_hint(self) -> None:
        sync = getattr(self.accessor, "sync_env_phase_hint", None)
        if sync is None:
            return
        substage = (
            self._dump_substage
            if self.stage == PlannerStage.DUMP_AND_VERIFY
            else self._return_substage
            if self.stage == PlannerStage.RETURN_TO_SOURCE
            else ""
        )
        sync(self.stage, substage=substage)

    def _transport_bucket_rad(self) -> float:
        return (
            self.cfg.transport_first_bucket_rad
            if self.trip_index == 1
            else self.cfg.transport_later_bucket_rad
        )

    def _fail(self, reason: str) -> None:
        self.failure_reason = reason
        self._enter_stage(PlannerStage.FAILED, note=reason)

    def _smooth_targets(
        self,
        wheel: float,
        boom: float,
        bucket: float,
        steering: float,
        *,
        dumping: bool = False,
    ) -> Any:
        desired = self.accessor.targets_to_action(wheel, boom, bucket, steering)
        limits = self.cfg.action_delta_limits
        if dumping:
            limits = (limits[0], limits[1], limits[2], self.cfg.dump_bucket_delta_limit)
        action = self.accessor.rate_limit_action(desired, self._last_action, limits)
        self._last_action = action
        return action

    def _start_source_setup(self) -> Any:
        if self._setup_factory is not None:
            return self._setup_factory(self.task, self.trip_index, self.cfg)
        from .source_recovery_setup import SourceRecoverySetup

        return SourceRecoverySetup(
            self.task,
            self.cfg.source_entry_cut_target_x_m,
            bucket_radius_m=self._bucket_radius_m,
            approach_material_face=self._bucket_radius_m is not None,
            bucket_collisions=self._bucket_collisions,
            maximum_retreat_m=self.cfg.source_entry_max_retreat_m,
        )

    def _start_fixed_return(self) -> Any:
        if self._return_factory is not None:
            return self._return_factory(self.task, self.trip_index, self.cfg)
        from .fixed_source_return import FixedSourceReturn

        if self._bucket_corners is None:
            raise ValueError(
                "FixedSourceReturn requires composed bucket_corners; pass them "
                "from audit_granular_asset_geometry.audit()."
            )
        return FixedSourceReturn(self.task, self._bucket_corners)

    def _begin_scoop_skill(self, snap: LoaderObservationSnapshot) -> None:
        self.scoop_attempt += 1
        contract = trip_contract(self.trip_index)
        ctx = ScoopSkillContext(
            trip_index=self.trip_index,
            attempt_index=self.scoop_attempt,
            required_loaded=contract.min_loaded,
            required_delivered=contract.min_delivered_same_id,
            max_duration_s=self.cfg.local_scoop_budget_s,
            entry_lip_x_m=self._entry_lip_x_m,
        )
        if self.scoop_attempt == 1:
            self._trip_start_step = self.total_steps
            self._trip_baseline_delivered_ids = snap.stable_delivered_ids
            self.redump_attempt = 0
        self.scoop_skill.reset(ctx)
        self._enter_stage(
            PlannerStage.EXECUTE_SCOOP_SKILL,
            note=f"attempt={self.scoop_attempt}",
        )

    def step(self) -> Any | None:
        """Advance the hierarchical planner by one control step."""
        if self.is_done:
            return None

        step_dt = float(self.accessor.step_dt)
        snap = self.accessor.read_snapshot()

        # 1. Global safety and episode-budget guards apply in EVERY stage.
        for key in self.safety_flags:
            if snap.safety_flags.get(key, False):
                self.safety_flags[key] = True
                self._fail(f"safety_violation:{key}")
                return None
        if self.elapsed_s >= self.cfg.episode_budget_s:
            self._fail("episode_budget_exceeded")
            return None

        action = self._dispatch_stage(snap, step_dt)
        if action is not None:
            self.total_steps += 1
            self.stage_step += 1
        return action

    def _dispatch_stage(self, snap: LoaderObservationSnapshot, step_dt: float) -> Any | None:
        stage_elapsed_s = self.stage_step * step_dt

        if self.stage == PlannerStage.SETTLE_INITIAL_PILE:
            if stage_elapsed_s >= self.cfg.initial_settle_s:
                self._active_setup = None
                self._enter_stage(PlannerStage.PREPARE_SOURCE_ENTRY, note="initial_pile_settled")
                return self._dispatch_stage(snap, step_dt)
            return self._smooth_targets(
                0.0, self.cfg.settle_boom_rad, self.cfg.settle_bucket_rad, 0.0
            )

        if self.stage == PlannerStage.PREPARE_SOURCE_ENTRY:
            if stage_elapsed_s >= self.cfg.prepare_entry_timeout_s:
                self._fail("prepare_source_entry_timeout")
                return None
            if self._active_setup is None:
                try:
                    self._active_setup = self._start_source_setup()
                except ValueError as err:
                    self._fail(f"prepare_source_entry_infeasible:{err}")
                    return None
            setup_action = self._active_setup.action(self.stage_step)
            if setup_action is not None:
                self._last_action = setup_action
                return setup_action
            result = getattr(self._active_setup, "result", None) or {}
            self._active_setup = None
            if not result.get("ready", False):
                self._fail(f"prepare_source_entry_failed:{result.get('reason', 'unknown')}")
                return None
            self._entry_lip_x_m = result.get("final_lip_x_m")
            self._begin_scoop_skill(snap)
            return self._dispatch_stage(snap, step_dt)

        if self.stage == PlannerStage.EXECUTE_SCOOP_SKILL:
            if stage_elapsed_s >= self.cfg.local_scoop_budget_s + step_dt:
                skill_action = None
                skill_result = ScoopSkillResult(
                    accepted=False,
                    reason="planner_local_scoop_budget_exceeded",
                    loaded_particle_ids=(),
                    steps=self.stage_step,
                    duration_s=stage_elapsed_s,
                    skill_name=self.scoop_skill.name,
                )
            else:
                skill_action, skill_result = self.scoop_skill.step(self.stage_step)
            if skill_action is not None:
                self._last_action = skill_action
                return skill_action
            assert skill_result is not None
            self._trip_scoop_result = skill_result
            if skill_result.accepted:
                self._trip_loaded_ids = skill_result.loaded_particle_ids
                self._enter_stage(
                    PlannerStage.REVERSE_CLEAR,
                    note=f"skill={skill_result.skill_name},loaded={len(self._trip_loaded_ids)}",
                )
                return self._dispatch_stage(snap, step_dt)
            if self.scoop_attempt < self.cfg.max_scoop_attempts_per_trip:
                self._active_setup = None
                self._enter_stage(
                    PlannerStage.PREPARE_SOURCE_ENTRY,
                    note=f"retry_after:{skill_result.reason}",
                )
                return self._dispatch_stage(snap, step_dt)
            self._fail(f"scoop_skill_failed:{skill_result.reason}")
            return None

        if self.stage == PlannerStage.REVERSE_CLEAR:
            reached_staging = (
                snap.root_x_m <= self.cfg.reverse_clear_x_m
                and snap.root_y_m <= self.cfg.reverse_clear_y_m
            )
            unwound = abs(snap.steering_rad) <= self.cfg.reverse_clear_max_steering_rad
            if (reached_staging and unwound) or stage_elapsed_s >= self.cfg.reverse_clear_timeout_s:
                self._enter_stage(
                    PlannerStage.TRANSIT_TO_RECEIVER,
                    note="cleared" if (reached_staging and unwound) else "reverse_clear_timeout_proceed",
                )
                return self._dispatch_stage(snap, step_dt)
            if reached_staging:
                # Unwind articulation in place before driving forward so the loader
                # launches directly down the open receiver corridor.
                return self._smooth_targets(
                    0.0,
                    self.cfg.transport_boom_rad,
                    self._transport_bucket_rad(),
                    0.0,
                )
            return self._smooth_targets(
                self.cfg.reverse_clear_wheel_speed,
                self.cfg.transport_boom_rad,
                self._transport_bucket_rad(),
                self.cfg.reverse_clear_steering_rad,
            )

        if self.stage == PlannerStage.TRANSIT_TO_RECEIVER:
            return self._step_transit_to_receiver(snap, step_dt, stage_elapsed_s)

        if self.stage == PlannerStage.DUMP_AND_VERIFY:
            return self._step_dump_and_verify(snap, step_dt)

        if self.stage == PlannerStage.RETURN_TO_SOURCE:
            return self._step_return_to_source(snap, step_dt, stage_elapsed_s)

        return None

    def _step_transit_to_receiver(
        self,
        snap: LoaderObservationSnapshot,
        step_dt: float,
        stage_elapsed_s: float,
    ) -> Any | None:
        if stage_elapsed_s >= self.cfg.transit_timeout_s:
            self._fail("transit_to_receiver_timeout")
            return None

        switch_y = (
            self.cfg.receiver_first_entry_switch_y
            if self.trip_index == 1
            else self.cfg.receiver_later_entry_switch_y
        )
        use_entry = snap.root_y_m > switch_y
        direct_dx = self.cfg.receiver_navigation_target_xy[0] - snap.root_x_m
        direct_dy = self.cfg.receiver_navigation_target_xy[1] - snap.root_y_m
        direct_err = _wrap_angle(math.atan2(direct_dy, direct_dx) - snap.front_heading_rad)

        if use_entry:
            wp_dx = self.cfg.receiver_entry_waypoint_xy[0] - snap.root_x_m
            wp_dy = self.cfg.receiver_entry_waypoint_xy[1] - snap.root_y_m
            heading_err = _wrap_angle(math.atan2(wp_dy, wp_dx) - snap.front_heading_rad)
        else:
            heading_err = direct_err

        if not self._transit_aligned and (
            abs(heading_err) <= self.cfg.receiver_alignment_rad
            or snap.hopper_clearance_m <= 1.00
        ):
            self._transit_aligned = True

        contract = trip_contract(self.trip_index)
        dump_clearance = (
            self.cfg.receiver_first_dump_clearance_m
            if self.trip_index == 1
            else self.cfg.receiver_later_dump_clearance_m
        )
        dump_aligned = abs(direct_err) <= self.cfg.receiver_dump_alignment_rad
        payload_over = (
            snap.payload_over_receiver_count >= contract.min_delivered_same_id
            and snap.hopper_clearance_m <= self.cfg.receiver_payload_over_max_clearance_m
            and dump_aligned
            and not use_entry
        )
        clearance_ready = (
            snap.hopper_clearance_m <= dump_clearance and dump_aligned and not use_entry
        )
        dump_ready = payload_over or clearance_ready
        if dump_ready:
            self._enter_stage(
                PlannerStage.DUMP_AND_VERIFY,
                note=f"clearance={snap.hopper_clearance_m:.2f}m",
            )
            return self._dispatch_stage(snap, step_dt)

        steering = _clamp(
            self.cfg.receiver_steering_gain * heading_err,
            -self.cfg.receiver_steering_limit_rad,
            self.cfg.receiver_steering_limit_rad,
        )
        wheel = (
            self.cfg.receiver_approach_speed
            if self._transit_aligned
            else self.cfg.receiver_turn_speed
        )

        # Three-point unstick pulse if tire lateral scrub stalls the approach.
        if (
            self._unstick_start_step is None
            and stage_elapsed_s >= max(1.50, self.cfg.unstick_stall_s)
            and snap.root_speed_m_s < self.cfg.unstick_speed_threshold_m_s
        ):
            self._unstick_start_step = self.stage_step
        if self._unstick_start_step is not None:
            unstick_s = (self.stage_step - self._unstick_start_step) * step_dt
            if unstick_s < self.cfg.unstick_reverse_s:
                wheel = self.cfg.unstick_reverse_speed
                steering = -steering
            elif unstick_s < self.cfg.unstick_total_s:
                wheel = self.cfg.unstick_forward_speed
            else:
                self._unstick_start_step = None

        transit_boom = (
            self.cfg.dump_first_boom_rad
            if self.trip_index == 1
            else self.cfg.dump_later_boom_rad
        )
        boom_target = (
            transit_boom
            if snap.hopper_clearance_m <= self.cfg.receiver_prelift_clearance_m
            else self.cfg.transport_boom_rad
        )
        return self._smooth_targets(
            wheel,
            boom_target,
            self._transport_bucket_rad(),
            steering,
        )

    def _step_dump_and_verify(
        self,
        snap: LoaderObservationSnapshot,
        step_dt: float,
    ) -> Any | None:
        contract = trip_contract(self.trip_index)
        dump_boom = (
            self.cfg.dump_first_boom_rad
            if self.trip_index == 1
            else self.cfg.dump_later_boom_rad
        )
        sub_elapsed_s = self._dump_substage_step * step_dt

        if self._dump_substage == "tip_and_shake":
            residual_count = len(snap.active_residual_ids)
            if (
                sub_elapsed_s >= self.cfg.dump_shake_s
                and residual_count <= contract.max_residual
            ) or sub_elapsed_s >= self.cfg.dump_timeout_s:
                self._dump_substage = "release_and_verify"
                self._dump_substage_step = 0
                self._sync_phase_hint()
                return self._step_dump_and_verify(snap, step_dt)
            half_period_steps = max(1, round(self.cfg.dump_shake_half_period_s / step_dt))
            # Tip cleanly to full dump first before starting brisk shake cycles so
            # stones pour out smoothly without re-curling halfway through the dump.
            if snap.bucket_rad < self.cfg.dump_bucket_rad - 0.16 and sub_elapsed_s < 3.2:
                bucket_target = self.cfg.dump_bucket_rad
            else:
                shake_inward = (self._dump_substage_step // half_period_steps) % 2 == 1
                bucket_target = (
                    self.cfg.dump_shake_bucket_rad
                    if shake_inward
                    else self.cfg.dump_bucket_rad
                )
            self._dump_substage_step += 1
            return self._smooth_targets(
                0.0, dump_boom, bucket_target, snap.steering_rad, dumping=True
            )

        # Substage: release_and_verify
        new_delivered = sorted(
            snap.stable_delivered_ids - self._trip_baseline_delivered_ids
        )
        lost_earlier = sorted(
            self._trip_baseline_delivered_ids - snap.stable_delivered_ids
        )
        loaded_set = set(self._trip_loaded_ids)
        same_id_delivered = sorted(loaded_set.intersection(new_delivered))
        residual_count = len(snap.active_residual_ids)
        clear_of_hopper = snap.hopper_clearance_m >= self.cfg.release_clearance_m

        delivery_verified = (
            clear_of_hopper
            and not lost_earlier
            and len(same_id_delivered) >= contract.min_delivered_same_id
            and residual_count <= contract.max_residual
        )
        if delivery_verified:
            self.trip_records.append(
                {
                    "trip": self.trip_index,
                    "loaded_particle_ids": list(self._trip_loaded_ids),
                    "new_delivered_ids": new_delivered,
                    "same_id_delivered_ids": same_id_delivered,
                    "lost_earlier_ids": lost_earlier,
                    "residual_count": residual_count,
                    "scoop_attempts": self.scoop_attempt,
                    "redump_attempts": self.redump_attempt,
                    "skill_name": (
                        self._trip_scoop_result.skill_name
                        if self._trip_scoop_result
                        else self.scoop_skill.name
                    ),
                    "trip_steps": self.total_steps - self._trip_start_step,
                    "trip_seconds": round(
                        (self.total_steps - self._trip_start_step) * step_dt, 3
                    ),
                }
            )
            if self.trip_index >= self.cfg.target_cycles:
                self._enter_stage(PlannerStage.COMPLETE, note="all_trips_verified")
                return None
            self.trip_index += 1
            self.scoop_attempt = 0
            self._enter_stage(
                PlannerStage.RETURN_TO_SOURCE,
                note=f"prepare_trip_{self.trip_index}",
            )
            return self._dispatch_stage(snap, step_dt)

        # Bounded physical redump if material is still stuck in the bucket.
        needs_redump = (
            clear_of_hopper
            and residual_count > 0
            and (
                residual_count > contract.max_residual
                or len(same_id_delivered) < contract.min_delivered_same_id
            )
            and sub_elapsed_s >= self.cfg.redump_settle_s
            and self.redump_attempt < self.cfg.max_redump_attempts
        )
        if needs_redump:
            self.redump_attempt += 1
            self._enter_stage(
                PlannerStage.TRANSIT_TO_RECEIVER,
                note=f"redump_attempt={self.redump_attempt}",
            )
            return self._dispatch_stage(snap, step_dt)

        if sub_elapsed_s >= self.cfg.verify_settle_timeout_s:
            if lost_earlier:
                self._fail("lost_earlier_deposits_during_dump")
            else:
                self._fail(
                    f"delivery_verification_failed:same_id={len(same_id_delivered)},"
                    f"residual={residual_count}"
                )
            return None

        self._dump_substage_step += 1
        if not clear_of_hopper:
            sep_bucket = (
                self.cfg.separation_first_bucket_rad
                if self.trip_index == 1
                else self.cfg.separation_later_bucket_rad
            )
            return self._smooth_targets(
                self.cfg.separation_speed,
                self.cfg.separation_boom_rad,
                sep_bucket,
                snap.steering_rad,
                dumping=True,
            )
        return self._smooth_targets(
            0.0, dump_boom, self.cfg.dump_bucket_rad, snap.steering_rad, dumping=True
        )

    def _step_return_to_source(
        self,
        snap: LoaderObservationSnapshot,
        step_dt: float,
        stage_elapsed_s: float,
    ) -> Any | None:
        if self._return_substage == "unload_articulation":
            relaxed = abs(snap.steering_rad) <= self.cfg.return_unload_max_steering_rad
            if relaxed or stage_elapsed_s >= self.cfg.return_unload_s:
                self._return_substage = "backout_to_yard"
                self._return_substage_start_step = self.stage_step
                self._sync_phase_hint()
                return self._step_return_to_source(snap, step_dt, stage_elapsed_s)
            return self._smooth_targets(
                0.0, self.cfg.dump_first_boom_rad, self.cfg.dump_bucket_rad, 0.0
            )

        if self._return_substage == "backout_to_yard":
            backout_elapsed_s = (
                self.stage_step - self._return_substage_start_step
            ) * step_dt
            if backout_elapsed_s >= self.cfg.return_backout_timeout_s:
                self._fail("return_backout_timeout")
                return None

            tx, ty = self.cfg.return_yard_target_xy
            dist = math.hypot(tx - snap.root_x_m, ty - snap.root_y_m)
            gate_reached = (
                snap.root_x_m <= self.cfg.return_yard_gate_x_m
                and abs(snap.root_y_m - ty) <= self.cfg.return_yard_lateral_max_m
            )
            if dist <= self.cfg.return_yard_tolerance_m or gate_reached:
                self._return_substage = "fixed_source_line"
                self._return_fixed_start_step = self.stage_step
                self._active_return = self._start_fixed_return()
                self._sync_phase_hint()
                return self._step_return_to_source(snap, step_dt, stage_elapsed_s)

            # Reverse steering targets the rear of the loader toward the open yard.
            reverse_heading = _wrap_angle(snap.rear_heading_rad + math.pi)
            desired_heading = math.atan2(ty - snap.root_y_m, tx - snap.root_x_m)
            rev_err = _wrap_angle(desired_heading - reverse_heading)

            if backout_elapsed_s < self.cfg.return_straighten_s:
                wheel = 0.0
                steering = 0.0
            else:
                steering = _clamp(
                    -self.cfg.return_steering_gain * rev_err,
                    -self.cfg.return_steering_limit_rad,
                    self.cfg.return_steering_limit_rad,
                )
                wheel = (
                    self.cfg.return_reverse_slow_speed
                    if (abs(rev_err) > 0.25 or dist < 2.0)
                    else self.cfg.return_reverse_fast_speed
                )

            if snap.hopper_clearance_m >= self.cfg.return_clear_hopper_clearance_m:
                boom = self.cfg.return_cruise_boom_rad
                bucket = self.cfg.return_cruise_bucket_rad
            else:
                boom = self.cfg.dump_first_boom_rad
                bucket = self.cfg.dump_bucket_rad
            return self._smooth_targets(wheel, boom, bucket, steering)

        # Substage: fixed_source_line (delegated to FixedSourceReturn)
        assert self._active_return is not None
        fixed_elapsed_s = (self.stage_step - self._return_fixed_start_step) * step_dt
        if fixed_elapsed_s >= self.cfg.return_fixed_line_timeout_s:
            self._active_return = None
            self._fail("fixed_source_return_timeout")
            return None
        ret_action = self._active_return.action()
        if ret_action is not None:
            self._last_action = ret_action
            return ret_action
        result = getattr(self._active_return, "result", None) or {}
        self._active_return = None
        if not result.get("ready", False):
            self._fail(f"fixed_source_return_failed:{result.get('reason', 'unknown')}")
            return None
        self._active_setup = None
        self._enter_stage(PlannerStage.PREPARE_SOURCE_ENTRY, note="fixed_return_verified")
        return self._dispatch_stage(snap, step_dt)

    def summary(self) -> dict[str, Any]:
        evaluation = evaluate_two_scoop_episode(
            trip_records=self.trip_records,
            safety_flags=self.safety_flags,
            elapsed_s=self.elapsed_s,
        )
        return {
            "schema": "wheel_loader_hierarchical_two_scoop_run_v1",
            "stage": self.stage.value,
            "failure_reason": self.failure_reason,
            "scoop_skill": self.scoop_skill.name,
            "total_steps": self.total_steps,
            "elapsed_s": round(self.elapsed_s, 3),
            "safety_flags": dict(self.safety_flags),
            "trip_records": list(self.trip_records),
            "stage_history": list(self.stage_history),
            "evaluation": evaluation,
            "passed": self.stage == PlannerStage.COMPLETE and evaluation["passed"],
        }


__all__ = [
    "FixedPlannerConfig",
    "FixedTransferPlanner",
    "LoaderObservationSnapshot",
    "PlannerStage",
    "TaskStateAccessor",
]
