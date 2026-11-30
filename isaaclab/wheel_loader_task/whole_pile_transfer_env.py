"""Whole-pile verification using the existing granular expert and sloped bay."""

from __future__ import annotations

import torch
from isaaclab.utils import configclass

from .granular_multicycle_layout import PARTICLE_COUNT as FULL_PARTICLE_COUNT
from .pile_scoop_expert import PileScoopExpert
from .pile_cut_selection import recovery_cut_target
from .whole_pile_progress import uses_local_scoop
from .single_scoop_controller import LipScoopController
from .single_scoop_metrics import ScoopMetrics
from .wheel_loader_granular_multicycle_env import WheelLoaderGranularMultiCycleEnv
from .wheel_loader_granular_multicycle_env_cfg import WheelLoaderGranularFeasibility160EnvCfg
from .whole_pile_transfer_scene_cfg import PILE_POSITIONS, WholePileTransferSceneCfg


PARTICLE_COUNT = len(PILE_POSITIONS)


@configclass
class WholePileTransferEnvCfg(WheelLoaderGranularFeasibility160EnvCfg):
    """Fixed-start validation. A productive cycle can move as little as one particle."""

    scene: WholePileTransferSceneCfg = WholePileTransferSceneCfg(
        num_envs=1, env_spacing=24.0, replicate_physics=True, clone_in_fabric=True
    )
    episode_length_s = 360.0
    particle_count = PARTICLE_COUNT
    observation_space = 36 + 6 * PARTICLE_COUNT
    state_observation_dim = observation_space
    payload_levels = (0,) * 20 + (1,) * 4
    pile_layer_xy_offsets = ((0.0, 0.0), (0.0, 0.0))
    pile_xy_jitter = (0.0, 0.0)
    # One slot per initial particle bounds bookkeeping. Whole-pile success
    # is determined by physical delivery, independently of how many are used.
    target_cycles = PARTICLE_COUNT
    minimum_success_cubes = 1
    minimum_delivered_cubes = 1
    minimum_pickup_ready_cubes = 1
    expert_capture_trigger_cubes = 2
    cycle_minimum_success_cubes = (1,)
    cycle_minimum_delivered_cubes = (1,)
    cycle_maximum_residual_particles = (2,)
    maximum_out_of_bounds_particles = 0


@configclass
class WholePileContinuation160EnvCfg(WheelLoaderGranularFeasibility160EnvCfg):
    """Continue the v37 prefix on the original 160-particle sloped yard."""

    episode_length_s = 480.0
    raised_pickup_apron = False
    transfer_apron_v1 = False
    steeper_transfer_apron = False
    gravity_funnel_apron = False
    # This is bookkeeping capacity. The inherited whole-pile environment
    # only succeeds when the entire inventory has physically settled.
    target_cycles = FULL_PARTICLE_COUNT
    cycle_minimum_success_cubes = (6, 4, 4)
    cycle_minimum_delivered_cubes = (5, 2, 2)
    cycle_maximum_residual_particles = (4, 2, 2)
    maximum_out_of_bounds_particles = 0
    expert_seam_roll_third_scoop: bool = False
    expert_seam_roll_fourth_scoop: bool = False
    expert_pile_selected_cut: bool = False
    expert_repeat_pile_scoops: bool = False
    expert_repeat_scoop_recovery: bool = False


class WholePileTransferEnv(WheelLoaderGranularMultiCycleEnv):
    """Require the full initial inventory to settle inside the receiver."""

    supported_particle_counts = (PARTICLE_COUNT, FULL_PARTICLE_COUNT)
    supported_cycle_slots = supported_particle_counts

    def __init__(self, cfg: WholePileTransferEnvCfg | WholePileContinuation160EnvCfg, **kwargs):
        if cfg.target_cycles != cfg.particle_count:
            raise ValueError("Whole-pile bookkeeping needs one possible trip per initial particle.")
        self._seam_roll_trips = tuple(
            trip for trip, option in (
                (3, "expert_seam_roll_third_scoop"), (4, "expert_seam_roll_fourth_scoop")
            ) if getattr(cfg, option, False)
        )
        if self._seam_roll_trips and (
            cfg.scene.num_envs != 1 or not cfg.expert_later_cleanup_scoops
        ):
            raise ValueError("Seam control requires one environment and cleanup scoring.")
        if getattr(cfg, "expert_pile_selected_cut", False) and not self._seam_roll_trips:
            raise ValueError("Pile-selected control requires a seam-roll trip.")
        if getattr(cfg, "expert_repeat_pile_scoops", False) and not (
            cfg.expert_pile_selected_cut and self._seam_roll_trips == (3, 4)
        ):
            raise ValueError("Repeated scoops require the validated pile-selected third/fourth prefix.")
        if getattr(cfg, "expert_repeat_scoop_recovery", False) and not cfg.expert_repeat_pile_scoops:
            raise ValueError("Scoop recovery requires continuous pile-selected scoops.")
        self._seam_roll_controller: LipScoopController | PileScoopExpert | None = None
        self._seam_roll_metrics: ScoopMetrics | None = None
        self._seam_roll_start_step = 0
        self.seam_roll_result: dict | None = None
        self.local_scoop_history: list[dict] = []
        self._local_scoop_attempt = 0
        self._pending_recovery_target: float | None = None
        super().__init__(cfg, **kwargs)
        self._stable_delivery_steps = torch.zeros_like(self._delivered, dtype=torch.long)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.num_envs == 1 and (env_ids is None or len(env_ids) > 0):
            self._seam_roll_controller = None
            self._seam_roll_metrics = None
            self.seam_roll_result = None
            self.local_scoop_history = []
            self._local_scoop_attempt = 0
            self._pending_recovery_target = None
        if hasattr(self, "_stable_delivery_steps"):
            self._stable_delivery_steps[slice(None) if env_ids is None else env_ids] = 0

    def state_feedback_expert_action(self) -> torch.Tensor:
        if not self._seam_roll_trips:
            return super().state_feedback_expert_action()
        completed = int(self._cycle_count[0])
        trip = completed + 1
        previous_trip = self.seam_roll_result["trip"] if self.seam_roll_result is not None else None
        if not uses_local_scoop(
            trip, self._seam_roll_trips, repeat=getattr(self.cfg, "expert_repeat_pile_scoops", False)
        ) or (trip == previous_trip and self._pending_recovery_target is None and self._seam_roll_controller is None):
            return super().state_feedback_expert_action()

        if self._seam_roll_controller is None:
            if self._pending_recovery_target is not None:
                self._seam_roll_controller = PileScoopExpert(self, cut_target_x_m=self._pending_recovery_target)
                self._pending_recovery_target = None
                self._local_scoop_attempt += 1
            else:
                approaching = int(self._expert_phase[0]) == 1
                action = super().state_feedback_expert_action()
                if not approaching or int(self._expert_phase[0]) != 2:
                    return action
                self._local_scoop_attempt = 1
            if self._seam_roll_controller is None and getattr(self.cfg, "expert_pile_selected_cut", False):
                self._seam_roll_controller = PileScoopExpert(self)
            elif self._seam_roll_controller is None:
                self._seam_roll_controller = LipScoopController(self, "seam_roll")
                self._seam_roll_metrics = ScoopMetrics(self)
            self._seam_roll_start_step = int(self.episode_length_buf[0])

        controller = self._seam_roll_controller
        step = int(self.episode_length_buf[0]) - self._seam_roll_start_step
        local_result = None
        if isinstance(controller, PileScoopExpert):
            action = controller.action(step)
            if action is not None:
                return action
            local_result = controller.result
            assert local_result is not None
            required = local_result["required_particles"]
            accepted = local_result["accepted"]
            measured = local_result["metrics"]
        else:
            metrics = self._seam_roll_metrics
            assert metrics is not None
            metrics.update(controller.stage if controller.stage != "retreat" else "reverse")
            if step < round(14.0 / self.step_dt):
                action = controller.action(step)
                if controller.stage == "retreat":
                    metrics.update("reverse")
                self._expert_actions.copy_(action)
                return action
            required_pickup = self._minimum_lifted_for_trip(
                self._cycle_contract_value(self.cfg.cycle_minimum_success_cubes)
            )
            required_delivery = self._cycle_contract_value(self.cfg.cycle_minimum_delivered_cubes)
            required = int(torch.maximum(required_pickup, required_delivery)[0])
            accepted = bool(self._cycle_armed[0]) and metrics.stable_retained_count >= required
            measured = metrics.summary()
        self.seam_roll_result = {
            "trip": trip,
            "attempt": self._local_scoop_attempt,
            "start_step": self._seam_roll_start_step,
            "stop_step": int(self.episode_length_buf[0]),
            "required_retained": required,
            "handoff": "reverse_clear" if accepted else "reverse_retry",
            "dump_clearance_m": float(self.cfg.expert_receiver_clearance_dump_m if accepted
                                      else self.cfg.expert_receiver_later_clearance_dump_m),
            "metrics": measured,
            "pile_selected_local_expert": local_result,
        }
        if self.cfg.expert_repeat_scoop_recovery and local_result is not None:
            self._pending_recovery_target = recovery_cut_target(
                accepted=accepted, attempt=self._local_scoop_attempt,
                previous_target_m=local_result["cut_target_x_m"],
            )
        self.seam_roll_result["retry_scheduled"] = self._pending_recovery_target is not None
        self.local_scoop_history.append(self.seam_roll_result)
        self._seam_roll_controller = None
        self._seam_roll_metrics = None
        if self._pending_recovery_target is not None:
            # Hold the last executed command for this transition tick. The
            # next bounded skill lowers and re-enters using measured geometry.
            return self._expert_actions.clone()
        self._advance_expert_phase(self._cycle_count == completed, 8 if accepted else 4, self.episode_length_buf)
        return super().state_feedback_expert_action()

    def _later_receiver_dump_clearance(self) -> float:
        # Give seam-roll payloads room to spread as they leave the cutting plate.
        if self.seam_roll_result is not None and int(self._cycle_count[0]) + 1 == self.seam_roll_result["trip"]:
            return self.seam_roll_result["dump_clearance_m"]
        return super()._later_receiver_dump_clearance()

    def _update_episode_success(self) -> None:
        self._stable_delivery_steps[:] = torch.where(
            self._delivered, self._stable_delivery_steps + 1, 0
        )
        stable = self._stable_delivery_steps >= self._delivery_hold_steps_required
        self._episode_succeeded |= stable.all(dim=-1) & (
            self._hopper_clearance >= self.cfg.expert_receiver_completion_clearance_m
        ) & ~self._hopper_safety_violation

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated, truncated = super()._get_dones()
        # Snapshot before DirectRLEnv auto-resets a terminated episode.
        self.extras["whole_pile"] = {
            "stable_in_receiver": self._stable_delivery_steps >= self._delivery_hold_steps_required,
            "in_receiver": self._in_hopper.clone(),
            "in_bucket": self._contained.clone(),
            "positions": self._cube_positions - self.scene.env_origins.unsqueeze(1),
        }
        return terminated, truncated
