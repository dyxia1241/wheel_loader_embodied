"""Bounded local scoop, transport lift and particle-ID handoff checks."""

from __future__ import annotations

from collections import deque

import torch

from .pile_cut_selection import select_cut_target, select_recovery_lane, source_support_height
from .transfer_apron_layout import support_for as transfer_support_for
from .single_scoop_controller import LipScoopController
from .single_scoop_metrics import ScoopMetrics


class PileScoopExpert:
    """Select and execute one local scoop before returning to the route expert.

    Call action at consecutive control ticks starting from zero. A None return
    means the local operation has finished and result contains its handoff.
    """

    def __init__(self, task, *, select_endpoint: bool = True, cut_target_x_m: float | None = None,
                 adaptive_loading: bool = False):
        self.task = task
        active = ~task._credited_delivery[0] & ~task._in_hopper[0]
        positions = task.cubes.data.body_pos_w.torch[0] - task.scene.env_origins[0]
        support = transfer_support_for(task.cfg) if getattr(task.cfg, "transfer_apron_v1", False) else source_support_height
        self.selection = select_cut_target(positions[active].tolist(), support_height=support)
        self.target_x_m = self.selection["target_x_m"] if select_endpoint else 7.56
        recovery_lane = None
        if cut_target_x_m is not None:
            if not select_endpoint or not 7.30 <= cut_target_x_m <= 8.10:
                raise ValueError("Recovery cuts must remain inside the pile-selected guard band.")
            self.selection = {**self.selection, "unmodified_target_x_m": self.target_x_m,
                              "target_x_m": cut_target_x_m, "reason": "deeper_retry_after_rejected_supported_load"}
            self.target_x_m = cut_target_x_m
            lane = select_recovery_lane(positions[active].tolist(), self.target_x_m)
            self.selection["recovery_lane"] = lane
            self.selection["recovery_profile"] = "lane_aligned_guarded_crowd_during_rollback"
            recovery_lane = lane["lane_y_m"]
        self.controller = LipScoopController(
            task, "seam_roll", cut_target_x_m=self.target_x_m if self.target_x_m != 7.56 else None,
            lane_target_y_m=recovery_lane,
            adaptive_loading=adaptive_loading,
        )
        self.metrics = ScoopMetrics(task)
        self.metrics.update("start")
        self.stage = "start"
        self.scoop_steps = round(14.0 / task.step_dt)
        self.lift_steps = round(4.0 / task.step_dt)
        self.transport_window = deque(maxlen=round(0.30 / task.step_dt))
        self.withdrawal: dict | None = None
        self.result: dict | None = None
        self._next_step = 0

    def action(self, step: int) -> torch.Tensor | None:
        if step != self._next_step:
            raise ValueError(f"Expected local scoop tick {self._next_step}, received {step}.")
        self._next_step += 1
        task = self.task
        self.metrics.update("reverse" if self.stage == "retreat" else self.stage)
        if self.stage == "shared_transport_lift":
            self.transport_window.append(task._cube_bucket_local[0].clone())

        if step < self.scoop_steps:
            action = self.controller.action(step)
            self.stage = self.controller.stage
            if self.stage == "retreat":
                self.metrics.update("reverse")
        elif step < self.scoop_steps + self.lift_steps:
            if self.withdrawal is None:
                self.withdrawal = self.metrics.summary()
            joints = task.loader.data.joint_pos.torch
            desired = task._targets_to_actions(
                joints.new_zeros(1),
                joints.new_full((1,), task.cfg.expert_transport_boom_rad),
                joints.new_full((1,), task.cfg.expert_depleted_closed_bucket_rad),
                steering=joints[:, task.steering_joint_ids[0]],
            )
            limits = desired.new_tensor(task.cfg.expert_action_delta_limits)
            action = task._expert_actions + (desired - task._expert_actions).clamp(-limits, limits)
            self.stage = "shared_transport_lift"
        else:
            self.result = self._handoff()
            self.stage = "handoff"
            return None
        # The route expert interpolates from the last executed local action.
        task._expert_actions.copy_(action)
        return action

    def _handoff(self) -> dict:
        task = self.task
        assert self.withdrawal is not None
        pickup_required = task._minimum_lifted_for_trip(
            task._cycle_contract_value(task.cfg.cycle_minimum_success_cubes)
        )
        delivery_required = task._cycle_contract_value(task.cfg.cycle_minimum_delivered_cubes)
        required = int(torch.maximum(pickup_required, delivery_required)[0])
        checked = self.metrics.summary()
        possible_ids = sorted(set(self.withdrawal["stable_retained_ids"]).intersection(
            checked["final_qualified_lift_ids"]
        ))
        transport_ids = []
        if len(self.transport_window) == self.transport_window.maxlen:
            local_window = torch.stack(list(self.transport_window))
            stable_local = torch.linalg.vector_norm(local_window - local_window[0], dim=-1).amax(dim=0) <= 0.09
            transport_ids = [particle_id for particle_id in possible_ids
                             if bool(stable_local[particle_id] & task._contained[0, particle_id]
                                     & task._lifted[0, particle_id])]
        accepted = bool(task._cycle_armed[0]) and len(transport_ids) >= required
        return {
            "accepted": accepted,
            "adaptive_loading": self.controller.adaptive_loading,
            "extended_cut": self.controller.extended_cut,
            "required_particles": required,
            "metrics": self.withdrawal,
            "selection": self.selection,
            "cut_target_x_m": self.target_x_m,
            "native_cycle_armed": bool(task._cycle_armed[0]),
            "native_peak_lifted": int(task._cycle_peak_lifted[0]),
            "transport_retained_ids": transport_ids,
            "particle_positions_at_handoff": {
                str(particle_id): task._cube_positions[0, particle_id].tolist()
                for particle_id in self.withdrawal["stable_retained_ids"]
            },
        }
