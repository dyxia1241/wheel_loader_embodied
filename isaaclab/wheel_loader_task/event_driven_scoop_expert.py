"""Local expert that initiates transport lifting from withdrawal/load feedback."""

import torch

from .pile_scoop_expert import PileScoopExpert


class EventDrivenScoopExpert(PileScoopExpert):
    def __init__(self, task):
        super().__init__(task, adaptive_loading=True)
        self.lift_start_step = None
        self.lift_trigger_state = None

    def _required(self):
        task = self.task
        return int(torch.maximum(
            task._minimum_lifted_for_trip(task._cycle_contract_value(task.cfg.cycle_minimum_success_cubes)),
            task._cycle_contract_value(task.cfg.cycle_minimum_delivered_cubes))[0])

    def action(self, step):
        if step != self._next_step:
            raise ValueError(f"Expected local scoop tick {self._next_step}, received {step}.")
        self._next_step += 1
        task = self.task
        self.metrics.update("reverse" if self.stage == "retreat" else self.stage)
        if self.stage == "shared_transport_lift":
            self.transport_window.append(task._cube_bucket_local[0].clone())
        if step >= self.scoop_steps + self.lift_steps:
            self.withdrawal = self.withdrawal or self.metrics.summary()
            self.result = self._handoff()
            self.result.update(teacher_profile="withdrawal_triggered_lift_v3",
                lift_start_step=self.lift_start_step,
                lift_trigger_state=self.lift_trigger_state,
                lift_start_seconds=None if self.lift_start_step is None else self.lift_start_step * task.step_dt,
                lift_trigger="completed_withdrawal_certified_load_and_root_speed_below_0.03")
            self.stage = "handoff"
            return None
        speed = float(torch.linalg.vector_norm(task.loader.data.root_lin_vel_w.torch[0, :2]))
        if (self.lift_start_step is None and self.controller.stage == "hold"
            and self.metrics.stable_retained_count >= self._required() and speed < .03):
            self.lift_start_step = step
            self.withdrawal = self.metrics.summary()
            self.lift_trigger_state = {"controller_stage": self.controller.stage,
                "root_speed_m_s": speed, "required_particles": self._required(),
                "stable_retained_ids": self.withdrawal["stable_retained_ids"]}
        if self.lift_start_step is None:
            if step >= self.scoop_steps:
                self.withdrawal = self.metrics.summary()
                self.result = self._handoff()
                self.result.update(accepted=False, teacher_profile="withdrawal_triggered_lift_v3",
                    reason="withdrawal_not_ready_before_existing_scoop_budget", lift_start_seconds=None)
                return None
            action = self.controller.action(step)
            self.stage = self.controller.stage
            if self.stage == "retreat":
                self.metrics.update("reverse")
        else:
            joints = task.loader.data.joint_pos.torch
            desired = task._targets_to_actions(joints.new_zeros(1),
                joints.new_full((1,), task.cfg.expert_transport_boom_rad),
                joints.new_full((1,), task.cfg.expert_depleted_closed_bucket_rad),
                steering=joints[:, task.steering_joint_ids[0]])
            limits = desired.new_tensor(task.cfg.expert_action_delta_limits)
            action = task._expert_actions + (desired - task._expert_actions).clamp(-limits, limits)
            self.stage = "shared_transport_lift"
        task._expert_actions.copy_(action)
        return action
