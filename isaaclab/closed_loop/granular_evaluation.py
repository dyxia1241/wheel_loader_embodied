"""Observe local-policy support, withdrawal and transport without changing actions."""

from collections import deque

import torch

from wheel_loader_task.single_scoop_metrics import ScoopMetrics


class LocalScoopEvaluator:
    def __init__(self, task):
        self.task = task
        self.metrics = ScoopMetrics(task)
        self.metrics.update("start")
        self.scoop_steps = round(14 / task.step_dt)
        self.local_steps = round(18 / task.step_dt)
        self.transport_window = deque(maxlen=round(.30 / task.step_dt))
        self.withdrawal = None
        self.reversing = False
        self.index = 0
        required_lift = task._minimum_lifted_for_trip(task._cycle_contract_value(task.cfg.cycle_minimum_success_cubes))
        required_delivery = task._cycle_contract_value(task.cfg.cycle_minimum_delivered_cubes)
        self.required = int(torch.maximum(required_lift, required_delivery)[0])

    def before_action(self, index: int):
        self.index = index
        self.metrics.update("transport" if index >= self.scoop_steps else "reverse" if self.reversing else "scoop")
        if index == self.scoop_steps:
            self.withdrawal = self.metrics.summary()
        if index >= self.scoop_steps:
            self.transport_window.append(self.task._cube_bucket_local[0].clone())

    def observe_executed_action(self, action):
        # This labels the evaluation window only. Its load measurements are
        # never returned to the actor and do not replace a policy command.
        low, high = self.task.cfg.wheel_target_range
        wheel_rad_s = low + .5 * (float(action[0, 0]) + 1) * (high - low)
        if (not self.reversing and self.index < self.scoop_steps and wheel_rad_s < -.05
            and int(self.metrics._last_lift_like.sum()) >= self.required):
            self.reversing = True
            self.metrics.update("reverse")

    def finish(self) -> dict:
        task = self.task
        self.metrics.update("transport")
        self.transport_window.append(task._cube_bucket_local[0].clone())
        if self.withdrawal is None:
            return {"accepted": False, "required_particles": self.required, "reason": "local_window_incomplete"}
        checked = self.metrics.summary()
        possible = sorted(set(self.withdrawal["stable_retained_ids"]).intersection(checked["final_qualified_lift_ids"]))
        retained = []
        if len(self.transport_window) == self.transport_window.maxlen:
            window = torch.stack(list(self.transport_window))
            stable = torch.linalg.vector_norm(window - window[0], dim=-1).amax(0) <= .09
            retained = [index for index in possible if bool(stable[index] & task._contained[0, index] & task._lifted[0, index])]
        accepted = bool(task._cycle_armed[0]) and len(retained) >= self.required
        return {"accepted": accepted, "required_particles": self.required,
                "transport_retained_ids": retained, "native_cycle_armed": bool(task._cycle_armed[0]),
                "withdrawal_detected": self.reversing, "metrics": self.withdrawal,
                "same_thresholds_as_scripted_expert": True}
