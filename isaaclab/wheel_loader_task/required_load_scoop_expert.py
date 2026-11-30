"""Match adaptive insertion to this trip's unmodified certified-payload contract."""

from .event_driven_scoop_expert import EventDrivenScoopExpert
from .single_scoop_controller import LipScoopController


class RequiredLoadScoopExpert(EventDrivenScoopExpert):
    def __init__(self, task, *, distance_aware_insertion=False, crowd_during_curl=False):
        super().__init__(task)
        required = self._required()
        maximum_cut_x_m = 7.70 if getattr(task.cfg, "gravity_funnel_apron", False) else 8.10
        self.controller = LipScoopController(task, "seam_roll", cut_target_x_m=self.target_x_m,
            adaptive_loading=True, minimum_inboard_particles=required,
            distance_aware_insertion=distance_aware_insertion, crowd_during_curl=crowd_during_curl,
            maximum_cut_x_m=maximum_cut_x_m)

    def action(self, step):
        action = super().action(step)
        if action is None:
            self.result["teacher_profile"] = "required_load_distance_bounded_lift_v5" if self.controller.distance_aware_insertion else "required_load_triggered_lift_v4"
            if self.controller.crowd_during_curl:
                self.result["teacher_profile"] = "required_load_moving_curl_v6"
                if self.controller.curl_forward_distance_m > .45:
                    self.result.update(accepted=False, reason="curl_forward_distance_limit_exceeded")
            self.result["crowd_during_curl"] = self.controller.crowd_during_curl
            self.result["curl_forward_distance_m"] = self.controller.curl_forward_distance_m
            self.result["insertion_minimum_inboard_particles"] = self.controller.minimum_inboard_particles
            self.result["insert_time_budget_s"] = self.controller.insert_time_budget_s
            self.result["operation_time_budget_s"] = self.controller.operation_time_budget_s
            self.result["local_action_window_s"] = (self.scoop_steps + self.lift_steps) * self.task.step_dt
        return action
