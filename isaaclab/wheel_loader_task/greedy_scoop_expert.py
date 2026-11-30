"""Reusable deep cut, moving curl, withdrawal and verified transport lift."""

from .event_driven_scoop_expert import EventDrivenScoopExpert
from .greedy_scoop_planner import plan_greedy_cut
from .pile_cut_selection import source_support_height
from .single_scoop_controller import LipScoopController
from .transfer_apron_layout import support_for as transfer_support_for


class GreedyScoopExpert(EventDrivenScoopExpert):
    def __init__(self, task, *, maximum_cut_x_m=None, low_apron_entry=False, match_apron_pitch=False):
        super().__init__(task)
        active = ~task._credited_delivery[0] & ~task._in_hopper[0]
        positions = task.cubes.data.body_pos_w.torch[0] - task.scene.env_origins[0]
        support = transfer_support_for(task.cfg) if getattr(task.cfg, "transfer_apron_v1", False) else source_support_height
        self.selection = plan_greedy_cut(positions[active].tolist(), maximum_cut_x_m=maximum_cut_x_m, support_height=support)
        if not self.selection["feasible"]:
            raise ValueError(self.selection["reason"])
        self.target_x_m = self.selection["target_x_m"]
        self.controller = LipScoopController(task, "seam_roll", cut_target_x_m=self.target_x_m,
            lane_target_y_m=self.selection["lane_y_m"], adaptive_loading=True,
            minimum_inboard_particles=max(6, self._required()), distance_aware_insertion=True,
            crowd_during_curl=True, maximum_cut_x_m=self.selection["maximum_cut_x_m"],
            supervised_full_cut=True, geometry_limited_forward=True,
            low_apron_entry=low_apron_entry, match_apron_pitch=match_apron_pitch)
        self.scoop_steps = round(28.0 / task.step_dt)

    def action(self, step):
        action = super().action(step)
        # Four seconds of verified transport lift, without a fixed final wait.
        if self.lift_start_step is not None:
            self.scoop_steps = self.lift_start_step
        if action is None:
            profile = "geometry_limited_greedy_scoop_v8"
            if self.controller.match_apron_pitch:
                profile = "geometry_limited_apron_pitch_probe_v1"
            elif self.controller.low_apron_entry:
                profile = "geometry_limited_low_apron_probe_v1"
            self.result.update(teacher_profile=profile, plan=self.selection,
                cut_stop_reason=self.controller.cut_stop_reason,
                achieved_lip_x_m=self.controller.maximum_insert_lip_x_m,
                curl_forward_distance_m=self.controller.curl_forward_distance_m,
                local_action_window_s=step * self.task.step_dt,
                insert_time_budget_s=self.controller.insert_time_budget_s)
            if self.controller.curl_forward_distance_m > .45:
                self.result.update(accepted=False, reason="curl_forward_distance_limit_exceeded")
        return action
