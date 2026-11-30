"""Opt-in lower cutting-edge insertion for the depleted, loose material layer.

The established expert, asset geometry, time budget and safety guards are
unchanged. This candidate tests blade entry height before any route integration.
"""

from .pile_scoop_expert import PileScoopExpert
from .single_scoop_controller import LipScoopController, _clamp


class LowLayerLipScoopController(LipScoopController):
    def _blade_targets(self, boom, bucket, boom_height_gain, bucket_height_gain,
                       target_clearance, target_pitch, *, reference_clearance=None):
        if self.stage == "insert" and reference_clearance is None:
            # The old ramp target is 71 mm; after static deflection its blade
            # still runs about 35 mm above the support. On a thin layer the
            # 80-mm plate can push the grain centres ahead instead of entering
            # beneath them. Test a smaller positive entry clearance, retaining
            # the original floor, tire, pitch and actuator bounds.
            target_clearance = .050 + _clamp(.030 - self.floor_clearance_m, 0.0, .055)
        return super()._blade_targets(boom, bucket, boom_height_gain, bucket_height_gain,
            target_clearance, target_pitch, reference_clearance=reference_clearance)

    def action(self, step):
        previous_bias = self._edge_height_bias
        action = super().action(step)
        if self.stage == "insert":
            # Keep the existing integral feedback structure, with the lower
            # measured insertion target. Setup and all loaded stages retain
            # their native targets. The current tick differs only by the
            # bounded one-tick integral increment, not a joint-state write.
            self._edge_height_bias = _clamp(previous_bias + .55 *
                (.015 - self.lip_clearance_m) * self.task.step_dt, 0.0, .10)
        return action


class LowLayerScoopExpert(PileScoopExpert):
    def __init__(self, task, *, cut_target_x_m):
        super().__init__(task, cut_target_x_m=cut_target_x_m, adaptive_loading=True)
        self.controller = LowLayerLipScoopController(task, "seam_roll",
            cut_target_x_m=self.target_x_m,
            lane_target_y_m=self.selection["recovery_lane"]["lane_y_m"], adaptive_loading=True)

    def _handoff(self):
        result = super()._handoff()
        result["candidate_profile"] = "low_layer_positive_blade_clearance_v1"
        return result
