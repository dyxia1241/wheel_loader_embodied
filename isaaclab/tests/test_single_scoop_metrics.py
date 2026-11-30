"""CPU regressions for retention certification after a loaded reverse stops."""

import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch


root = Path(__file__).resolve().parents[1] / "wheel_loader_task"
package = types.ModuleType("scoop_metrics_offline")
package.__path__ = [str(root)]
math_stub = types.ModuleType("isaaclab.utils.math")
# The test fixture uses identity orientations for every rigid body.
math_stub.quat_apply = lambda quaternion, vector: vector.clone()
math_stub.quat_apply_inverse = lambda quaternion, vector: vector.clone()
with patch.dict(sys.modules, {package.__name__: package, "isaaclab.utils.math": math_stub}):
    spec = importlib.util.spec_from_file_location("scoop_metrics_offline.single_scoop_metrics", root / "single_scoop_metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def wrapped(value):
    return types.SimpleNamespace(torch=value)


class RetentionAfterStopTest(unittest.TestCase):
    def setUp(self):
        self.particle = torch.tensor([[[6.80, 0.0, 0.25], [7.10, 0.0, 0.25]]])
        self.bucket = torch.tensor([[[5.80, 0.0, 0.65]]])
        self.root_pose = torch.zeros((1, 3))
        identity = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]])
        self.task = types.SimpleNamespace(
            num_envs=1, step_dt=1 / 30, episode_length_buf=torch.zeros(1, dtype=torch.long),
            scene=types.SimpleNamespace(env_origins=torch.zeros((1, 3))), bucket_body_id=0,
            cfg=types.SimpleNamespace(particle_collision_half_extent_m=0.115,
                                      bucket_local_x_range=(0.20, 2.15), bucket_local_z_range=(-0.30, 0.62),
                                      bucket_local_abs_y_max=1.25),
            _credited_delivery=torch.zeros((1, 2), dtype=torch.bool),
            _in_hopper=torch.zeros((1, 2), dtype=torch.bool),
            cubes=types.SimpleNamespace(data=types.SimpleNamespace(
                body_pos_w=wrapped(self.particle), body_quat_w=wrapped(identity.expand(1, 2, 4)))),
            loader=types.SimpleNamespace(data=types.SimpleNamespace(
                body_pos_w=wrapped(self.bucket), body_quat_w=wrapped(identity),
                root_pos_w=wrapped(self.root_pose), root_quat_w=wrapped(identity[:, 0]))),
        )
        self.metrics = module.ScoopMetrics(self.task)
        self.metrics.update("start")
        self.particle[0, 0, 2] = 0.65
        self.tick("lift", 12)
        self.metrics.update("reverse")
        self.root_pose[0, 0] -= 0.40
        self.bucket[0, 0, 0] -= 0.40
        self.particle[0, 0, 0] -= 0.40
        self.tick("reverse", 12)
        self.assertEqual(self.metrics.stable_retained_count, 1)

    def tick(self, stage, count=1):
        for _ in range(count):
            self.task.episode_length_buf += 1
            self.metrics.update(stage)

    def test_supported_particle_can_resettle_after_stopping(self):
        self.particle[0, 0, 0] += 0.12
        self.tick("hold")
        self.assertEqual(self.metrics.stable_retained_count, 0)
        self.tick("hold", 12)
        self.assertEqual(self.metrics.summary()["stable_retained_ids"], [0])

    def test_particle_that_fell_out_cannot_be_recredited(self):
        self.particle[0, 0, 2] = 0.0
        self.tick("hold")
        self.particle[0, 0, 2] = 0.65
        self.tick("hold", 12)
        self.assertEqual(self.metrics.stable_retained_count, 0)

    def test_new_particle_after_reverse_cannot_join_retained_ids(self):
        self.particle[0, 1] = self.particle[0, 0]
        self.tick("hold", 12)
        self.assertEqual(self.metrics.summary()["stable_retained_ids"], [0])


if __name__ == "__main__":
    unittest.main()
