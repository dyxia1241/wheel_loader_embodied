"""Asset checks inspect composed collision shapes, even when visuals disagree."""

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from pxr import Gf, Usd, UsdGeom, UsdPhysics

path = Path(__file__).resolve().parents[1] / "scripts/audit_granular_asset_geometry.py"
spec = importlib.util.spec_from_file_location("granular_geometry_audit_offline", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
snapshot_path = path.parents[1] / "wheel_loader_task/single_scoop_snapshot.py"
snapshot_spec = importlib.util.spec_from_file_location("granular_snapshot_geometry_offline", snapshot_path)
snapshot_module = importlib.util.module_from_spec(snapshot_spec)
snapshot_spec.loader.exec_module(snapshot_module)


class GranularAssetGeometryTest(unittest.TestCase):
    def asset(self, directory, collision_width, visual_width=2.8):
        path = Path(directory) / "loader.usda"
        stage = Usd.Stage.CreateNew(str(path))
        bucket = UsdGeom.Xform.Define(stage, "/loader/bucket_link")
        for name, width, collision in [("floor", collision_width, True), ("visual", visual_width, False)]:
            cube = UsdGeom.Cube.Define(stage, f"{bucket.GetPath()}/{name}")
            cube.CreateSizeAttr(1)
            cube.AddTranslateOp().Set(Gf.Vec3d(.75, 0, -.44))
            cube.AddScaleOp().Set(Gf.Vec3f(1.5, width, .12))
            if collision:
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        stage.GetRootLayer().Save()
        return path

    def test_wide_visual_does_not_hide_narrow_collisions(self):
        with tempfile.TemporaryDirectory() as directory:
            result = module.audit(self.asset(directory, 1.8), 2.8)
        self.assertFalse(result["passed"])
        self.assertFalse(result["claimed_payload_band_inside_floor"])
        self.assertAlmostEqual(result["actual_floor_width_m"], 1.8, places=5)

    def test_composed_reference_override_is_measured(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.asset(directory, 1.8)
            composed = Path(directory) / "composed.usda"
            stage = Usd.Stage.CreateNew(str(composed))
            prim = stage.DefinePrim("/loader")
            prim.GetReferences().AddReference(str(source), "/loader")
            shape = stage.GetPrimAtPath("/loader/bucket_link/floor")
            shape.GetAttribute("xformOp:scale").Set(Gf.Vec3f(1.5, 2.8, .12))
            stage.GetRootLayer().Save()
            result = module.audit(composed, 2.8)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["actual_floor_width_m"], 2.8, places=5)

    def test_legacy_state_cannot_be_restored_under_wider_collisions(self):
        task = SimpleNamespace(num_envs=1,
            cfg=SimpleNamespace(scene=SimpleNamespace(loader=SimpleNamespace(spawn=SimpleNamespace(
                usd_path="/assets/granular_v5/8ce373ccbdf456a3/loader/robot/robot.usda")))),
            loader=SimpleNamespace(joint_names=[], body_names=[]), cubes=SimpleNamespace(body_names=[]),
            scene=SimpleNamespace(env_origins=torch.zeros(1, 3)))
        compatibility = snapshot_module._compatibility(task)
        compatibility.pop("granular_asset_digest")
        snapshot = {"format": "wheel_loader_single_scoop_snapshot_v1", "compatibility": compatibility}
        with self.assertRaisesRegex(ValueError, "asset differs"):
            snapshot_module.restore_snapshot(task, snapshot)


if __name__ == "__main__":
    unittest.main()
