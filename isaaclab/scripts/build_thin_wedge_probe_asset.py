#!/usr/bin/env python3
"""Build an isolated tapered cutting plate from the current composed loader USD."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wheel_loader_task"))
from granular_asset_paths import GENERATED_ROOT, asset_digest

LOADER_PATH = Path("loader/wheel_loader_granular/wheel_loader_granular.usda")


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    baseline = GENERATED_ROOT / asset_digest()
    identity = hashlib.sha256(Path(__file__).read_bytes())
    for layer in sorted(baseline.rglob("*.usda")):
        identity.update(str(layer.relative_to(baseline)).encode())
        identity.update(layer.read_bytes())
    target = GENERATED_ROOT / identity.hexdigest()[:16]
    if target.is_dir():
        if not (target / "thin_wedge_manifest.json").is_file():
            raise ValueError("Existing thin wedge asset has no manifest.")
        return target.name
    with TemporaryDirectory(dir=GENERATED_ROOT, prefix=".thin-wedge-") as temp:
        staged = Path(temp) / target.name
        shutil.copytree(baseline, staged)
        path = staged / LOADER_PATH
        stage = Usd.Stage.Open(str(path))
        bucket, = (prim for prim in stage.Traverse() if prim.GetName() == "bucket_link")
        blade = stage.GetPrimAtPath(bucket.GetPath().AppendChild("box_11"))
        rib = stage.GetPrimAtPath(bucket.GetPath().AppendChild("box_12"))
        if not blade.HasAPI(UsdPhysics.CollisionAPI) or not rib.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError("The baseline bucket does not contain the expected plate and front rib.")
        scale = blade.GetAttribute("xformOp:scale").Get()
        if any(abs(actual - required) > 1e-6 for actual, required in zip(scale, (.8, 2.8, .08))):
            raise ValueError(f"Unexpected cutting plate dimensions: {scale}.")
        transforms = UsdGeom.XformCache()
        plate_to_bucket = transforms.GetLocalToWorldTransform(blade) * (
            transforms.GetLocalToWorldTransform(bucket).GetInverse())
        plan = ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))
        # Preserve the entire underside, the front reach and the rear joint
        # with the bucket floor. The upper surface tapers to 2 cm at its tip.
        vertices = [plate_to_bucket.Transform(Gf.Vec3d(u, v, -.5)) for u, v in plan]
        vertices.extend(plate_to_bucket.Transform(Gf.Vec3d(u, v, .5 if u < 0 else -.25))
            for u, v in plan)
        for name in ("box_8", "box_9", "box_11", "box_12"):
            stage.GetPrimAtPath(bucket.GetPath().AppendChild(name)).SetActive(False)
        mesh = UsdGeom.Mesh.Define(stage, bucket.GetPath().AppendChild("thin_cutting_wedge"))
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in vertices])
        faces = ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
                 (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
        mesh.CreateFaceVertexCountsAttr([4] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        material = UsdShade.Material.Get(stage, "/wheel_loader/Materials/wear_steel")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        stage.GetRootLayer().Save()
        manifest = {"schema": "wheel_loader_thin_wedge_probe_v1",
            "baseline_digest": baseline.name, "variant_digest": target.name,
            "loader_usd_sha256": hash_file(path), "baseline_loader_usd_sha256": hash_file(baseline / LOADER_PATH),
            "tip_thickness_m": .02, "rear_thickness_m": .08, "removed_toe_rib_height_m": .06,
            "scope": "cutting plate and front rib only"}
        (staged / "thin_wedge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(target)
    return target.name


if __name__ == "__main__":
    print(build())
