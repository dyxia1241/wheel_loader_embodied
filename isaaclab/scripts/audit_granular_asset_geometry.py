#!/usr/bin/env python3
"""Check composed collision geometry against the declared research bucket width.

Runs on CPU without starting Isaac Sim. File names, source URDFs, visual meshes
and a content-directory label do not prove the dimensions of loaded colliders.
"""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

from pxr import Gf, Usd, UsdGeom, UsdPhysics


def audit(loader_usd: Path, expected_width_m: float, claimed_payload_half_width_m: float = 1.25):
    stage = Usd.Stage.Open(str(loader_usd.resolve()))
    if stage is None:
        raise ValueError(f"Cannot open loader USD: {loader_usd}")
    buckets = [prim for prim in stage.Traverse() if prim.GetName() == "bucket_link"]
    if len(buckets) != 1:
        raise ValueError("Expected one composed bucket_link.")
    bucket = buckets[0]
    transforms = UsdGeom.XformCache()
    bucket_inverse = transforms.GetLocalToWorldTransform(bucket).GetInverse()
    collisions = []
    for prim in Usd.PrimRange(bucket):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        transform = transforms.GetLocalToWorldTransform(prim) * bucket_inverse
        if prim.IsA(UsdGeom.Cube):
            half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
            corners = [transform.Transform(Gf.Vec3d(x * half, y * half, z * half))
                for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        elif prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            corners = [transform.Transform(Gf.Vec3d(*point))
                for point in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
        else:
            continue
        low = [min(point[axis] for point in corners) for axis in range(3)]
        high = [max(point[axis] for point in corners) for axis in range(3)]
        collisions.append({"path": str(prim.GetPath()), "minimum_xyz_m": low, "maximum_xyz_m": high,
            "extent_xyz_m": [hi - lo for lo, hi in zip(low, high)]})
    floors = [row for row in collisions if row["extent_xyz_m"][0] > 1.4
              and abs(row["minimum_xyz_m"][2] + .5) < .002
              and abs(row["maximum_xyz_m"][2] + .38) < .002]
    if len(floors) != 1:
        raise ValueError("Cannot identify the canonical flat bucket floor collider.")
    floor = floors[0]
    actual = floor["extent_xyz_m"][1]
    sources = {str(Path(layer.realPath).resolve()): hashlib.sha256(Path(layer.realPath).read_bytes()).hexdigest()
        for layer in stage.GetUsedLayers() if layer.realPath and Path(layer.realPath).is_file()}
    width_matches = abs(actual - expected_width_m) < .001
    claimed_band_supported = (floor["minimum_xyz_m"][1] <= -claimed_payload_half_width_m
                             and floor["maximum_xyz_m"][1] >= claimed_payload_half_width_m)
    return {"schema": "wheel_loader_composed_bucket_geometry_audit_v1",
        "passed": width_matches and claimed_band_supported,
        "loader_usd": str(loader_usd.resolve()), "composed_layer_sha256": sources,
        "expected_bucket_width_m": expected_width_m, "actual_floor_width_m": actual,
        "width_matches_declared_scene": width_matches,
        "claimed_payload_half_width_m": claimed_payload_half_width_m,
        "claimed_payload_band_inside_floor": claimed_band_supported,
        "floor_collision": floor, "bucket_collisions": collisions,
        "physics_started": False, "training_started": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loader-usd", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    layout = runpy.run_path(str(Path(__file__).resolve().parents[1] / "wheel_loader_task/granular_multicycle_layout.py"))
    result = audit(args.loader_usd, layout["RESEARCH_BUCKET_WIDTH_M"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("passed", "expected_bucket_width_m",
        "actual_floor_width_m", "claimed_payload_band_inside_floor")}))
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
