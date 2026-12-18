"""Pure-CPU content-addressed USD builder for V7 irregular fractured quarry gravel.

Generates three irregular angular fractured polyhedral rock variants (sandstone,
granite, basalt) sized ~13.8-17.0 cm with distinct aspect ratios and natural
quarry PBR tones without touching any frozen V6 asset.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from .chamfered_granule_mesh import ConvexMeshData
from . import two_scoop_asset_paths as v6_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WIDE_YARD_V7_GENERATED_ROOT = (
    PROJECT_ROOT / "isaaclab" / "assets" / "generated" / "wide_yard_v7"
)

WIDE_YARD_V7_ASSET_SCHEMA = "wide-yard-v7-fractured-gravel-v2|3-rock-variants|0.138-0.170m"


@dataclass(frozen=True)
class GravelVariantSpec:
    name: str
    visual_extents_m: tuple[float, float, float]
    collision_scale: float
    mass_kg: float
    diffuse_rgb: tuple[float, float, float]
    seed: int
    n_planes: int = 16
    roughness: float = 0.92

    @property
    def nominal_diameter_m(self) -> float:
        ex, ey, ez = self.visual_extents_m
        return round(self.collision_scale * ((ex * ey * ez) ** (1.0 / 3.0)), 4)

    @property
    def max_collision_diameter_m(self) -> float:
        return round(self.collision_scale * max(self.visual_extents_m), 4)


GRAVEL_VARIANTS: tuple[GravelVariantSpec, ...] = (
    GravelVariantSpec(
        name="gravel_sandstone_sm",
        visual_extents_m=(0.158, 0.138, 0.120),
        collision_scale=0.94,
        mass_kg=1.15,
        diffuse_rgb=(0.34, 0.29, 0.23),  # weathered warm quarry sandstone
        seed=101,
        n_planes=15,
    ),
    GravelVariantSpec(
        name="gravel_granite_md",
        visual_extents_m=(0.176, 0.154, 0.136),
        collision_scale=0.94,
        mass_kg=1.55,
        diffuse_rgb=(0.24, 0.23, 0.22),  # fractured grey granite
        seed=202,
        n_planes=17,
    ),
    GravelVariantSpec(
        name="gravel_basalt_lg",
        visual_extents_m=(0.194, 0.170, 0.148),
        collision_scale=0.94,
        mass_kg=2.05,
        diffuse_rgb=(0.14, 0.15, 0.16),  # dark crushed basalt
        seed=303,
        n_planes=16,
    ),
)


def build_fractured_rock_mesh(
    extents_m: tuple[float, float, float],
    *,
    seed: int,
    n_planes: int = 16,
    name: str = "fractured_rock",
) -> ConvexMeshData:
    """Build a watertight irregular angular convex rock polyhedron via half-space clipping.

    Uses exact plane-triple intersection on golden-spiral jittered fracture planes
    around an ellipsoidal support envelope, yielding ~20-30 vertices and crisp
    quarry rock facets with zero external geometry dependencies.
    """
    rng = np.random.default_rng(seed)
    hx, hy, hz = 0.5 * extents_m[0], 0.5 * extents_m[1], 0.5 * extents_m[2]

    planes: list[tuple[np.ndarray, float]] = [
        (np.array([1.0, 0.0, 0.0]), hx),
        (np.array([-1.0, 0.0, 0.0]), hx),
        (np.array([0.0, 1.0, 0.0]), hy),
        (np.array([0.0, -1.0, 0.0]), hy),
        (np.array([0.0, 0.0, 1.0]), hz),
        (np.array([0.0, 0.0, -1.0]), hz),
    ]

    golden = np.pi * (3.0 - np.sqrt(5.0))
    for k in range(n_planes):
        z = 1.0 - (2.0 * (k + 0.5) / n_planes)
        r = float(np.sqrt(max(0.0, 1.0 - z * z)))
        theta = golden * k + float(rng.uniform(-0.38, 0.38))
        n = np.array([r * np.cos(theta), r * np.sin(theta), z], dtype=np.float64)
        n += rng.normal(0.0, 0.14, size=3)
        n /= np.linalg.norm(n)
        support = float(np.sqrt((n[0] * hx) ** 2 + (n[1] * hy) ** 2 + (n[2] * hz) ** 2))
        d = support * float(rng.uniform(0.75, 0.93))
        planes.append((n, d))

    normals = np.stack([p[0] for p in planes], axis=0)
    ds = np.array([p[1] for p in planes], dtype=np.float64)
    num_p = len(planes)

    raw_verts: list[np.ndarray] = []
    for i in range(num_p):
        for j in range(i + 1, num_p):
            for k in range(j + 1, num_p):
                A = np.stack([normals[i], normals[j], normals[k]], axis=0)
                if abs(float(np.linalg.det(A))) < 1e-5:
                    continue
                x = np.linalg.solve(A, np.array([ds[i], ds[j], ds[k]], dtype=np.float64))
                if np.all(normals @ x <= ds + 1e-5):
                    raw_verts.append(x)

    verts: list[np.ndarray] = []
    for v in raw_verts:
        if all(float(np.linalg.norm(v - u)) > 3.0e-3 for u in verts):
            verts.append(v)

    verts_arr = np.stack(verts, axis=0)
    verts_arr -= verts_arr.mean(axis=0, keepdims=True)
    ds = np.max(normals @ verts_arr.T, axis=1)

    faces: list[tuple[int, ...]] = []
    for p_idx in range(num_p):
        n = normals[p_idx]
        d = ds[p_idx]
        on_face = [
            idx for idx in range(len(verts_arr))
            if abs(float(np.dot(n, verts_arr[idx]) - d)) < 4.0e-3
        ]
        if len(on_face) < 3:
            continue
        pts = verts_arr[on_face]
        center = pts.mean(axis=0)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        angles = np.arctan2((pts - center) @ v, (pts - center) @ u)
        order = [on_face[i] for i in np.argsort(angles)]
        # Verify CCW outward winding
        e1 = verts_arr[order[1]] - verts_arr[order[0]]
        e2 = verts_arr[order[2]] - verts_arr[order[0]]
        if float(np.dot(np.cross(e1, e2), n)) < 0.0:
            order.reverse()
        faces.append(tuple(order))

    vertices_out = tuple((float(p[0]), float(p[1]), float(p[2])) for p in verts_arr)
    return ConvexMeshData(name=name, vertices=vertices_out, faces=tuple(faces))


def gravel_spec_dict() -> dict:
    return {
        "schema": WIDE_YARD_V7_ASSET_SCHEMA,
        "variants": [
            {
                "name": v.name,
                "visual_extents_m": list(v.visual_extents_m),
                "collision_scale": v.collision_scale,
                "mass_kg": v.mass_kg,
                "diffuse_rgb": list(v.diffuse_rgb),
                "seed": v.seed,
                "n_planes": v.n_planes,
                "roughness": v.roughness,
            }
            for v in GRAVEL_VARIANTS
        ],
    }


def asset_digest() -> str:
    h = hashlib.sha256(WIDE_YARD_V7_ASSET_SCHEMA.encode("utf-8"))
    h.update(
        json.dumps(gravel_spec_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return h.hexdigest()[:16]


def asset_root() -> Path:
    return WIDE_YARD_V7_GENERATED_ROOT / asset_digest()


def gravel_usd_path(variant_name: str) -> Path:
    return asset_root() / variant_name / f"{variant_name}.usda"


def _define_usd_mesh(
    stage: Usd.Stage,
    prim_path: Sdf.Path,
    mesh_data: ConvexMeshData,
    *,
    collision: bool,
    purpose: str | None = None,
    material_path: str | None = None,
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([Gf.Vec3f(*pt) for pt in mesh_data.vertices])
    mesh.CreateFaceVertexCountsAttr([len(face) for face in mesh_data.faces])
    mesh.CreateFaceVertexIndicesAttr(
        [index for face in mesh_data.faces for index in face]
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    low, high = mesh_data.bounding_box()
    mesh.CreateExtentAttr([Gf.Vec3f(*low), Gf.Vec3f(*high)])
    if purpose is not None:
        mesh.CreatePurposeAttr(purpose)
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
            "convexHull"
        )
    if material_path is not None:
        material = UsdShade.Material.Get(stage, material_path)
        if material:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _build_single_variant(template_dir: Path, spec: GravelVariantSpec, out_dir: Path) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(template_dir, out_dir)

    src_usda = out_dir / "payload_granule_chamfered.usda"
    dst_usda = out_dir / f"{spec.name}.usda"
    if src_usda.is_file():
        src_usda.rename(dst_usda)

    # Patch material color & roughness in payloads/materials.usda.
    mat_usda = out_dir / "payloads" / "materials.usda"
    if mat_usda.is_file():
        mat_stage = Usd.Stage.Open(str(mat_usda))
        if mat_stage is not None:
            mat_prim = mat_stage.GetPrimAtPath("/Materials/dry_earth")
            if mat_prim.IsValid():
                r, g, b = spec.diffuse_rgb
                mat_prim.CreateAttribute("inputs:diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                    Gf.Vec3f(r, g, b)
                )
                mat_prim.CreateAttribute("inputs:roughness", Sdf.ValueTypeNames.Float).Set(
                    float(spec.roughness)
                )
                mat_prim.CreateAttribute("inputs:metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            mat_stage.GetRootLayer().Save()

    stage = Usd.Stage.Open(str(dst_usda))
    if stage is None:
        raise RuntimeError(f"Failed to open gravel USD stage: {dst_usda}")
    links = [p for p in stage.Traverse() if p.GetName() == "payload_granule"]
    if len(links) != 1:
        raise RuntimeError(f"Expected 1 payload_granule prim in {dst_usda}, got {len(links)}")
    link = links[0]

    # Deactivate inherited V6 meshes cleanly.
    for old_name in ("box", "box_1", "chamfered_visual", "chamfered_collision"):
        prim = stage.GetPrimAtPath(link.GetPath().AppendChild(old_name))
        if prim.IsValid():
            prim.SetActive(False)

    vis_mesh = build_fractured_rock_mesh(
        spec.visual_extents_m,
        seed=spec.seed,
        n_planes=spec.n_planes,
        name=f"{spec.name}_visual",
    )
    col_extents = tuple(e * spec.collision_scale for e in spec.visual_extents_m)
    col_mesh = build_fractured_rock_mesh(
        col_extents,
        seed=spec.seed,
        n_planes=spec.n_planes,
        name=f"{spec.name}_collision",
    )

    _define_usd_mesh(
        stage,
        link.GetPath().AppendChild("v7_visual"),
        vis_mesh,
        collision=False,
        material_path="/payload_granule_rounded_collision/Materials/dry_earth",
    )
    _define_usd_mesh(
        stage,
        link.GetPath().AppendChild("v7_collision"),
        col_mesh,
        collision=True,
        purpose="guide",
    )

    ixx, iyy, izz = col_mesh.diagonal_inertia(spec.mass_kg)
    mass_api = UsdPhysics.MassAPI.Apply(link)
    mass_api.CreateMassAttr(spec.mass_kg)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(ixx, iyy, izz))
    if link.HasAttribute("newton:inertia"):
        link.GetAttribute("newton:inertia").Set([ixx, iyy, izz, 0.0, 0.0, 0.0])

    stage.GetRootLayer().Save()
    return dst_usda


def ensure_v7_gravel_assets(*, force: bool = False) -> dict[str, Path]:
    """Ensure all 3 V7 fine gravel USD variants exist on disk (pure CPU, <1 s)."""
    root = asset_root()
    paths = {v.name: gravel_usd_path(v.name) for v in GRAVEL_VARIANTS}
    manifest = root / "manifest.json"
    if not force and manifest.is_file() and all(p.is_file() for p in paths.values()):
        return paths

    template_usd = v6_paths.require_two_scoop_granule_asset()
    template_dir = template_usd.parent
    root.mkdir(parents=True, exist_ok=True)
    for spec in GRAVEL_VARIANTS:
        _build_single_variant(template_dir, spec, root / spec.name)

    manifest.write_text(
        json.dumps(gravel_spec_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths
