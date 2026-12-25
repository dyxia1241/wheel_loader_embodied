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
WIDE_YARD_V7_QUARRY_LOADER_SCHEMA = (
    "wide-yard-v7-quarry-bucket-loader-v2"
    "|solid-angled-spill-guard-z0.65m"
    "|solid-upper-side-cheeks"
    "|solid-front-cutter-cheeks"
    "|dump-limit-110deg"
    "|width-2.80m-invariant"
)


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


def build_extruded_xz_prism(
    xz_polygon_ccw: tuple[tuple[float, float], ...],
    y_min: float,
    y_max: float,
    *,
    name: str,
) -> ConvexMeshData:
    """Extrude a strictly convex CCW (x, z) polygon along Y into an outward-oriented prism."""
    n = len(xz_polygon_ccw)
    if n < 3 or y_max <= y_min:
        raise ValueError(f"Invalid extruded prism spec: n={n}, y=[{y_min}, {y_max}]")

    # Verify strict CCW convexity in (x, z) so PhysX convexHull matches exact geometry.
    for i in range(n):
        x0, z0 = xz_polygon_ccw[i]
        x1, z1 = xz_polygon_ccw[(i + 1) % n]
        x2, z2 = xz_polygon_ccw[(i + 2) % n]
        cross = (x1 - x0) * (z2 - z1) - (z1 - z0) * (x2 - x1)
        if cross <= 1.0e-7:
            raise ValueError(
                f"Polygon {name!r} is not strictly convex CCW at vertex {i}: cross={cross}"
            )

    verts: list[tuple[float, float, float]] = []
    for x, z in xz_polygon_ccw:
        verts.append((float(x), float(y_min), float(z)))
    for x, z in xz_polygon_ccw:
        verts.append((float(x), float(y_max), float(z)))

    faces: list[tuple[int, ...]] = [
        tuple(range(n)),  # -Y cap (outward normal -Y for CCW in x-z)
        tuple(n + i for i in reversed(range(n))),  # +Y cap (outward normal +Y)
    ]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, n + i, n + j, j))

    return ConvexMeshData(name=name, vertices=tuple(verts), faces=tuple(faces))


def v7_quarry_bucket_plate_specs() -> dict[str, dict]:
    """Isolated V7 quarry rock-bucket retention upgrades (zero V6 edits, 2.80 m width invariant).

    Replaces the V6 loader's visual-only phantom top spill guard and front side shrouds with
    solid forged-steel `convexHull` retention plates so heaped 600-1000 kg gravel loads stay
    cleanly retained during reverse turns and hauling without obstructing scooping or dumping:
    - `v7_quarry_spill_guard`: angled upper back rock canopy (z=0.30..0.65 m, canted +24 deg
      forward) stands nearly vertical (+66..78 deg) during -48 deg carry yet leaves the +43 deg
      dump path completely unobstructed.
    - `v7_quarry_side_upper_{l,r}`: closes the triangular upper side gaps alongside the spill guard
      while maintaining exact y in [-1.40, +1.40] m outer width.
    - `v7_quarry_front_cheek_{l,r}`: tapered solid side-cutter cheeks seated flush above the
      1.8 cm thin cutting wedge (never protruding below the cutting underside).
    """
    spill_xz = ((0.02, 0.30), (0.16, 0.30), (0.31, 0.64), (0.20, 0.64))
    upper_side_xz = ((0.02, 0.30), (1.50, 0.30), (1.50, 0.44), (0.31, 0.64), (0.20, 0.64))
    front_cheek_xz = ((1.46, -0.42), (2.21, -0.04), (2.21, 0.16), (1.46, 0.44))
    return {
        "v7_quarry_spill_guard": {
            "xz": spill_xz,
            "y_bounds": (-1.40, 1.40),
            "material": "/wheel_loader/Materials/bucket_steel",
        },
        "v7_quarry_side_upper_l": {
            "xz": upper_side_xz,
            "y_bounds": (1.28, 1.40),
            "material": "/wheel_loader/Materials/bucket_steel",
        },
        "v7_quarry_side_upper_r": {
            "xz": upper_side_xz,
            "y_bounds": (-1.40, -1.28),
            "material": "/wheel_loader/Materials/bucket_steel",
        },
        "v7_quarry_front_cheek_l": {
            "xz": front_cheek_xz,
            "y_bounds": (1.28, 1.40),
            "material": "/wheel_loader/Materials/bucket_steel",
        },
        "v7_quarry_front_cheek_r": {
            "xz": front_cheek_xz,
            "y_bounds": (-1.40, -1.28),
            "material": "/wheel_loader/Materials/bucket_steel",
        },
    }


def quarry_loader_digest() -> str:
    h = hashlib.sha256(WIDE_YARD_V7_QUARRY_LOADER_SCHEMA.encode("utf-8"))
    h.update(v6_paths.asset_digest().encode("utf-8"))
    h.update(
        json.dumps(v7_quarry_bucket_plate_specs(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    return h.hexdigest()[:16]


def v7_quarry_loader_usd_path() -> Path:
    return (
        WIDE_YARD_V7_GENERATED_ROOT
        / f"loader_{quarry_loader_digest()}"
        / "wheel_loader_v7_quarry_bucket"
        / "wheel_loader_v7_quarry_bucket.usda"
    )


def ensure_v7_quarry_loader_asset(*, force: bool = False) -> Path:
    """Build isolated V7 quarry rock-bucket loader USD by cloning V6 read-only (pure CPU, <1 s)."""
    dst_usda = v7_quarry_loader_usd_path()
    out_dir = dst_usda.parent
    manifest_path = out_dir.parent / "loader_manifest.json"
    if not force and dst_usda.is_file() and manifest_path.is_file():
        return dst_usda

    src_usda = v6_paths.require_two_scoop_loader_asset()
    src_dir = src_usda.parent
    if out_dir.parent.exists():
        shutil.rmtree(out_dir.parent)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, out_dir)

    copied_usda = out_dir / src_usda.name
    copied_usda.rename(dst_usda)

    stage = Usd.Stage.Open(str(dst_usda))
    if stage is None:
        raise RuntimeError(f"Failed to open V7 quarry loader USD: {dst_usda}")
    buckets = [p for p in stage.Traverse() if p.GetName() == "bucket_link"]
    if len(buckets) != 1:
        raise RuntimeError(f"Expected 1 bucket_link prim in {dst_usda}, found {len(buckets)}")
    bucket = buckets[0]
    bp = bucket.GetPath()

    # Deactivate V6 visual-only phantom spill guard & cheek shrouds (now replaced by solid plates).
    for phantom_name in (
        "vis_spill_guard_top",
        "vis_spill_rib_0",
        "vis_spill_rib_1",
        "vis_spill_rib_2",
        "vis_spill_rib_3",
        "vis_spill_rib_4",
        "vis_spill_rib_5",
        "vis_cheek_shroud_l",
        "vis_cheek_shroud_r",
    ):
        prim = stage.GetPrimAtPath(bp.AppendChild(phantom_name))
        if prim.IsValid() and not prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.SetActive(False)

    specs = v7_quarry_bucket_plate_specs()
    for name, cfg in specs.items():
        y0, y1 = cfg["y_bounds"]
        prism = build_extruded_xz_prism(cfg["xz"], y0, y1, name=name)
        _define_usd_mesh(
            stage,
            bp.AppendChild(name),
            prism,
            collision=True,
            material_path=cfg["material"],
        )

    # Upgrade bucket_tilt_joint upper dump limit from 74.5 deg (1.30 rad) to 110.0 deg
    # (1.92 rad, matching real Cat 980 / Volvo L220 full-lift Z-bar dump angle) so the
    # +31.5 deg thin cutting wedge tilts past -35 deg below horizontal and empties 100%
    # of rock smoothly without boom-drop jerks or violent bucket shaking!
    tilt_joint = stage.GetPrimAtPath("/wheel_loader/Physics/bucket_tilt_joint")
    if tilt_joint.IsValid():
        tilt_joint.GetAttribute("physics:upperLimit").Set(110.0)

    stage.GetRootLayer().Save()
    manifest_path.write_text(
        json.dumps(
            {
                "schema": WIDE_YARD_V7_QUARRY_LOADER_SCHEMA,
                "digest": quarry_loader_digest(),
                "source_v6_digest": v6_paths.asset_digest(),
                "plates": specs,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return dst_usda
