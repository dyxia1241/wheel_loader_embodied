"""Deterministic convex mesh generators for two-scoop V6 bucket & granules.

Pure-Python geometry with zero simulator dependencies so both offline tests
and the CPU USD asset builder share identical vertices, faces and inertia.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path


@dataclass(frozen=True)
class ConvexMeshData:
    """Watertight, outward-oriented convex polyhedron."""

    name: str
    vertices: tuple[tuple[float, float, float], ...]
    faces: tuple[tuple[int, ...], ...]

    def triangles(self) -> tuple[tuple[int, int, int], ...]:
        result: list[tuple[int, int, int]] = []
        for face in self.faces:
            for index in range(1, len(face) - 1):
                result.append((face[0], face[index], face[index + 1]))
        return tuple(result)

    def volume_m3(self) -> float:
        total = 0.0
        for i0, i1, i2 in self.triangles():
            x0, y0, z0 = self.vertices[i0]
            x1, y1, z1 = self.vertices[i1]
            x2, y2, z2 = self.vertices[i2]
            cross_x = y1 * z2 - z1 * y2
            cross_y = z1 * x2 - x1 * z2
            cross_z = x1 * y2 - y1 * x2
            total += (x0 * cross_x + y0 * cross_y + z0 * cross_z) / 6.0
        return abs(total)

    def diagonal_inertia(self, mass_kg: float) -> tuple[float, float, float]:
        """Exact diagonal inertia about the origin for a uniform-density mesh."""
        if mass_kg <= 0.0:
            raise ValueError("Mass must be positive.")
        total_vol = 0.0
        sum_xx = 0.0
        sum_yy = 0.0
        sum_zz = 0.0
        for i0, i1, i2 in self.triangles():
            v0 = self.vertices[i0]
            v1 = self.vertices[i1]
            v2 = self.vertices[i2]
            det = (
                v0[0] * (v1[1] * v2[2] - v1[2] * v2[1])
                - v0[1] * (v1[0] * v2[2] - v1[2] * v2[0])
                + v0[2] * (v1[0] * v2[1] - v1[1] * v2[0])
            )
            tet_vol = det / 6.0
            total_vol += tet_vol
            # For a tetrahedron with one vertex at the origin:
            # \int x^2 dV = (V / 10) * (x0^2 + x1^2 + x2^2 + x0*x1 + x1*x2 + x2*x0)
            sum_xx += (tet_vol / 10.0) * (
                v0[0] ** 2 + v1[0] ** 2 + v2[0] ** 2
                + v0[0] * v1[0] + v1[0] * v2[0] + v2[0] * v0[0]
            )
            sum_yy += (tet_vol / 10.0) * (
                v0[1] ** 2 + v1[1] ** 2 + v2[1] ** 2
                + v0[1] * v1[1] + v1[1] * v2[1] + v2[1] * v0[1]
            )
            sum_zz += (tet_vol / 10.0) * (
                v0[2] ** 2 + v1[2] ** 2 + v2[2] ** 2
                + v0[2] * v1[2] + v1[2] * v2[2] + v2[2] * v0[2]
            )
        density = mass_kg / abs(total_vol)
        ixx = density * (sum_yy + sum_zz)
        iyy = density * (sum_xx + sum_zz)
        izz = density * (sum_xx + sum_yy)
        return (abs(ixx), abs(iyy), abs(izz))

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        low = tuple(min(v[axis] for v in self.vertices) for axis in range(3))
        high = tuple(max(v[axis] for v in self.vertices) for axis in range(3))
        return (low, high)  # type: ignore[return-value]

    def to_obj_text(self) -> str:
        lines = [f"# Deterministic convex mesh: {self.name}", f"o {self.name}"]
        for x, y, z in self.vertices:
            lines.append(f"v {x:.8f} {y:.8f} {z:.8f}")
        for face in self.faces:
            indices = " ".join(str(idx + 1) for idx in face)
            lines.append(f"f {indices}")
        return "\n".join(lines) + "\n"

    def write_obj(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_obj_text(), encoding="utf-8")
        return path


def _orient_face_outward(
    vertices: list[tuple[float, float, float]],
    indices: list[int],
    outward_normal: tuple[float, float, float],
) -> tuple[int, ...]:
    """Order coplanar face vertices counter-clockwise around outward_normal."""
    cx = sum(vertices[i][0] for i in indices) / len(indices)
    cy = sum(vertices[i][1] for i in indices) / len(indices)
    cz = sum(vertices[i][2] for i in indices) / len(indices)
    nx, ny, nz = outward_normal
    n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / n_len, ny / n_len, nz / n_len
    ref = (0.0, 0.0, 1.0) if abs(nz) < 0.9 else (1.0, 0.0, 0.0)
    # u = normalize(ref x n), v = n x u
    ux = ref[1] * nz - ref[2] * ny
    uy = ref[2] * nx - ref[0] * nz
    uz = ref[0] * ny - ref[1] * nx
    u_len = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / u_len, uy / u_len, uz / u_len
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux

    def angle(index: int) -> float:
        dx = vertices[index][0] - cx
        dy = vertices[index][1] - cy
        dz = vertices[index][2] - cz
        return math.atan2(dx * vx + dy * vy + dz * vz, dx * ux + dy * uy + dz * uz)

    return tuple(sorted(indices, key=angle))


def build_chamfered_cube_mesh(
    half_extent_m: float,
    chamfer_m: float,
    *,
    name: str = "chamfered_granule",
) -> ConvexMeshData:
    """Build a 24-vertex, 26-face chamfered cube (flat main faces + 45-deg bevels).

    Vertices are all signed permutations of (h, a, a) with a = h - chamfer:
    - 6 flat square main faces of width 2*a prevent perpetual sphere-like rolling.
    - 12 beveled 45-degree edge facets of height `chamfer_m` let a thin cutting
      edge wedge cleanly underneath resting granules instead of bulldozing a
      90-degree vertical wall.
    - 8 corner bevel triangles remove sharp 3-axis corner interlocking.
    """
    if half_extent_m <= 0.0:
        raise ValueError("half_extent_m must be positive.")
    if not (0.0 < chamfer_m < 0.5 * half_extent_m):
        raise ValueError(
            f"chamfer_m ({chamfer_m}) must satisfy 0 < chamfer_m < 0.5 * half_extent_m."
        )
    h = float(half_extent_m)
    a = float(half_extent_m - chamfer_m)

    vertices: list[tuple[float, float, float]] = []
    vertex_index: dict[tuple[float, float, float], int] = {}

    def add_vertex(pt: tuple[float, float, float]) -> int:
        if pt not in vertex_index:
            vertex_index[pt] = len(vertices)
            vertices.append(pt)
        return vertex_index[pt]

    for s0 in (-1.0, 1.0):
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                add_vertex((s0 * h, s1 * a, s2 * a))
                add_vertex((s1 * a, s0 * h, s2 * a))
                add_vertex((s1 * a, s2 * a, s0 * h))

    faces: list[tuple[int, ...]] = []
    tol = 1.0e-9

    # 6 flat main faces: axis_i == +/- h
    for axis in range(3):
        for sign in (-1.0, 1.0):
            normal = [0.0, 0.0, 0.0]
            normal[axis] = sign
            ids = [i for i, v in enumerate(vertices) if abs(v[axis] - sign * h) < tol]
            assert len(ids) == 4
            faces.append(_orient_face_outward(vertices, ids, tuple(normal)))  # type: ignore[arg-type]

    # 12 edge bevel faces: s_i * v[i] + s_j * v[j] == h + a
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for si in (-1.0, 1.0):
            for sj in (-1.0, 1.0):
                normal = [0.0, 0.0, 0.0]
                normal[i] = si
                normal[j] = sj
                ids = [
                    idx
                    for idx, v in enumerate(vertices)
                    if abs(si * v[i] + sj * v[j] - (h + a)) < tol
                ]
                assert len(ids) == 4
                faces.append(_orient_face_outward(vertices, ids, tuple(normal)))  # type: ignore[arg-type]

    # 8 corner bevel triangles: s0 * x + s1 * y + s2 * z == h + 2*a
    for s0 in (-1.0, 1.0):
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                ids = [
                    idx
                    for idx, v in enumerate(vertices)
                    if abs(s0 * v[0] + s1 * v[1] + s2 * v[2] - (h + 2.0 * a)) < tol
                ]
                assert len(ids) == 3
                faces.append(_orient_face_outward(vertices, ids, (s0, s1, s2)))

    return ConvexMeshData(name=name, vertices=tuple(vertices), faces=tuple(faces))


def build_thin_cutting_wedge_mesh(
    *,
    width_m: float = 2.80,
    plate_center_x_m: float = 1.86,
    plate_center_z_m: float = -0.23,
    plate_length_m: float = 0.80,
    plate_pitch_rad: float = -0.55,
    rear_thickness_m: float = 0.08,
    tip_thickness_m: float = 0.018,
    rear_seam_overlap_m: float = 0.045,
    name: str = "thin_cutting_wedge",
) -> ConvexMeshData:
    """Build a tapered flat-bottom cutting wedge in bucket_link coordinates.

    Design invariants:
    - Exact bottom cutting lip coordinates match the canonical V5 underside
      so existing lip-clearance and pitch kinematics stay calibrated.
    - Front tip tapers linearly from `rear_thickness_m` down to `tip_thickness_m`
      (1.8 cm default) with zero vertical toe rib.
    - Rear bottom extends slightly into the bucket floor seam (`rear_seam_overlap_m`)
      so granules transition seamlessly onto the flat bucket floor with no step.
    """
    if width_m <= 0.0 or plate_length_m <= 0.0:
        raise ValueError("Cutting wedge width and length must be positive.")
    if not (0.005 <= tip_thickness_m <= rear_thickness_m):
        raise ValueError("tip_thickness_m must lie in [0.005, rear_thickness_m].")
    if rear_seam_overlap_m < 0.0:
        raise ValueError("rear_seam_overlap_m must be non-negative.")

    # Plate frame -> bucket_link frame (rotation about +Y by plate_pitch_rad).
    # Standard right-handed Ry(theta): x' = x*cos + z*sin, z' = -x*sin + z*cos.
    cos_p = math.cos(plate_pitch_rad)
    sin_p = math.sin(plate_pitch_rad)

    def to_bucket(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        bx = plate_center_x_m + lx * cos_p + lz * sin_p
        bz = plate_center_z_m - lx * sin_p + lz * cos_p
        return (bx, ly, bz)

    half_l = 0.5 * plate_length_m
    half_w = 0.5 * width_m
    z_bottom = -0.5 * rear_thickness_m
    z_rear_top = 0.5 * rear_thickness_m
    z_tip_top = z_bottom + tip_thickness_m
    x_rear = -half_l - rear_seam_overlap_m
    x_tip = half_l

    # 8 vertices: bottom quad (0..3), top quad (4..7)
    vertices = (
        to_bucket(x_rear, -half_w, z_bottom),  # 0: rear-right bottom
        to_bucket(x_tip, -half_w, z_bottom),   # 1: tip-right bottom
        to_bucket(x_tip, half_w, z_bottom),    # 2: tip-left bottom
        to_bucket(x_rear, half_w, z_bottom),   # 3: rear-left bottom
        to_bucket(x_rear, -half_w, z_rear_top),  # 4: rear-right top
        to_bucket(x_tip, -half_w, z_tip_top),    # 5: tip-right top
        to_bucket(x_tip, half_w, z_tip_top),     # 6: tip-left top
        to_bucket(x_rear, half_w, z_rear_top),   # 7: rear-left top
    )
    # Outward-facing quads (verified by signed volume > 0).
    faces = (
        (3, 2, 1, 0),  # underside
        (4, 5, 6, 7),  # tapered upper ramp
        (0, 1, 5, 4),  # right side (-Y)
        (1, 2, 6, 5),  # thin front tip (+X)
        (2, 3, 7, 6),  # left side (+Y)
        (3, 0, 4, 7),  # rear joint (-X)
    )
    return ConvexMeshData(name=name, vertices=vertices, faces=faces)


__all__ = [
    "ConvexMeshData",
    "build_chamfered_cube_mesh",
    "build_thin_cutting_wedge_mesh",
]
