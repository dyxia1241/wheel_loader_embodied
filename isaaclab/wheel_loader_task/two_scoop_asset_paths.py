"""Content-addressed asset paths for the frozen V6 two-scoop loader & granules."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GENERATED_ROOT = PROJECT_ROOT / "isaaclab" / "assets" / "generated" / "two_scoop_v6"
URDF_ROOT = PROJECT_ROOT / "isaaclab" / "assets" / "urdf"
MESH_ROOT = PROJECT_ROOT / "isaaclab" / "assets" / "meshes" / "two_scoop_v6"

TWO_SCOOP_LOADER_URDF = URDF_ROOT / "wheel_loader_two_scoop.urdf"
TWO_SCOOP_GRANULE_URDF = URDF_ROOT / "payload_granule_chamfered.urdf"
THIN_WEDGE_MESH_OBJ = MESH_ROOT / "thin_cutting_wedge.obj"
GRANULE_VISUAL_MESH_OBJ = MESH_ROOT / "chamfered_granule_visual.obj"
GRANULE_COLLISION_MESH_OBJ = MESH_ROOT / "chamfered_granule_collision.obj"

# Canonical V6 modeling parameters (frozen for the two-scoop task).
BUCKET_WIDTH_M = 2.80
WEDGE_TIP_THICKNESS_M = 0.018
WEDGE_REAR_THICKNESS_M = 0.080
WEDGE_REAR_SEAM_OVERLAP_M = 0.045
REMOVED_TOE_RIB_HEIGHT_M = 0.060
REMOVED_INNER_FLOOR_LIP_HEIGHT_M = 0.060

GRANULE_MASS_KG = 3.5
GRANULE_VISUAL_HALF_EXTENT_M = 0.125
GRANULE_VISUAL_CHAMFER_M = 0.034
GRANULE_COLLISION_HALF_EXTENT_M = 0.115
GRANULE_COLLISION_CHAMFER_M = 0.032

TWO_SCOOP_ASSET_SCHEMA = (
    "two-scoop-v6-usd-v2"
    "|thin-wedge-0.018m"
    "|no-toe-rib"
    "|no-inner-lip"
    "|chamfered-granule-0.23m-bevel-0.032m"
    "|industrial-pbr-visual-v2"
)


def modeling_spec() -> dict:
    return {
        "schema": TWO_SCOOP_ASSET_SCHEMA,
        "bucket": {
            "width_m": BUCKET_WIDTH_M,
            "cutting_edge_type": "thin_flat_bottom_wedge",
            "tip_thickness_m": WEDGE_TIP_THICKNESS_M,
            "rear_thickness_m": WEDGE_REAR_THICKNESS_M,
            "rear_seam_overlap_m": WEDGE_REAR_SEAM_OVERLAP_M,
            "toe_rib_present": False,
            "inner_floor_lip_present": False,
            "removed_toe_rib_height_m": REMOVED_TOE_RIB_HEIGHT_M,
            "removed_inner_floor_lip_height_m": REMOVED_INNER_FLOOR_LIP_HEIGHT_M,
        },
        "granule": {
            "geometry_type": "chamfered_cube_convex_hull",
            "mass_kg": GRANULE_MASS_KG,
            "visual_half_extent_m": GRANULE_VISUAL_HALF_EXTENT_M,
            "visual_chamfer_m": GRANULE_VISUAL_CHAMFER_M,
            "collision_half_extent_m": GRANULE_COLLISION_HALF_EXTENT_M,
            "collision_chamfer_m": GRANULE_COLLISION_CHAMFER_M,
            "flat_face_width_m": round(
                2.0 * (GRANULE_COLLISION_HALF_EXTENT_M - GRANULE_COLLISION_CHAMFER_M), 6
            ),
            "edge_bevel_angle_deg": 45.0,
        },
    }


def asset_digest() -> str:
    """Stable 16-char digest combining baseline V5 assets and V6 modeling spec."""
    from .granular_asset_paths import asset_digest as v5_digest

    digest = hashlib.sha256(TWO_SCOOP_ASSET_SCHEMA.encode("utf-8"))
    digest.update(v5_digest().encode("utf-8"))
    digest.update(
        json.dumps(modeling_spec(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return digest.hexdigest()[:16]


def asset_root() -> Path:
    override = os.environ.get("TWO_SCOOP_ASSET_DIGEST_OVERRIDE")
    if override is not None:
        if re.fullmatch(r"[0-9a-f]{16}", override) is None:
            raise ValueError(
                "TWO_SCOOP_ASSET_DIGEST_OVERRIDE must be a 16-character "
                "lowercase hexadecimal digest."
            )
        root = GENERATED_ROOT / override
        if not root.is_dir():
            raise FileNotFoundError(f"Missing pinned two-scoop V6 asset directory: {root}")
        return root
    return GENERATED_ROOT / asset_digest()


def two_scoop_loader_usd_path() -> Path:
    return (
        asset_root()
        / "loader"
        / "wheel_loader_two_scoop"
        / "wheel_loader_two_scoop.usda"
    )


def two_scoop_granule_usd_path() -> Path:
    return (
        asset_root()
        / "payload"
        / "payload_granule_chamfered"
        / "payload_granule_chamfered.usda"
    )


def two_scoop_manifest_path() -> Path:
    return asset_root() / "two_scoop_asset_manifest.json"


def require_two_scoop_loader_asset() -> Path:
    path = two_scoop_loader_usd_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Preconverted V6 two-scoop loader asset is missing: {path}\n"
            "Run isaaclab/scripts/build_two_scoop_assets.sh first."
        )
    return path


def require_two_scoop_granule_asset() -> Path:
    path = two_scoop_granule_usd_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Preconverted V6 chamfered granule asset is missing: {path}\n"
            "Run isaaclab/scripts/build_two_scoop_assets.sh first."
        )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "field",
        choices=("digest", "asset-root", "loader-usd", "granule-usd", "manifest"),
    )
    args = parser.parse_args()
    values = {
        "digest": asset_digest,
        "asset-root": asset_root,
        "loader-usd": two_scoop_loader_usd_path,
        "granule-usd": two_scoop_granule_usd_path,
        "manifest": two_scoop_manifest_path,
    }
    print(values[args.field]())


if __name__ == "__main__":
    main()
