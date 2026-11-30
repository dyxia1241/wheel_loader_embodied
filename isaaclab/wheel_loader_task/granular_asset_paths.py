"""Content-addressed paths for the isolated V5 loader and granule USDs."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRANULE_URDF = (
    PROJECT_ROOT
    / "isaaclab"
    / "assets"
    / "urdf"
    / "payload_granule_rounded_collision.urdf"
)
GRANULAR_LOADER_URDF = (
    PROJECT_ROOT / "isaaclab" / "assets" / "urdf" / "wheel_loader_granular.urdf"
)
GENERATED_ROOT = PROJECT_ROOT / "isaaclab" / "assets" / "generated" / "granular_v5"
CONVERSION_SCHEMA = b"granular-v5-usd-v21|isolated-loader|merge-fixed-joints|box-0.23|dump-1.30|collision-lips-0.06"


def asset_digest() -> str:
    digest = hashlib.sha256(CONVERSION_SCHEMA)
    for source in (GRANULAR_LOADER_URDF, GRANULE_URDF):
        if not source.is_file():
            raise FileNotFoundError(f"Missing V5 granular source asset: {source}")
        digest.update(source.read_bytes())
    return digest.hexdigest()[:16]


def asset_root() -> Path:
    override = os.environ.get("GRANULAR_ASSET_DIGEST_OVERRIDE")
    if override is not None:
        if re.fullmatch(r"[0-9a-f]{16}", override) is None:
            raise ValueError(
                "GRANULAR_ASSET_DIGEST_OVERRIDE must be a 16-character "
                "lowercase hexadecimal digest."
            )
        root = GENERATED_ROOT / override
        if not root.is_dir():
            raise FileNotFoundError(f"Missing pinned V5 asset directory: {root}")
        return root
    return GENERATED_ROOT / asset_digest()


def granule_usd_path() -> Path:
    return (
        asset_root()
        / "payload"
        / "payload_granule_rounded_collision"
        / "payload_granule_rounded_collision.usda"
    )


def loader_usd_path() -> Path:
    return (
        asset_root()
        / "loader"
        / "wheel_loader_granular"
        / "wheel_loader_granular.usda"
    )


def require_granule_asset() -> Path:
    path = granule_usd_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Preconverted V5 granular asset is missing: {path}\n"
            "Run isaaclab/scripts/build_granular_assets.sh first."
        )
    return path


def require_granular_loader_asset() -> Path:
    path = loader_usd_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Preconverted V5 loader asset is missing: {path}\n"
            "Run isaaclab/scripts/build_granular_assets.sh first."
        )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "field", choices=("digest", "asset-root", "granule-usd", "loader-usd")
    )
    args = parser.parse_args()
    values = {
        "digest": asset_digest,
        "asset-root": asset_root,
        "granule-usd": granule_usd_path,
        "loader-usd": loader_usd_path,
    }
    print(values[args.field]())


if __name__ == "__main__":
    main()
