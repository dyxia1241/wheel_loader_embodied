"""Deterministic paths for the preconverted mobile-scoop USD assets."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROBOT_URDF = PROJECT_ROOT / "isaaclab" / "assets" / "urdf" / "wheel_loader_mobile.urdf"
PAYLOAD_URDF = (
    PROJECT_ROOT / "isaaclab" / "assets" / "urdf" / "payload_cube_rounded_collision.urdf"
)
GENERATED_ROOT = PROJECT_ROOT / "isaaclab" / "assets" / "generated" / "mobile_scoop"
CONVERSION_SCHEMA = b"mobile-scoop-usd-v1|merge-fixed-joints|free-base|zero-drive-gains"


def asset_digest() -> str:
    """Return a short content hash for both URDFs and the conversion settings."""
    digest = hashlib.sha256(CONVERSION_SCHEMA)
    for source in (ROBOT_URDF, PAYLOAD_URDF):
        if not source.is_file():
            raise FileNotFoundError(
                f"Missing source asset: {source}. Run isaaclab/scripts/build_mobile_urdf.sh first."
            )
        digest.update(source.read_bytes())
    return digest.hexdigest()[:16]


def asset_root() -> Path:
    return GENERATED_ROOT / asset_digest()


def loader_usd_path() -> Path:
    return asset_root() / "loader" / "wheel_loader_mobile" / "wheel_loader_mobile.usda"


def payload_usd_path() -> Path:
    return (
        asset_root()
        / "payload"
        / "payload_cube_rounded_collision"
        / "payload_cube_rounded_collision.usda"
    )


def require_preconverted_assets() -> tuple[Path, Path]:
    """Resolve the canonical USDs or fail with the exact build command."""
    loader_usd = loader_usd_path()
    payload_usd = payload_usd_path()
    missing = [str(path) for path in (loader_usd, payload_usd) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Preconverted mobile-scoop assets are missing:\n- "
            + "\n- ".join(missing)
            + "\nRun isaaclab/scripts/build_mobile_assets.sh before launching the scene."
        )
    return loader_usd, payload_usd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "field",
        choices=("digest", "asset-root", "loader-usd", "payload-usd"),
    )
    args = parser.parse_args()
    values = {
        "digest": asset_digest,
        "asset-root": asset_root,
        "loader-usd": loader_usd_path,
        "payload-usd": payload_usd_path,
    }
    print(values[args.field]())


if __name__ == "__main__":
    main()
