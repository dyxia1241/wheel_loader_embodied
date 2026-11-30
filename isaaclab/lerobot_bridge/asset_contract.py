"""Content identity for the composed USD layers, not just an unchanged wrapper."""

import hashlib
from pathlib import Path, PurePosixPath
import re

from .contract import canonical_json_sha256


SCHEMA = "wheel_loader_composed_usd_asset_identity_v1"


def validate_asset_identity(identity: dict) -> str:
    if not isinstance(identity, dict) or identity.get("schema") != SCHEMA:
        raise ValueError("Invalid composed asset identity schema.")
    content = {key: value for key, value in identity.items() if key != "sha256"}
    if canonical_json_sha256(content) != identity.get("sha256"):
        raise ValueError("Composed asset identity hash is invalid.")
    layers, root = identity.get("layer_sha256"), identity.get("root_usd")
    if not isinstance(layers, dict) or not layers or root not in layers:
        raise ValueError("Composed asset identity must bind its root layer.")
    for name, digest in layers.items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or str(path) != name:
            raise ValueError("Asset layer paths must stay inside the asset package.")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Invalid asset layer digest.")
    return identity["sha256"]


def build_asset_identity(root_usd: Path, layer_hashes: dict[str, str]) -> dict:
    root_usd = Path(root_usd).resolve()
    layers = {}
    for filename, digest in layer_hashes.items():
        try:
            name = Path(filename).resolve().relative_to(root_usd.parent).as_posix()
        except ValueError as error:
            raise ValueError("Composed USD dependencies must be inside the asset package.") from error
        if name in layers:
            raise ValueError("Duplicated composed asset layer.")
        layers[name] = digest
    identity = {"schema": SCHEMA, "root_usd": root_usd.name, "layer_sha256": dict(sorted(layers.items()))}
    identity["sha256"] = canonical_json_sha256(identity)
    validate_asset_identity(identity)
    return identity


def fingerprint_composed_usd(root_usd: Path) -> dict:
    # Capture calls this in the Isaac environment; conversion can validate the
    # serialized identity on CPU without depending on pxr or opening a stage.
    from pxr import Usd

    root_usd = Path(root_usd).resolve()
    stage = Usd.Stage.Open(str(root_usd))
    if stage is None:
        raise ValueError("Cannot open the asset's composed USD stage.")
    hashes = {}
    for layer in stage.GetUsedLayers():
        if not layer.realPath:
            continue
        path = Path(layer.realPath)
        if not path.is_file():
            raise ValueError("A composed USD layer cannot be read locally.")
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return build_asset_identity(root_usd, hashes)
