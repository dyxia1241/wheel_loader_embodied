"""Small physical yard for the whole-pile transfer task's layout review."""

from __future__ import annotations

from isaaclab.assets import RigidObjectCollectionCfg
from isaaclab.utils import configclass

from .granular_multicycle_layout import PARTICLE_SIDE_M, pickup_apron_top_z
from .wheel_loader_granular_multicycle_scene_cfg import (
    GranularMultiCycleSceneCfg,
    _particle_cfg,
)


# The existing V5 asset uses a 0.23 m contact shape inside its 0.25 m visual.
_CONTACT_SIDE_M = 0.23
_GRID_SPACING_M = PARTICLE_SIDE_M + 0.02


def _position(row: int, column: int, layer: int) -> tuple[float, float, float]:
    x = 6.66 + row * _GRID_SPACING_M
    y = column * _GRID_SPACING_M
    z = pickup_apron_top_z(x) + (layer + 0.5) * _CONTACT_SIDE_M + 0.025
    return x, y, z


PILE_POSITIONS = tuple(
    _position(row, column, 0) for row in range(4) for column in range(-2, 3)
) + tuple(
    _position(row, column, 1) for row in (1, 2) for column in (0, 1)
)


@configclass
class WholePileTransferSceneCfg(GranularMultiCycleSceneCfg):
    """V5 sloped loading bay and receiver with a smaller initial pile."""

    payload_cubes = RigidObjectCollectionCfg(
        rigid_objects={
            f"particle_{index:03d}": _particle_cfg(index, position)
            for index, position in enumerate(PILE_POSITIONS)
        }
    )


__all__ = ["PILE_POSITIONS", "WholePileTransferSceneCfg"]
