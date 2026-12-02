"""Frozen scene and environment configuration for the V6 two-scoop transfer task.

Single canonical scene:
- V6 thin-wedge bucket loader (1.8 cm tip, zero toe rib, zero inner floor lip)
- V6 chamfered-cube granules (0.23 m convex hull, 3.2 cm 45-deg edge bevels)
- Validated 4 / 14 / 24 deg flared-entry steeper transfer apron + compact hopper
- Strictly 2 trips, 300 s budget, no scene-variant feature flags.
"""

from __future__ import annotations

from copy import deepcopy

from isaaclab.utils import configclass

from .two_scoop_asset_paths import (
    require_two_scoop_granule_asset,
    require_two_scoop_loader_asset,
)
from .two_scoop_transfer_contract import (
    EPISODE_LENGTH_S,
    FROZEN_ASSET_PROFILE,
    FROZEN_SCENE_PROFILE,
    PARTICLE_COUNT,
    TARGET_CYCLES,
    frozen_contract_sha256,
)
from .wheel_loader_granular_multicycle_env_cfg import (
    WheelLoaderGranularFeasibility160EnvCfg,
)
from .wheel_loader_granular_multicycle_scene_cfg import (
    GRANULAR_WHEEL_LOADER_CFG,
    GranularMultiCycleSceneCfg,
    apply_transfer_apron,
)


def _bind_v6_assets(scene_cfg: GranularMultiCycleSceneCfg) -> dict:
    """Install the frozen 4/14/24 deg apron and bind V6 loader & chamfered granules."""
    loader_usd = require_two_scoop_loader_asset()
    granule_usd = require_two_scoop_granule_asset()

    loader_cfg = deepcopy(GRANULAR_WHEEL_LOADER_CFG)
    loader_cfg.spawn.usd_path = str(loader_usd)
    scene_cfg.loader = loader_cfg

    apron_meta = apply_transfer_apron(scene_cfg, steeper=True, funnel=False)
    for rigid_cfg in scene_cfg.payload_cubes.rigid_objects.values():
        rigid_cfg.spawn = deepcopy(rigid_cfg.spawn)
        rigid_cfg.spawn.usd_path = str(granule_usd)
    return {
        "scene_profile": FROZEN_SCENE_PROFILE,
        "asset_profile": FROZEN_ASSET_PROFILE,
        "loader_usd": str(loader_usd),
        "granule_usd": str(granule_usd),
        "apron": apron_meta,
    }


@configclass
class TwoScoopTransferSceneCfg(GranularMultiCycleSceneCfg):
    """Frozen 160-particle two-scoop scene using V6 modeling & 4/14/24 deg apron."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _bind_v6_assets(self)


@configclass
class TwoScoopTransferEnvCfg(WheelLoaderGranularFeasibility160EnvCfg):
    """Frozen two-scoop transfer task configuration (single canonical profile)."""

    scene: TwoScoopTransferSceneCfg = TwoScoopTransferSceneCfg(
        num_envs=1, env_spacing=24.0, replicate_physics=True, clone_in_fabric=True
    )
    episode_length_s = EPISODE_LENGTH_S
    particle_count = PARTICLE_COUNT
    target_cycles = TARGET_CYCLES

    # Frozen apron profile: 4 / 14 / 24 deg flared-entry steeper transfer apron.
    transfer_apron_v1 = True
    steeper_transfer_apron = True
    raised_pickup_apron = False
    gravity_funnel_apron = False

    # Frozen two-trip acceptance thresholds (Trip 1: 6/5/4, Trip 2: 4/2/2).
    cycle_minimum_success_cubes = (6, 4)
    cycle_minimum_delivered_cubes = (5, 2)
    cycle_maximum_residual_particles = (4, 2)
    maximum_out_of_bounds_particles = 0

    # Provenance & contract lock.
    frozen_scene_profile = FROZEN_SCENE_PROFILE
    frozen_asset_profile = FROZEN_ASSET_PROFILE
    frozen_contract_sha256 = frozen_contract_sha256()


__all__ = [
    "TwoScoopTransferEnvCfg",
    "TwoScoopTransferSceneCfg",
]
