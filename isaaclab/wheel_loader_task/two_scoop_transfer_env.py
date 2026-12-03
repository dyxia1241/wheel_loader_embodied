"""Frozen two-scoop short-transfer environment for hierarchical control."""

from __future__ import annotations

import torch

from .two_scoop_transfer_contract import (
    PARTICLE_COUNT,
    TARGET_CYCLES,
    validate_frozen_two_scoop_cfg,
)
from .two_scoop_transfer_env_cfg import TwoScoopTransferEnvCfg
from .wheel_loader_granular_multicycle_env import WheelLoaderGranularMultiCycleEnv


class TwoScoopTransferEnv(WheelLoaderGranularMultiCycleEnv):
    """Canonical two-scoop transfer environment paired with FixedTransferPlanner."""

    cfg: TwoScoopTransferEnvCfg
    supported_particle_counts = (PARTICLE_COUNT,)
    supported_cycle_slots = (TARGET_CYCLES,)

    def __init__(self, cfg: TwoScoopTransferEnvCfg, **kwargs) -> None:
        validate_frozen_two_scoop_cfg(cfg)
        super().__init__(cfg, **kwargs)
        self._stable_delivery_steps = torch.zeros_like(
            self._delivered, dtype=torch.long
        )

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)
        if hasattr(self, "_stable_delivery_steps"):
            self._stable_delivery_steps[slice(None) if env_ids is None else env_ids] = 0
        # Clear stale per-step extras so a previous episode's safety flag never leaks
        # into tick 0 of a newly reset episode before the first _get_dones() runs.
        for key in ("task_metrics", "two_scoop", "whole_pile"):
            self.extras.pop(key, None)

    def _update_episode_success(self) -> None:
        self._stable_delivery_steps[:] = torch.where(
            self._delivered, self._stable_delivery_steps + 1, 0
        )
        super()._update_episode_success()

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated, truncated = super()._get_dones()
        stable_in_receiver = (
            self._stable_delivery_steps >= self._delivery_hold_steps_required
        )
        active_residual = (
            self._contained & (~self._delivered) & (~self._credited_delivery)
        )
        inset = float(getattr(self.cfg, "expert_payload_inset_m", 0.35))
        pos = self._cube_positions - self.scene.env_origins.unsqueeze(1)
        over_receiver = (
            self._contained
            & (~self._credited_delivery)
            & (pos[..., 0] >= self._hopper_interior_x_range[0] + inset)
            & (pos[..., 0] <= self._hopper_interior_x_range[1] - inset)
            & (pos[..., 1] >= self._hopper_interior_y_range[0] + inset)
            & (pos[..., 1] <= self._hopper_interior_y_range[1] - inset)
        )
        self.extras["two_scoop"] = {
            "stable_in_receiver": stable_in_receiver,
            "in_receiver": self._in_hopper.clone(),
            "in_bucket": self._contained.clone(),
            "active_residual": active_residual,
            "hopper_clearance_m": self._hopper_clearance.clone(),
            "payload_over_receiver_count": over_receiver.sum(dim=-1),
            "completed_cycles": self._cycle_count.clone(),
            "episode_succeeded": self._episode_succeeded.clone(),
            "frozen_contract_sha256": self.cfg.frozen_contract_sha256,
            "positions": pos,
        }
        return terminated, truncated


__all__ = [
    "TwoScoopTransferEnv",
    "validate_frozen_two_scoop_cfg",
]
