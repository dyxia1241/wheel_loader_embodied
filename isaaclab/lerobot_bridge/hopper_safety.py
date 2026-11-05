"""Pure NumPy safety shield for fixed-hopper ACT deployment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class HopperSafetyShieldConfig:
    soft_clearance_m: float = 1.50
    stop_clearance_m: float = 0.75
    physical_clearance_m: float = 0.30
    minimum_command: float = 0.05
    minimum_approach_alignment: float = 0.15
    minimum_approach_speed_mps: float = 0.05

    def validate(self) -> None:
        if not (
            self.soft_clearance_m > self.stop_clearance_m
            > self.physical_clearance_m
            >= 0.0
        ):
            raise ValueError("Hopper shield clearances must be strictly ordered.")
        if not 0.0 <= self.minimum_command <= 1.0:
            raise ValueError("Hopper shield minimum command must lie in [0, 1].")
        if not 0.0 <= self.minimum_approach_alignment <= 1.0:
            raise ValueError("Hopper shield approach alignment must lie in [0, 1].")
        if self.minimum_approach_speed_mps < 0.0:
            raise ValueError("Hopper shield approach speed must be non-negative.")

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class HopperSafetyShieldResult:
    action: np.ndarray
    active: bool
    modified: bool
    wheel_scale: float
    command_approach_alignment: float
    velocity_toward_hopper_mps: float
    reason: str

    def audit_record(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "modified": self.modified,
            "wheel_scale": self.wheel_scale,
            "command_approach_alignment": self.command_approach_alignment,
            "velocity_toward_hopper_mps": self.velocity_toward_hopper_mps,
            "reason": self.reason,
        }


def apply_hopper_safety_shield(
    action: np.ndarray,
    *,
    clearance_m: float,
    root_xy: np.ndarray,
    forward_xy: np.ndarray,
    linear_velocity_xy: np.ndarray,
    hopper_center_xy: np.ndarray,
    config: HopperSafetyShieldConfig,
) -> HopperSafetyShieldResult:
    """Scale only wheel velocity when the commanded motion approaches the hopper."""
    config.validate()
    command = np.asarray(action, dtype=np.float32)
    if command.shape != (4,) or not np.isfinite(command).all():
        raise ValueError("Hopper shield requires one finite 4-D action.")
    if not np.isfinite(clearance_m):
        raise ValueError("Hopper shield clearance must be finite.")
    vectors = tuple(
        np.asarray(value, dtype=np.float32)
        for value in (root_xy, forward_xy, linear_velocity_xy, hopper_center_xy)
    )
    if any(value.shape != (2,) or not np.isfinite(value).all() for value in vectors):
        raise ValueError("Hopper shield geometry inputs must be finite 2-D vectors.")
    root, forward, velocity, hopper = vectors
    to_hopper = hopper - root
    target_norm = float(np.linalg.norm(to_hopper))
    forward_norm = float(np.linalg.norm(forward))
    if target_norm < 1.0e-6 or forward_norm < 1.0e-6:
        raise ValueError("Hopper shield cannot normalize degenerate geometry.")
    target_direction = to_hopper / target_norm
    forward_direction = forward / forward_norm
    wheel = float(command[0])
    command_alignment = float(
        np.dot(np.sign(wheel) * forward_direction, target_direction)
    )
    velocity_toward = float(np.dot(velocity, target_direction))
    command_approaches = (
        abs(wheel) >= config.minimum_command
        and command_alignment >= config.minimum_approach_alignment
    )
    command_retreats = (
        abs(wheel) >= config.minimum_command
        and command_alignment <= -config.minimum_approach_alignment
    )
    motion_approaches = velocity_toward >= config.minimum_approach_speed_mps
    if clearance_m >= config.soft_clearance_m:
        return HopperSafetyShieldResult(
            command.copy(), False, False, 1.0, command_alignment, velocity_toward, "clear"
        )
    if command_retreats:
        return HopperSafetyShieldResult(
            command.copy(), False, False, 1.0, command_alignment, velocity_toward, "retreat"
        )
    if not command_approaches and not motion_approaches:
        return HopperSafetyShieldResult(
            command.copy(), False, False, 1.0, command_alignment, velocity_toward, "not_approaching"
        )

    scale = float(
        np.clip(
            (clearance_m - config.stop_clearance_m)
            / (config.soft_clearance_m - config.stop_clearance_m),
            0.0,
            1.0,
        )
    )
    safe_action = command.copy()
    safe_action[0] = np.float32(wheel * scale)
    modified = not np.isclose(safe_action[0], command[0], atol=1.0e-7)
    return HopperSafetyShieldResult(
        safe_action,
        True,
        modified,
        scale,
        command_alignment,
        velocity_toward,
        "soft_brake" if scale > 0.0 else "stop",
    )


__all__ = [
    "HopperSafetyShieldConfig",
    "HopperSafetyShieldResult",
    "apply_hopper_safety_shield",
]
