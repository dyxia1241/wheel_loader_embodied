"""Gym registration for the fixed-base wheel-loader scoop task."""

import gymnasium as gym


TASK_ID = "Isaac-WheelLoader-Fixed-Scoop-Direct-v0"


gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.wheel_loader_scoop_env:WheelLoaderScoopEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.wheel_loader_scoop_env_cfg:WheelLoaderScoopEnvCfg"
        ),
    },
)


from .wheel_loader_scoop_env import WheelLoaderScoopEnv  # noqa: E402, F401
from .wheel_loader_scoop_env_cfg import WheelLoaderScoopEnvCfg  # noqa: E402, F401

__all__ = ["TASK_ID", "WheelLoaderScoopEnv", "WheelLoaderScoopEnvCfg"]
