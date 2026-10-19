"""Gym registrations for the fixed and mobile wheel-loader scoop tasks."""

import gymnasium as gym


TASK_ID = "Isaac-WheelLoader-Fixed-Scoop-Direct-v0"
MOBILE_TASK_ID = "Isaac-WheelLoader-Mobile-Scoop-Direct-v0"
MOBILE_VISION_TASK_ID = "Isaac-WheelLoader-Mobile-Scoop-RGB-Direct-v0"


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

gym.register(
    id=MOBILE_TASK_ID,
    entry_point=f"{__name__}.wheel_loader_mobile_scoop_env:WheelLoaderMobileScoopEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.wheel_loader_mobile_scoop_env_cfg:WheelLoaderMobileScoopEnvCfg"
        ),
    },
)

gym.register(
    id=MOBILE_VISION_TASK_ID,
    entry_point=(
        f"{__name__}.wheel_loader_mobile_scoop_vision_env:"
        "WheelLoaderMobileScoopVisionEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.wheel_loader_mobile_scoop_vision_env_cfg:"
            "WheelLoaderMobileScoopVisionEnvCfg"
        ),
    },
)


from .wheel_loader_scoop_env import WheelLoaderScoopEnv  # noqa: E402, F401
from .wheel_loader_scoop_env_cfg import WheelLoaderScoopEnvCfg  # noqa: E402, F401

__all__ = [
    "MOBILE_TASK_ID",
    "MOBILE_VISION_TASK_ID",
    "TASK_ID",
    "WheelLoaderScoopEnv",
    "WheelLoaderScoopEnvCfg",
]
