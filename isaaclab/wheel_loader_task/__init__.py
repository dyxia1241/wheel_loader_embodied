"""Gym registrations for the fixed and mobile wheel-loader scoop tasks."""

import gymnasium as gym


TASK_ID = "Isaac-WheelLoader-Fixed-Scoop-Direct-v0"
MOBILE_TASK_ID = "Isaac-WheelLoader-Mobile-Scoop-Direct-v0"
MOBILE_VISION_TASK_ID = "Isaac-WheelLoader-Mobile-Scoop-RGB-Direct-v0"
GRAVITY_FEED_TASK_ID = "Isaac-WheelLoader-Gravity-Feed-Scoop-Direct-v0"
GRAVITY_FEED_VISION_TASK_ID = "Isaac-WheelLoader-Gravity-Feed-Scoop-RGB-Direct-v0"
GRAVITY_FEED_DUMP_TASK_ID = "Isaac-WheelLoader-Gravity-Feed-Dump-Direct-v0"
HOPPER_TASK_ID = "Isaac-WheelLoader-Gravity-Feed-Hopper-Direct-v0"
HOPPER_VISION_TASK_ID = "Isaac-WheelLoader-Gravity-Feed-Hopper-RGB-Direct-v0"
GRANULAR_MULTICYCLE_TASK_ID = "Isaac-WheelLoader-Granular-MultiCycle-Direct-v0"
WHOLE_PILE_TRANSFER_TASK_ID = "Isaac-WheelLoader-WholePileTransfer-Direct-v0"
WHOLE_PILE_VISION_TASK_ID = "Isaac-WheelLoader-WholePileTransfer-RGB-Direct-v0"
TWO_SCOOP_TRANSFER_TASK_ID = "Isaac-WheelLoader-TwoScoopTransfer-Direct-v0"
TWO_SCOOP_VISION_TASK_ID = "Isaac-WheelLoader-TwoScoopTransfer-RGB-Direct-v0"
TWO_SCOOP_LOCAL_RL_TASK_ID = "Isaac-WheelLoader-TwoScoopLocalRL-Direct-v0"

gym.register(
    id=TWO_SCOOP_LOCAL_RL_TASK_ID,
    entry_point=f"{__name__}.two_scoop_local_rl_env:TwoScoopLocalRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.two_scoop_local_rl_env_cfg:TwoScoopLocalRLEnvCfg"},
)

gym.register(
    id=TWO_SCOOP_TRANSFER_TASK_ID,
    entry_point=f"{__name__}.two_scoop_transfer_env:TwoScoopTransferEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.two_scoop_transfer_env_cfg:TwoScoopTransferEnvCfg"},
)

gym.register(
    id=TWO_SCOOP_VISION_TASK_ID,
    entry_point=f"{__name__}.two_scoop_vision_env:TwoScoopVisionEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.two_scoop_vision_env:TwoScoopVisionEnvCfg"},
)

gym.register(
    id=WHOLE_PILE_VISION_TASK_ID,
    entry_point=f"{__name__}.whole_pile_vision_env:WholePileVisionEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.whole_pile_vision_env:WholePileVisionEnvCfg"},
)


gym.register(
    id=WHOLE_PILE_TRANSFER_TASK_ID,
    entry_point=f"{__name__}.whole_pile_transfer_env:WholePileTransferEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.whole_pile_transfer_env:WholePileTransferEnvCfg"},
)


gym.register(
    id=GRANULAR_MULTICYCLE_TASK_ID,
    entry_point=(
        f"{__name__}.wheel_loader_granular_multicycle_env:"
        "WheelLoaderGranularMultiCycleEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.wheel_loader_granular_multicycle_env_cfg:"
            "WheelLoaderGranularMultiCycleEnvCfg"
        ),
    },
)


gym.register(
    id=HOPPER_VISION_TASK_ID,
    entry_point=(
        f"{__name__}.wheel_loader_hopper_vision_env:"
        "WheelLoaderHopperVisionEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.wheel_loader_hopper_vision_env_cfg:"
            "WheelLoaderHopperVisionEnvCfg"
        ),
    },
)


gym.register(
    id=HOPPER_TASK_ID,
    entry_point=f"{__name__}.wheel_loader_hopper_env:WheelLoaderHopperEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.wheel_loader_hopper_env_cfg:WheelLoaderHopperEnvCfg"
        ),
    },
)

gym.register(
    id=GRAVITY_FEED_DUMP_TASK_ID,
    entry_point=(
        f"{__name__}.wheel_loader_gravity_feed_dump_env:"
        "WheelLoaderGravityFeedDumpEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.wheel_loader_gravity_feed_dump_env_cfg:"
            "WheelLoaderGravityFeedDumpEnvCfg"
        ),
    },
)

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
    id=GRAVITY_FEED_TASK_ID,
    entry_point=(
        f"{__name__}.wheel_loader_gravity_feed_env:WheelLoaderGravityFeedEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.wheel_loader_gravity_feed_env_cfg:"
            "WheelLoaderGravityFeedEnvCfg"
        ),
    },
)

gym.register(
    id=GRAVITY_FEED_VISION_TASK_ID,
    entry_point=(
        f"{__name__}.wheel_loader_gravity_feed_vision_env:"
        "WheelLoaderGravityFeedVisionEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.wheel_loader_gravity_feed_vision_env_cfg:"
            "WheelLoaderGravityFeedVisionEnvCfg"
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
    "TWO_SCOOP_TRANSFER_TASK_ID",
    "WHOLE_PILE_VISION_TASK_ID",
    "GRANULAR_MULTICYCLE_TASK_ID",
    "GRAVITY_FEED_DUMP_TASK_ID",
    "GRAVITY_FEED_TASK_ID",
    "GRAVITY_FEED_VISION_TASK_ID",
    "HOPPER_TASK_ID",
    "HOPPER_VISION_TASK_ID",
    "MOBILE_TASK_ID",
    "MOBILE_VISION_TASK_ID",
    "TASK_ID",
    "WheelLoaderScoopEnv",
    "WheelLoaderScoopEnvCfg",
]
