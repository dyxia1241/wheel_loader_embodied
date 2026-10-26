"""LeRobot v3 bridge for the resource-bounded wheel-loader task."""

from .contract import (
    ACTION_NAMES,
    DATASET_FPS,
    DEPLOYABLE_STATE_NAMES,
    LEROBOT_PIN,
    STAGING_SCHEMA,
    TASK_PROMPT,
    build_dataset_contract,
    extract_deployable_state,
    lerobot_features,
    validate_dataset_contract,
)
from .staging import load_staged_episode, sha256_file, sha256_tree
from .randomization import (
    PILOT_V1_PROFILE,
    PILOT_V1_RANGES,
    apply_episode_randomization,
    build_episode_randomization,
    pilot_profile_contract,
    validate_episode_randomization,
)
from .plan import PLAN_SCHEMA, load_episode_plan
from .video_index import validate_episode_video_index
from .hopper_contract import (
    HOPPER_ACTION_NAMES,
    HOPPER_ACTION_TARGET_RANGES,
    HOPPER_DATASET_FPS,
    HOPPER_DEPLOYABLE_STATE_NAMES,
    HOPPER_STAGING_SCHEMA,
    HOPPER_TASK_PROMPT,
    build_hopper_dataset_contract,
    extract_hopper_deployable_state,
    hopper_lerobot_features,
    validate_hopper_dataset_contract,
)
from .hopper_staging import load_hopper_staged_episode
from .hopper_randomization import (
    HOPPER_CANARY_V1_PROFILE,
    HOPPER_CANARY_V1_RANGES,
    apply_hopper_episode_randomization,
    build_hopper_episode_randomization,
    hopper_canary_profile_contract,
    validate_hopper_episode_randomization,
)
from .hopper_plan import (
    HOPPER_CANARY_EPISODES,
    HOPPER_CANARY_PLAN_SCHEMA,
    load_hopper_canary_plan,
)

__all__ = [
    "ACTION_NAMES",
    "DATASET_FPS",
    "DEPLOYABLE_STATE_NAMES",
    "LEROBOT_PIN",
    "PILOT_V1_PROFILE",
    "PILOT_V1_RANGES",
    "PLAN_SCHEMA",
    "STAGING_SCHEMA",
    "TASK_PROMPT",
    "apply_episode_randomization",
    "build_dataset_contract",
    "build_episode_randomization",
    "extract_deployable_state",
    "lerobot_features",
    "load_staged_episode",
    "load_episode_plan",
    "pilot_profile_contract",
    "sha256_file",
    "sha256_tree",
    "validate_dataset_contract",
    "validate_episode_randomization",
    "validate_episode_video_index",
    "HOPPER_ACTION_NAMES",
    "HOPPER_ACTION_TARGET_RANGES",
    "HOPPER_DATASET_FPS",
    "HOPPER_DEPLOYABLE_STATE_NAMES",
    "HOPPER_STAGING_SCHEMA",
    "HOPPER_TASK_PROMPT",
    "build_hopper_dataset_contract",
    "extract_hopper_deployable_state",
    "hopper_lerobot_features",
    "load_hopper_staged_episode",
    "validate_hopper_dataset_contract",
    "HOPPER_CANARY_EPISODES",
    "HOPPER_CANARY_PLAN_SCHEMA",
    "HOPPER_CANARY_V1_PROFILE",
    "HOPPER_CANARY_V1_RANGES",
    "apply_hopper_episode_randomization",
    "build_hopper_episode_randomization",
    "hopper_canary_profile_contract",
    "load_hopper_canary_plan",
    "validate_hopper_episode_randomization",
]
