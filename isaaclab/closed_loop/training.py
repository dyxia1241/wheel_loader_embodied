"""Training preparation utilities that never execute an optimizer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import h5py

from .artifacts import sha256_file
from .config import canonical_json_sha256, validate_training_config


@dataclass(frozen=True)
class EpisodeInfo:
    name: str
    seed: int
    samples: int
    successful: bool


@dataclass(frozen=True)
class DatasetInventory:
    path: str
    sha256: str
    bytes: int
    schema: str
    task_id: str
    observation_dim: int
    action_dim: int
    episodes: tuple[EpisodeInfo, ...]

    @property
    def total_samples(self) -> int:
        return sum(episode.samples for episode in self.episodes)


def inspect_dataset(path: str | Path) -> DatasetInventory:
    """Read dataset metadata and episode sizes without loading trajectory arrays."""
    path = Path(path).resolve()
    with h5py.File(path, "r") as dataset:
        if int(dataset.attrs.get("format_version", -1)) != 1 or "data" not in dataset:
            raise ValueError("Expected Isaac Lab HDF5 format_version=1 with a data group.")
        data = dataset["data"]
        env_args = json.loads(data.attrs["env_args"])
        episodes = []
        seen_seeds = set()
        for name in sorted(data.keys()):
            episode = data[name]
            seed = int(episode.attrs["seed"])
            if seed in seen_seeds:
                raise ValueError(f"Duplicate episode seed {seed}.")
            seen_seeds.add(seed)
            samples = int(episode.attrs["num_samples"])
            if samples <= 0:
                raise ValueError(f"Episode {name} has no samples.")
            episodes.append(
                EpisodeInfo(
                    name=name,
                    seed=seed,
                    samples=samples,
                    successful=bool(episode.attrs.get("success", False)),
                )
            )
    if not episodes:
        raise ValueError("Dataset contains no episodes.")
    return DatasetInventory(
        path=str(path),
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
        schema=str(env_args["schema"]),
        task_id=str(env_args["env_name"]),
        observation_dim=int(env_args["observation_dim"]),
        action_dim=int(env_args["action_dim"]),
        episodes=tuple(episodes),
    )


def split_episodes(
    episodes: tuple[EpisodeInfo, ...],
    *,
    seed: int,
    validation_fraction: float,
    test_fraction: float,
) -> dict[str, list[EpisodeInfo]]:
    """Create deterministic whole-episode train/validation/test splits."""
    successful = [episode for episode in episodes if episode.successful]
    if len(successful) < 2:
        raise ValueError("Training preparation requires at least two successful episodes.")

    def ranking(episode: EpisodeInfo) -> str:
        key = f"{seed}:{episode.name}:{episode.seed}".encode("utf-8")
        return hashlib.sha256(key).hexdigest()

    ranked = sorted(successful, key=ranking)
    count = len(ranked)
    validation_count = max(1, round(count * validation_fraction)) if validation_fraction else 0
    test_count = max(1, round(count * test_fraction)) if test_fraction else 0
    while validation_count + test_count >= count:
        if test_count > 0:
            test_count -= 1
        elif validation_count > 0:
            validation_count -= 1
        else:
            break
    train_count = count - validation_count - test_count
    if train_count < 1:
        raise ValueError("Split configuration leaves no training episode.")
    return {
        "train": ranked[:train_count],
        "validation": ranked[train_count : train_count + validation_count],
        "test": ranked[train_count + validation_count :],
    }


def build_training_plan(
    config: dict[str, Any], dataset_path: str | Path
) -> dict[str, Any]:
    """Build a reproducible plan and explicitly leave execution disabled."""
    validate_training_config(config)
    inventory = inspect_dataset(dataset_path)
    if inventory.task_id != config["task_id"]:
        raise ValueError("Training task ID does not match the dataset.")
    if inventory.schema != config["dataset_schema"]:
        raise ValueError("Training dataset schema does not match the configuration.")
    limits = config["limits"]
    if len(inventory.episodes) > int(limits["max_episodes"]):
        raise ValueError("Dataset exceeds limits.max_episodes.")
    if inventory.total_samples > int(limits["max_samples"]):
        raise ValueError("Dataset exceeds limits.max_samples.")
    if inventory.bytes > int(limits["max_dataset_bytes"]):
        raise ValueError("Dataset exceeds limits.max_dataset_bytes.")

    split_config = config["split"]
    splits = split_episodes(
        inventory.episodes,
        seed=int(split_config["seed"]),
        validation_fraction=float(split_config["validation_fraction"]),
        test_fraction=float(split_config["test_fraction"]),
    )

    def summarize(items: list[EpisodeInfo]) -> dict[str, Any]:
        return {
            "episodes": [item.name for item in items],
            "seeds": [item.seed for item in items],
            "samples": sum(item.samples for item in items),
        }

    return {
        "schema": "wheel_loader_training_plan_v1",
        "status": "planned",
        "execution_enabled": False,
        "optimizer_steps_executed": 0,
        "config_sha256": canonical_json_sha256(config),
        "config": config,
        "dataset": {
            **{key: value for key, value in asdict(inventory).items() if key != "episodes"},
            "episode_count": len(inventory.episodes),
            "successful_episode_count": sum(item.successful for item in inventory.episodes),
            "total_samples": inventory.total_samples,
        },
        "splits": {name: summarize(items) for name, items in splits.items()},
    }
