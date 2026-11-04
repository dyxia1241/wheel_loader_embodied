"""Train-only normalization contracts for formal hopper datasets."""

from __future__ import annotations

from typing import Any

import numpy as np


HOPPER_TRAIN_NORMALIZATION_SCHEMA = "wheel_loader_hopper_train_normalization_v1"


def split_episode_indices(specs: list[dict[str, Any]]) -> dict[str, list[int]]:
    result = {"train": [], "validation": [], "test": []}
    for spec in specs:
        split = spec.get("split")
        if split not in result:
            raise ValueError(f"Unexpected formal split: {split}.")
        result[split].append(int(spec["episode_index"]))
    if not all(result.values()):
        raise ValueError("Formal normalization requires non-empty train/validation/test splits.")
    return result


def feature_statistics(values: np.ndarray, names: list[str]) -> dict[str, Any]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(names) or matrix.shape[0] < 1:
        raise ValueError("Normalization values do not match their feature names.")
    if not np.isfinite(matrix).all():
        raise ValueError("Normalization values contain non-finite values.")
    standard_deviation = matrix.std(axis=0)
    return {
        "count": int(matrix.shape[0]),
        "shape": [int(matrix.shape[1])],
        "names": list(names),
        "mean": matrix.mean(axis=0).tolist(),
        "std": standard_deviation.tolist(),
        "min": matrix.min(axis=0).tolist(),
        "max": matrix.max(axis=0).tolist(),
        "zero_std_indices": np.flatnonzero(standard_deviation == 0.0).tolist(),
    }


__all__ = [
    "HOPPER_TRAIN_NORMALIZATION_SCHEMA",
    "feature_statistics",
    "split_episode_indices",
]
