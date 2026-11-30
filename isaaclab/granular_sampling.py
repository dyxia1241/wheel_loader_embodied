"""Training-only balanced sampling for startup and action transitions."""

import numpy as np


POOL_NAMES = ("initial_frame", "early_motion", "transitions", "uniform")


def training_pools(windows: list[dict], actions: np.ndarray) -> dict[str, np.ndarray]:
    pools = {name: [] for name in POOL_NAMES}
    offset = 0
    for window in windows:
        frames = window["frames"]
        if window["split"] == "train":
            local = np.asarray(actions[offset:offset + frames])
            if local.shape != (540, 4) or not np.isfinite(local).all():
                raise ValueError("Balanced sampling requires complete finite training episodes.")
            jumps = np.flatnonzero(np.abs(np.diff(local, axis=0)).max(axis=1) >= .08) + 1
            if not len(jumps):
                raise ValueError("The training episode has no action transitions to balance.")
            nearby = np.unique(np.concatenate([np.arange(max(0, tick - 6), min(frames, tick + 7)) for tick in jumps]))
            pools["initial_frame"].append(np.array([offset]))
            pools["early_motion"].append(offset + np.arange(60))
            pools["transitions"].append(offset + nearby)
            pools["uniform"].append(offset + np.arange(frames))
        offset += frames
    if offset != len(actions) or not pools["initial_frame"]:
        raise ValueError("Action rows differ from the declared episode windows.")
    return {name: np.concatenate(parts) for name, parts in pools.items()}


def sample_training_rows(rng, pools, size=2):
    categories = rng.choice(len(POOL_NAMES), size=size)
    indices = np.asarray([rng.choice(pools[POOL_NAMES[index]]) for index in categories])
    return indices, categories
