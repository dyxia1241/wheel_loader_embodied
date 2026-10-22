"""Pure validation helpers for LeRobot v3 episode-to-video indexing."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def validate_episode_video_index(
    records: Sequence[Mapping[str, Any]],
    sample_counts: Sequence[int],
    *,
    fps: int,
    video_key: str,
) -> dict[tuple[int, int], int]:
    """Validate v3 episode segments and return expected frames per video shard.

    LeRobot v3 may concatenate many episodes into one MP4. Segment timestamps
    are local to each video shard, while dataset indices remain global.
    """

    if fps <= 0:
        raise ValueError("Video frame rate must be positive.")
    if len(records) != len(sample_counts):
        raise ValueError("Episode metadata count does not match staged episodes.")

    expected_dataset_index = 0
    frames_by_file: dict[tuple[int, int], int] = {}
    prefix = f"videos/{video_key}"
    for episode_index, (record, raw_count) in enumerate(
        zip(records, sample_counts, strict=True)
    ):
        count = int(raw_count)
        if count <= 0:
            raise ValueError(f"Episode {episode_index} has no video frames.")
        if int(record["episode_index"]) != episode_index:
            raise ValueError(f"Episode metadata is out of order at {episode_index}.")
        if int(record["length"]) != count:
            raise ValueError(f"Episode {episode_index} length differs from staging.")
        if (
            int(record["dataset_from_index"]) != expected_dataset_index
            or int(record["dataset_to_index"]) != expected_dataset_index + count
        ):
            raise ValueError(
                f"Episode {episode_index} dataset indices are not contiguous."
            )

        chunk_index = int(record[f"{prefix}/chunk_index"])
        file_index = int(record[f"{prefix}/file_index"])
        if chunk_index < 0 or file_index < 0:
            raise ValueError(f"Episode {episode_index} has a negative video file index.")
        file_key = (chunk_index, file_index)
        prior_frames = frames_by_file.get(file_key, 0)
        start = float(record[f"{prefix}/from_timestamp"])
        stop = float(record[f"{prefix}/to_timestamp"])
        expected_start = prior_frames / fps
        expected_stop = (prior_frames + count) / fps
        if not math.isfinite(start) or not math.isfinite(stop):
            raise ValueError(f"Episode {episode_index} has non-finite video timestamps.")
        if not math.isclose(start, expected_start, rel_tol=0.0, abs_tol=1.0e-6):
            raise ValueError(
                f"Episode {episode_index} video start timestamp is inconsistent."
            )
        if not math.isclose(stop, expected_stop, rel_tol=0.0, abs_tol=1.0e-6):
            raise ValueError(
                f"Episode {episode_index} video stop timestamp is inconsistent."
            )

        frames_by_file[file_key] = prior_frames + count
        expected_dataset_index += count

    return frames_by_file
