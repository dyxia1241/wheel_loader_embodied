"""Prevent training resampling from accessing heldout windows."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from granular_sampling import sample_training_rows, training_pools


class SamplingTest(unittest.TestCase):
    def test_balanced_pools_and_samples_exclude_both_heldout_splits(self):
        windows = [{"frames": 540, "split": split} for split in ("train", "validation", "train", "test")]
        actions = np.zeros((2160, 4))
        actions[np.arange(2160) % 540 >= 100, 0] = 1
        pools = training_pools(windows, actions)
        self.assertEqual(pools["initial_frame"].tolist(), [0, 1080])
        allowed = np.concatenate([np.arange(540), np.arange(1080, 1620)])
        for values in pools.values():
            self.assertTrue(np.isin(values, allowed).all())
        indices, categories = sample_training_rows(np.random.default_rng(42), pools, 1000)
        self.assertTrue(np.isin(indices, allowed).all())
        self.assertEqual(set(categories), {0, 1, 2, 3})

    def test_missing_transition_is_rejected(self):
        with self.assertRaises(ValueError):
            training_pools([{"frames": 540, "split": "train"}], np.zeros((540, 4)))


if __name__ == "__main__":
    unittest.main()
