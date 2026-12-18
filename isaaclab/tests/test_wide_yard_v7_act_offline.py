"""Offline unit tests for V7 Wide-Yard Pure-Vision ACT contract, anti-leakage splits, and normalization.

Runs on pure CPU in `env_act` (no Isaac Sim required).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from wide_yard_v7_act import (
    ACTION_DIM,
    DEFAULT_V7_ACT_POLICY_CONFIG,
    HELD_OUT_SEED_MIN,
    IMAGE_HEIGHT,
    IMAGE_KEY,
    IMAGE_WIDTH,
    PILE_MODES,
    STATE_DIM,
    V7_DEMO_SCHEMA,
    WideYardV7Dataset,
    actor_inputs,
    apply_v7_train_odom_augmentation,
    apply_v7_train_vision_augmentation,
    assert_not_held_out_seed,
    build_v7_pile_seed_splits,
    build_v7_vision_contract,
    compute_v7_train_only_normalization,
    denormalize_actions,
    encode_rgb_jpeg,
    make_v7_policy_config,
    normalize_actions,
    validate_v7_manifest,
)


def _make_fake_dataset(root: Path, seeds: list[int], frames_per_ep: int = 12) -> dict:
    ep_dir = root / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    contract = build_v7_vision_contract()
    rng = np.random.default_rng(123)
    episodes = []
    for seed in seeds:
        for mode in PILE_MODES:
            idx = len(episodes)
            st = rng.normal(0.0, 0.3, size=(frames_per_ep, STATE_DIM)).astype(np.float32)
            # Tag seed into state channel 0 so we can test train-only normalization!
            st[:, 0] = float(seed)
            ac = rng.uniform(-0.8, 0.8, size=(frames_per_ep, ACTION_DIM)).astype(np.float32)
            jpegs = [
                encode_rgb_jpeg(
                    rng.integers(0, 255, size=(IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
                )
                for _ in range(frames_per_ep)
            ]
            rel = f"episodes/ep_{idx:04d}.npz"
            np.savez_compressed(root / rel, state=st, action=ac, rgb_jpeg=np.array(jpegs, dtype=object))
            episodes.append(
                {
                    "episode_index": idx,
                    "file": rel,
                    "pile_bank_seed": seed,
                    "pile_mode": mode,
                    "frames": frames_per_ep,
                    "succeeded": True,
                    "wall_safe": True,
                }
            )
    manifest = {
        "schema": V7_DEMO_SCHEMA,
        "vision_contract_sha256": contract["sha256"],
        "privileged_features": False,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "episodes": episodes,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_zero_privileged_contract_and_odom_tracker() -> None:
    contract = build_v7_vision_contract()
    assert contract["privileged_features"] is False
    assert contract["state_dim"] == 18
    assert contract["action_dim"] == 4
    assert contract["rgb_shape_nhwc"] == [240, 320, 3]
    assert len(contract["state_names"]) == 18
    for forbidden in ("heightmap", "density", "contained_mass", "prev_action", "rock"):
        assert all(forbidden not in name for name in contract["state_names"])

    # Verify entry-local odom invariance to global XY translation & rotation.
    import importlib.util

    p = ISAACLAB_DIR / "wheel_loader_task" / "wide_yard_v7_vision_contract.py"
    spec = importlib.util.spec_from_file_location("_c", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    t1 = mod.V7EntryLocalOdomTracker()
    t1.reset((0.0, 0.0), 0.0)
    s1 = t1.build_state_18(
        root_xy=(2.0, 1.0), root_yaw_rad=0.25, lin_vel_b_xy=(1.0, 0.0), ang_vel_bz=0.1,
        steer_pos=0.1, boom_pos=0.0, bucket_pos=0.2, steer_vel=0.0, boom_vel=0.0, bucket_vel=0.0,
        wheel_vel_mean=2.0, wheel_vel_diff=0.2, elapsed_s=3.0,
    )
    # Shift global frame by (+100, -50) and rotate by +pi/2 -> local odom must be identical!
    t2 = mod.V7EntryLocalOdomTracker()
    t2.reset((100.0, -50.0), math.pi / 2.0)
    s2 = t2.build_state_18(
        root_xy=(100.0 - 1.0, -50.0 + 2.0), root_yaw_rad=math.pi / 2.0 + 0.25,
        lin_vel_b_xy=(1.0, 0.0), ang_vel_bz=0.1,
        steer_pos=0.1, boom_pos=0.0, bucket_pos=0.2, steer_vel=0.0, boom_vel=0.0, bucket_vel=0.0,
        wheel_vel_mean=2.0, wheel_vel_diff=0.2, elapsed_s=3.0,
    )
    assert np.allclose(s1, s2, atol=1e-5)


def test_anti_leakage_rejects_held_out_seeds() -> None:
    for bad_seed in (HELD_OUT_SEED_MIN, 10000, 15000, 19999):
        raised = False
        try:
            assert_not_held_out_seed(bad_seed)
        except ValueError:
            raised = True
        assert raised, f"Seed {bad_seed} should have been rejected"

    with tempfile.TemporaryDirectory() as tmp:
        bad_manifest = _make_fake_dataset(Path(tmp), [2001, 2002, 10000, 2004])
        raised = False
        try:
            validate_v7_manifest(bad_manifest)
        except ValueError:
            raised = True
        assert raised, "Manifest containing held-out seed 10000 must fail validation"


def test_pile_seed_splits_train_only_norm_and_chunk_padding() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = _make_fake_dataset(root, [2001, 2002, 2003, 2004, 2005, 2006], frames_per_ep=10)
        splits = build_v7_pile_seed_splits(manifest, val_pile_seeds=1, test_pile_seeds=1, split_seed=2026)

        tr = set(splits["pile_bank_seeds"]["train"])
        va = set(splits["pile_bank_seeds"]["validation"])
        te = set(splits["pile_bank_seeds"]["test"])
        assert len(tr) == 4 and len(va) == 1 and len(te) == 1
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        # Every split covers all 6 pile modes!
        for sp in ("train", "validation", "test"):
            for m in PILE_MODES:
                assert splits["mode_counts"][sp][m] >= 1

        # Normalization mean of channel 0 must equal mean of train seeds ONLY!
        stats = compute_v7_train_only_normalization(root, manifest, splits["episodes"]["train"])
        expected_mean0 = float(np.mean(list(tr)))
        assert abs(stats["observation.state"]["mean"][0] - expected_mean0) < 1e-4

        # Non-crossing action chunks & tail padding check.
        ds = WideYardV7Dataset(root, manifest, splits["episodes"]["train"], chunk_size=15)
        tail_item = ds.get_item(8)  # frame 8 of a 10-frame episode -> 2 valid, 13 padded
        assert tail_item["action"].shape == (15, ACTION_DIM)
        assert tail_item["action_is_pad"].tolist() == [False, False] + [True] * 13
        assert np.allclose(tail_item["action"][2:], tail_item["action"][1])


def test_masked_rgb_and_policy_configs_act_vs_bc() -> None:
    from lerobot.policies.act.modeling_act import ACTPolicy

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = _make_fake_dataset(root, [2001, 2002, 2003, 2004], frames_per_ep=8)
        splits = build_v7_pile_seed_splits(manifest, val_pile_seeds=1, test_pile_seeds=1)
        stats = compute_v7_train_only_normalization(root, manifest, splits["episodes"]["train"])

        st = np.zeros((STATE_DIM,), dtype=np.float32)
        rgb = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 180, dtype=np.uint8)
        in_vis = actor_inputs(st, rgb, stats, "rgb_and_robot_state", device="cpu")
        in_blk = actor_inputs(st, rgb, stats, "masked_rgb_and_robot_state", device="cpu")
        assert float(in_vis[IMAGE_KEY].abs().max()) > 0.1
        assert float(in_blk[IMAGE_KEY].abs().max()) == 0.0
        assert torch.allclose(in_vis["observation.state"], in_blk["observation.state"])

        # Photometric aug + odom aug preserve shapes & valid bounds.
        aug_rgb = apply_v7_train_vision_augmentation(rgb[None], device="cpu")
        assert aug_rgb.shape == (1, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
        assert float(aug_rgb.min()) >= 0.0 and float(aug_rgb.max()) <= 1.0
        aug_st = apply_v7_train_odom_augmentation(st[None], np.random.default_rng(7))
        assert aug_st.shape == (1, STATE_DIM) and np.isfinite(aug_st).all()

        # Both ACT (chunk=15, use_vae=True) and Single-Step BC (chunk=1, use_vae=False) forward cleanly!
        for cfg_override in (
            {"chunk_size": 15, "n_action_steps": 5, "use_vae": True},
            {"chunk_size": 1, "n_action_steps": 1, "use_vae": False},
        ):
            pcfg = dict(DEFAULT_V7_ACT_POLICY_CONFIG)
            pcfg.update(cfg_override)
            policy = ACTPolicy(make_v7_policy_config(pcfg, "cpu", load_backbone=False)).eval()
            policy.reset()
            with torch.inference_mode():
                out_norm = policy.select_action(in_vis)
                out = denormalize_actions(out_norm, stats)
            assert out.shape == (1, ACTION_DIM)
            assert float(out.min()) >= -1.0 and float(out.max()) <= 1.0
            norm_rt = normalize_actions(out, stats)
            assert norm_rt.shape == (1, ACTION_DIM)


def main() -> None:
    tests = [
        test_zero_privileged_contract_and_odom_tracker,
        test_anti_leakage_rejects_held_out_seeds,
        test_pile_seed_splits_train_only_norm_and_chunk_padding,
        test_masked_rgb_and_policy_configs_act_vs_bc,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} V7 W3 ACT OFFLINE TESTS PASSED")


if __name__ == "__main__":
    main()
