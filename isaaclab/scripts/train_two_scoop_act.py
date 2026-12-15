#!/usr/bin/env python3
"""Train one V6 two-scoop local-skill ACT arm in `env_act` (CUDA).

Supports paired comparison under identical splits, train-only normalization,
architecture, and optimizer budget:
  - rgb_and_robot_state
  - masked_rgb_and_robot_state
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from lerobot.policies.act.modeling_act import ACTPolicy
from two_scoop_act import (
    DEFAULT_POLICY_CONFIG,
    MODES,
    STAGE3B_ODOM_AUG_CONFIG,
    STAGE3B_VISION_AUG_CONFIG,
    STATE_LAYOUT_V2,
    TwoScoopLocalDataset,
    V2_STATE_NORM_CLIP,
    V2_STATE_STD_FLOOR,
    actor_inputs,
    apply_train_odom_augmentation,
    apply_train_vision_augmentation,
    build_parent_seed_splits,
    canonical_sha256,
    compute_train_only_normalization,
    denormalize_actions,
    make_policy_config,
    manifest_state_layout,
    normalize_actions,
    sha256_file,
    validate_manifest,
)


def _assert_no_isaac_gpu_overlap() -> None:
    lines = subprocess.check_output(["ps", "-eo", "comm=,args="], text=True).splitlines()
    for line in lines:
        parts = line.strip().split(maxsplit=1)
        if len(parts) < 2:
            continue
        comm, cmd = parts
        if comm.startswith("python") and any(
            tok in cmd
            for tok in (
                "collect_two_scoop_local_demos",
                "eval_two_scoop",
                "record_continuous_scoop_video",
                "env_isaaclab",
            )
        ):
            raise RuntimeError(f"Refusing to start CUDA ACT training while Isaac Lab is active: {cmd[:140]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-stride", type=int, default=15)
    parser.add_argument("--val-seeds", type=int, default=2)
    parser.add_argument("--test-seeds", type=int, default=2)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=30)
    parser.add_argument("--n-action-steps", type=int, default=10)
    parser.add_argument(
        "--temporal-ensemble-coeff",
        type=float,
        default=None,
        help="Optional ACT temporal ensembling decay coeff (e.g. 0.01); requires n_action_steps=1.",
    )
    parser.add_argument(
        "--state-std-floor",
        type=float,
        default=None,
        help="Minimum std floor for state normalization (defaults to 0.05 for v2, 1e-6 for v1).",
    )
    parser.add_argument(
        "--state-norm-clip",
        type=float,
        default=None,
        help="Optional symmetric clip bound for normalized state (defaults to 10.0 for v2, None for v1).",
    )
    parser.add_argument(
        "--action-clamp-train-bounds",
        action="store_true",
        help="Clamp decoded actions strictly to the training-split [min, max] support envelope.",
    )
    parser.add_argument(
        "--aug-vision",
        action="store_true",
        help="Enable Stage 3B train-only photometric + mild camera-mount affine RGB augmentation.",
    )
    parser.add_argument(
        "--aug-odom",
        action="store_true",
        help="Enable Stage 3B train-only entry-local odometry slip/drift augmentation (V2 state).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _assert_no_isaac_gpu_overlap()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ACT training in env_act.")

    dataset_dir = args.dataset_dir.resolve()
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest)
    state_layout = manifest_state_layout(manifest)

    state_std_floor = (
        float(args.state_std_floor)
        if args.state_std_floor is not None
        else (V2_STATE_STD_FLOOR if state_layout == STATE_LAYOUT_V2 else 1e-6)
    )
    state_norm_clip = (
        float(args.state_norm_clip)
        if args.state_norm_clip is not None
        else (V2_STATE_NORM_CLIP if state_layout == STATE_LAYOUT_V2 else None)
    )
    if args.temporal_ensemble_coeff is not None and int(args.n_action_steps) != 1:
        raise ValueError("temporal_ensemble_coeff requires --n-action-steps 1.")

    splits = build_parent_seed_splits(
        manifest,
        val_seed_count=args.val_seeds,
        test_seed_count=args.test_seeds,
        split_seed=args.split_seed,
    )
    stats = compute_train_only_normalization(
        dataset_dir,
        manifest,
        splits["episodes"]["train"],
        state_std_floor=state_std_floor,
        state_norm_clip=state_norm_clip,
        action_clamp_train_bounds=bool(args.action_clamp_train_bounds),
    )

    policy_cfg_dict = dict(DEFAULT_POLICY_CONFIG)
    policy_cfg_dict["chunk_size"] = int(args.chunk_size)
    policy_cfg_dict["n_action_steps"] = int(args.n_action_steps)
    policy_cfg_dict["temporal_ensemble_coeff"] = (
        float(args.temporal_ensemble_coeff) if args.temporal_ensemble_coeff is not None else None
    )

    plan_payload = {
        "schema": "wheel_loader_two_scoop_act_plan_v2" if state_layout == STATE_LAYOUT_V2 else "wheel_loader_two_scoop_act_plan_v1",
        "state_layout": state_layout,
        "state_std_floor": state_std_floor,
        "state_norm_clip": state_norm_clip,
        "manifest_sha256": sha256_file(manifest_path),
        "frozen_contract_sha256": manifest["frozen_contract_sha256"],
        "splits": splits,
        "policy": policy_cfg_dict,
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "lr_backbone": float(args.lr_backbone),
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "train_seed": int(args.train_seed),
    }
    if args.action_clamp_train_bounds:
        plan_payload["action_clamp_train_bounds"] = True
    if args.aug_vision:
        plan_payload["aug_vision"] = STAGE3B_VISION_AUG_CONFIG
    if args.aug_odom:
        if state_layout != STATE_LAYOUT_V2:
            raise ValueError("--aug-odom requires V2 state layout (proprio19_entry_odom4).")
        plan_payload["aug_odom"] = STAGE3B_ODOM_AUG_CONFIG
    plan_sha256 = canonical_sha256(plan_payload)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    torch.manual_seed(args.train_seed)
    torch.cuda.manual_seed_all(args.train_seed)
    np.random.seed(args.train_seed)
    rng = np.random.default_rng(args.train_seed)
    aug_cuda_gen = torch.Generator(device="cuda").manual_seed(int(args.train_seed) + 7919)

    train_ds = TwoScoopLocalDataset(
        dataset_dir, manifest, splits["episodes"]["train"], chunk_size=args.chunk_size
    )
    val_ds = TwoScoopLocalDataset(
        dataset_dir, manifest, splits["episodes"]["validation"], chunk_size=args.chunk_size
    )
    test_ds = TwoScoopLocalDataset(
        dataset_dir, manifest, splits["episodes"]["test"], chunk_size=args.chunk_size
    )

    train_ep_set = set(splits["episodes"]["train"])
    val_indices = np.arange(0, len(val_ds), max(1, int(args.val_stride)))
    test_indices = np.arange(0, len(test_ds), max(1, int(args.val_stride)))

    policy = ACTPolicy(make_policy_config(policy_cfg_dict, "cuda", load_backbone=True)).to("cuda")
    init_hash = hashlib.sha256()
    for name, param in policy.state_dict().items():
        init_hash.update(name.encode("utf-8"))
        init_hash.update(param.detach().cpu().numpy().tobytes())
    initial_weights_sha256 = init_hash.hexdigest()

    backbone_params = [p for n, p in policy.named_parameters() if "backbone" in n and p.requires_grad]
    other_params = [p for n, p in policy.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": backbone_params, "lr": args.lr_backbone},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.steps), eta_min=args.lr_backbone * 0.1
    )

    def make_batch(ds: TwoScoopLocalDataset, indices: np.ndarray, *, verify_train: bool = False):
        items = [ds.get_item(int(i)) for i in indices]
        if verify_train:
            for item in items:
                if item["episode_index"] not in train_ep_set:
                    raise ValueError("Leakage detected: non-training episode sampled during training.")
        states = np.stack([it["state"] for it in items], axis=0)
        rgbs = np.stack([it["rgb"] for it in items], axis=0)
        if verify_train and args.aug_odom:
            states = apply_train_odom_augmentation(states, rng, state_layout=state_layout)
        if verify_train and args.aug_vision:
            rgbs_input = apply_train_vision_augmentation(rgbs, device="cuda", generator=aug_cuda_gen)
        else:
            rgbs_input = rgbs
        actions = torch.as_tensor(
            np.stack([it["action"] for it in items], axis=0), device="cuda", dtype=torch.float32
        )
        is_pad = torch.as_tensor(
            np.stack([it["action_is_pad"] for it in items], axis=0), device="cuda", dtype=torch.bool
        )
        inputs = actor_inputs(states, rgbs_input, stats, args.mode, device="cuda")
        inputs["action"] = normalize_actions(actions, stats)
        inputs["action_is_pad"] = is_pad
        return inputs, actions

    def evaluate(ds: TwoScoopLocalDataset, indices: np.ndarray) -> dict[str, float]:
        policy.eval()
        errs = []
        per_dim_errs = []
        with torch.inference_mode():
            for start in range(0, len(indices), args.batch_size):
                batch_idx = indices[start : start + args.batch_size]
                inputs, target = make_batch(ds, batch_idx, verify_train=False)
                pred_norm = policy.predict_action_chunk(inputs)
                pred = denormalize_actions(pred_norm, stats)
                valid = ~inputs["action_is_pad"]
                diff = torch.abs(pred - target)
                errs.append(diff[valid].detach().cpu().numpy())
                per_dim_errs.append(diff[valid].detach().cpu().numpy().reshape(-1, 4))
        flat = np.concatenate(errs, axis=0)
        by_dim = np.concatenate(per_dim_errs, axis=0).mean(axis=0)
        return {
            "mae": float(flat.mean()),
            "wheel_mae": float(by_dim[0]),
            "steer_mae": float(by_dim[1]),
            "boom_mae": float(by_dim[2]),
            "bucket_mae": float(by_dim[3]),
        }

    best_val_mae = float("inf")
    best_step = 0
    started = time.perf_counter()
    updates = 0
    checkpoint_path = out_dir / "best.pt"

    print(
        f"[train] mode={args.mode} train_eps={len(train_ds.episodes)} ({len(train_ds)} frames) "
        f"val_eps={len(val_ds.episodes)} test_eps={len(test_ds.episodes)} "
        f"steps={args.steps} bs={args.batch_size} plan={plan_sha256[:12]}",
        flush=True,
    )

    try:
        with (out_dir / "metrics.jsonl").open("w") as stream:
            for step in range(1, args.steps + 1):
                batch_idx = rng.integers(0, len(train_ds), size=args.batch_size)
                inputs, _ = make_batch(train_ds, batch_idx, verify_train=True)
                policy.train()
                optimizer.zero_grad(set_to_none=True)
                loss, details = policy(inputs)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Non-finite ACT loss at step {step}.")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
                if not bool(torch.isfinite(grad_norm)):
                    raise RuntimeError(f"Non-finite ACT grad norm at step {step}.")
                optimizer.step()
                scheduler.step()
                updates += 1

                if step == 1 or step % 100 == 0 or step == args.steps:
                    entry = {
                        "step": step,
                        "loss": float(loss.detach()),
                        "l1_loss": float(details.get("l1_loss", math.nan)),
                        "kld_loss": float(details.get("kld_loss", math.nan)),
                        "grad_norm": float(grad_norm),
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "wall_s": round(time.perf_counter() - started, 2),
                    }
                    stream.write(json.dumps(entry) + "\n")
                    stream.flush()
                    if step == 1 or step % 500 == 0 or step == args.steps:
                        print(
                            f"[{args.mode}] step={step}/{args.steps} loss={entry['loss']:.4f} "
                            f"l1={entry['l1_loss']:.4f} wall={entry['wall_s']:.1f}s",
                            flush=True,
                        )

                if step % args.val_every == 0 or step == args.steps:
                    val_metrics = evaluate(val_ds, val_indices)
                    stream.write(json.dumps({"step": step, "validation": val_metrics}) + "\n")
                    stream.flush()
                    improved = val_metrics["mae"] < best_val_mae
                    if improved:
                        best_val_mae = val_metrics["mae"]
                        best_step = step
                        torch.save(
                            {
                                "state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                                "mode": args.mode,
                                "state_layout": state_layout,
                                "policy": policy_cfg_dict,
                                "normalization": stats,
                                "plan_sha256": plan_sha256,
                                "frozen_contract_sha256": manifest["frozen_contract_sha256"],
                                "step": step,
                                "validation_metrics": val_metrics,
                            },
                            checkpoint_path,
                        )
                    print(
                        f"[{args.mode}] step={step} val_mae={val_metrics['mae']:.4f} "
                        f"(w={val_metrics['wheel_mae']:.3f} s={val_metrics['steer_mae']:.3f} "
                        f"bm={val_metrics['boom_mae']:.3f} bk={val_metrics['bucket_mae']:.3f}) "
                        f"{'*BEST*' if improved else ''}",
                        flush=True,
                    )

        saved = torch.load(checkpoint_path, map_location="cuda", weights_only=True)
        policy.load_state_dict(saved["state_dict"], strict=True)
        test_metrics = evaluate(test_ds, test_indices)

        report = {
            "schema": "wheel_loader_two_scoop_act_training_report_v1",
            "passed": True,
            "mode": args.mode,
            "state_layout": state_layout,
            "dataset_dir": str(dataset_dir),
            "plan": plan_payload,
            "plan_sha256": plan_sha256,
            "train_frames": len(train_ds),
            "validation_frames": len(val_ds),
            "test_frames": len(test_ds),
            "optimizer_steps": updates,
            "best_checkpoint_step": best_step,
            "best_validation_metrics": saved["validation_metrics"],
            "offline_test_metrics": test_metrics,
            "test_used_for_checkpoint_selection": False,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "policy_parameters": int(sum(p.numel() for p in policy.parameters())),
            "initial_weights_sha256": initial_weights_sha256,
            "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "wall_seconds": round(time.perf_counter() - started, 2),
        }
        (out_dir / "training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            f"[done] mode={args.mode} best_step={best_step} val_mae={best_val_mae:.4f} "
            f"test_mae={test_metrics['mae']:.4f} wall={report['wall_seconds']:.1f}s",
            flush=True,
        )
    except Exception as exc:
        (out_dir / "training_report.json").write_text(
            json.dumps(
                {
                    "schema": "wheel_loader_two_scoop_act_training_report_v1",
                    "passed": False,
                    "mode": args.mode,
                    "error": str(exc),
                    "optimizer_steps": updates,
                    "traceback": traceback.format_exc(),
                },
                indent=2,
            )
            + "\n"
        )
        raise


if __name__ == "__main__":
    main()
