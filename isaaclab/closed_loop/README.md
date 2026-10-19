# Data, training, deployment, and evaluation loop

This directory contains the model-independent contracts for the state-only loop. Cameras and
parallel environments remain disabled, and none of the offline planning commands imports Isaac Sim.

## Pre-scaling golden quality gate

Run the resource-bounded two-seed smoke from the repository root:

```bash
./isaaclab/run_golden_quality_gate.sh
```

It does not train a model. It validates the scripted expert on explicit seeds, collects only those
validated successful episodes, performs strict offline schema/synchronization checks, and replays
every action sequence against the same task contract. The dataset is bound to the robot USD and all
behavior-affecting task settings by SHA-256.

The default two-seed run verifies pipeline mechanics and reports `formal_gate_passed=false`. The
formal gate is an explicit later action:

```bash
GOLDEN_EPISODES=20 GOLDEN_SEED_START=4200 ./isaaclab/run_golden_quality_gate.sh
```

The formal threshold is 20 episodes with at least 90% expert success and deterministic replay error
at or below `1e-3`. All stages use one headless, camera-free environment and run sequentially under
the GPU/RAM watchdog.

The formal 20-seed gate has been exercised locally with 20/20 successes and exact replay of all
1,640 transitions. Its isolated artifacts live under `isaaclab/data/golden_expert.hdf5` and
`isaaclab/logs/golden_quality/formal`; the two-seed smoke artifacts remain separate.

## Bounded overfit and deployment check

After the formal gate passes, run:

```bash
./isaaclab/run_golden_overfit.sh
```

The runner verifies the formal dataset hash, creates an episode-level 16/4 train/validation split,
performs one CPU closed-form ridge solve, enforces explicit RMSE gates, verifies model/dataset/task
contract hashes, deploys on locked seeds 9001-9003, evaluates the task and runtime gates, and records
a non-promoted release candidate. No gradient loop, camera pipeline, large model, or production
promotion is involved.

## Safe offline dry-run

Run this command to validate the existing dataset and policy lifecycle without training or simulation:

```bash
./isaaclab/run_closed_loop_dry_run.sh
```

It produces four auditable records:

1. A deterministic whole-episode training plan. It records `optimizer_steps_executed=0`.
2. A deployment preflight bound to the dataset and model SHA-256 digests. It records
   `simulator_started=false` and `actions_sent=0`.
3. An offline evaluation report with locked seeds, aggregate metrics, a Wilson success interval,
   and explicit pass/fail gates.
4. A release-candidate record. Candidate registration does not deploy or promote the policy.

Configurations are versioned under `isaaclab/configs/closed_loop`. The training planner has no
optimizer execution path. The actual smoke trainer separately requires both a reviewed training plan,
`execution.require_explicit_execute=true`, and an explicit `--execute` acknowledgement.

## Executing the smoke loop

Run every smoke stage from the repository root:

```bash
./isaaclab/run_closed_loop_smoke.sh
```

The script performs exactly these stages:

1. Collect two successful scripted-expert episodes into Isaac Lab-compatible HDF5.
2. Validate shapes, finite values, action bounds, episode boundaries, and success labels offline.
3. Replay one episode from its recorded seed and require state errors below `1e-3`.
4. Build a deterministic episode-level training plan, then fit a small RBF/ridge behavior-cloning
   policy in the CPU-only training environment.
5. Verify data/model hashes, deploy on three unseen seeds, and require the real task success condition.
6. Write any failed seed and metrics to a machine-readable hard-case queue for the next collection round.

The saved model is fitted only on the training split. Validation episodes are never mixed back into
the candidate model. This removes the leakage that was acceptable in the earliest interface smoke.

## Layer boundaries

- `training.py`: streaming dataset inventory, deterministic episode splits, hard resource caps, and
  immutable training plans. It cannot execute an optimizer.
- `deployment.py`: offline model/data/task contract and safety-profile preflight.
- `policy.py`: model-neutral inference protocol plus bounds, rate limiting, late-result rejection,
  safe fallback, and classified runtime diagnostics.
- `evaluation.py`: locked-seed coverage, task metrics, runtime metrics, failure taxonomy, confidence
  interval, and configurable acceptance gates.
- `release.py`: hash-bound candidate registration after both preflight and evaluation pass.

The training environment is `/home/limx/tsinghua/manip_research/env_train` and contains only NumPy
and h5py. Training commands run with `CUDA_VISIBLE_DEVICES` empty. Simulator stages remain headless,
single-environment, camera-free, and protected by the same VRAM/RAM watchdog as the task smoke test.

Generated smoke artifacts are ignored by Git:

- `isaaclab/data/smoke_expert.hdf5`
- `isaaclab/artifacts/smoke_bc_policy.npz`
- `isaaclab/artifacts/smoke_bc_policy.json`
- `isaaclab/data/hard_cases_smoke.json`
- `isaaclab/logs/closed_loop/summary.json`
- `isaaclab/data/golden_smoke.hdf5`
- `isaaclab/data/golden_expert.hdf5`
- `isaaclab/logs/golden_quality/**/*.json`
- `isaaclab/logs/golden_overfit/*.json`
- `isaaclab/artifacts/golden_*`

This policy is an interface test, not a useful learning baseline. Scaling data volume, adding cameras,
or installing VLA/WAM dependencies requires a separate explicit step.
