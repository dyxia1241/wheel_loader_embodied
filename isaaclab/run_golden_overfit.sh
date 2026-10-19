#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
TRAIN_ENV="${TRAIN_ENV:-$MANIP_ROOT/env_train}"
DATASET="$PROJECT_ROOT/isaaclab/data/golden_expert.hdf5"
FORMAL_GATE="$PROJECT_ROOT/isaaclab/logs/golden_quality/formal/summary.json"
LOG_DIR="$PROJECT_ROOT/isaaclab/logs/golden_overfit"
MODEL="$PROJECT_ROOT/isaaclab/artifacts/golden_bc_policy.npz"
MANIFEST="$PROJECT_ROOT/isaaclab/artifacts/golden_bc_policy.json"
TRAINING_PLAN="$PROJECT_ROOT/isaaclab/artifacts/golden_training_plan.json"
FIT_REPORT="$LOG_DIR/fit_validation.json"
PREFLIGHT="$PROJECT_ROOT/isaaclab/artifacts/golden_deployment_preflight.json"
DEPLOYMENT="$LOG_DIR/deployment.json"
EVALUATION="$LOG_DIR/evaluation.json"
HARD_CASES="$PROJECT_ROOT/isaaclab/data/golden_hard_cases.json"
RELEASE_CANDIDATE="$PROJECT_ROOT/isaaclab/artifacts/golden_release_candidate.json"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi
if [[ ! -x "$TRAIN_ENV/bin/python" ]]; then
  printf 'Missing CPU-only training environment: %s\n' "$TRAIN_ENV" >&2
  exit 1
fi

mkdir -p "$LOG_DIR" "$(dirname "$MODEL")" "$(dirname "$HARD_CASES")"
export OMNI_KIT_ACCEPT_EULA=yes
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/validate_formal_golden_gate.py" \
  --summary "$FORMAL_GATE" --dataset "$DATASET"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/plan_training_run.py" \
  --config "$PROJECT_ROOT/isaaclab/configs/closed_loop/training_golden_state_bc.json" \
  --dataset "$DATASET" --output "$TRAINING_PLAN"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/train_bc_smoke.py" \
  --dataset "$DATASET" --model "$MODEL" --manifest "$MANIFEST" \
  --training-plan "$TRAINING_PLAN" --execute

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/validate_bc_fit.py" \
  --manifest "$MANIFEST" --model "$MODEL" --dataset "$DATASET" \
  --max-train-rmse 0.001 --max-holdout-rmse 0.005 --report "$FIT_REPORT"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/preflight_policy_deployment.py" \
  --config "$PROJECT_ROOT/isaaclab/configs/closed_loop/deployment_headless.json" \
  --manifest "$MANIFEST" --model "$MODEL" --dataset "$DATASET" --output "$PREFLIGHT"

peak_gpu_used_mib=0
minimum_mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
if (( gpu_free_mib < 12000 )); then
  printf 'Refusing deployment: only %s MiB GPU memory is free.\n' "$gpu_free_mib" >&2
  exit 2
fi
if (( minimum_mem_available_kib < 16777216 )); then
  printf 'Refusing deployment: less than 16 GiB system memory is available.\n' >&2
  exit 2
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$ISAACLAB_ROOT/isaaclab.sh" -p \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/deploy_policy_smoke.py" \
  --device cuda:0 --model "$MODEL" --manifest "$MANIFEST" --dataset "$DATASET" \
  --deployment-config "$PROJECT_ROOT/isaaclab/configs/closed_loop/deployment_headless.json" \
  --seeds 9001 9002 9003 --report "$DEPLOYMENT" --hard-cases "$HARD_CASES" &
sim_pid=$!
guard_reason=""
trap 'kill -TERM "$sim_pid" 2>/dev/null || true' INT TERM
while kill -0 "$sim_pid" 2>/dev/null; do
  gpu_used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')"
  mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  (( gpu_used_mib > peak_gpu_used_mib )) && peak_gpu_used_mib="$gpu_used_mib"
  (( mem_available_kib < minimum_mem_available_kib )) && minimum_mem_available_kib="$mem_available_kib"
  if (( gpu_used_mib > 22000 )); then
    guard_reason="GPU memory exceeded 22000 MiB"
    kill -TERM "$sim_pid" 2>/dev/null || true
    break
  fi
  if (( mem_available_kib < 4194304 )); then
    guard_reason="available system memory fell below 4 GiB"
    kill -TERM "$sim_pid" 2>/dev/null || true
    break
  fi
  sleep 2
done

set +e
wait "$sim_pid"
sim_status=$?
set -e
if [[ -n "$guard_reason" ]]; then
  printf 'Resource watchdog stopped deployment: %s\n' "$guard_reason" >&2
  exit 86
fi
if (( sim_status != 0 )); then
  printf 'Deployment failed with status %s.\n' "$sim_status" >&2
  exit "$sim_status"
fi

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/evaluate_policy_report.py" \
  --config "$PROJECT_ROOT/isaaclab/configs/closed_loop/evaluation_smoke.json" \
  --deployment-report "$DEPLOYMENT" --output "$EVALUATION"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/register_release_candidate.py" \
  --manifest "$MANIFEST" --preflight "$PREFLIGHT" --evaluation "$EVALUATION" \
  --output "$RELEASE_CANDIDATE"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/summarize_golden_overfit.py" \
  --formal-gate "$FORMAL_GATE" --manifest "$MANIFEST" --fit-report "$FIT_REPORT" \
  --preflight "$PREFLIGHT" --deployment "$DEPLOYMENT" --evaluation "$EVALUATION" \
  --release-candidate "$RELEASE_CANDIDATE" --peak-gpu-mib "$peak_gpu_used_mib" \
  --minimum-memory-gib "$((minimum_mem_available_kib / 1048576))" \
  --output "$LOG_DIR/summary.json"

printf 'GOLDEN_OVERFIT_PIPELINE_PASS model=%s evaluation=%s peak_gpu_used_mib=%s\n' \
  "$MODEL" "$EVALUATION" "$peak_gpu_used_mib"
