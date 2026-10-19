#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
TRAIN_ENV="${TRAIN_ENV:-$MANIP_ROOT/env_train}"
LOG_DIR="$PROJECT_ROOT/isaaclab/logs/closed_loop"
DATASET="$PROJECT_ROOT/isaaclab/data/smoke_expert.hdf5"
MODEL="$PROJECT_ROOT/isaaclab/artifacts/smoke_bc_policy.npz"
MANIFEST="$PROJECT_ROOT/isaaclab/artifacts/smoke_bc_policy.json"
TRAINING_PLAN="$PROJECT_ROOT/isaaclab/artifacts/training_plan.json"
PREFLIGHT="$PROJECT_ROOT/isaaclab/artifacts/deployment_preflight.json"
EVALUATION="$LOG_DIR/evaluation.json"
RELEASE_CANDIDATE="$PROJECT_ROOT/isaaclab/artifacts/release_candidate.json"
HARD_CASES="$PROJECT_ROOT/isaaclab/data/hard_cases_smoke.json"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi
if [[ ! -x "$TRAIN_ENV/bin/python" ]]; then
  "$PROJECT_ROOT/isaaclab/scripts/setup_train_environment.sh"
fi

mkdir -p "$(dirname "$DATASET")" "$(dirname "$MODEL")" "$LOG_DIR"
export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

peak_gpu_used_mib=0
minimum_mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
current_pid=""
trap '[[ -n "$current_pid" ]] && kill -TERM "$current_pid" 2>/dev/null || true' INT TERM

run_guarded_sim() {
  local stage="$1"
  shift
  local gpu_free_mib
  local mem_available_kib
  gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
  mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( gpu_free_mib < 12000 )); then
    printf 'Refusing %s: only %s MiB GPU memory is free.\n' "$stage" "$gpu_free_mib" >&2
    exit 2
  fi
  if (( mem_available_kib < 16777216 )); then
    printf 'Refusing %s: less than 16 GiB system memory is available.\n' "$stage" >&2
    exit 2
  fi

  "$ISAACLAB_ROOT/isaaclab.sh" -p "$@" &
  current_pid=$!
  local guard_reason=""
  while kill -0 "$current_pid" 2>/dev/null; do
    local gpu_used_mib
    gpu_used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
    (( gpu_used_mib > peak_gpu_used_mib )) && peak_gpu_used_mib="$gpu_used_mib"
    (( mem_available_kib < minimum_mem_available_kib )) && minimum_mem_available_kib="$mem_available_kib"
    if (( gpu_used_mib > 22000 )); then
      guard_reason="GPU memory exceeded 22000 MiB"
      kill -TERM "$current_pid" 2>/dev/null || true
      break
    fi
    if (( mem_available_kib < 4194304 )); then
      guard_reason="available system memory fell below 4 GiB"
      kill -TERM "$current_pid" 2>/dev/null || true
      break
    fi
    sleep 2
  done

  set +e
  wait "$current_pid"
  local stage_status=$?
  set -e
  current_pid=""
  if [[ -n "$guard_reason" ]]; then
    printf 'Resource watchdog stopped %s: %s\n' "$stage" "$guard_reason" >&2
    exit 86
  fi
  if (( stage_status != 0 )); then
    printf 'Stage %s failed with status %s.\n' "$stage" "$stage_status" >&2
    exit "$stage_status"
  fi
}

run_guarded_sim collect \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/collect_smoke_dataset.py" \
  --device cuda:0 --episodes 2 --output "$DATASET" --report "$LOG_DIR/collect.json"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/validate_smoke_dataset.py" \
  --dataset "$DATASET" --report "$LOG_DIR/validate.json"

run_guarded_sim replay \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/replay_smoke_dataset.py" \
  --device cuda:0 --dataset "$DATASET" --episode 0 --report "$LOG_DIR/replay.json"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/plan_training_run.py" \
  --config "$PROJECT_ROOT/isaaclab/configs/closed_loop/training_state_bc.json" \
  --dataset "$DATASET" --output "$TRAINING_PLAN"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/train_bc_smoke.py" \
  --dataset "$DATASET" --model "$MODEL" --manifest "$MANIFEST" \
  --training-plan "$TRAINING_PLAN" --execute

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/preflight_policy_deployment.py" \
  --config "$PROJECT_ROOT/isaaclab/configs/closed_loop/deployment_headless.json" \
  --manifest "$MANIFEST" --model "$MODEL" --dataset "$DATASET" --output "$PREFLIGHT"

run_guarded_sim deploy \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/deploy_policy_smoke.py" \
  --device cuda:0 --model "$MODEL" --manifest "$MANIFEST" --dataset "$DATASET" \
  --deployment-config "$PROJECT_ROOT/isaaclab/configs/closed_loop/deployment_headless.json" \
  --seeds 9001 9002 9003 --report "$LOG_DIR/deploy.json" --hard-cases "$HARD_CASES"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/evaluate_policy_report.py" \
  --config "$PROJECT_ROOT/isaaclab/configs/closed_loop/evaluation_smoke.json" \
  --deployment-report "$LOG_DIR/deploy.json" --output "$EVALUATION"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/register_release_candidate.py" \
  --manifest "$MANIFEST" --preflight "$PREFLIGHT" --evaluation "$EVALUATION" \
  --output "$RELEASE_CANDIDATE"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/summarize_smoke.py" \
  --log-dir "$LOG_DIR" --manifest "$MANIFEST" --dataset "$DATASET" --model "$MODEL" \
  --hard-cases "$HARD_CASES" \
  --evaluation "$EVALUATION" --release-candidate "$RELEASE_CANDIDATE" \
  --peak-gpu-mib "$peak_gpu_used_mib" \
  --minimum-memory-gib "$((minimum_mem_available_kib / 1048576))" \
  --output "$LOG_DIR/summary.json"

printf 'CLOSED_LOOP_SMOKE_PASS dataset=%s model=%s peak_gpu_used_mib=%s minimum_mem_available_gib=%s\n' \
  "$DATASET" "$MODEL" "$peak_gpu_used_mib" "$((minimum_mem_available_kib / 1048576))"
