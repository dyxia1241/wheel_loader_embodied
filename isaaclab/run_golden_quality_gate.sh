#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
TRAIN_ENV="${TRAIN_ENV:-$MANIP_ROOT/env_train}"
EPISODES="${GOLDEN_EPISODES:-2}"
SEED_START="${GOLDEN_SEED_START:-4200}"

if (( EPISODES >= 20 )); then
  PROFILE="formal"
  DEFAULT_DATASET="$PROJECT_ROOT/isaaclab/data/golden_expert.hdf5"
else
  PROFILE="smoke"
  DEFAULT_DATASET="$PROJECT_ROOT/isaaclab/data/golden_smoke.hdf5"
fi
LOG_DIR="${GOLDEN_LOG_DIR:-$PROJECT_ROOT/isaaclab/logs/golden_quality/$PROFILE}"
DATASET="${GOLDEN_DATASET:-$DEFAULT_DATASET}"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi
if [[ ! -x "$TRAIN_ENV/bin/python" ]]; then
  printf 'Missing CPU-only training environment: %s\n' "$TRAIN_ENV" >&2
  exit 1
fi
if (( EPISODES < 1 || EPISODES > 50 )); then
  printf 'GOLDEN_EPISODES must be between 1 and 50.\n' >&2
  exit 2
fi

mkdir -p "$LOG_DIR" "$(dirname "$DATASET")"
export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

seeds=()
for ((index = 0; index < EPISODES; index++)); do
  seeds+=("$((SEED_START + index))")
done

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

run_guarded_sim expert-validation \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/validate_scripted_expert.py" \
  --device cuda:0 --seeds "${seeds[@]}" --min-success-rate 0.9 \
  --report "$LOG_DIR/expert_validation.json"

run_guarded_sim golden-collection \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/collect_golden_dataset.py" \
  --device cuda:0 --seeds "${seeds[@]}" \
  --validation-report "$LOG_DIR/expert_validation.json" \
  --output "$DATASET" --report "$LOG_DIR/collection.json" --replace

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/validate_golden_dataset.py" \
  --dataset "$DATASET" --seeds "${seeds[@]}" --min-episodes "$EPISODES" \
  --report "$LOG_DIR/dataset_validation.json"

run_guarded_sim deterministic-replay \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/replay_golden_dataset.py" \
  --device cuda:0 --dataset "$DATASET" --atol 0.001 \
  --report "$LOG_DIR/replay.json"

CUDA_VISIBLE_DEVICES="" "$TRAIN_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/closed_loop/summarize_golden_quality_gate.py" \
  --expert-report "$LOG_DIR/expert_validation.json" \
  --collection-report "$LOG_DIR/collection.json" \
  --validation-report "$LOG_DIR/dataset_validation.json" \
  --replay-report "$LOG_DIR/replay.json" --formal-min-episodes 20 \
  --peak-gpu-mib "$peak_gpu_used_mib" \
  --minimum-memory-gib "$((minimum_mem_available_kib / 1048576))" \
  --output "$LOG_DIR/summary.json"

printf 'GOLDEN_QUALITY_GATE_PASS profile=%s episodes=%s dataset=%s peak_gpu_used_mib=%s\n' \
  "$PROFILE" "$EPISODES" "$DATASET" "$peak_gpu_used_mib"
