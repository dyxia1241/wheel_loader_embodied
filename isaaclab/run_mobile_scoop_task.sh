#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
REPORT="${MOBILE_TASK_REPORT:-$PROJECT_ROOT/isaaclab/logs/mobile_task/smoke.json}"
SEEDS="${MOBILE_TASK_SEEDS:-42 43 44}"
REPORT_DIR="$(dirname "$REPORT")/per_seed"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"

export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 12000 )); then
  printf 'Refusing mobile task: only %s MiB GPU memory is free; 12000 MiB is required.\n' \
    "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing mobile task: less than 16 GiB system memory is available.\n' >&2
  exit 2
fi

guard_reason=""
peak_gpu_used_mib=0
minimum_mem_available_kib="$mem_available_kib"
sim_pid=""
trap '[[ -n "$sim_pid" ]] && kill -TERM "$sim_pid" 2>/dev/null || true' INT TERM
mkdir -p "$REPORT_DIR"
read -r -a seed_values <<< "$SEEDS"
if (( ${#seed_values[@]} < 1 || ${#seed_values[@]} > 5 )); then
  printf 'MOBILE_TASK_SEEDS must contain between one and five integer seeds.\n' >&2
  exit 2
fi
per_seed_reports=()
declare -A seen_seeds=()

for seed in "${seed_values[@]}"; do
  if [[ ! "$seed" =~ ^-?[0-9]+$ ]]; then
    printf 'Invalid seed in MOBILE_TASK_SEEDS: %s\n' "$seed" >&2
    exit 2
  fi
  if [[ -n "${seen_seeds[$seed]+present}" ]]; then
    printf 'Duplicate seed in MOBILE_TASK_SEEDS: %s\n' "$seed" >&2
    exit 2
  fi
  seen_seeds[$seed]=1
  seed_report="$REPORT_DIR/seed_${seed}.json"
  per_seed_reports+=("$seed_report")
  "$ISAACLAB_ROOT/isaaclab.sh" -p \
    "$PROJECT_ROOT/isaaclab/scripts/run_mobile_scoop_task.py" \
    --device cuda:0 --seeds "$seed" --report "$seed_report" "$@" &
  sim_pid=$!
  guard_reason=""

  while kill -0 "$sim_pid" 2>/dev/null; do
    gpu_used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')"
    mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
    (( gpu_used_mib > peak_gpu_used_mib )) && peak_gpu_used_mib="$gpu_used_mib"
    (( mem_available_kib < minimum_mem_available_kib )) && minimum_mem_available_kib="$mem_available_kib"
    if (( gpu_used_mib > 18000 )); then
      guard_reason="total GPU memory exceeded 18000 MiB"
      kill -TERM "$sim_pid" 2>/dev/null || true
      break
    fi
    if (( mem_available_kib < 4194304 )); then
      guard_reason="available system memory fell below 4 GiB"
      kill -TERM "$sim_pid" 2>/dev/null || true
      break
    fi
    sleep 1
  done

  set +e
  wait "$sim_pid"
  sim_status=$?
  set -e
  sim_pid=""
  if [[ -n "$guard_reason" ]]; then
    printf 'Resource watchdog stopped mobile task seed %s: %s\n' "$seed" "$guard_reason" >&2
    exit 86
  fi
  if (( sim_status != 0 )); then
    printf 'Mobile task seed %s failed with status %s.\n' "$seed" "$sim_status" >&2
    exit "$sim_status"
  fi
done

python3 "$PROJECT_ROOT/isaaclab/scripts/summarize_mobile_scoop_task.py" \
  --inputs "${per_seed_reports[@]}" --output "$REPORT"

printf 'MOBILE_TASK_RESOURCE_PASS peak_gpu_used_mib=%s minimum_memory_gib=%s report=%s\n' \
  "$peak_gpu_used_mib" "$((minimum_mem_available_kib / 1048576))" "$REPORT"
