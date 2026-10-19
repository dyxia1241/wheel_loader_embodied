#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi

source "$ISAACLAB_ENV/bin/activate"
export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 12000 )); then
  printf 'Refusing to start: only %s MiB GPU memory is free; 12000 MiB is required.\n' "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing to start: less than 16 GiB system memory is available.\n' >&2
  exit 2
fi

"$ISAACLAB_ROOT/isaaclab.sh" -p \
  "$PROJECT_ROOT/isaaclab/scripts/run_fixed_operation.py" \
  --device cuda:0 --steps "${ISAAC_STEPS:-2400}" "$@" &
sim_pid=$!
guard_reason=""
peak_gpu_used_mib=0
minimum_mem_available_kib="$mem_available_kib"
trap 'kill -TERM "$sim_pid" 2>/dev/null || true' INT TERM

while kill -0 "$sim_pid" 2>/dev/null; do
  gpu_used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')"
  mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( gpu_used_mib > peak_gpu_used_mib )); then
    peak_gpu_used_mib="$gpu_used_mib"
  fi
  if (( mem_available_kib < minimum_mem_available_kib )); then
    minimum_mem_available_kib="$mem_available_kib"
  fi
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
  printf 'Resource watchdog stopped Isaac Sim: %s\n' "$guard_reason" >&2
  exit 86
fi
printf 'RESOURCE_GUARD_PASS peak_gpu_used_mib=%s minimum_mem_available_gib=%s\n' \
  "$peak_gpu_used_mib" "$((minimum_mem_available_kib / 1048576))"
exit "$sim_status"
